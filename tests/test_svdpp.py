"""End-to-end tests on a local Spark session."""

import numpy as np
import pytest
from pyspark.sql import functions as F

from spark_svdpp import SVDpp, SVDppConfig, cli
from spark_svdpp.algos.kernel import user_vectors
from spark_svdpp.utils.split import split_by_user

pytestmark = pytest.mark.spark


@pytest.fixture(scope='module')
def data(ratings):
    train, test = split_by_user(ratings, 0.2)
    return train.cache(), test.cache()


@pytest.fixture(scope='module')
def model(data):
    return SVDpp(SVDppConfig(n_factors=4, n_epochs=8)).fit(data[0], n_blocks=3)


def test_model_beats_the_global_mean(model, data):
    baseline = data[1].agg(F.sqrt(F.avg((F.col('r') - model.global_mean) ** 2))).first()[0]
    assert model.rmse(data[1]) < 0.9 * baseline
    assert len(model.train_rmse) == 8 and model.train_rmse[-1] < model.train_rmse[0]


def test_training_is_reproducible(model, data):
    again = SVDpp(model.config).fit(data[0], n_blocks=3)
    np.testing.assert_allclose(again.item_params.qi, model.item_params.qi, atol=1e-6)


def test_predict_matches_the_formula(model, spark):
    block = next(block for block in model.blocks.collect() if block.user_ids)
    expected = model.global_mean + block.bu[0] + model.item_params.bi[3]
    expected += user_vectors(block, model.item_params)[0] @ model.item_params.qi[3]
    pairs = spark.createDataFrame([(block.user_ids[0], model.item_ids[3])], 'u int, i int')
    assert model.predict(pairs).first()['r_pred'] == pytest.approx(expected, abs=1e-5)


def test_predict_falls_back_for_unknown_ids(model, spark):
    pairs = spark.createDataFrame([(-1, model.item_ids[0]), (-1, -1)], 'u int, i int')
    result = {row.i: row.r_pred for row in model.predict(pairs).collect()}
    assert result[-1] == pytest.approx(model.global_mean)
    assert result[model.item_ids[0]] == pytest.approx(model.global_mean + model.item_params.bi[0], abs=1e-6)


def test_recommend_leaves_out_rated_items_and_agrees_with_predict(model, data):
    recommendations = model.recommend(5).cache()
    assert recommendations.columns == ['i', 'u', 'r_pred', 'rank']
    assert recommendations.schema['i'].dataType == data[0].schema['i'].dataType
    assert {row['count'] for row in recommendations.groupBy('u').count().collect()} == {5}
    assert recommendations.join(data[0], ['u', 'i']).count() == 0
    check = model.predict(recommendations.withColumnRenamed('r_pred', 'score'))
    assert check.agg(F.max(F.abs(F.col('score') - F.col('r_pred')))).first()[0] < 1e-4


def test_invalid_arguments(model, data):
    with pytest.raises(ValueError, match='top_n'):
        model.recommend(0)
    with pytest.raises(ValueError, match='n_blocks'):
        SVDpp().fit(data[0], n_blocks=0)
    with pytest.raises(ValueError, match='empty'):
        SVDpp().fit(data[0].limit(0))


def test_divergence_is_reported(data):
    rates = dict.fromkeys(['lr_bu', 'lr_bi', 'lr_pu', 'lr_qi', 'lr_yj'], 5.0)
    with np.errstate(all='ignore'), pytest.raises(FloatingPointError, match='diverged'):
        SVDpp(SVDppConfig(n_factors=4, n_epochs=5, **rates)).fit(data[0], n_blocks=2)


def test_cli_writes_recommendations(spark, ratings, tmp_path, monkeypatch):
    source, target = str(tmp_path / 'in.parquet'), str(tmp_path / 'out.parquet')
    ratings.write.parquet(source)
    monkeypatch.setattr(type(spark), 'stop', lambda self: None)  # keep the shared session alive
    cli.main([source, target, '--epochs', '1', '--factors', '2', '--top-n', '3', '--test-fraction', '0.2'])
    assert spark.read.parquet(target).count() == 3 * ratings.select('u').distinct().count()
