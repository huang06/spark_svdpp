"""Tests of loading, indexing and splitting."""

import pytest

from spark_svdpp.utils.dataset import clean_ratings, index_items
from spark_svdpp.utils.split import split_by_user

pytestmark = pytest.mark.spark
SCHEMA = 'i string, u int, r double'


def test_clean_ratings_averages_duplicates(spark):
    df = spark.createDataFrame([('a', 1, 2.0), ('a', 1, 4.0), ('b', 1, 5.0)], SCHEMA)
    assert sorted(map(tuple, clean_ratings(df).collect())) == [(1, 'a', 3.0), (1, 'b', 5.0)]


@pytest.mark.parametrize('row', [(None, 1, 2.0), ('a', None, 2.0), ('a', 1, None), ('a', 1, float('nan'))])
def test_clean_ratings_rejects_invalid_rows(spark, row):
    with pytest.raises(ValueError, match='1 rows'):
        clean_ratings(spark.createDataFrame([row, ('b', 2, 1.0)], SCHEMA))


def test_clean_ratings_rejects_missing_columns(spark):
    with pytest.raises(ValueError, match="'r'"):
        clean_ratings(spark.createDataFrame([(1, 2)], 'i int, u int'))


def test_index_items(spark):
    df = spark.createDataFrame([('b', 1, 2.0), ('a', 1, 4.0), ('b', 2, 5.0)], SCHEMA)
    item_ids, indexed = index_items(df)
    assert item_ids == ['a', 'b']
    assert sorted(map(tuple, indexed.collect())) == [(1, 0, 4.0), (1, 1, 2.0), (2, 1, 5.0)]


def test_split_by_user(ratings):
    train, test = split_by_user(ratings, test_fraction=0.25)
    pairs = [{(row.u, row.i) for row in part.collect()} for part in (train, test)]
    assert not pairs[0] & pairs[1]
    assert pairs[0] | pairs[1] == {(row.u, row.i) for row in ratings.collect()}
    assert {row['count'] for row in test.groupBy('u').count().collect()} == {5}
    assert {(row.u, row.i) for row in split_by_user(ratings, 0.25)[1].collect()} == pairs[1]


def test_split_keeps_users_with_one_rating_in_train(spark):
    train, test = split_by_user(spark.createDataFrame([('a', 1, 2.0)], SCHEMA), 0.9)
    assert (train.count(), test.count()) == (1, 0)
