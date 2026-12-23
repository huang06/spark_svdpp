import pytest
from pyspark.sql import SparkSession

from spark_svdpp.utils.synthetic import make_ratings


@pytest.fixture(scope='session')
def spark(tmp_path_factory):
    session = (
        SparkSession.builder.master('local[2]')
        .appName('pytest-spark-svdpp')
        .config('spark.ui.enabled', 'false')
        .config('spark.sql.shuffle.partitions', '4')
        .config('spark.sql.catalog.lake.warehouse', str(tmp_path_factory.mktemp('warehouse')))
        .getOrCreate()
    )
    yield session
    session.stop()


@pytest.fixture(scope='session')
def ratings(spark):
    rows = make_ratings(n_users=120, n_items=60, n_per_user=20)
    return spark.createDataFrame(rows, 'i int, u int, r double').cache()
