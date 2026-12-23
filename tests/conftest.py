import pytest
from pyspark.sql import SparkSession

from spark_svdpp.utils.synthetic import make_ratings


@pytest.fixture(scope='session')
def spark():
    session = (
        SparkSession.builder.master('local[2]')
        .appName('pytest-spark-svdpp')
        .config('spark.ui.enabled', 'false')
        .config('spark.sql.shuffle.partitions', '4')
        # Most tests of the tables use this catalog instead of "lake", so they need no other service.
        .config('spark.sql.catalog.memory', 'org.apache.iceberg.spark.SparkCatalog')
        .config('spark.sql.catalog.memory.catalog-impl', 'org.apache.iceberg.inmemory.InMemoryCatalog')
        .getOrCreate()
    )
    yield session
    session.stop()


@pytest.fixture(scope='session')
def ratings(spark):
    rows = make_ratings(n_users=120, n_items=60, n_per_user=20)
    return spark.createDataFrame(rows, 'i int, u int, r double').cache()
