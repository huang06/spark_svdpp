"""Split ratings into training and test data."""

from pyspark.sql import DataFrame, Window
from pyspark.sql import functions as F

from spark_svdpp.utils.dataset import DEFAULT_COLUMNS, Columns, clean_ratings


def split_by_user(
    ratings: DataFrame, test_fraction: float = 0.2, seed: int = 9999, columns: Columns = DEFAULT_COLUMNS
) -> tuple[DataFrame, DataFrame]:
    """Hold out a fraction of every user's ratings and return (train, test).

    Splitting within users, not between them, keeps every test user in the training data, which SVD++ needs
    to predict anything personal. Each user keeps at least one training rating.
    """
    if not 0 < test_fraction < 1:
        raise ValueError(f'test_fraction must be between 0 and 1, got {test_fraction!r}')
    user = Window.partitionBy(columns.user)
    order = F.xxhash64(columns.user, columns.item, F.lit(seed))
    ranked = (
        clean_ratings(ratings, columns)
        .withColumn('_rank', F.row_number().over(user.orderBy(order, columns.item)))
        .withColumn('_is_test', F.col('_rank') <= F.floor(F.count('*').over(user) * test_fraction))
    )
    train = ranked.filter(~F.col('_is_test')).drop('_rank', '_is_test')
    test = ranked.filter('_is_test').drop('_rank', '_is_test')
    return train, test
