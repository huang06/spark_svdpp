"""Validate and index rating data."""

from typing import NamedTuple

from pyspark.sql import DataFrame
from pyspark.sql import functions as F
from pyspark.sql.types import IntegerType, StructField, StructType


class Columns(NamedTuple):
    """Names of the rating columns."""

    item: str = 'i'
    user: str = 'u'
    rating: str = 'r'

    @property
    def prediction(self) -> str:
        """Name of the prediction column."""
        return f'{self.rating}_pred'


DEFAULT_COLUMNS = Columns()


def clean_ratings(ratings: DataFrame, columns: Columns = DEFAULT_COLUMNS) -> DataFrame:
    """Return (user, item, rating) rows with one row per pair; repeated ratings of a pair are averaged."""
    missing = [name for name in columns if name not in ratings.columns]
    if missing:
        raise ValueError(f'columns {missing} not in data, which has {ratings.columns}')
    selected = ratings.select(columns.user, columns.item, F.col(columns.rating).cast('double'))
    invalid = F.isnan(columns.rating)
    for name in columns:
        invalid = invalid | F.col(name).isNull()
    n_invalid = selected.filter(invalid).count()
    if n_invalid:
        raise ValueError(f'{n_invalid} rows have a null user, a null item or an invalid rating')
    return selected.groupBy(columns.user, columns.item).agg(F.avg(columns.rating).alias(columns.rating))


def index_items(ratings: DataFrame, columns: Columns = DEFAULT_COLUMNS) -> tuple[list, DataFrame]:
    """Return the sorted item IDs and the ratings as (user, item_index, rating) rows."""
    item_ids = [row[0] for row in ratings.select(columns.item).distinct().orderBy(columns.item).collect()]
    schema = StructType(
        [
            StructField(columns.item, ratings.schema[columns.item].dataType),
            StructField('item_index', IntegerType()),
        ]
    )
    index = ratings.sparkSession.createDataFrame([(item, n) for n, item in enumerate(item_ids)], schema)
    indexed = ratings.join(F.broadcast(index), columns.item).select(
        columns.user, 'item_index', columns.rating
    )
    return item_ids, indexed
