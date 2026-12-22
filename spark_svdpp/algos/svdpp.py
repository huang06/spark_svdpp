"""SVD++ on Spark: distributed training, prediction and top-N recommendation.

Ratings are partitioned by user, so each user's parameters live in exactly one partition and stay on the
executors. Only the item parameters are broadcast, trained locally in each partition and averaged per epoch.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Iterator
from dataclasses import dataclass, field

from pyspark import RDD, StorageLevel
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import (
    ArrayType,
    DoubleType,
    FloatType,
    IntegerType,
    StructField,
    StructType,
)

from spark_svdpp.algos.kernel import (
    ItemParams,
    SVDppConfig,
    UpdateSum,
    UserBlock,
    recommend_block,
    train_block,
    user_vectors,
)
from spark_svdpp.utils.dataset import DEFAULT_COLUMNS, Columns, clean_ratings, index_items

logger = logging.getLogger(__name__)


@dataclass
class SVDppModel:
    """A fitted SVD++ model. User parameters stay distributed in ``blocks``."""

    spark: SparkSession
    config: SVDppConfig
    columns: Columns
    global_mean: float
    item_ids: list
    item_params: ItemParams
    blocks: RDD
    user_field: StructField
    item_field: StructField
    train_rmse: list[float] = field(default_factory=list)

    def recommend(self, top_n: int = 10) -> DataFrame:
        """Return the ``top_n`` best unseen items of every training user as (item, user, prediction, rank)."""
        if not isinstance(top_n, int) or top_n <= 0:
            raise ValueError(f'top_n must be a positive integer, got {top_n!r}')
        shared = self.spark.sparkContext.broadcast((self.item_params, self.item_ids))
        global_mean = self.global_mean

        def score(block: UserBlock) -> Iterator[tuple]:
            params, item_ids = shared.value
            for user_id, item, prediction, rank in recommend_block(block, params, global_mean, top_n):
                yield item_ids[item], user_id, prediction, rank

        schema = StructType(
            [
                self.item_field,
                self.user_field,
                StructField(self.columns.prediction, DoubleType()),
                StructField('rank', IntegerType()),
            ]
        )
        return self.spark.createDataFrame(self.blocks.flatMap(score), schema)

    def predict(self, pairs: DataFrame) -> DataFrame:
        """Add a prediction column to a DataFrame of (user, item) pairs.

        Unknown users or items contribute nothing, so the prediction falls back to the remaining bias terms.
        """
        users, items = self._user_factors(), self._item_factors()
        dot = F.aggregate(F.zip_with('_pu', '_qi', lambda x, y: x * y), F.lit(0.0), lambda acc, x: acc + x)
        prediction = F.lit(self.global_mean)
        for term in (F.col('_bu'), F.col('_bi'), dot):
            prediction = prediction + F.coalesce(term.cast('double'), F.lit(0.0))
        return (
            pairs.join(users, self.columns.user, 'left')
            .join(items, self.columns.item, 'left')
            .withColumn(self.columns.prediction, prediction)
            .select(*pairs.columns, self.columns.prediction)
        )

    def rmse(self, ratings: DataFrame) -> float:
        """Return the root mean squared error on a DataFrame of ratings."""
        error = F.col(self.columns.rating) - F.col(self.columns.prediction)
        value = self.predict(ratings).agg(F.sqrt(F.avg(error * error))).first()[0]
        if value is None:
            raise ValueError('cannot compute the RMSE of an empty DataFrame')
        return value

    def unpersist(self) -> None:
        """Release the cached user parameters."""
        self.blocks.unpersist()

    def _user_factors(self) -> DataFrame:
        shared = self.spark.sparkContext.broadcast(self.item_params)

        def rows(block: UserBlock) -> Iterator[tuple]:
            return zip(
                block.user_ids, block.bu.tolist(), user_vectors(block, shared.value).tolist(), strict=True
            )

        schema = StructType(
            [self.user_field, StructField('_bu', FloatType()), StructField('_pu', ArrayType(FloatType()))]
        )
        return self.spark.createDataFrame(self.blocks.flatMap(rows), schema)

    def _item_factors(self) -> DataFrame:
        schema = StructType(
            [self.item_field, StructField('_bi', FloatType()), StructField('_qi', ArrayType(FloatType()))]
        )
        rows = zip(self.item_ids, self.item_params.bi.tolist(), self.item_params.qi.tolist(), strict=True)
        return self.spark.createDataFrame(list(rows), schema)


class SVDpp:
    """SVD++ estimator."""

    def __init__(self, config: SVDppConfig | None = None, columns: Columns = DEFAULT_COLUMNS) -> None:
        self.config = config or SVDppConfig()
        self.columns = columns

    def fit(self, ratings: DataFrame, n_blocks: int | None = None) -> SVDppModel:
        """Train on a DataFrame of ratings.

        ``n_blocks`` is the number of user partitions trained in parallel (default: Spark's parallelism).
        More blocks run faster, but the item parameters are averaged over more partial solutions, so more
        epochs are needed for the same accuracy.
        """
        config, columns = self.config, self.columns
        spark = ratings.sparkSession
        sc = spark.sparkContext
        if n_blocks is None:
            n_blocks = sc.defaultParallelism
        if not isinstance(n_blocks, int) or n_blocks <= 0:
            raise ValueError(f'n_blocks must be a positive integer, got {n_blocks!r}')

        ratings = clean_ratings(ratings, columns).persist(StorageLevel.MEMORY_AND_DISK)
        n_ratings, global_mean = ratings.agg(F.count('*'), F.avg(columns.rating)).first()
        if n_ratings == 0:
            raise ValueError('cannot train on an empty DataFrame')
        item_ids, indexed = index_items(ratings, columns)
        n_items = len(item_ids)

        blocks = (
            indexed.repartition(n_blocks, columns.user)
            .sortWithinPartitions(columns.user, 'item_index')
            .rdd.mapPartitionsWithIndex(lambda index, rows: [UserBlock.build(index, rows, config)])
            .persist(StorageLevel.MEMORY_AND_DISK)
        )
        n_users = blocks.map(lambda block: len(block.user_ids)).sum()
        ratings.unpersist()
        logger.info(
            'training on %d ratings, %d users, %d items in %d blocks', n_ratings, n_users, n_items, n_blocks
        )

        params = ItemParams.initialize(n_items, config)
        history: list[float] = []
        for epoch in range(config.n_epochs):
            shared = sc.broadcast(params)

            def step(block: UserBlock, shared=shared, epoch=epoch) -> tuple:
                return train_block(block, shared.value, global_mean, config, epoch)

            trained = blocks.map(step).persist(StorageLevel.MEMORY_AND_DISK)
            total = trained.map(lambda result: result[1]).treeAggregate(
                UpdateSum(n_items, config.n_factors), UpdateSum.add, UpdateSum.merge
            )
            new_blocks = trained.map(lambda result: result[0]).persist(StorageLevel.MEMORY_AND_DISK)
            new_blocks.count()
            # Unpersist rather than destroy: Spark can still rebuild a lost partition from its lineage.
            trained.unpersist()
            blocks.unpersist()
            shared.unpersist()
            blocks, params = new_blocks, total.apply_to(params)

            history.append(math.sqrt(total.squared_error / n_ratings))
            logger.info('epoch %d/%d: training RMSE %.4f', epoch + 1, config.n_epochs, history[-1])
            if not math.isfinite(history[-1]):
                raise FloatingPointError(f'training diverged in epoch {epoch + 1}; lower the learning rates')

        return SVDppModel(
            spark=spark,
            config=config,
            columns=columns,
            global_mean=global_mean,
            item_ids=item_ids,
            item_params=params,
            blocks=blocks,
            user_field=StructField(columns.user, ratings.schema[columns.user].dataType),
            item_field=StructField(columns.item, ratings.schema[columns.item].dataType),
            train_rmse=history,
        )
