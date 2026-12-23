"""Iceberg tables for ratings, movie titles, training runs and recommendations."""

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from spark_svdpp.utils.dataset import DEFAULT_COLUMNS, Columns, check_ratings


class Lake:
    """The tables ``ratings``, ``movies``, ``runs`` and ``top_k`` in one namespace, created if needed."""

    def __init__(self, spark: SparkSession, namespace: str = 'lake.svdpp') -> None:
        self.spark = spark
        self.ratings, self.movies, self.runs, self.top_k = (
            f'{namespace}.{name}' for name in ('ratings', 'movies', 'runs', 'top_k')
        )
        if spark.catalog.tableExists(self.top_k):  # the last one to be created
            return
        spark.sql(f'CREATE NAMESPACE IF NOT EXISTS {namespace}')
        spark.sql(f"""
            CREATE TABLE IF NOT EXISTS {self.ratings} (u BIGINT, i BIGINT, r DOUBLE, rated_at TIMESTAMP)
            USING iceberg""")
        # Without an order, a merge writes one small file per shuffle partition.
        spark.sql(f'ALTER TABLE {self.ratings} WRITE ORDERED BY u, i')
        spark.sql(f'CREATE TABLE IF NOT EXISTS {self.movies} (i BIGINT, title STRING) USING iceberg')
        spark.sql(f"""
            CREATE TABLE IF NOT EXISTS {self.runs} (
                run_id STRING, ratings_snapshot_id BIGINT,
                n_factors INT, n_epochs INT, lr DOUBLE, reg DOUBLE, seed BIGINT, n_blocks INT,
                test_fraction DOUBLE, train_rmse DOUBLE, test_rmse DOUBLE,
                created_at TIMESTAMP, published_at TIMESTAMP)
            USING iceberg""")
        # Sorted by user and in small row groups, so that a lookup of one user can skip most of a run.
        spark.sql(f"""
            CREATE TABLE IF NOT EXISTS {self.top_k} (
                run_id STRING, u BIGINT, i BIGINT, r_pred DOUBLE, rank INT)
            USING iceberg PARTITIONED BY (run_id)
            TBLPROPERTIES ('write.parquet.row-group-size-bytes' = '8388608')""")
        spark.sql(f'ALTER TABLE {self.top_k} WRITE ORDERED BY u, rank')

    def import_ratings(
        self, batch: DataFrame, columns: Columns = DEFAULT_COLUMNS, time_col: str = 'rated_at'
    ) -> int:
        """Merge a batch into the ratings and return the number of new or changed rows.

        The latest rating of a (user, item) pair wins, and the highest one if the times are equal. So the
        result does not depend on the order of the batches. A newer rating with the same score updates
        ``rated_at``: otherwise, a late rating from between the two times would replace the score.
        """
        check_ratings(batch, (*columns, time_col), columns.rating)
        latest = (
            batch.select(
                F.col(columns.user).cast('bigint').alias('u'),
                F.col(columns.item).cast('bigint').alias('i'),
                F.struct(
                    F.col(time_col).cast('timestamp').alias('rated_at'),
                    F.col(columns.rating).cast('double').alias('r'),
                ).alias('rating'),
            )
            .groupBy('u', 'i')
            .agg(F.max('rating').alias('rating'))
            .select('u', 'i', 'rating.r', 'rating.rated_at')
        )
        same_pair = 'ratings.u = s.u AND ratings.i = s.i'
        newer = '(s.rated_at, s.r) > (ratings.rated_at, ratings.r)'
        # MERGE rewrites every file with a matching row, even if no row changes. So leave those rows out.
        changes = self.spark.sql(
            f"""SELECT s.* FROM {{latest}} s LEFT JOIN {self.ratings} ON {same_pair}
            WHERE ratings.u IS NULL OR {newer}""",
            latest=latest,
        ).persist()
        try:
            n_changes = changes.count()
            if n_changes:
                # Not in SQL: Spark 4.1.4 cannot plan a MERGE from a view that reads the target table.
                (
                    changes.alias('s')
                    .mergeInto(self.ratings, F.expr(same_pair))
                    .whenMatched(F.expr(newer))
                    .updateAll()
                    .whenNotMatched()
                    .insertAll()
                    .merge()
                )
        finally:
            changes.unpersist()
        return n_changes

    def import_movies(self, movies: DataFrame) -> None:
        """Replace the movie titles by the rows (i, title)."""
        movies = movies.select(F.col('i').cast('bigint'), F.col('title').cast('string'))
        counts = movies.agg(
            F.count('*').alias('rows'),
            F.count_if(F.expr('i IS NOT NULL AND title IS NOT NULL')).alias('complete'),
            F.countDistinct('i').alias('items'),
        ).first()
        if not counts.rows or not counts.rows == counts.complete == counts.items:
            raise ValueError(f'each row needs a title and its own item ID, but found {counts}')
        movies.coalesce(1).writeTo(self.movies).overwrite(F.lit(True))

    def ratings_snapshot(self) -> int:
        """Return the ID of the current version of the ratings."""
        row = self.spark.sql(f"SELECT snapshot_id FROM {self.ratings}.refs WHERE name = 'main'").first()
        if row is None:
            raise ValueError(f'{self.ratings} is empty; import ratings first')
        return row.snapshot_id

    def read_ratings(self, snapshot_id: int) -> DataFrame:
        """Return the ratings as they were in a snapshot."""
        return self.spark.read.option('versionAsOf', snapshot_id).table(self.ratings)

    def check_unpublished(self, run_id: str) -> None:
        """Raise an error if the run is published, because readers may already use it."""
        published = self.spark.table(self.runs).filter('published_at IS NOT NULL')
        if published.filter(F.col('run_id') == run_id).count():
            raise ValueError(f'run {run_id!r} is already published; use another run ID')

    def record_run(self, run: dict) -> None:
        """Add an unpublished run, or replace the one with the same ID."""
        row = self.spark.createDataFrame([run], self.spark.table(self.runs).schema)
        self.spark.sql(
            f"""MERGE INTO {self.runs} t USING {{row}} s ON t.run_id = s.run_id
            WHEN MATCHED THEN UPDATE SET * WHEN NOT MATCHED THEN INSERT *""",
            row=row,
        )

    def write_top_k(self, run_id: str, recommendations: DataFrame) -> None:
        """Write the recommendations of a run in place of any that it already has."""
        rows = recommendations.select(F.lit(run_id).alias('run_id'), 'u', 'i', 'r_pred', 'rank')
        rows.persist()  # sorting reads them twice
        try:
            rows.writeTo(self.top_k).overwritePartitions()
        finally:
            rows.unpersist()

    def mark_published(self, run_id: str) -> None:
        """Make a run visible to readers. This must be the last step."""
        self.spark.sql(
            f'UPDATE {self.runs} SET published_at = current_timestamp() WHERE run_id = :run_id',
            {'run_id': run_id},
        )
