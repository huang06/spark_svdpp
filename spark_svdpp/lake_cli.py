"""Command line interface of the Iceberg tables: import data, train on it and publish the result."""

import argparse
import logging
import uuid
from datetime import UTC, datetime

from spark_svdpp.algos.svdpp import SVDpp
from spark_svdpp.cli import add_column_arguments, add_training_arguments, evaluate, make_config, start_spark
from spark_svdpp.lake import Lake
from spark_svdpp.utils.dataset import Columns

logger = logging.getLogger(__name__)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the command line."""
    options = {'formatter_class': argparse.ArgumentDefaultsHelpFormatter}
    parser = argparse.ArgumentParser(prog='spark-svdpp-lake', description=__doc__, **options)
    commands = parser.add_subparsers(required=True)

    command = commands.add_parser('import', help='merge a batch of ratings into the ratings table', **options)
    command.set_defaults(run=import_ratings)
    command.add_argument('input', help='Parquet data with item, user, rating and time columns')
    add_column_arguments(command)
    command.add_argument('--time-col', default='rated_at')

    command = commands.add_parser('import-movies', help='replace the movie titles', **options)
    command.set_defaults(run=import_movies)
    command.add_argument('input', help='the file u.item of MovieLens 100K')

    command = commands.add_parser('train', help='train on the ratings table and publish the top k', **options)
    command.set_defaults(run=train)
    command.add_argument('--run-id', help='ID of a failed run to replace; leave out for a new run')
    command.add_argument(
        '--snapshot-id', type=int, help='version of the ratings; leave out for the current one'
    )
    add_training_arguments(command)

    for command in commands.choices.values():
        command.add_argument('--master', help='Spark master URL; leave out to use the Spark configuration')
    return parser.parse_args(argv)


def import_ratings(lake: Lake, args: argparse.Namespace) -> None:
    """Import a batch of ratings."""
    columns = Columns(args.item_col, args.user_col, args.rating_col)
    n_changes = lake.import_ratings(lake.spark.read.parquet(args.input), columns, args.time_col)
    logger.info('%d new or changed ratings', n_changes)


def import_movies(lake: Lake, args: argparse.Namespace) -> None:
    """Import the movie titles of MovieLens 100K."""
    # The file has more columns, which Spark ignores.
    movies = lake.spark.read.csv(
        args.input, sep='|', quote='', encoding='ISO-8859-1', schema='i bigint, title string'
    )
    lake.import_movies(movies)
    logger.info('%d movies', lake.spark.table(lake.movies).count())


def train(lake: Lake, args: argparse.Namespace) -> None:
    """Train on one version of the ratings and publish the recommendations."""
    run_id = args.run_id or str(uuid.uuid7())
    lake.check_unpublished(run_id)
    created_at = datetime.now(UTC)
    snapshot_id = args.snapshot_id or lake.ratings_snapshot()
    logger.info('run %s uses snapshot %d of the ratings', run_id, snapshot_id)
    ratings = lake.read_ratings(snapshot_id)
    estimator = SVDpp(make_config(args))
    n_blocks = args.blocks or lake.spark.sparkContext.defaultParallelism
    test_rmse = evaluate(ratings, estimator, args.test_fraction, n_blocks) if args.test_fraction else None
    model = estimator.fit(ratings, n_blocks)
    lake.record_run(
        {
            'run_id': run_id,
            'ratings_snapshot_id': snapshot_id,
            'n_factors': args.factors,
            'n_epochs': args.epochs,
            'lr': args.lr,
            'reg': args.reg,
            'seed': args.seed,
            'n_blocks': n_blocks,
            'test_fraction': args.test_fraction,
            'train_rmse': model.train_rmse[-1],
            'test_rmse': test_rmse,
            'created_at': created_at,
        }
    )
    lake.write_top_k(run_id, model.recommend(args.top_n))
    lake.mark_published(run_id)
    logger.info('published run %s', run_id)


def main(argv: list[str] | None = None) -> None:
    """Run the application."""
    args = parse_args(argv)
    spark = start_spark('spark-svdpp-lake', args.master)
    try:
        args.run(Lake(spark), args)
    finally:
        spark.stop()


if __name__ == '__main__':
    main()
