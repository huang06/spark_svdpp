"""Command line interface: train SVD++ on a Parquet file and write top-N recommendations."""

import argparse
import logging

from pyspark.sql import DataFrame, SparkSession

from spark_svdpp.algos.svdpp import SVDpp, SVDppConfig
from spark_svdpp.utils.dataset import Columns
from spark_svdpp.utils.split import split_by_user

logger = logging.getLogger(__name__)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the command line."""
    default = SVDppConfig()
    parser = argparse.ArgumentParser(
        prog='spark-svdpp', description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument('input', help='Parquet data with item, user and rating columns')
    parser.add_argument('output', help='where to write the recommendations as Parquet')
    parser.add_argument('--master', help='Spark master URL; leave out to use the Spark configuration')
    parser.add_argument('--overwrite', action='store_true', help='replace existing output')
    parser.add_argument('--item-col', default='i')
    parser.add_argument('--user-col', default='u')
    parser.add_argument('--rating-col', default='r')
    parser.add_argument('--top-n', type=int, default=10)
    parser.add_argument('--blocks', type=int, help='user partitions; leave out to use the Spark parallelism')
    parser.add_argument('--factors', type=int, default=default.n_factors)
    parser.add_argument('--epochs', type=int, default=default.n_epochs)
    parser.add_argument('--lr', type=float, default=default.lr_bu, help='learning rate of all parameters')
    parser.add_argument('--reg', type=float, default=default.reg_bu, help='regularization of all parameters')
    parser.add_argument('--seed', type=int, default=default.seed)
    parser.add_argument(
        '--test-fraction',
        type=float,
        default=0.0,
        help='if positive, first train on the rest and report the RMSE on this fraction of the ratings',
    )
    return parser.parse_args(argv)


def evaluate(ratings: DataFrame, estimator: SVDpp, test_fraction: float, n_blocks: int | None) -> float:
    """Train on a part of the ratings and return the RMSE on the held-out rest."""
    train, test = split_by_user(ratings, test_fraction, estimator.config.seed, estimator.columns)
    model = estimator.fit(train, n_blocks)
    rmse = model.rmse(test)
    model.unpersist()
    return rmse


def main(argv: list[str] | None = None) -> None:
    """Run the application."""
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(name)s: %(message)s')
    logging.getLogger('py4j').setLevel(logging.WARNING)
    rates = {f'lr_{name}': args.lr for name in ('bu', 'bi', 'pu', 'qi', 'yj')}
    penalties = {f'reg_{name}': args.reg for name in ('bu', 'bi', 'pu', 'qi', 'yj')}
    config = SVDppConfig(n_factors=args.factors, n_epochs=args.epochs, seed=args.seed, **rates, **penalties)
    estimator = SVDpp(config, Columns(args.item_col, args.user_col, args.rating_col))

    builder = SparkSession.builder.appName('spark-svdpp')
    if args.master:
        builder = builder.master(args.master)
    spark = builder.getOrCreate()
    try:
        ratings = spark.read.parquet(args.input)
        if args.test_fraction:
            rmse = evaluate(ratings, estimator, args.test_fraction, args.blocks)
            logger.info('test RMSE %.4f; training again on all ratings', rmse)
        model = estimator.fit(ratings, args.blocks)
        mode = 'overwrite' if args.overwrite else 'errorifexists'
        model.recommend(args.top_n).write.parquet(args.output, mode=mode)
        logger.info('wrote the recommendations to %s', args.output)
    finally:
        spark.stop()


if __name__ == '__main__':
    main()
