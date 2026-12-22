"""Train SVD++ on MovieLens 100K and show what one user likes and which movies are recommended."""

import argparse
import logging
import sys
from pathlib import Path

from pyspark.sql import SparkSession
from pyspark.sql import functions as F

from spark_svdpp import SVDpp, SVDppConfig
from spark_svdpp.utils.split import split_by_user


def parse_args() -> argparse.Namespace:
    """Parse the command line."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument(
        '--data', type=Path, default=Path('/input/ml-100k'), help='unpacked ml-100k directory'
    )
    parser.add_argument('--master', default='local[*]', help='Spark master URL')
    parser.add_argument('--user', type=int, default=196, help='user to show, from 1 to 943')
    parser.add_argument('--top-n', type=int, default=10)
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--blocks', type=int, default=4)
    return parser.parse_args()


def read_titles(path: Path) -> dict[int, str]:
    """Return the movie titles by item ID."""
    with path.open(encoding='latin-1') as lines:
        return {int(item): title for item, title, *_ in (line.split('|') for line in lines)}


def main() -> None:
    """Run the demo."""
    args = parse_args()
    try:
        titles = read_titles(args.data / 'u.item')
        (args.data / 'u.data').open().close()
    except FileNotFoundError as error:
        sys.exit(f'{error.filename} not found. See "Demo" in README.md for how to get MovieLens 100K.')
    except PermissionError as error:
        sys.exit(f'{error.filename} is not readable. On the host, run: chmod -R a+rX data/ml-100k')

    logging.basicConfig(level=logging.WARNING, format='%(message)s', stream=sys.stdout)
    logging.getLogger('spark_svdpp').setLevel(logging.INFO)
    spark = (
        SparkSession.builder.appName('movielens-demo')
        .master(args.master)
        .config('spark.sql.shuffle.partitions', 8)
        .config('spark.ui.showConsoleProgress', 'false')
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel('ERROR')
    schema = 'u int, i int, r double, t long'
    ratings = spark.read.csv(str(args.data / 'u.data'), sep='\t', schema=schema).drop('t').cache()
    rated = ratings.filter(F.col('u') == args.user).orderBy(F.desc('r'), 'i').collect()
    if not rated:
        sys.exit(f'user {args.user} has no ratings')

    estimator = SVDpp(SVDppConfig(n_factors=20, n_epochs=args.epochs))
    print('\n== 1. Evaluate: train on 80% of the ratings, test on the rest', flush=True)
    train, test = split_by_user(ratings, test_fraction=0.2)
    model = estimator.fit(train, args.blocks)
    baseline = test.agg(F.sqrt(F.avg((F.col('r') - model.global_mean) ** 2))).first()[0]
    print(f'test RMSE: {model.rmse(test):.3f} (always predicting the mean: {baseline:.3f})')
    model.unpersist()

    print('\n== 2. Recommend: train on all ratings', flush=True)
    model = estimator.fit(ratings, args.blocks)
    best = model.recommend(args.top_n).filter(F.col('u') == args.user).orderBy('rank').collect()

    print(f'\nUser {args.user} rated {len(rated)} movies. The favourites:')
    for row in rated[: args.top_n]:
        print(f'  {row.r:.0f}     {titles[row.i]}')
    print(f'\nRecommended movies that user {args.user} has not rated, with the predicted rating:')
    for row in best:
        print(f'  {row.r_pred:.2f}  {titles[row.i]}')
    spark.stop()


if __name__ == '__main__':
    main()
