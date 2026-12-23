# /// script
# requires-python = ">=3.14"
# dependencies = ["pyarrow>=22"]
# ///
"""Convert the ratings of MovieLens 100K to a Parquet file with the columns i, u, r and rated_at."""

import argparse
import sys
from pathlib import Path

import pyarrow as pa
from pyarrow import csv, parquet

DATA_DIR = Path(__file__).resolve().parent.parent / 'data'


def parse_args() -> argparse.Namespace:
    """Parse the command line."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument('--input', type=Path, default=DATA_DIR / 'ml-100k/u.data', help='MovieLens ratings')
    parser.add_argument('--output', type=Path, default=DATA_DIR / 'ratings.parquet', help='file to write')
    parser.add_argument('--overwrite', action='store_true', help='replace an existing output file')
    return parser.parse_args()


def read_ratings(path: Path) -> pa.Table:
    """Return the (item, user, rating, time) rows of a tab-separated MovieLens file."""
    ratings = csv.read_csv(
        path,
        read_options=csv.ReadOptions(column_names=['u', 'i', 'r', 'rated_at']),
        parse_options=csv.ParseOptions(delimiter='\t'),
        convert_options=csv.ConvertOptions(
            column_types={'i': pa.int32(), 'u': pa.int32(), 'r': pa.float64()},
            include_columns=['i', 'u', 'r', 'rated_at'],
        ),
    )
    # The file has seconds since 1970 in UTC.
    rated_at = ratings['rated_at'].cast(pa.timestamp('s', 'UTC')).cast(pa.timestamp('us', 'UTC'))
    return ratings.set_column(3, 'rated_at', rated_at)


def main() -> None:
    """Run the conversion."""
    args = parse_args()
    if not args.input.is_file():
        sys.exit(f'{args.input} not found. See "Demo" in README.md for how to get MovieLens 100K.')
    if args.output.exists() and not args.overwrite:
        sys.exit(f'{args.output} already exists. Add --overwrite to replace it.')
    ratings = read_ratings(args.input)
    parquet.write_table(ratings, args.output)
    # The user in the container is not the owner of the file, so everyone must be able to read it.
    args.output.chmod(0o644)
    print(f'wrote {ratings.num_rows} ratings to {args.output}')


if __name__ == '__main__':
    main()
