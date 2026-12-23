# Run on your own ratings

The training job reads a Parquet file of ratings and writes the top recommendations for each user to another
Parquet file. To keep ratings and recommendations in tables instead, see [Iceberg tables](iceberg.md).

## Prepare the ratings

Put a Parquet file with the columns `u` (user), `i` (item) and `r` (rating) into `data/`, which the containers
see as `/input`. The file must be readable by everyone (`chmod a+r`).

To try it with the MovieLens data from the [demo](../README.md#demo), convert that to `data/ratings.parquet`
with [uv](https://docs.astral.sh/uv/):

```bash
uv run scripts/movielens_to_parquet.py
```

## Local mode

Everything runs in one container:

```bash
docker compose run --rm --build app --overwrite /input/ratings.parquet /output/top_n.parquet
```

`--overwrite` replaces earlier output; without it, the job fails if the output exists. For all options, run
`docker compose run --rm app --help`.

The output is in a Docker volume. Copy it to `data/` with:

```bash
docker compose run --rm -T --entrypoint tar app -C /output -c top_n.parquet | tar -x -C data
```

## Cluster mode

Start a [standalone Spark cluster](https://spark.apache.org/docs/4.1.4/spark-standalone.html), submit to it and
stop it again. While it runs, the Spark UI is on <http://localhost:8080>.

```bash
docker compose up -d --build --scale worker=2 master worker
docker compose run --rm app --master spark://master:7077 --overwrite /input/ratings.parquet /output/top_n.parquet
docker compose down
```

Always name the services after `up`; without names, it starts every service of the project.

All containers run on one machine, so this shows distributed behaviour but is not faster than local mode.

Environment variables set the memory, the worker size, the input directory and the UI port; see
[compose.yaml](../compose.yaml).
