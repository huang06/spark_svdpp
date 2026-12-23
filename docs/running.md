# Run on your own ratings

This page trains on a Parquet file and writes the recommendations to another one. To keep ratings and
recommendations in tables instead, see [Iceberg tables](iceberg.md).

## Prepare the ratings

Put a Parquet file with the columns `i` (item), `u` (user) and `r` (rating) into `data/`. The containers see
that directory as `/input`. The file must be readable by everyone (`chmod a+r`).

To try it with MovieLens 100K, download the data as described in the [demo](../README.md#demo) and convert it.
This writes `data/ratings.parquet`, which the commands below use:

```bash
uv run scripts/movielens_to_parquet.py
```

The script runs on the host and needs only [uv](https://docs.astral.sh/uv/), which installs its dependencies
in a separate environment.

## Local mode

Everything runs in one container:

```bash
docker compose run --rm --build app --overwrite /input/ratings.parquet /output/top_n.parquet
```

`--overwrite` replaces the output of an earlier run. Without it, the job fails if the output already exists.

`--build` is needed after every code change, because the image contains the code. `docker compose build` only
builds it. To see all options:

```bash
docker compose run --rm app --help
```

## Cluster mode

Start a standalone cluster, submit to it, and stop it again. The Spark UI is on <http://localhost:8080>.

```bash
docker compose up -d --build --scale worker=2
docker compose run --rm app --master spark://master:7077 --overwrite /input/ratings.parquet /output/top_n.parquet
docker compose down
```

All containers run on one machine, so this checks distributed behaviour but is not faster than local mode. For
more about such clusters, see [Spark Standalone Mode](https://spark.apache.org/docs/4.1.4/spark-standalone.html).

The [demo](../README.md#demo) also runs on the cluster if you add `--master spark://master:7077`.

## Get the output

The output is in a Docker volume. Copy it to `data/` with:

```bash
docker compose run --rm -T --entrypoint tar app -C /output -c top_n.parquet | tar -x -C data
```

## Settings

Set these environment variables for `docker compose`:

| Variable                         | Default    | Meaning                                |
| -------------------------------- | ---------- | -------------------------------------- |
| `DATA_DIR`                       | `./data`   | input directory                        |
| `DRIVER_MEMORY`                  | `4g`       | memory in local mode                   |
| `WORKER_CORES`, `WORKER_MEMORY`  | `2`, `2g`  | size of each worker                    |
| `SPARK_UI_PORT`                  | `8080`     | port of the Spark UI in cluster mode   |
