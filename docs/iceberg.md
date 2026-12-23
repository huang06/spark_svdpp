# Iceberg tables

With [Iceberg](https://iceberg.apache.org) tables, ratings can accumulate over time and anyone can read the
recommendations with SQL. There are three tables:

- `ratings` keeps the latest rating of each user and item.
- `runs` records each training run: its settings, its accuracy and the version of `ratings` it used.
- `top_k` holds the recommendations of each run.

## Import, train, read

The input is a Parquet file as in [Prepare the ratings](running.md#prepare-the-ratings), with the time of each
rating in the column `rated_at`. The conversion script writes that column.

```bash
docker compose build
docker compose run --rm lake import /input/ratings.parquet
docker compose run --rm lake train --test-fraction 0.2
docker compose run --rm --entrypoint /opt/spark/bin/spark-sql app -f examples/top_k.sql
```

- `import` merges a batch into `ratings`. You can import batches in any order, and import one again.
- `train` works on a fixed version of `ratings` and publishes the run when all recommendations are written, so
  readers never see a failed run.
- [examples/top_k.sql](../examples/top_k.sql) shows one user's recommendations from the latest published run.

For all options, such as retrying a failed run or training on older ratings, add `--help` after `import` or
`train`. Both also run on the [cluster](running.md#cluster-mode) with `--master spark://master:7077`. The table
definitions are in [spark_svdpp/lake.py](../spark_svdpp/lake.py).

## Limits

The tables are files in a Docker volume, set up in [conf/spark-defaults.conf](../conf/spark-defaults.conf).

- Run only one `import` or `train` at a time, because concurrent writes can damage the tables.
- Everything must run on one machine; to use several, configure a REST catalog with shared storage.
- `docker compose down -v` deletes the tables.
