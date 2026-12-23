# Iceberg tables

With [Iceberg](https://iceberg.apache.org) tables, ratings can accumulate over time and anyone can read the
recommendations with SQL. There are four tables:

- `ratings` keeps the latest rating of each user and item.
- `movies` holds the titles of the items. It is optional.
- `runs` records each training run: its settings, its accuracy and the version of `ratings` it used.
- `top_k` holds the recommendations of each run.

## Import, train, read

The input is a Parquet file as in [Prepare the ratings](running.md#prepare-the-ratings), with the time of each
rating in the column `rated_at`. The conversion script writes that column.

```bash
docker compose build
docker compose run --rm lake import /input/ratings.parquet
docker compose run --rm lake train --test-fraction 0.2
docker compose run --rm --entrypoint /opt/spark/bin/spark-sql lake -f examples/top_k.sql
```

- `import` merges a batch into `ratings`. You can import batches in any order, and import one again.
- `train` works on a fixed version of `ratings` and publishes the run when all recommendations are written, so
  readers never see a failed run.
- [examples/top_k.sql](../examples/top_k.sql) shows one user's recommendations from the latest published run.
  [Trino and DuckDB](engines.md) can run it too.

For all options, such as retrying a failed run or training on older ratings, add `--help` after `import` or
`train`. Both also run on the [cluster](running.md#cluster-mode) with `--master spark://master:7077`. The table
definitions are in [spark_svdpp/lake.py](../spark_svdpp/lake.py).

## Limits

The tables are in [RustFS](https://rustfs.com), which starts with the first command and keeps running. Its data is
in a Docker volume.

- Run only one `import` or `train` at a time. If two write to a table at once, one of them can fail
  and must be run again. The tables stay intact.
- `docker compose --profile "*" down` stops RustFS. With `-v`, it also deletes the tables.
- RustFS calls its Iceberg catalog a preview, and the default passwords are for a demo only; see the
  [other limits](engines.md#limits).
