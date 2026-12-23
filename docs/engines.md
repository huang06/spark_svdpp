# One result in Spark, Trino and DuckDB

This demo keeps one copy of the data and reads it with three engines. They run the same SQL and give the same
answer.

- **Spark** imports the ratings, trains the model and writes the recommendations.
- **[RustFS](https://rustfs.com)** stores the tables. It is the S3 storage and also the Iceberg catalog, which
  tells every engine where the current version of a table is.
- **[Trino](https://trino.io)** and **[DuckDB](https://duckdb.org)** read the tables. Trino is a server for many
  users; DuckDB is a single program. RustFS refuses all writes from both.

Services are started by name. RustFS starts together with any service that needs it.

## Import and train

Download MovieLens 100K as in [step 1 of the README](../README.md#demo). Then convert the ratings with
[uv](https://docs.astral.sh/uv/), import them with the movie titles, and train:

```bash
uv run scripts/movielens_to_parquet.py
docker compose build
docker compose run --rm lake import /input/ratings.parquet
docker compose run --rm lake import-movies /input/ml-100k/u.item
docker compose run --rm lake train
```

## Ask three engines

[examples/top_k.sql](../examples/top_k.sql) shows the 10 movies recommended to user 196. Run it in Spark, Trino and
DuckDB:

```bash
docker compose run --rm --entrypoint /opt/spark/bin/spark-sql lake -f examples/top_k.sql
docker compose up -d --wait trino
docker compose exec trino trino --output-format ALIGNED -f examples/top_k.sql
docker compose run --rm duckdb -f examples/top_k.sql
```

All three show the same movies with the same predicted ratings. Without `-f examples/top_k.sql`, each command opens
a prompt for your own SQL.

## Train again

Train with other settings, then ask Trino and DuckDB again:

```bash
docker compose run --rm lake train --factors 50 --epochs 20
docker compose exec trino trino --output-format ALIGNED -f examples/top_k.sql
docker compose run --rm duckdb -f examples/top_k.sql
```

Both show the new recommendations. Nothing was restarted or copied: publishing a run changes the tables that all
engines read.

## Stop

```bash
docker compose down
```

This stops everything and keeps the tables. Add `-v` to delete them.

## Limits

- RustFS calls its Iceberg catalog a preview. Do not keep your only copy of important data in it.
- The passwords in [compose.yaml](../compose.yaml) are public and for a demo only. For real data, set your own as shown
  there before the first import: a demo user that already exists keeps its access.
- Trino has no login. It is open to all users of your computer on port 8081, but not to the network.
- Trino needs up to 2 GB of memory. Stop it with `docker compose stop trino` when you do not use it.
- The first start of DuckDB downloads its extensions from the internet.

To use another S3 storage or Iceberg REST catalog, change the files in [conf](../conf) for the three engines.
