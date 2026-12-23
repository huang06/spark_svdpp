# Iceberg tables

Ratings can also accumulate in an [Iceberg](https://iceberg.apache.org) table. Training then reads a fixed
version of that table and writes the recommendations to another one, which anyone can read with SQL.

The commands below use `data/ratings.parquet`. To create it, see
[Prepare the ratings](running.md#prepare-the-ratings).

```bash
docker compose build
docker compose run --rm lake import /input/ratings.parquet
docker compose run --rm lake train --test-fraction 0.2
docker compose run --rm --entrypoint /opt/spark/bin/spark-sql app -f examples/top_k.sql
```

To use the cluster, start it as described in [Cluster mode](running.md#cluster-mode) and add
`--master spark://master:7077` to `import` and `train`. `--help` after either of them shows all options.

## Tables

- `lake.svdpp.ratings` has the latest rating of each user and item: `u` and `i` (bigint), `r` (double) and
  `rated_at` (timestamp).
- `lake.svdpp.runs` has one row per training run: `run_id` (string), `ratings_snapshot_id`, the
  hyper-parameters `n_factors`, `n_epochs`, `lr`, `reg`, `seed` and `n_blocks`, then `test_fraction`,
  `train_rmse`, `test_rmse` (null without `--test-fraction`), `created_at` and `published_at` (null until the
  run is published).
- `lake.svdpp.top_k` has the recommendations: `run_id`, `u`, `i`, `r_pred` and `rank` (from 1).

`top_k` is partitioned by `run_id` and sorted by `u`, so a lookup of one user skips the other runs and most of
the data of large runs.

## Import

The input is a Parquet file as described in [Prepare the ratings](running.md#prepare-the-ratings), with the time of each rating in the column
`rated_at`. `scripts/movielens_to_parquet.py` writes that column; add `--overwrite` if your `ratings.parquet`
is from an older version.

- The latest rating of a user and an item wins, within a batch and across batches. If the times are equal, the
  highest rating wins. So the order of the imports does not matter.
- A newer rating with the same score updates `rated_at`. Otherwise, a late rating from between the two times
  would replace the score.
- Importing a batch again changes nothing and adds no snapshot.

## Train and publish

`train` looks up the current snapshot of `ratings` once, reads only that version, and records its ID in `runs`.
`--snapshot-id` selects an older version. `published_at` is set last, after all recommendations are written, so
readers never see a failed run. To retry one, pass its ID with `--run-id`: this replaces the run and its
recommendations, and leaves the other runs alone. The retry uses the current ratings unless you also pass
`--snapshot-id`. A published run cannot be replaced.

## Read

`examples/top_k.sql` returns the recommendations for one user from the latest published run:

```sql
SELECT t.rank, t.i, t.r_pred
FROM lake.svdpp.top_k t
JOIN lake.svdpp.runs r ON r.run_id = t.run_id
WHERE t.u = 196
  AND r.published_at = (SELECT max(published_at) FROM lake.svdpp.runs)
ORDER BY t.rank;
```

## Catalog

`conf/spark-defaults.conf` configures the catalog `lake`. It is copied into the image, so rebuild after a
change. By default it is a `hadoop` catalog, which keeps everything as files in the Docker volume `warehouse`.
This needs no extra service, but has limits:

- Run only one writing command at a time. Concurrent commits are not safe on a local file system.
- Driver, workers and readers must all see the volume as `/warehouse`, so everything stays on one machine.

A REST catalog has neither limit if its warehouse is on shared storage. `docker compose down -v` deletes the
tables.
