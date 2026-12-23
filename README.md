# PySpark implementation of SVD++ for Top-N Recommendation

This project trains the recommendation model SVD++ on Apache Spark and recommends to each user the items that
the user has not rated yet. It reads ratings from Parquet files or [Iceberg](https://iceberg.apache.org) tables
and runs in Docker, on one machine or on a Spark cluster.

![Animation in five steps: import 100,000 ratings, train SVD++ in parallel with Spark, publish the recommendations as Iceberg tables in RustFS, get the same movies with the same SQL from Spark, Trino and DuckDB, then retrain and see all three change.](docs/images/flow.svg)

This is the full setup, described in [Spark, Trino and DuckDB](docs/engines.md). The demo below is simpler: it only
trains and prints recommendations, without tables or other engines.

## Demo

You need Docker with Compose, `curl` and `python3`. Run the commands in the root of this repository.

1. Download [MovieLens 100K](https://grouplens.org/datasets/movielens/100k/), a set of 100,000 movie ratings,
   and make it readable for the user in the container:

   ```bash
   curl -fLo data/ml-100k.zip https://web.archive.org/web/20241230070322id_/http://files.grouplens.org/datasets/movielens/ml-100k.zip
   python3 -m zipfile -e data/ml-100k.zip data
   chmod -R a+rX data/ml-100k
   ```

   This is a copy in the Internet Archive, because some systems no longer trust the certificate of the original
   server.

2. Build the image, train the model and show the recommendations for user 196:

   ```bash
   docker compose run --rm --build --entrypoint python3 app examples/movielens_demo.py --user 196
   ```

The demo reports the test RMSE, then prints the favourite and the recommended movies of the user:

```text
test RMSE: 0.942 (always predicting the mean: 1.120)
...
Recommended movies that user 196 has not rated, with the predicted rating:
  4.48  Casablanca (1942)
  4.42  Schindler's List (1993)
  4.42  Shawshank Redemption, The (1994)
  ...
```

For another user, change `--user` to a number from 1 to 943.

## Documentation

- [Run on your own ratings](docs/running.md): input format, local and cluster mode, output
- [Iceberg tables](docs/iceberg.md): import ratings, train, read recommendations with SQL
- [Spark, Trino and DuckDB](docs/engines.md): the same SQL on the same tables in three engines
- [Algorithm](docs/algorithm.md): the idea of SVD++, how it trains on Spark, references
- [Development](docs/development.md): dependencies, Git hooks, tests
