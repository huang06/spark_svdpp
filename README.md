# PySpark implementation of SVD++ for Top-N Recommendation

This project trains the recommendation model SVD++ on Apache Spark and recommends to each user the items that
the user has not rated yet. It reads ratings from Parquet files or [Iceberg](https://iceberg.apache.org) tables
and runs in Docker, on one machine or on a Spark cluster.

## Demo

You need Docker with Compose, `curl` and `python3`. Run the commands in the root of this repository.

1. Download [MovieLens 100K](https://grouplens.org/datasets/movielens/100k/), a set of 100,000 movie ratings,
   and make it readable for the user in the container:

   ```bash
   curl -fLo data/ml-100k.zip https://web.archive.org/web/20241230070322id_/http://files.grouplens.org/datasets/movielens/ml-100k.zip
   echo "50d2a982c66986937beb9ffb3aa76efe955bf3d5c6b761f4e3a7cd717c6a3229  data/ml-100k.zip" | sha256sum -c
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

- [Run on your own ratings](docs/running.md): input format, local and cluster mode, output, settings
- [Iceberg tables](docs/iceberg.md): import ratings, train, read recommendations with SQL, table schemas
- [Algorithm](docs/algorithm.md): the SVD++ model, how the training is distributed, references
- [Development](docs/development.md): dependencies, Git hooks, tests
