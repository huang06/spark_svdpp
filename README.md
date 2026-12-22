# PySpark implementation of SVD++ for Top-N Recommendation

![pyspark-flow](img/pyspark-flow.png)

SVD++ predicts the rating of user *u* for item *i* from biases, latent factors and the set of items
*I(u)* that the user has rated:

```text
r(u,i) = mu + b(u) + b(i) + q(i) . (p(u) + |I(u)|^-1/2 * sum of y(j) for j in I(u))
```

Ratings are partitioned by user into *blocks*. The parameters of a user stay in that user's block on the
executors. Only the item parameters are broadcast, trained in every block with SGD and averaged after each
epoch, weighted by the number of ratings behind them. Recommendations leave out items that the user has
already rated.

## Requirements

Docker with Compose. The image is based on `spark:3.5.8-scala2.12-java17-python3-ubuntu`, which contains
Spark 3.5.8, Java 17 and Python 3.10.

## Demo

Download [MovieLens 100K](https://grouplens.org/datasets/movielens/100k/), unpack it to `data/ml-100k` and
make it readable for the user in the container:

```bash
unzip ml-100k.zip -d data
chmod -R a+rX data/ml-100k
```

The demo trains the model, reports the test RMSE, and prints the favourite and the recommended movies of a
user:

```bash
docker compose run --rm --build --entrypoint python3 app examples/movielens_demo.py --user 196
```

To run it on the cluster described below, add `--master spark://master:7077`.

## Run

Put a Parquet file with the columns `i` (item), `u` (user) and `r` (rating) into `data/`. The containers see
that directory as `/input`. The file must be readable by everyone (`chmod a+r`).

### Local mode

Everything runs in one container:

```bash
docker compose run --rm --build app /input/ratings.parquet /output/top_n.parquet
```

`--build` is needed after every code change, because the image contains the code. `docker compose build` only
builds it. To see all options:

```bash
docker compose run --rm app --help
```

### Cluster mode

Start a standalone cluster, submit to it, and stop it again. The Spark UI is on <http://localhost:8080>.

```bash
docker compose up -d --build --scale worker=2
docker compose run --rm app --master spark://master:7077 /input/ratings.parquet /output/top_n.parquet
docker compose down
```

All containers run on one machine, so this checks distributed behaviour but is not faster than local mode.

### Get the output

The output is in a Docker volume. Copy it to `data/` with:

```bash
docker compose run --rm -T --entrypoint tar app -C /output -c top_n.parquet | tar -x -C data
```

### Settings

| Variable                         | Default    | Meaning                                |
| -------------------------------- | ---------- | -------------------------------------- |
| `DATA_DIR`                       | `./data`   | input directory                        |
| `DRIVER_MEMORY`                  | `4g`       | memory in local mode                   |
| `WORKER_CORES`, `WORKER_MEMORY`  | `2`, `2g`  | size of each worker                    |
| `SPARK_UI_PORT`                  | `8080`     | port of the Spark UI in cluster mode   |

## Accuracy

Test RMSE on MovieLens 100K with 20 factors, 20 epochs and 20% of every user's ratings held out. Predicting
the global mean gives 1.120.

| `--blocks` | Test RMSE |
| ---------- | --------- |
| 1          | 0.912     |
| 4          | 0.924     |
| 16         | 0.951     |

More blocks train in parallel but need more epochs for the same accuracy.

## Development

Run the example and the tests in Docker:

```bash
docker compose run --rm --build --entrypoint python3 app examples/svdpp_example.py
docker compose run --rm --build -u root -v ./tests:/app/tests:ro -v ./pyproject.toml:/app/pyproject.toml:ro \
  --entrypoint sh app -c "pip3 install -q pytest && python3 -m pytest -p no:cacheprovider"
```

For editor support and the Git hooks, install the development packages with Python 3.10:

```bash
python3.10 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
prek install
```

[prek](https://prek.j178.dev) runs the hooks in `.pre-commit-config.yaml` on every commit. To run them on all
files, use `prek run --all-files`.

## References

- [Factorization Meets the Neighborhood: A Multifaceted Collaborative Filtering Model. Yehuda Koren, KDD’08](https://www.cs.rochester.edu/twiki/pub/Main/HarpSeminar/Factorization_Meets_the_Neighborhood-_a_Multifaceted_Collaborative_Filtering_Model.pdf)
- [Spark: Cluster Computing with Working Sets](https://www.usenix.org/legacy/event/hotcloud10/tech/full_papers/Zaharia.pdf)
- [Scaling Collaborative Filtering with PySpark](https://engineeringblog.yelp.com/2018/05/scaling-collaborative-filtering-with-pyspark.html)
- [Spark Standalone Mode](https://spark.apache.org/docs/3.5.8/spark-standalone.html)
- [NicolasHug/Surprise](https://github.com/NicolasHug/Surprise)
