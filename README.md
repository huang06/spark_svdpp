# PySpark implementation of SVD++ for Top-N Recommendation

SVD++ predicts the rating of user *u* for item *i* from biases, latent factors and the set of items
*I(u)* that the user has rated:

```text
r(u,i) = mu + b(u) + b(i) + q(i) . (p(u) + |I(u)|^-1/2 * sum of y(j) for j in I(u))
```

Ratings are partitioned by user into *blocks*. The parameters of a user stay in that user's block on the
executors. Only the item parameters are broadcast, trained in every block with SGD and averaged after each
epoch, weighted by the number of ratings behind them. Recommendations leave out items that the user has
already rated.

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

To try it with MovieLens 100K, download the data as described in [Demo](#demo) and convert it. This writes
`data/ratings.parquet`, which the commands below use:

```bash
uv run scripts/movielens_to_parquet.py
```

The script runs on the host and needs only [uv](https://docs.astral.sh/uv/), which installs its dependencies
in a separate environment.

### Local mode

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

### Cluster mode

Start a standalone cluster, submit to it, and stop it again. The Spark UI is on <http://localhost:8080>.

```bash
docker compose up -d --build --scale worker=2
docker compose run --rm app --master spark://master:7077 --overwrite /input/ratings.parquet /output/top_n.parquet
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

## Development

The image is based on `spark:4.1.4-scala2.13-java21-ubuntu`, which provides Spark, PySpark and Java 21. The
build adds uv, Python 3.14 and the dependencies in `uv.lock`. Change the dependencies with `uv add` or
`uv lock --upgrade`, commit `pyproject.toml` and `uv.lock`, and rebuild the image. Do not add PySpark: it must
match the Spark in the base image.

### Set up the Git hooks

Create the Python 3.14 environment with [uv](https://docs.astral.sh/uv/). It contains
[prek](https://prek.j178.dev), which manages the hooks:

```bash
uv sync
uv run prek install -t pre-commit -t commit-msg
```

The hooks in `prek.toml` now run on every commit. To run them on all files:

```bash
uv run prek run --all-files
```

### Run the tests

The tests run in Docker and start their own local Spark, so no cluster is needed:

```bash
docker compose run --rm --build -u root \
  -v ./tests:/app/tests:ro \
  --entrypoint uv app run --locked pytest -p no:cacheprovider
```

To run only some of them, add a path such as `tests/test_kernel.py` after `no:cacheprovider`.

## References

- [Factorization Meets the Neighborhood: A Multifaceted Collaborative Filtering Model. Yehuda Koren, KDD’08](https://www.cs.rochester.edu/twiki/pub/Main/HarpSeminar/Factorization_Meets_the_Neighborhood-_a_Multifaceted_Collaborative_Filtering_Model.pdf)
- [Spark: Cluster Computing with Working Sets](https://www.usenix.org/legacy/event/hotcloud10/tech/full_papers/Zaharia.pdf)
- [Scaling Collaborative Filtering with PySpark](https://engineeringblog.yelp.com/2018/05/scaling-collaborative-filtering-with-pyspark.html)
- [Spark Standalone Mode](https://spark.apache.org/docs/4.1.4/spark-standalone.html)
- [NicolasHug/Surprise](https://github.com/NicolasHug/Surprise)
