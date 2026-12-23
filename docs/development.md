# Development

The image is based on `spark:4.1.4-scala2.13-java21-ubuntu`, which provides Spark, PySpark and Java 21. The
build adds uv, Python 3.14 and the dependencies in `uv.lock`. Change the dependencies with `uv add` or
`uv lock --upgrade`, commit `pyproject.toml` and `uv.lock`, and rebuild the image. Do not add PySpark: it must
match the Spark in the base image.

## Set up the Git hooks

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

## Run the tests

The tests run in Docker and start their own local Spark, so no cluster is needed:

```bash
docker compose run --rm --build -u root \
  -v ./tests:/app/tests:ro \
  --entrypoint uv app run --locked pytest -p no:cacheprovider
```

To run only some of them, add a path such as `tests/test_kernel.py` after `no:cacheprovider`.
