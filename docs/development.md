# Development

The code runs in a Docker image that adds Python and the dependencies to an official Spark image; see the
[Dockerfile](../Dockerfile). [uv](https://docs.astral.sh/uv/) manages the dependencies: change them with
`uv add`, commit `pyproject.toml` and `uv.lock`, and rebuild the image. Do not add PySpark, because it must match
the Spark in the image.

## Git hooks

[prek](https://prek.j178.dev) runs the hooks in [prek.toml](../prek.toml) on every commit. Install them once:

```bash
uv sync
uv run prek install -t pre-commit -t commit-msg
```

To run them on all files, use `uv run prek run --all-files`.

## Tests

The tests run in Docker and start their own local Spark:

```bash
docker compose run --rm --build -u root \
  -v ./tests:/app/tests:ro \
  --entrypoint uv lake run --locked pytest -p no:cacheprovider
```

One test uses RustFS, in tables of its own. To run the others without RustFS, use the service `app` instead of
`lake` and add `-m "not rustfs"` at the end. To run only some tests, add a path such as `tests/test_kernel.py`.
