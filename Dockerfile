FROM spark:4.3.0-scala2.13-java21-ubuntu
USER root
COPY --from=ghcr.io/astral-sh/uv:0.14.0 /uv /usr/local/bin/
RUN install -d -o spark -g spark /output
ENV UV_COMPILE_BYTECODE=1 \
    UV_NO_CACHE=1 \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_PYTHON_INSTALL_DIR=/opt/python \
    UV_PYTHON_PREFERENCE=only-managed
RUN uv python install 3.14
ENV PATH=/opt/venv/bin:$PATH \
    PYTHONPATH=/app:/opt/spark/python:/opt/spark/python/lib/py4j-0.10.9.9-src.zip
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev
COPY spark_svdpp ./spark_svdpp
COPY examples ./examples
USER spark
