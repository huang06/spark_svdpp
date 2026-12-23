FROM spark:4.1.4-scala2.13-java21-ubuntu
USER root
COPY --from=ghcr.io/astral-sh/uv:0.14.0 /uv /usr/local/bin/
ADD --chmod=644 --checksum=sha256:3123c3798af642dd537230923548e013ef41cc28b6626e5225808cf5670a0f82 \
    https://repo1.maven.org/maven2/org/apache/iceberg/iceberg-spark-runtime-4.1_2.13/1.12.0/iceberg-spark-runtime-4.1_2.13-1.12.0.jar \
    /opt/spark/jars/
RUN install -d -o spark -g spark /output /warehouse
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
COPY conf /opt/spark/conf
COPY spark_svdpp ./spark_svdpp
COPY examples ./examples
USER spark
