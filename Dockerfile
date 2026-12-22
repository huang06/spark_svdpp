# The official image provides Spark, PySpark, Java 17 and Python 3.10, but not NumPy.
FROM spark:3.5.8-scala2.12-java17-python3-ubuntu
USER root
RUN install -d -o spark -g spark /output
ENV PYTHONPATH=/app:/opt/spark/python:/opt/spark/python/lib/py4j-0.10.9.7-src.zip
WORKDIR /app
COPY requirements.txt ./
RUN pip3 install --no-cache-dir -r requirements.txt
COPY spark_svdpp ./spark_svdpp
COPY examples ./examples
USER spark
