"""Train and evaluate SVD++ on generated ratings, then show some recommendations."""

import logging

from pyspark.sql import SparkSession

from spark_svdpp import SVDpp, SVDppConfig
from spark_svdpp.utils.split import split_by_user
from spark_svdpp.utils.synthetic import make_ratings

logging.basicConfig(level=logging.WARNING)
logging.getLogger('spark_svdpp').setLevel(logging.INFO)

spark = SparkSession.builder.appName('svdpp-example').getOrCreate()
ratings = spark.createDataFrame(make_ratings(), 'i int, u int, r double')
train, test = split_by_user(ratings, test_fraction=0.2)

model = SVDpp(SVDppConfig(n_factors=8, n_epochs=20)).fit(train, n_blocks=4)
print(f'test RMSE: {model.rmse(test):.4f}')
model.recommend(top_n=5).show(10)
spark.stop()
