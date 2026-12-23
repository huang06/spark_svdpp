# Algorithm

SVD++ predicts a rating from the average rating, the biases of the user and the item, and how well their latent
factors match. Unlike plain matrix factorization, it also learns from *which* items a user has rated, not only
from the scores.

To train on Spark, the ratings are split by user into blocks. Each block trains on its own users in parallel, and
the item parameters, which all blocks share, are averaged after each epoch. The code is in
[spark_svdpp/algos](../spark_svdpp/algos).

## References

- [Factorization Meets the Neighborhood: A Multifaceted Collaborative Filtering Model. Yehuda Koren, KDD’08](https://www.cs.rochester.edu/twiki/pub/Main/HarpSeminar/Factorization_Meets_the_Neighborhood-_a_Multifaceted_Collaborative_Filtering_Model.pdf)
- [Spark: Cluster Computing with Working Sets](https://www.usenix.org/legacy/event/hotcloud10/tech/full_papers/Zaharia.pdf)
- [Scaling Collaborative Filtering with PySpark](https://engineeringblog.yelp.com/2018/05/scaling-collaborative-filtering-with-pyspark.html)
- [NicolasHug/Surprise](https://github.com/NicolasHug/Surprise)
