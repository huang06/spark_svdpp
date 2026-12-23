# Algorithm

SVD++ predicts the rating of user *u* for item *i* from biases, latent factors and the set of items
*I(u)* that the user has rated:

```text
r(u,i) = mu + b(u) + b(i) + q(i) . (p(u) + |I(u)|^-1/2 * sum of y(j) for j in I(u))
```

## Distributed training

Ratings are partitioned by user into *blocks*. The parameters of a user stay in that user's block on the
executors. Only the item parameters are broadcast, trained in every block with SGD and averaged after each
epoch, weighted by the number of ratings behind them. Recommendations leave out items that the user has
already rated.

## References

- [Factorization Meets the Neighborhood: A Multifaceted Collaborative Filtering Model. Yehuda Koren, KDD’08](https://www.cs.rochester.edu/twiki/pub/Main/HarpSeminar/Factorization_Meets_the_Neighborhood-_a_Multifaceted_Collaborative_Filtering_Model.pdf)
- [Spark: Cluster Computing with Working Sets](https://www.usenix.org/legacy/event/hotcloud10/tech/full_papers/Zaharia.pdf)
- [Scaling Collaborative Filtering with PySpark](https://engineeringblog.yelp.com/2018/05/scaling-collaborative-filtering-with-pyspark.html)
- [NicolasHug/Surprise](https://github.com/NicolasHug/Surprise)
