-- The recommendations for user 196 from the latest published run, in Spark, Trino or DuckDB.
SELECT t.rank, m.title, round(t.r_pred, 2) AS predicted_rating
FROM lake.svdpp.top_k t
JOIN lake.svdpp.runs r ON r.run_id = t.run_id
LEFT JOIN lake.svdpp.movies m ON m.i = t.i
WHERE t.u = 196
  AND r.published_at = (SELECT max(published_at) FROM lake.svdpp.runs)
ORDER BY t.rank;
