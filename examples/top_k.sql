-- The recommendations for user 196 from the latest published run.
SELECT t.rank, t.i, t.r_pred
FROM lake.svdpp.top_k t
JOIN lake.svdpp.runs r ON r.run_id = t.run_id
WHERE t.u = 196
  AND r.published_at = (SELECT max(published_at) FROM lake.svdpp.runs)
ORDER BY t.rank;
