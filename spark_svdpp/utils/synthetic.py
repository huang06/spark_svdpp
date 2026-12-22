"""Generate small rating data sets for the example and the tests."""

import numpy as np


def make_ratings(
    n_users: int = 300, n_items: int = 120, n_per_user: int = 30, n_factors: int = 4, seed: int = 0
) -> list[tuple[int, int, float]]:
    """Return (item, user, rating) rows drawn from a biased matrix factorization with popular items."""
    rng = np.random.default_rng(seed)
    bu, bi = rng.normal(0, 0.4, n_users), rng.normal(0, 0.4, n_items)
    pu, qi = rng.normal(0, 0.6, (n_users, n_factors)), rng.normal(0, 0.6, (n_items, n_factors))
    popularity = 1 / np.arange(1, n_items + 1) ** 0.7
    popularity /= popularity.sum()
    rows = []
    for u in range(n_users):
        for i in rng.choice(n_items, n_per_user, replace=False, p=popularity):
            rating = 3.5 + bu[u] + bi[i] + pu[u] @ qi[i] + rng.normal(0, 0.3)
            rows.append((int(i) + 1000, u + 5000, float(np.clip(rating, 1, 5))))
    return rows
