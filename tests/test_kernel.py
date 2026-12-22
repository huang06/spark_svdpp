"""Tests of the NumPy kernels. They need neither Java nor Spark."""

from dataclasses import replace

import numpy as np
import pytest

from spark_svdpp.algos.kernel import (
    ItemParams,
    SVDppConfig,
    UpdateSum,
    UserBlock,
    recommend_block,
    train_block,
    user_vectors,
)
from spark_svdpp.utils.synthetic import make_ratings


def make_block(rows, config, block_id=0):
    """Build a block from (item_index, user, rating) rows."""
    return UserBlock.build(block_id, iter(sorted((u, i, r) for i, u, r in rows)), config)


def naive_epoch(block, params, mean, config, epoch):
    """Run textbook SVD++ SGD that rewrites every y_j after every rating, in the kernel's visiting order."""
    bi, qi, yj = (np.float64(x) for x in (params.bi, params.qi, params.yj))
    bu, pu = np.float64(block.bu), np.float64(block.pu)
    c = config
    rng = np.random.default_rng([c.seed, 2, block.block_id, epoch])
    for u in rng.permutation(len(block.user_ids)):
        items = block.items[block.indptr[u] : block.indptr[u + 1]]
        ratings = block.ratings[block.indptr[u] : block.indptr[u + 1]]
        for n in rng.permutation(len(items)):
            i, q = items[n], qi[items[n]].copy()
            z = pu[u] + yj[items].sum(axis=0) / np.sqrt(len(items))
            error = ratings[n] - (mean + bu[u] + bi[i] + q @ z)
            bu[u] += c.lr_bu * (error - c.reg_bu * bu[u])
            bi[i] += c.lr_bi * (error - c.reg_bi * bi[i])
            pu[u] += c.lr_pu * (error * q - c.reg_pu * pu[u])
            qi[i] += c.lr_qi * (error * z - c.reg_qi * q)
            for j in items:
                yj[j] += c.lr_yj * (error * q / np.sqrt(len(items)) - c.reg_yj * yj[j])
    return bu, pu, bi, qi, yj


def fit(rows, config, n_blocks=1):
    """Train like the Spark driver does and return (blocks, params, mean, RMSE per epoch)."""
    n_items = max(i for i, _, _ in rows) + 1
    mean = float(np.mean([r for _, _, r in rows]))
    blocks = [make_block([x for x in rows if x[1] % n_blocks == b], config, b) for b in range(n_blocks)]
    params = ItemParams.initialize(n_items, config)
    history = []
    for epoch in range(config.n_epochs):
        total = UpdateSum(n_items, config.n_factors)
        results = [train_block(block, params, mean, config, epoch) for block in blocks]
        for _, update in results:
            total.add(update)
        blocks, params = [block for block, _ in results], total.apply_to(params)
        history.append((total.squared_error / len(rows)) ** 0.5)
    return blocks, params, mean, history


@pytest.fixture
def rows():
    return [(i - 1000, u, r) for i, u, r in make_ratings(n_users=40, n_items=30, n_per_user=10)]


def test_train_block_matches_naive_sgd(rows):
    config = SVDppConfig(n_factors=5, lr_yj=0.02, reg_yj=0.1, lr_bu=0.01, reg_pu=0.05)
    block = make_block(rows, config)
    params = ItemParams.initialize(30, config)
    trained, update = train_block(block, params, 3.5, config, epoch=3)
    total = UpdateSum(30, 5).add(update).apply_to(params)
    expected = naive_epoch(block, params, 3.5, config, epoch=3)
    for actual, wanted in zip((trained.bu, trained.pu, total.bi, total.qi, total.yj), expected, strict=True):
        np.testing.assert_allclose(actual, wanted, atol=2e-5)


def test_train_block_does_not_modify_its_inputs(rows):
    config = SVDppConfig(n_factors=4)
    block, params = make_block(rows, config), ItemParams.initialize(30, config)
    arrays = [block.bu, block.pu, params.bi, params.qi, params.yj]
    before = [a.copy() for a in arrays]
    train_block(block, params, 3.5, config, epoch=0)
    for array, copy in zip(arrays, before, strict=True):
        np.testing.assert_array_equal(array, copy)


def test_popular_items_do_not_diverge():
    """2000 ratings of one item in one block made the first version of this project overflow."""
    rng = np.random.default_rng(0)
    rows = [(i, u, 3.0 + i + rng.normal(0, 0.1)) for u in range(2000) for i in range(3)]
    *_, history = fit(rows, SVDppConfig(n_factors=4, n_epochs=3))
    assert history[-1] < 0.2


def test_update_is_not_diluted_by_blocks_without_the_item():
    config = SVDppConfig(n_factors=2)
    params = ItemParams.initialize(2, config)
    results = [
        train_block(make_block([(item, item, 5.0)], config, item), params, 3.0, config, 0)[1]
        for item in (0, 1)
    ]
    merged = UpdateSum(2, 2).add(results[0]).merge(UpdateSum(2, 2).add(results[1])).apply_to(params)
    for update in results:
        np.testing.assert_allclose(merged.bi[update.items] - params.bi[update.items], update.bi, rtol=1e-5)
        assert update.bi[0] > 0


@pytest.mark.parametrize('n_blocks', [1, 4])
def test_training_beats_the_global_mean(rows, n_blocks):
    *_, history = fit(rows, SVDppConfig(n_factors=4, n_epochs=30), n_blocks)
    assert history[-1] < 0.8 * np.std([r for _, _, r in rows])


def test_recommendations_are_the_best_unseen_items(rows):
    config = SVDppConfig(n_factors=4, n_epochs=2)
    (block,), params, mean, _ = fit(rows, config)
    scores = mean + block.bu[:, None] + params.bi + user_vectors(block, params) @ params.qi.T
    output = list(recommend_block(block, params, mean, top_n=5, batch_size=7))
    assert len(output) == 5 * len(block.user_ids)
    for u, user_id in enumerate(block.user_ids):
        seen = set(block.items[block.indptr[u] : block.indptr[u + 1]].tolist())
        expected = [i for i in np.argsort(-scores[u]).tolist() if i not in seen][:5]
        mine = [row for row in output if row[0] == user_id]
        assert [row[1] for row in mine] == expected
        assert [row[3] for row in mine] == [1, 2, 3, 4, 5]
        np.testing.assert_allclose([row[2] for row in mine], scores[u, expected], rtol=1e-5)


def test_users_get_fewer_items_when_they_rated_almost_everything():
    config = SVDppConfig(n_factors=2)
    block = make_block([(0, 7, 4.0), (1, 7, 3.0), (0, 8, 2.0), (1, 8, 2.0), (2, 8, 2.0)], config)
    output = list(recommend_block(block, ItemParams.initialize(3, config), 3.0, top_n=10))
    assert [(user, item, rank) for user, item, _, rank in output] == [(7, 2, 1)]


def test_empty_block():
    config = SVDppConfig(n_factors=2)
    block, params = make_block([], config), ItemParams.initialize(3, config)
    trained, update = train_block(block, params, 3.0, config, 0)
    assert trained.user_ids == [] and update.items.size == 0 and update.squared_error == 0
    assert list(recommend_block(block, params, 3.0, 2)) == []


@pytest.mark.parametrize(
    'change', [{'n_factors': 0}, {'n_epochs': -1}, {'n_factors': 1.5}, {'lr_qi': 0}, {'reg_bu': -0.1}]
)
def test_config_rejects_invalid_values(change):
    with pytest.raises(ValueError, match=next(iter(change))):
        replace(SVDppConfig(), **change)
