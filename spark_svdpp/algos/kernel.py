"""SVD++ training and scoring kernels in plain NumPy, independent of Spark.

The model is Koren's SVD++ (KDD'08)::

    r_ui = mu + b_u + b_i + q_i . (p_u + |I_u|^-1/2 * sum_{j in I_u} y_j)
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, replace

import numpy as np


@dataclass(frozen=True)
class SVDppConfig:
    """Hyper-parameters of SVD++."""

    n_factors: int = 32
    n_epochs: int = 20
    init_std: float = 0.1
    lr_bu: float = 0.007
    lr_bi: float = 0.007
    lr_pu: float = 0.007
    lr_qi: float = 0.007
    lr_yj: float = 0.007
    reg_bu: float = 0.02
    reg_bi: float = 0.02
    reg_pu: float = 0.02
    reg_qi: float = 0.02
    reg_yj: float = 0.02
    seed: int = 9999

    def __post_init__(self) -> None:
        for name in ('n_factors', 'n_epochs'):
            value = getattr(self, name)
            if not isinstance(value, int) or value <= 0:
                raise ValueError(f'{name} must be a positive integer, got {value!r}')
        for name in ('init_std', 'lr_bu', 'lr_bi', 'lr_pu', 'lr_qi', 'lr_yj'):
            if not getattr(self, name) > 0:
                raise ValueError(f'{name} must be positive, got {getattr(self, name)!r}')
        for name in ('reg_bu', 'reg_bi', 'reg_pu', 'reg_qi', 'reg_yj'):
            if not getattr(self, name) >= 0:
                raise ValueError(f'{name} must not be negative, got {getattr(self, name)!r}')


@dataclass(frozen=True)
class ItemParams:
    """Parameters shared by every block: item biases and both item factor matrices."""

    bi: np.ndarray
    qi: np.ndarray
    yj: np.ndarray

    @classmethod
    def initialize(cls, n_items: int, config: SVDppConfig) -> ItemParams:
        rng = np.random.default_rng([config.seed, 0])
        shape = (n_items, config.n_factors)
        return cls(
            bi=np.zeros(n_items, np.float32),
            qi=rng.normal(0, config.init_std, shape).astype(np.float32),
            yj=rng.normal(0, config.init_std, shape).astype(np.float32),
        )


@dataclass(frozen=True)
class UserBlock:
    """All ratings of a disjoint group of users, together with those users' parameters.

    The ratings of ``user_ids[n]`` are ``items[indptr[n]:indptr[n + 1]]`` (item indices, unique per user) and
    the matching slice of ``ratings``.
    """

    block_id: int
    user_ids: list
    indptr: np.ndarray
    items: np.ndarray
    ratings: np.ndarray
    bu: np.ndarray
    pu: np.ndarray

    @classmethod
    def build(cls, block_id: int, rows: Iterator[tuple], config: SVDppConfig) -> UserBlock:
        """Build a block from ``(user_id, item_index, rating)`` rows in which each user is contiguous."""
        user_ids: list = []
        indptr: list[int] = []
        items: list[int] = []
        ratings: list[float] = []
        for user_id, item, rating in rows:
            if not user_ids or user_ids[-1] != user_id:
                user_ids.append(user_id)
                indptr.append(len(items))
            items.append(item)
            ratings.append(rating)
        indptr.append(len(items))
        rng = np.random.default_rng([config.seed, 1, block_id])
        n_users = len(user_ids)
        return cls(
            block_id=block_id,
            user_ids=user_ids,
            indptr=np.array(indptr, np.int64),
            items=np.array(items, np.int32),
            ratings=np.array(ratings, np.float32),
            bu=np.zeros(n_users, np.float32),
            pu=rng.normal(0, config.init_std, (n_users, config.n_factors)).astype(np.float32),
        )


@dataclass(frozen=True)
class ItemUpdate:
    """Change of the item parameters made by one block, restricted to the items the block has seen."""

    items: np.ndarray
    counts: np.ndarray
    bi: np.ndarray
    qi: np.ndarray
    yj: np.ndarray
    squared_error: float


def train_block(
    block: UserBlock, params: ItemParams, global_mean: float, config: SVDppConfig, epoch: int
) -> tuple[UserBlock, ItemUpdate]:
    """Run one epoch of SGD over a block. The inputs are never modified.

    Every rating uses an error computed from the current parameters. Ratings are visited user by user, which
    makes SVD++ cheap: within one user, each step changes all ``y_j`` of that user by the same decay and the
    same offset, so the implicit term can be updated in O(k) and ``y_j`` written back once per user. The
    result is the same as updating every ``y_j`` after every rating.
    """
    touched, local_items, counts = np.unique(block.items, return_inverse=True, return_counts=True)
    # Indexing with an array copies. This matters: `params` is a broadcast value that Spark shares between
    # tasks running in the same Python worker, so it must not be updated in place.
    bi = params.bi[touched]
    qi = params.qi[touched]
    yj = params.yj[touched]
    bu = block.bu.copy()
    pu = block.pu.copy()

    decay = 1 - config.lr_yj * config.reg_yj
    squared_error = 0.0
    rng = np.random.default_rng([config.seed, 2, block.block_id, epoch])
    for u in rng.permutation(len(block.user_ids)):
        start, end = block.indptr[u], block.indptr[u + 1]
        items = local_items[start:end]
        ratings = block.ratings[start:end]
        norm = 1 / np.sqrt(len(items))
        b_u = float(bu[u])
        p_u = pu[u]
        implicit_start = yj[items].sum(axis=0) * norm
        implicit = implicit_start
        total_decay = 1.0
        for n in rng.permutation(len(items)):
            i = items[n]
            q_i = qi[i]
            b_i = float(bi[i])
            user_vector = p_u + implicit
            error = float(ratings[n]) - (global_mean + b_u + b_i + float(q_i @ user_vector))
            squared_error += error * error
            b_u += config.lr_bu * (error - config.reg_bu * b_u)
            bi[i] = b_i + config.lr_bi * (error - config.reg_bi * b_i)
            p_u = p_u + config.lr_pu * (error * q_i - config.reg_pu * p_u)
            implicit = decay * implicit + (config.lr_yj * error) * q_i
            total_decay *= decay
            qi[i] = q_i + config.lr_qi * (error * user_vector - config.reg_qi * q_i)
        bu[u] = b_u
        pu[u] = p_u
        yj[items] = total_decay * yj[items] + norm * (implicit - total_decay * implicit_start)

    update = ItemUpdate(
        items=touched,
        counts=counts,
        bi=bi - params.bi[touched],
        qi=qi - params.qi[touched],
        yj=yj - params.yj[touched],
        squared_error=squared_error,
    )
    return replace(block, bu=bu, pu=pu), update


class UpdateSum:
    """Sum of item updates, each weighted by the number of ratings behind it."""

    def __init__(self, n_items: int, n_factors: int) -> None:
        self.counts = np.zeros(n_items, np.int64)
        self.bi = np.zeros(n_items, np.float32)
        self.qi = np.zeros((n_items, n_factors), np.float32)
        self.yj = np.zeros((n_items, n_factors), np.float32)
        self.squared_error = 0.0

    def add(self, update: ItemUpdate) -> UpdateSum:
        """Add the update of one block."""
        weights = update.counts.astype(np.float32)
        self.counts[update.items] += update.counts
        self.bi[update.items] += weights * update.bi
        self.qi[update.items] += weights[:, None] * update.qi
        self.yj[update.items] += weights[:, None] * update.yj
        self.squared_error += update.squared_error
        return self

    def merge(self, other: UpdateSum) -> UpdateSum:
        """Add another sum."""
        self.counts += other.counts
        self.bi += other.bi
        self.qi += other.qi
        self.yj += other.yj
        self.squared_error += other.squared_error
        return self

    def apply_to(self, params: ItemParams) -> ItemParams:
        """Return new parameters moved by the weighted average update.

        An item is averaged only over the blocks that rated it, so blocks without that item do not dilute it.
        """
        counts = np.maximum(self.counts, 1).astype(np.float32)
        return ItemParams(
            bi=params.bi + self.bi / counts,
            qi=params.qi + self.qi / counts[:, None],
            yj=params.yj + self.yj / counts[:, None],
        )


def user_vectors(block: UserBlock, params: ItemParams) -> np.ndarray:
    """Return ``p_u`` plus the implicit feedback term for every user of the block."""
    vectors = block.pu.copy()
    for u in range(len(block.user_ids)):
        items = block.items[block.indptr[u] : block.indptr[u + 1]]
        vectors[u] += params.yj[items].sum(axis=0) / np.sqrt(len(items))
    return vectors


def recommend_block(
    block: UserBlock, params: ItemParams, global_mean: float, top_n: int, batch_size: int = 512
) -> Iterator[tuple[object, int, float, int]]:
    """Yield ``(user_id, item_index, prediction, rank)`` for the best items each user has not rated yet."""
    vectors = user_vectors(block, params)
    n_items = len(params.bi)
    n_candidates = min(top_n, n_items)
    for first in range(0, len(block.user_ids), batch_size):
        last = min(first + batch_size, len(block.user_ids))
        scores = global_mean + block.bu[first:last, None] + params.bi + vectors[first:last] @ params.qi.T
        for row, u in enumerate(range(first, last)):
            scores[row, block.items[block.indptr[u] : block.indptr[u + 1]]] = -np.inf
        best = np.argpartition(-scores, n_candidates - 1, axis=1)[:, :n_candidates]
        for row, u in enumerate(range(first, last)):
            ranked = best[row][np.argsort(-scores[row, best[row]], kind='stable')]
            for rank, item in enumerate(ranked, start=1):
                if scores[row, item] == -np.inf:  # the user has rated everything that is left
                    break
                yield block.user_ids[u], int(item), float(scores[row, item]), rank
