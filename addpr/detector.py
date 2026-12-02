"""ADDPR detector.

Several randomized HYDRA hierarchies are built on the same windows. Each
level's nearest-representative distances become conservative upper-tail ranks.
Partition agreement, tail-set agreement, hub-set overlap, and the stability of
adjacent-level isolation share set a reliability score. Cross-partition
variance is shrunk toward the typical level with that reliability, and the
resulting weights are capped so one scale cannot take over.

A trimmed weighted mean keeps anomalies that stay extreme across scales. The
per-window maximum keeps anomalies that are extreme at only one scale. The
more extreme of those two branches is overlap-averaged onto the timeline and
calibrated by a time-block empirical tail.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .hydra import HYDRA, _prepare_series
from .ranks import aggregate_hierarchy, block_tail_probability, conservative_upper_tail


@dataclass
class ADDPRResult:
    """Time-aligned detection output.

    ``tail_probability`` is small for anomalous blocks. Copied onto each
    timestamp, it is a block false-alarm probability when the block statistics
    are exchangeable. ``point_score`` is the pre-calibration series and is the
    one to use for localization inside a flagged block. ``score`` is
    ``-log(tail_probability)``.
    """

    tail_probability: np.ndarray
    score: np.ndarray
    point_score: np.ndarray
    window_score: np.ndarray
    level_weights: np.ndarray
    level_reliability: np.ndarray
    robust_window: np.ndarray
    sensitive_window: np.ndarray
    level_evidence: np.ndarray


class ADDPR(HYDRA):
    def __init__(
        self,
        win_size: int,
        stride: int = 1,
        K: int = 2,
        n_partitions: int = 4,
        ref_ratio: float = 0.6,
        subspace_ratio: float = 0.75,
        max_ref: int = 2500,
        max_levels: int = 12,
        block_size: int | None = None,
        sample_block: int | None = None,
        tail_alpha: float = 0.05,
        weight_cap: float = 0.5,
        trim_highest: int = 1,
        random_state: int = 0,
        ann_backend: str = "auto",
        ann_threads: int = 1,
    ):
        super().__init__(
            win_size=win_size,
            stride=stride,
            K=K,
            include_all_windows=True,
            ann_backend=ann_backend,
            ann_threads=ann_threads,
        )
        if int(n_partitions) < 1:
            raise ValueError("n_partitions must be positive")
        if not 0 < float(ref_ratio) <= 1:
            raise ValueError("ref_ratio must lie in (0, 1]")
        if not 0 < float(subspace_ratio) <= 1:
            raise ValueError("subspace_ratio must lie in (0, 1]")
        if not 0 < float(weight_cap) <= 1:
            raise ValueError("weight_cap must lie in (0, 1]")
        self.n_partitions = int(n_partitions)
        self.ref_ratio = float(ref_ratio)
        self.subspace_ratio = float(subspace_ratio)
        self.max_ref = None if max_ref is None else int(max_ref)
        self.max_levels = int(max_levels)
        self.block_size = None if block_size is None else int(block_size)
        self.sample_block = None if sample_block is None else int(sample_block)
        self.tail_alpha = float(tail_alpha)
        self.weight_cap = float(weight_cap)
        self.trim_highest = int(trim_highest)
        self.random_state = int(random_state)

    def score_series(self, X: np.ndarray) -> ADDPRResult:
        prepared = _prepare_series(X)
        length = prepared.shape[0]
        if length < self.win_size:
            raise ValueError("series is shorter than win_size")
        windows = self.sliding_windows_view(prepared, self.win_size, self.stride)
        n_win, dim = windows.shape
        if n_win < 2:
            raise ValueError("win_size leaves fewer than two windows")

        ranks, hubs = self._collect_partitions(windows)
        fused = aggregate_hierarchy(
            ranks,
            hubs,
            tail_alpha=self.tail_alpha,
            weight_cap=self.weight_cap,
            trim_highest=self.trim_highest,
        )
        point = self.reverse_windowing_min(fused["window_evidence"], self.win_size, self.stride)
        point = _fit_length(point, length)
        block_len = self.block_size
        if block_len is None:
            block_len = max(self.win_size, int(np.ceil(length / 20)))
        tail = block_tail_probability(point, block_len)
        score = -np.log(np.clip(tail, 1e-12, 1.0))
        return ADDPRResult(
            tail_probability=tail,
            score=score,
            point_score=point,
            window_score=fused["window_evidence"],
            level_weights=fused["weights"],
            level_reliability=fused["reliability"],
            robust_window=fused["robust"],
            sensitive_window=fused["sensitive"],
            level_evidence=fused["level_evidence"],
        )

    def _collect_partitions(self, windows: np.ndarray) -> tuple[np.ndarray, list[list[np.ndarray]]]:
        n_win, dim = windows.shape
        seed = np.random.SeedSequence(self.random_state)
        children = seed.spawn(self.n_partitions)
        rank_rows: list[np.ndarray] = []
        hub_rows: list[list[np.ndarray]] = []
        query_ids = np.arange(n_win, dtype=np.int64)

        for part in range(self.n_partitions):
            rng = np.random.default_rng(children[part])
            if part == 0:
                cols = np.arange(dim)
                ref_ids = _stride_cap(n_win, self.max_ref)
                prefer = None
            else:
                cols = _subspace_columns(dim, self.subspace_ratio, rng)
                capped = _stride_cap(n_win, self.max_ref)
                block = self.sample_block if self.sample_block is not None else self.win_size
                local = _block_subsample(len(capped), self.ref_ratio, max(1, block), rng)
                ref_ids = capped[local]
                prefer = rng.random(len(ref_ids))
            if ref_ids.size < 2:
                ref_ids = _stride_cap(n_win, self.max_ref)
                prefer = None
            ref = np.ascontiguousarray(windows[ref_ids][:, cols])
            query = np.ascontiguousarray(windows[:, cols])
            distances, hubs = self.level_distances(
                ref,
                query,
                ref_ids,
                query_ids,
                tie_preference=prefer,
                max_levels=self.max_levels,
            )
            if not distances:
                distances = [np.zeros(n_win, dtype=np.float64)]
                hubs = [ref_ids.copy()]
            level_ranks = np.vstack([conservative_upper_tail(d) for d in distances])
            rank_rows.append(level_ranks)
            hub_rows.append(hubs)

        depth = min(row.shape[0] for row in rank_rows)
        stacked = np.stack([row[:depth] for row in rank_rows], axis=0)
        aligned = [[hub_rows[r][ell] for ell in range(depth)] for r in range(self.n_partitions)]
        return stacked, aligned


def _fit_length(values: np.ndarray, length: int) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64).ravel()
    if values.size == length:
        return values
    if values.size > length:
        return values[:length]
    if values.size == 0:
        return np.zeros(length, dtype=np.float64)
    return np.pad(values, (0, length - values.size), mode="edge")


def _stride_cap(n: int, max_ref: int | None) -> np.ndarray:
    ids = np.arange(n, dtype=np.int64)
    if max_ref is None or n <= max_ref:
        return ids
    step = int(np.ceil(n / max_ref))
    return ids[::step]


def _subspace_columns(dim: int, ratio: float, rng: np.random.Generator) -> np.ndarray:
    width = min(dim, max(1, int(round(ratio * dim))))
    if width >= dim:
        return np.arange(dim)
    return np.sort(rng.choice(dim, size=width, replace=False))


def _block_subsample(n: int, ratio: float, block: int, rng: np.random.Generator) -> np.ndarray:
    if ratio >= 1 or n <= 2:
        return np.arange(n, dtype=np.int64)
    n_blocks = int(np.ceil(n / block))
    take = min(n_blocks, max(1, int(round(ratio * n_blocks))))
    chosen = np.sort(rng.choice(n_blocks, size=take, replace=False))
    pieces = [np.arange(b * block, min(n, (b + 1) * block), dtype=np.int64) for b in chosen]
    idx = np.concatenate(pieces) if pieces else np.arange(n, dtype=np.int64)
    if idx.size < 4:
        return np.arange(n, dtype=np.int64)
    return idx
