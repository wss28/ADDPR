"""ADDPR detector.

Each partition compresses windows by rank-close nearest neighbors, not by
in-degree. A component is represented by its heaviest member, and only the
centers that cover the bulk of the mass are retrieval references. Light
clusters stay out of the reference, so a repeated anomaly is far from the
bulk instead of being absorbed by a hub or kept as a center.

Distances to those centers become conservative upper-tail ranks. Partition
agreement, tail-set agreement, center-set overlap, and adjacent-level
isolation stability set a reliability score. Cross-partition variance is
shrunk with that reliability, and level weights are capped. A trimmed mean
and a per-window maximum then feed a time-block tail probability.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .compress import rank_compress_once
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
        merge_mass: float = 0.5,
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
        if not 0 <= float(merge_mass) <= 1:
            raise ValueError("merge_mass must lie in [0, 1]")
        self.tail_alpha = float(tail_alpha)
        self.weight_cap = float(weight_cap)
        self.trim_highest = int(trim_highest)
        self.merge_mass = float(merge_mass)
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
            else:
                cols = _subspace_columns(dim, self.subspace_ratio, rng)
                capped = _stride_cap(n_win, self.max_ref)
                block = self.sample_block if self.sample_block is not None else self.win_size
                local = _block_subsample(len(capped), self.ref_ratio, max(1, block), rng)
                ref_ids = capped[local]
            if ref_ids.size < 2:
                ref_ids = _stride_cap(n_win, self.max_ref)
            ref = np.ascontiguousarray(windows[ref_ids][:, cols])
            query = np.ascontiguousarray(windows[:, cols])
            distances, hubs = self.rank_level_distances(
                ref,
                query,
                ref_ids,
                query_ids,
                rng=rng,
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

    def rank_level_distances(
        self,
        reference: np.ndarray,
        queries: np.ndarray,
        ref_ids: np.ndarray,
        query_ids: np.ndarray,
        *,
        rng: np.random.Generator,
        max_levels: int = 12,
    ) -> tuple[list[np.ndarray], list[np.ndarray]]:
        """Build a rank-gated hierarchy and score queries against heavier centers."""
        ref_ids = np.asarray(ref_ids, dtype=np.int64)
        query_ids = np.asarray(query_ids, dtype=np.int64)
        cur_win = np.asarray(reference, dtype=np.float32, order="C")
        cur_idx = ref_ids.copy()
        cur_mass = np.ones(len(cur_idx), dtype=np.float64)
        distances: list[np.ndarray] = []
        hubs: list[np.ndarray] = []
        built = 0

        while len(cur_idx) >= 2 and built < int(max_levels):
            ann = self._build_ann(cur_win)
            dist_full, nn_full = ann.kneighbors(
                None, n_neighbors=min(2, len(cur_idx) - 1), return_distance=True
            )
            nearest = nn_full[:, 0].astype(np.int64, copy=False)
            neighbor_dist = np.asarray(dist_full[:, 0], dtype=np.float64)
            prefer = rng.random(len(cur_idx))
            labels = rank_compress_once(
                nearest, neighbor_dist, cur_mass, prefer, merge_mass=self.merge_mass
            )
            reps = np.unique(labels)
            if reps.size >= len(cur_idx) and self.merge_mass > 0:
                labels = rank_compress_once(
                    nearest, neighbor_dist, cur_mass, prefer, merge_mass=0.0
                )
                reps = np.unique(labels)
            rep_mass = np.zeros(len(cur_idx), dtype=np.float64)
            for rep in reps:
                rep_mass[rep] = cur_mass[labels == rep].sum()
            distances.append(
                self._distances_to_heavier_centers(
                    ann, cur_win, cur_idx, labels, rep_mass, reps, queries, query_ids
                )
            )
            max_mass = rep_mass[reps].max()
            hubs.append(cur_idx[reps[np.isclose(rep_mass[reps], max_mass)]].copy())
            built += 1
            if reps.size >= len(cur_idx) or len(cur_idx) <= max(self.K, 2):
                break
            cur_idx = cur_idx[reps]
            cur_win = np.ascontiguousarray(cur_win[reps])
            cur_mass = rep_mass[reps]
        return distances, hubs

    def _distances_to_heavier_centers(
        self,
        ann,
        cur_win: np.ndarray,
        cur_idx: np.ndarray,
        labels: np.ndarray,
        rep_mass: np.ndarray,
        reps: np.ndarray,
        queries: np.ndarray,
        query_ids: np.ndarray,
    ) -> np.ndarray:
        """Distance to a strictly heavier center, or to the home center when none exists."""
        assigned = self._assign_representatives(ann, cur_idx, labels, queries, query_ids)
        assigned_mass = rep_mass[assigned]
        scores = np.empty(len(query_ids), dtype=np.float64)
        medoid_mass = rep_mass[reps]
        for mass_value in np.unique(assigned_mass):
            group = np.flatnonzero(np.isclose(assigned_mass, mass_value))
            heavier = reps[medoid_mass > mass_value + 1e-8]
            reference = heavier if heavier.size else reps[np.isclose(medoid_mass, mass_value)]
            if reference.size == 0:
                scores[group] = 0.0
                continue
            same_database = reference.size == len(cur_idx) and np.array_equal(
                reference, np.arange(len(cur_idx))
            )
            ref_ann = ann if same_database else self._build_ann(cur_win[reference])
            scores[group] = self._distances_excluding_self(
                ref_ann, queries[group], query_ids[group], cur_idx[reference]
            )
        return scores

    @staticmethod
    def _assign_representatives(ann, cur_idx, labels, queries, query_ids) -> np.ndarray:
        local = _global_to_local(query_ids, cur_idx)
        assigned = np.empty(len(query_ids), dtype=np.int64)
        known = local >= 0
        if np.any(known):
            assigned[known] = labels[local[known]]
        if np.any(~known):
            _, ind = ann.kneighbors(queries[~known], n_neighbors=1, return_distance=True)
            assigned[~known] = labels[np.asarray(ind, dtype=np.int64)[:, 0]]
        return assigned


def _global_to_local(query_ids: np.ndarray, db_ids: np.ndarray) -> np.ndarray:
    query_ids = np.asarray(query_ids, dtype=np.int64)
    db_ids = np.asarray(db_ids, dtype=np.int64)
    if db_ids.size == 0:
        return np.full(query_ids.shape, -1, dtype=np.int64)
    sorter = np.argsort(db_ids, kind="mergesort")
    sorted_ids = db_ids[sorter]
    pos = np.clip(np.searchsorted(sorted_ids, query_ids), 0, db_ids.size - 1)
    matched = sorted_ids[pos] == query_ids
    local = np.full(query_ids.shape, -1, dtype=np.int64)
    local[matched] = sorter[pos[matched]]
    return local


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
