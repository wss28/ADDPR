"""HYDRA hierarchy, with the hooks ADDPR needs.

The compression loop and ANN wrapper follow
https://github.com/thedatumorg/HYDRA/blob/main/TSB-AD/TSB_AD/models/HYDRA.py
(Huang, Liu, Boniol, Paparrizos; PACMMOD 2026). Two practical guards are added:
self-queries never request more neighbors than the database holds, and a
non-shrinking or cyclic merge cannot spin forever. Scoring no longer repeats
the finest level.
"""

from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

try:
    import hnswlib

    _HAS_HNSW = True
except Exception:
    _HAS_HNSW = False

try:
    from pynndescent import NNDescent

    _HAS_PYNND = True
except Exception:
    _HAS_PYNND = False

try:
    from sklearn.neighbors import NearestNeighbors

    _HAS_SKLEARN_NN = True
except Exception:
    _HAS_SKLEARN_NN = False


def z_score(row: np.ndarray) -> np.ndarray:
    std = np.std(row)
    return (row - np.mean(row)) / (std if std > 1e-8 else 1.0)


class ANNIndex:
    """Euclidean ANN. Backend order: hnswlib, pynndescent, exact sklearn."""

    def __init__(
        self,
        metric="euclidean",
        backend="auto",
        hnsw_M=16,
        hnsw_ef_construction=200,
        hnsw_ef=200,
        pynnd_n_neighbors=30,
        pynnd_random_state=42,
        n_threads=1,
    ):
        self.metric = metric
        self.n_threads = n_threads
        if backend == "auto":
            if _HAS_HNSW:
                backend = "hnsw"
            elif _HAS_PYNND:
                backend = "pynnd"
            else:
                backend = "sklearn"
        if backend == "sklearn" and not _HAS_SKLEARN_NN:
            raise ImportError("sklearn is required for the exact nearest-neighbor backend")
        self.backend = backend
        self.hnsw_M = hnsw_M
        self.hnsw_ef_construction = hnsw_ef_construction
        self.hnsw_ef = hnsw_ef
        self.hnsw_space = "l2" if metric == "euclidean" else "ip"
        self.pynnd_n_neighbors = pynnd_n_neighbors
        self.pynnd_random_state = pynnd_random_state
        self._fitted = False
        self._X = None
        self._index = None

    def fit(self, X):
        X = np.asarray(X, dtype=np.float32, order="C")
        self._X = X
        n, d = X.shape
        if self.backend == "hnsw":
            index = hnswlib.Index(space=self.hnsw_space, dim=d)
            index.init_index(max_elements=max(n, 1), ef_construction=self.hnsw_ef_construction, M=self.hnsw_M)
            if n:
                index.add_items(X, np.arange(n, dtype=np.int32), num_threads=1)
            index.set_ef(max(self.hnsw_ef, 2))
            self._index = index
        elif self.backend == "pynnd":
            self._index = NNDescent(
                X,
                n_neighbors=min(max(self.pynnd_n_neighbors, 2), n),
                metric=self.metric,
                random_state=self.pynnd_random_state,
                n_jobs=self.n_threads if self.n_threads not in (0, None) else None,
            )
        else:
            self._index = NearestNeighbors(
                n_neighbors=min(2, n),
                algorithm="auto",
                metric=self.metric,
                n_jobs=self.n_threads if self.n_threads not in (0, None) else None,
            )
            self._index.fit(X)
        self._fitted = True
        return self

    def kneighbors(self, Xq=None, n_neighbors=1, return_distance=True):
        if not self._fitted:
            raise RuntimeError("ANNIndex is not fitted")
        self_query = Xq is None
        if self_query:
            Xq = self._X
        Xq = np.asarray(Xq, dtype=np.float32, order="C")
        n_db = int(self._X.shape[0])
        k = int(n_neighbors)
        extra = 1 if self_query else 0
        k_query = min(k + extra, n_db)
        if k_query < 1:
            raise ValueError("nearest-neighbor database is empty")

        if self.backend == "hnsw":
            ind, dist = self._index.knn_query(Xq, k=k_query, num_threads=max(int(self.n_threads), 1))
            if self.hnsw_space == "l2":
                dist = np.sqrt(np.maximum(dist, 0.0))
        elif self.backend == "pynnd":
            ind, dist = self._index.query(Xq, k=k_query)
        else:
            dist, ind = self._index.kneighbors(Xq, n_neighbors=k_query, return_distance=True)

        ind = np.asarray(ind)
        dist = np.asarray(dist, dtype=np.float64)
        if self_query:
            rows = np.arange(ind.shape[0])
            pruned_ind = []
            pruned_dist = []
            keep = min(k, max(k_query - 1, 1))
            for i in range(ind.shape[0]):
                mask = ind[i] != rows[i]
                if not np.any(mask):
                    mask = np.ones(ind.shape[1], dtype=bool)
                    mask[0] = False
                if not np.any(mask):
                    mask = np.ones(ind.shape[1], dtype=bool)
                chosen = np.flatnonzero(mask)[:keep]
                if chosen.size == 0:
                    chosen = np.array([0])
                pruned_ind.append(ind[i, chosen])
                pruned_dist.append(dist[i, chosen])
            width = max(len(row) for row in pruned_ind)
            ind = np.vstack([np.pad(row, (0, width - len(row)), constant_values=row[-1]) for row in pruned_ind])
            dist = np.vstack([np.pad(row, (0, width - len(row)), constant_values=row[-1]) for row in pruned_dist])
        return (dist, ind) if return_distance else ind


class HYDRA:
    """Hierarchical window compression and per-level nearest-representative scores."""

    def __init__(
        self,
        win_size,
        stride=1,
        K=2,
        include_all_windows=True,
        debug=False,
        ann_backend="auto",
        hnsw_M=16,
        hnsw_ef_construction=100,
        hnsw_ef=40,
        pynnd_n_neighbors=30,
        pynnd_random_state=42,
        ann_threads=1,
    ):
        if int(win_size) < 1:
            raise ValueError("win_size must be positive")
        if int(stride) < 1:
            raise ValueError("stride must be positive")
        self.win_size = int(win_size)
        self.stride = int(stride)
        self.K = int(max(K, 1))
        self.include_all_windows = include_all_windows
        self.debug = debug
        self.ann_backend = ann_backend
        self.ann_params = dict(
            metric="euclidean",
            backend=ann_backend,
            hnsw_M=hnsw_M,
            hnsw_ef_construction=hnsw_ef_construction,
            hnsw_ef=hnsw_ef,
            pynnd_n_neighbors=pynnd_n_neighbors,
            pynnd_random_state=pynnd_random_state,
            n_threads=ann_threads,
        )
        self.win_scores_mat = None
        self.ts_scores_mat = None
        self.level0 = None
        self.exe = None
        self.inf = None

    @staticmethod
    def relabel_zero_based(labels: np.ndarray) -> np.ndarray:
        _, inv = np.unique(labels, return_inverse=True)
        return inv

    @staticmethod
    def sliding_windows_view(x: np.ndarray, win_size: int, stride: int = 1) -> np.ndarray:
        slides = sliding_window_view(x, window_shape=win_size, axis=0)
        flat = slides.reshape((slides.shape[0], -1))
        return np.ascontiguousarray(flat[::stride], dtype=np.float32)

    @staticmethod
    def compute_count(nearest_idx: np.ndarray, n: int) -> np.ndarray:
        return np.bincount(nearest_idx.astype(np.int64, copy=False), minlength=n)

    @staticmethod
    def compress_once_dir(nearest_idx: np.ndarray, count: np.ndarray, tie_preference: np.ndarray | None = None) -> np.ndarray:
        """Merge each window into the more popular endpoint of its nearest-neighbor edge.

        Equal popularity keeps the smaller index unless ``tie_preference`` is set,
        in which case the smaller preference wins. The returned labels are the
        representative ids, compressed to ``0 .. n_reps-1``.
        """
        n = len(nearest_idx)
        parent = np.arange(n, dtype=np.int64)
        prefer = np.arange(n) if tie_preference is None else np.asarray(tie_preference)
        if len(prefer) != n:
            raise ValueError("tie_preference must have one entry per window")

        for i in range(n):
            j = int(nearest_idx[i])
            if i == j:
                continue
            j_wins = count[j] > count[i] or (count[j] == count[i] and prefer[j] < prefer[i])
            if j_wins:
                parent[i] = j
            else:
                parent[j] = i

        def find(a: int) -> int:
            hops = 0
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = int(parent[a])
                hops += 1
                if hops > n + 1:
                    nodes = []
                    seen = set()
                    b = a
                    while b not in seen and len(nodes) <= n:
                        seen.add(b)
                        nodes.append(b)
                        b = int(parent[b])
                    root = min(nodes) if nodes else a
                    for u in nodes:
                        parent[u] = root
                    return root
            return a

        for i in range(n):
            parent[i] = find(i)
        return HYDRA.relabel_zero_based(parent)

    @staticmethod
    def reverse_windowing_min(score_win: np.ndarray, win_size: int, stride: int) -> np.ndarray:
        """Overlap-average window scores back onto the time axis."""
        score_win = np.asarray(score_win, dtype=np.float64)
        if stride == 1:
            weights = np.ones(win_size, dtype=np.float64)
            out = np.convolve(score_win, weights, mode="full")
            denom = np.convolve(np.ones(len(score_win), dtype=np.float64), weights, mode="full")
            return out[: denom.size] / np.maximum(denom, 1e-12)
        num_win = len(score_win)
        length = stride * (num_win - 1) + win_size
        out = np.zeros(length, dtype=np.float64)
        cnt = np.zeros(length, dtype=np.float64)
        idx = np.arange(win_size)
        for i, score in enumerate(score_win):
            pos = i * stride + idx
            out[pos] += score
            cnt[pos] += 1
        return out / np.maximum(cnt, 1.0)

    def _build_ann(self, X: np.ndarray) -> ANNIndex:
        return ANNIndex(**self.ann_params).fit(X)

    def level_distances(
        self,
        reference: np.ndarray,
        queries: np.ndarray,
        ref_ids: np.ndarray,
        query_ids: np.ndarray,
        *,
        tie_preference: np.ndarray | None = None,
        max_levels: int = 12,
    ) -> tuple[list[np.ndarray], list[np.ndarray]]:
        """Score queries against every representative set produced from ``reference``.

        Returns per-level distances ``(n_query,)`` and the global ids of the
        nearest-neighbor hubs used to form the next coarser set. The finest
        database is the reference itself and is stored once.
        """
        ref_ids = np.asarray(ref_ids, dtype=np.int64)
        query_ids = np.asarray(query_ids, dtype=np.int64)
        cur_win = np.asarray(reference, dtype=np.float32, order="C")
        cur_idx = ref_ids.copy()
        distances: list[np.ndarray] = []
        hubs: list[np.ndarray] = []
        built = 0
        first_preference = None if tie_preference is None else np.asarray(tie_preference)

        while len(cur_idx) >= 2 and built < int(max_levels):
            ann = self._build_ann(cur_win)
            _, nn_full = ann.kneighbors(None, n_neighbors=min(2, len(cur_idx) - 1), return_distance=True)
            nn = nn_full[:, 0].astype(np.int64, copy=False)
            distances.append(self._distances_excluding_self(ann, queries, query_ids, cur_idx))
            cnt = self.compute_count(nn, len(cur_idx))
            hubs.append(cur_idx[cnt > 0])
            built += 1
            if len(cur_idx) <= max(self.K, 2):
                break
            prefer = first_preference if built == 1 else None
            if prefer is not None and len(prefer) != len(cur_idx):
                prefer = None
            inv = self.compress_once_dir(nn, cnt, prefer)
            _, first_idx = np.unique(inv, return_index=True)
            if len(first_idx) >= len(cur_idx):
                break
            cur_idx = cur_idx[first_idx]
            cur_win = np.ascontiguousarray(cur_win[first_idx])
        return distances, hubs

    @staticmethod
    def _distances_excluding_self(ann: ANNIndex, queries, query_ids, db_ids) -> np.ndarray:
        db_ids = np.asarray(db_ids, dtype=np.int64)
        query_ids = np.asarray(query_ids, dtype=np.int64)
        n_db = len(db_ids)
        sorter = np.argsort(db_ids, kind="mergesort")
        sorted_ids = db_ids[sorter]
        pos = np.searchsorted(sorted_ids, query_ids)
        pos = np.clip(pos, 0, max(n_db - 1, 0))
        matched = n_db > 0
        if matched:
            matched = sorted_ids[pos] == query_ids
        local = np.full(len(query_ids), -1, dtype=np.int64)
        local[matched] = sorter[pos[matched]]
        k = 2 if np.any(local >= 0) and n_db >= 2 else 1
        k = min(k, n_db)
        dist, ind = ann.kneighbors(queries, n_neighbors=k, return_distance=True)
        dist = np.asarray(dist, dtype=np.float64)
        ind = np.asarray(ind, dtype=np.int64)
        neighbor_ids = db_ids[ind]
        self_hit = neighbor_ids == query_ids[:, None]
        masked = np.where(self_hit, np.inf, dist)
        best = masked.min(axis=1)
        finite = np.isfinite(best)
        if not np.any(finite):
            return np.zeros(len(query_ids), dtype=np.float64)
        fill = np.median(best[finite])
        best[~finite] = fill
        return best

    def compress_and_score_multi(self, X: np.ndarray):
        """Original HYDRA path: one hierarchy and raw per-level distances.

        The finest database is recorded once. Upstream HYDRA appended that same
        1-NN distance a second time when ``include_all_windows`` was set.
        """
        import time

        t1 = time.time()
        prepared = _prepare_series(X)
        windows = self.sliding_windows_view(prepared, self.win_size, self.stride)
        ids = np.arange(len(windows), dtype=np.int64)
        distances, _ = self.level_distances(windows, windows, ids, ids, max_levels=64)
        if not self.include_all_windows and len(distances) > 1:
            distances = distances[1:]
        if not distances:
            distances = [np.zeros(len(windows), dtype=np.float64)]
        self.level0 = np.asarray(distances[0], dtype=np.float32)
        t2 = time.time()
        win_rows = [np.asarray(d, dtype=np.float32) for d in distances]
        ts_rows = [self.reverse_windowing_min(d, self.win_size, self.stride) for d in distances]
        self.win_scores_mat = np.vstack(win_rows)
        width = max(len(row) for row in ts_rows)
        padded = [np.pad(row, (0, width - len(row)), mode="edge") for row in ts_rows]
        self.ts_scores_mat = np.vstack(padded)
        t3 = time.time()
        self.exe = t2 - t1
        self.inf = t3 - t2
        return self.ts_scores_mat, self.win_scores_mat

    def ensemble_maxpool_windows(self):
        """HYDRA's z-score max ensemble, kept as the baseline fusion rule."""
        if self.win_scores_mat is None or self.win_scores_mat.size == 0:
            raise ValueError("run compress_and_score_multi before the ensemble")
        scores = self.win_scores_mat.astype(np.float64, copy=True)
        mu = np.nanmean(scores, axis=1, keepdims=True)
        sd = np.nanstd(scores, axis=1, keepdims=True)
        ok = np.isfinite(sd) & (sd > 0)
        standardized = np.zeros_like(scores)
        standardized[ok[:, 0]] = (scores[ok[:, 0]] - mu[ok[:, 0]]) / sd[ok[:, 0]]
        win_score = np.max(standardized, axis=0)
        ts_score = self.reverse_windowing_min(win_score, self.win_size, self.stride)
        return ts_score, win_score


def _prepare_series(X: np.ndarray) -> np.ndarray:
    """Match HYDRA: z-score each channel only when the series is multivariate."""
    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, None]
    if arr.ndim != 2:
        raise ValueError("series must have shape (T,) or (T, D)")
    if arr.shape[0] == 0:
        raise ValueError("series is empty")
    if arr.shape[1] > 1:
        arr = np.column_stack([z_score(arr[:, c]) for c in range(arr.shape[1])])
    return arr
