"""Rank-invariant level aggregation.

Distances at each hierarchy level are turned into conservative upper-tail
ranks before any cross-level fusion. A strictly increasing transform of a
level's distances does not change those ranks, so level location, scale, and
nonlinear monotone reparameterizations cannot dominate the ensemble.

The false-alarm reading of the final block tail probability needs the blocks
to be exchangeable. Level weights are a bounded heuristic from partition
stability; they are not an optimality certificate.
"""

from __future__ import annotations

import numpy as np


def conservative_upper_tail(scores: np.ndarray) -> np.ndarray:
    """Upper-tail rank of large scores.

    ``p_i = #{j : s_j >= s_i} / n``. Ties share one value, so tied distances
    contribute the same evidence. Non-finite scores are treated as the least
    extreme. The result is invariant to any strictly increasing transform.
    """
    s = np.asarray(scores, dtype=np.float64).ravel()
    n = s.size
    if n == 0:
        return s.copy()
    finite = np.isfinite(s)
    if not np.any(finite):
        return np.ones(n, dtype=np.float64)

    work = s.copy()
    if not np.all(finite):
        work[~finite] = np.min(work[finite]) - 1.0

    order = np.argsort(work, kind="mergesort")
    sorted_s = work[order]
    change = np.empty(n, dtype=bool)
    change[0] = True
    if n > 1:
        change[1:] = sorted_s[1:] != sorted_s[:-1]
    group_start = np.maximum.accumulate(np.where(change, np.arange(n), 0))
    p = np.empty(n, dtype=np.float64)
    p[order] = (n - group_start) / n
    return p


def cap_weights(weights: np.ndarray, cap: float) -> np.ndarray:
    """Project nonnegative weights onto the simplex with a per-coordinate cap."""
    w = np.asarray(weights, dtype=np.float64).ravel()
    w = np.where(np.isfinite(w) & (w > 0), w, 0.0)
    n = w.size
    if n == 0:
        return w
    if float(w.sum()) <= 0:
        return np.full(n, 1.0 / n)
    w = w / w.sum()
    if n == 1 or cap >= 1:
        return w
    cap = float(max(cap, 1.0 / n))
    for _ in range(n + 2):
        over = w > cap + 1e-12
        if not np.any(over):
            break
        excess = float(np.sum(w[over] - cap))
        w[over] = cap
        under = ~over
        mass = float(w[under].sum())
        if mass <= 0 or not np.any(under):
            return np.full(n, 1.0 / n)
        w[under] += excess * (w[under] / mass)
    total = float(w.sum())
    return w / total if total > 0 else np.full(n, 1.0 / n)


def _safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    if np.std(a) <= 1e-12 or np.std(b) <= 1e-12:
        return 0.0
    c = np.corrcoef(a, b)[0, 1]
    if not np.isfinite(c):
        return 0.0
    return float(np.clip(c, 0.0, 1.0))


def _mean_pairwise_corr(rows: np.ndarray) -> float:
    r = rows.shape[0]
    if r < 2:
        return 1.0
    acc = [_safe_corr(rows[i], rows[j]) for i in range(r) for j in range(i + 1, r)]
    return float(np.mean(acc)) if acc else 1.0


def _jaccard_bool(a: np.ndarray, b: np.ndarray) -> float:
    union = np.logical_or(a, b).sum()
    if union == 0:
        return 1.0
    return float(np.logical_and(a, b).sum() / union)


def _mean_pairwise_mask_jaccard(masks: np.ndarray) -> float:
    r = masks.shape[0]
    if r < 2:
        return 1.0
    acc = [_jaccard_bool(masks[i], masks[j]) for i in range(r) for j in range(i + 1, r)]
    return float(np.mean(acc)) if acc else 1.0


def _set_jaccard(a: np.ndarray, b: np.ndarray) -> float:
    left = set(np.asarray(a, dtype=np.int64).tolist())
    right = set(np.asarray(b, dtype=np.int64).tolist())
    union = left | right
    if not union:
        return 1.0
    return len(left & right) / len(union)


def _mean_pairwise_set_jaccard(sets: list[np.ndarray]) -> float:
    r = len(sets)
    if r < 2:
        return 1.0
    acc = [_set_jaccard(sets[i], sets[j]) for i in range(r) for j in range(i + 1, r)]
    return float(np.mean(acc)) if acc else 1.0


def _weighted_trimmed_mean(evidence: np.ndarray, weights: np.ndarray, trim_highest: int) -> np.ndarray:
    """Weighted mean after dropping the strongest levels of each window.

    ``evidence`` is ``(L, N)`` with larger values more anomalous. Dropping the
    top levels keeps a window high only when several scales agree.
    """
    level_count, n = evidence.shape
    if trim_highest <= 0 or level_count - trim_highest < 1:
        return weights @ evidence
    order = np.argsort(evidence, axis=0, kind="mergesort")
    keep = order[: level_count - trim_highest]
    gathered = np.take_along_axis(evidence, keep, axis=0)
    kept_w = weights[keep]
    mass = kept_w.sum(axis=0)
    out = np.zeros(n, dtype=np.float64)
    ok = mass > 1e-12
    out[ok] = np.sum(gathered[:, ok] * kept_w[:, ok], axis=0) / mass[ok]
    if np.any(~ok):
        out[~ok] = gathered[:, ~ok].mean(axis=0)
    return out


def aggregate_hierarchy(
    ranks: np.ndarray,
    hub_sets: list[list[np.ndarray]] | None = None,
    *,
    tail_alpha: float = 0.05,
    weight_cap: float = 0.5,
    trim_highest: int = 1,
    eps: float = 1e-8,
) -> dict[str, np.ndarray]:
    """Fuse per-partition level ranks into one window score.

    Parameters
    ----------
    ranks:
        Array ``(R, L, N)``. Small values are more anomalous. Each slice must
        already be a conservative upper-tail rank, so partitions and levels
        share a common unitless scale.
    hub_sets:
        ``hub_sets[r][l]`` holds the global ids of nearest-neighbor hubs at
        that partition and level. Used as the level's neighbor-graph stability.
        Omitted partitions contribute a neutral graph score.
    """
    ranks = np.asarray(ranks, dtype=np.float64)
    if ranks.ndim != 3:
        raise ValueError("ranks must have shape (partitions, levels, windows)")
    r_count, level_count, n = ranks.shape
    if level_count == 0 or n == 0 or r_count == 0:
        raise ValueError("ranks is empty")

    evidence = -np.log(np.clip(ranks, 1.0 / max(n, 1), 1.0))
    alpha = float(min(1.0, max(tail_alpha, 1.0 / n)))
    rho_rank = np.array([_mean_pairwise_corr(ranks[:, ell, :]) for ell in range(level_count)])
    tail_masks = ranks <= alpha
    rho_tail = np.array([_mean_pairwise_mask_jaccard(tail_masks[:, ell, :]) for ell in range(level_count)])

    if hub_sets is None:
        rho_graph = np.ones(level_count, dtype=np.float64)
    else:
        rho_graph = np.array(
            [
                _mean_pairwise_set_jaccard([hub_sets[r][ell] for r in range(r_count)])
                for ell in range(level_count)
            ],
            dtype=np.float64,
        )

    mass = evidence.sum(axis=1, keepdims=True)
    share = evidence / np.maximum(mass, eps)
    if level_count == 1:
        rho_hier = np.ones(1, dtype=np.float64)
    else:
        gap = np.abs(share[:, 1:, :] - share[:, :-1, :])
        gap = np.concatenate([gap, gap[:, -1:, :]], axis=1)
        mean_gap = gap.mean(axis=(0, 2))
        var_gap = gap.var(axis=0).mean(axis=1) if r_count >= 2 else np.zeros(level_count)
        rho_hier = mean_gap / (mean_gap + var_gap + eps)

    parts = np.clip(np.stack([rho_rank, rho_tail, rho_graph, rho_hier], axis=0), 0.0, 1.0)
    reliability = np.exp(np.mean(np.log(np.maximum(parts, 1e-6)), axis=0))

    centered = evidence.mean(axis=0)
    if r_count >= 2:
        level_var = np.median(evidence.var(axis=0), axis=1)
    else:
        level_var = np.zeros(level_count, dtype=np.float64)
    pooled = float(np.median(level_var))
    shrunk_var = reliability * level_var + (1.0 - reliability) * pooled
    raw = reliability / (np.sqrt(np.maximum(shrunk_var, 0.0)) + eps)
    if not np.isfinite(raw).all() or float(raw.sum()) <= 0:
        weights = np.full(level_count, 1.0 / level_count)
    else:
        weights = cap_weights(raw, weight_cap)

    trim = trim_highest if level_count >= trim_highest + 2 else 0
    robust = _weighted_trimmed_mean(centered, weights, trim)
    sensitive = centered.max(axis=0)
    combined = np.minimum(conservative_upper_tail(robust), conservative_upper_tail(sensitive))
    window_evidence = -np.log(np.clip(combined, 1.0 / max(n, 1), 1.0))
    return {
        "weights": weights,
        "reliability": reliability,
        "rho_rank": rho_rank,
        "rho_tail": rho_tail,
        "rho_graph": rho_graph,
        "rho_hier": rho_hier,
        "shrunk_variance": shrunk_var,
        "robust": robust,
        "sensitive": sensitive,
        "window_rank": combined,
        "window_evidence": window_evidence,
        "level_evidence": centered,
    }


def block_tail_probability(series: np.ndarray, block_len: int) -> np.ndarray:
    """Map a series to block-level conservative tail probabilities.

    Each contiguous block is summarized by its maximum. The block's tail
    probability is copied onto every timestamp in the block. Under exchangeability
    of the block statistics this is a conservative block false-alarm probability,
    not a pointwise p-value.
    """
    values = np.asarray(series, dtype=np.float64).ravel()
    length = values.size
    if length == 0:
        return values.copy()
    block_len = int(max(1, min(int(block_len), length)))
    edges = list(range(0, length, block_len))
    if edges[-1] != length:
        edges.append(length)
    if len(edges) >= 3 and (edges[-1] - edges[-2]) < max(1, block_len // 2):
        edges.pop(-2)
    stats = np.array([np.nanmax(values[edges[i] : edges[i + 1]]) for i in range(len(edges) - 1)])
    tails = conservative_upper_tail(stats)
    out = np.empty(length, dtype=np.float64)
    for i, p in enumerate(tails):
        out[edges[i] : edges[i + 1]] = p
    return out
