"""Rank-gated hierarchical compression.

HYDRA keeps the endpoint that more windows name as their nearest neighbor.
That choice depends on in-degree, so a far window can be absorbed by a hub
and a repeated anomaly can survive only by losing a popularity contest.

This compressor links two windows only when the nearest-neighbor distance is
close on the conservative upper-tail rank, so a strictly increasing transform
of distance does not change the links. Each linked component is named by its
heaviest member. Retrieval then uses only the centers that cover the bulk of
the windows. A light cluster, including a repeated anomaly, is not a center,
and its distance to the bulk is the anomaly evidence.
"""

from __future__ import annotations

import numpy as np

from .ranks import conservative_upper_tail


def rank_compress_once(
    nearest: np.ndarray,
    dist: np.ndarray,
    mass: np.ndarray,
    tie_preference: np.ndarray | None = None,
    merge_mass: float = 0.5,
) -> np.ndarray:
    """Assign every point to a representative local index.

    A nearest-neighbor link is kept when its upper-tail rank is at least
    ``merge_mass``. Large ranks are the close links. The representative of a
    component is its heaviest point; equal mass then prefers the smaller
    nearest-neighbor distance, then the smaller tie preference.
    """
    nearest = np.asarray(nearest, dtype=np.int64)
    dist = np.asarray(dist, dtype=np.float64)
    mass = np.asarray(mass, dtype=np.float64)
    n = nearest.size
    if dist.shape != (n,) or mass.shape != (n,):
        raise ValueError("nearest, dist, and mass must have the same length")
    prefer = np.arange(n) if tie_preference is None else np.asarray(tie_preference)
    if prefer.shape != (n,):
        raise ValueError("tie_preference must have one entry per point")

    closeness = conservative_upper_tail(dist)
    accept = closeness >= float(merge_mass)
    parent = np.arange(n, dtype=np.int64)

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = int(parent[a])
        return a

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra == rb:
            return
        if ra < rb:
            parent[rb] = ra
        else:
            parent[ra] = rb

    for i in range(n):
        j = int(nearest[i])
        if i == j or not accept[i]:
            continue
        if 0 <= j < n:
            union(i, j)

    roots = np.array([find(i) for i in range(n)], dtype=np.int64)
    labels = np.empty(n, dtype=np.int64)
    for root in np.unique(roots):
        members = np.flatnonzero(roots == root)
        labels[members] = _component_representative(members, dist, mass, prefer)
    return labels


def _component_representative(
    members: np.ndarray,
    dist: np.ndarray,
    mass: np.ndarray,
    prefer: np.ndarray,
) -> int:
    candidate_mass = mass[members]
    members = members[candidate_mass == candidate_mass.max()]
    candidate_dist = dist[members]
    members = members[np.isclose(candidate_dist, candidate_dist.min())]
    return int(members[np.argmin(prefer[members])])
