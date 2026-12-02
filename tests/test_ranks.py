import numpy as np

from addpr.ranks import aggregate_hierarchy, block_tail_probability, cap_weights, conservative_upper_tail


def test_ties_share_the_conservative_tail():
    scores = np.array([1.0, 3.0, 3.0, 2.0])
    tail = conservative_upper_tail(scores)
    assert tail[1] == tail[2] == 2 / 4
    assert tail[0] == 1.0
    assert tail[3] == 3 / 4


def test_rank_is_invariant_to_a_strictly_increasing_map():
    rng = np.random.default_rng(0)
    scores = rng.uniform(0, 5, size=40)
    scores[::5] = scores[1::5]
    base = conservative_upper_tail(scores)
    np.testing.assert_allclose(conservative_upper_tail(scores ** 3 + 0.1), base)
    np.testing.assert_allclose(conservative_upper_tail(np.exp(scores)), base)


def test_aggregate_ignores_monotone_level_transforms_that_move_zscore_max():
    rng = np.random.default_rng(1)
    distances = rng.uniform(0.1, 3.0, size=(3, 4, 30))
    distances[:, :, ::6] = distances[:, :, 1::6]
    ranks = np.stack(
        [[conservative_upper_tail(distances[r, ell]) for ell in range(4)] for r in range(3)]
    )
    squared = distances ** 2
    ranks_squared = np.stack(
        [[conservative_upper_tail(squared[r, ell]) for ell in range(4)] for r in range(3)]
    )
    hubs = [[np.arange(4) + 10 * ell for ell in range(4)] for _ in range(3)]
    left = aggregate_hierarchy(ranks, hubs, weight_cap=0.5)
    right = aggregate_hierarchy(ranks_squared, hubs, weight_cap=0.5)
    np.testing.assert_allclose(left["window_evidence"], right["window_evidence"])
    np.testing.assert_allclose(left["weights"], right["weights"])

    def zscore_max(level_dist):
        pooled = level_dist.mean(axis=0)
        mu = pooled.mean(axis=1, keepdims=True)
        sd = pooled.std(axis=1, keepdims=True)
        standardized = (pooled - mu) / sd
        return standardized.max(axis=0)

    z_left = zscore_max(distances)
    z_right = zscore_max(squared)
    assert not np.allclose(z_left, z_right)


def test_weight_cap_limits_a_single_informative_level():
    n = 40
    informative = conservative_upper_tail(np.linspace(0, 1, n))
    ranks = np.ones((3, 4, n))
    ranks[:, 0, :] = informative
    hubs = [[np.arange(5) for _ in range(4)] for _ in range(3)]
    fused = aggregate_hierarchy(ranks, hubs, weight_cap=0.5)
    assert fused["weights"].sum() == np.float64(1.0) or abs(fused["weights"].sum() - 1) < 1e-8
    assert fused["weights"].max() <= 0.5 + 1e-8
    assert fused["weights"][0] >= fused["weights"][1]


def test_cap_weights_limits_the_largest_coordinate():
    capped = cap_weights(np.array([10.0, 1.0, 1.0, 1.0]), cap=0.4)
    np.testing.assert_allclose(capped.sum(), 1.0)
    assert capped[0] <= 0.4 + 1e-8
    assert capped[0] > capped[1]


def test_cap_below_uniform_is_lifted_so_the_weights_can_sum_to_one():
    capped = cap_weights(np.array([10.0, 0.1, 0.1, 0.1]), cap=0.2)
    np.testing.assert_allclose(capped, np.full(4, 0.25))


def test_block_tail_matches_the_block_rank_and_stays_inside_the_block():
    series = np.array([0, 0, 5, 5, 1, 1, 3, 3], dtype=float)
    tail = block_tail_probability(series, block_len=2)
    # Block maxima 0, 5, 1, 3. The unique maximum has tail 1/4.
    assert tail[2] == tail[3] == 1 / 4
    assert tail[0] == tail[1] == 1.0
    assert tail[4] == tail[5] == 3 / 4
    assert tail[6] == tail[7] == 2 / 4
