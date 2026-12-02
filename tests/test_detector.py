import numpy as np

from addpr import ADDPR, HYDRA


def _repeated_bumps(length=480):
    series = np.zeros(length, dtype=float)
    series[140:160] = 4.0
    series[320:340] = 4.0
    return series


def _region_mean(values, start, stop):
    return float(np.mean(values[start:stop]))


def test_more_popular_neighbor_becomes_the_representative():
    nearest = np.array([1, 0, 1])
    counts = np.bincount(nearest, minlength=3)
    labels = HYDRA.compress_once_dir(nearest, counts)
    assert len(np.unique(labels)) == 1


def test_randomized_partitions_still_flag_repeated_bumps():
    series = _repeated_bumps()
    result = ADDPR(
        win_size=20, n_partitions=4, random_state=0, K=2, block_size=20, ann_backend="sklearn"
    ).score_series(series)
    bump = np.r_[140:160, 320:340]
    background = np.r_[40:100, 200:260, 380:440]
    assert result.point_score[bump].mean() > result.point_score[background].mean() * 2
    assert result.level_weights.max() <= 0.5 + 1e-8


def test_repeated_bumps_are_quiet_at_the_finest_scale_and_loud_after_fusion():
    series = _repeated_bumps()
    model = ADDPR(win_size=20, n_partitions=1, random_state=0, max_levels=10, K=2, block_size=20)
    result = model.score_series(series)
    bump = np.r_[140:160, 320:340]
    background = np.r_[40:100, 200:260, 380:440]
    finest = result.level_evidence[0]
    # Window index is the start position when stride is 1.
    assert finest[bump].mean() <= finest[background].mean() + 1e-8
    assert result.point_score[bump].mean() > result.point_score[background].mean() * 2
    assert result.tail_probability[bump].mean() < result.tail_probability[background].mean()


def test_single_spike_outranks_the_background():
    rng = np.random.default_rng(0)
    series = np.sin(np.linspace(0, 24 * np.pi, 500)) + 0.01 * rng.normal(size=500)
    series[250:258] += 8
    result = ADDPR(win_size=16, n_partitions=3, random_state=0, K=2, block_size=16).score_series(series)
    assert result.point_score[250:258].max() > np.quantile(result.point_score, 0.95)
    assert result.tail_probability[250:258].min() < np.median(result.tail_probability)


def test_persistent_shift_raises_the_robust_branch():
    series = np.sin(np.linspace(0, 16 * np.pi, 420))
    series[180:300] += 3
    result = ADDPR(win_size=24, n_partitions=2, random_state=1, K=2, block_size=24).score_series(series)
    assert _region_mean(result.point_score, 190, 290) > _region_mean(result.point_score, 20, 120)
    # The shift is visible on more than the single strongest scale.
    assert _region_mean(result.robust_window, 190, 276) > _region_mean(result.robust_window, 20, 100)


def test_positive_scaling_does_not_change_the_tail():
    series = _repeated_bumps()
    kwargs = dict(win_size=20, n_partitions=3, random_state=2, K=2, block_size=20, ann_backend="sklearn")
    first = ADDPR(**kwargs).score_series(series)
    second = ADDPR(**kwargs).score_series(series * 3.5)
    np.testing.assert_allclose(first.tail_probability, second.tail_probability)
    np.testing.assert_allclose(first.level_weights, second.level_weights)


def test_weights_stay_bounded_and_shapes_match():
    rng = np.random.default_rng(0)
    series = rng.normal(size=(180, 3))
    series[80:100, 0] += 6
    result = ADDPR(win_size=12, n_partitions=3, random_state=0, K=2).score_series(series)
    assert result.tail_probability.shape == (180,)
    assert result.point_score.shape == (180,)
    assert result.score.shape == (180,)
    np.testing.assert_allclose(result.level_weights.sum(), 1.0)
    assert result.level_weights.max() <= 0.5 + 1e-8
    assert np.all((result.tail_probability > 0) & (result.tail_probability <= 1))


def test_constant_series_and_determinism():
    series = np.ones(120)
    kwargs = dict(win_size=10, n_partitions=2, random_state=5, K=2, ann_backend="sklearn")
    first = ADDPR(**kwargs).score_series(series)
    second = ADDPR(**kwargs).score_series(series)
    np.testing.assert_allclose(first.tail_probability, second.tail_probability)
    assert np.all(first.tail_probability == 1)


def test_hydra_baseline_still_scores_without_duplicating_the_finest_level():
    series = np.sin(np.linspace(0, 10 * np.pi, 200))
    series[90:100] += 4
    model = HYDRA(win_size=16, K=2, ann_backend="sklearn")
    ts_scores, win_scores = model.compress_and_score_multi(series)
    assert win_scores.shape[0] == ts_scores.shape[0]
    assert win_scores.shape[0] >= 2
    # The old ensemble path still returns a time score.
    ens, _ = model.ensemble_maxpool_windows()
    assert ens.shape[0] >= series.shape[0] - 16
    if win_scores.shape[0] > 1:
        assert not np.allclose(win_scores[0], win_scores[1])
