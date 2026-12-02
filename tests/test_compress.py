import numpy as np

from addpr.compress import rank_compress_once
from addpr.hydra import HYDRA


def test_far_neighbor_is_not_absorbed_by_a_hub():
    nearest = np.array([1, 0, 0])
    dist = np.array([0.0, 0.0, 10.0])
    mass = np.ones(3)
    labels = rank_compress_once(nearest, dist, mass, merge_mass=0.5)
    assert labels[0] == labels[1]
    assert labels[2] == 2

    # The same graph under popularity compression pulls the far point into the hub.
    counts = np.bincount(nearest, minlength=3)
    popular = HYDRA.compress_once_dir(nearest, counts)
    assert len(np.unique(popular)) == 1


def test_link_decision_ignores_a_strictly_increasing_distance_map():
    nearest = np.array([1, 0, 0, 3])
    dist = np.array([0.2, 0.2, 4.0, 0.3])
    mass = np.ones(4)
    prefer = np.array([0.2, 0.1, 0.4, 0.3])
    original = rank_compress_once(nearest, dist, mass, prefer, merge_mass=0.5)
    transformed = rank_compress_once(nearest, dist ** 3 + 1.0, mass, prefer, merge_mass=0.5)
    np.testing.assert_array_equal(original, transformed)


def test_heavier_member_represents_the_component():
    nearest = np.array([1, 0, 1])
    dist = np.array([0.0, 0.0, 0.0])
    mass = np.array([1.0, 5.0, 1.0])
    labels = rank_compress_once(nearest, dist, mass, merge_mass=0.0)
    assert np.all(labels == 1)
