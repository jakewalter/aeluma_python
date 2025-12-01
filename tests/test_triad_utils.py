import os, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import numpy as np
from lib.triad_utils import normalize_tri_indices, count_unique_tri_footprints


def test_normalize_tri_indices_basic():
    # basic valid indices
    key = normalize_tri_indices([2, 1, 0], 5)
    assert key == (0, 1, 2)

    # invalid/out of range indices are removed
    key2 = normalize_tri_indices([0, -1, 10], 5)
    assert key2 == (0,)

    # empty or invalid input
    assert normalize_tri_indices([], 5) == ()


def test_count_unique_tri_footprints_with_duplicates():
    # Create indtri where first two triads are identical and valid, third is distinct, fourth degenerate
    indtri = np.array([
        [0, 1, 2],
        [0, 1, 2],
        [0, 3, 4],
        [5, 5, 5]
    ])
    # cluster contains indices referencing the above rows
    cluster_ntriad = [0, 1, 2, 3]
    keys, count = count_unique_tri_footprints(cluster_ntriad, indtri, n_stations=6, min_unique_vertices=3)
    # keys should include only two unique footprints: (0,1,2) and (0,3,4)
    assert count == 2
    assert (0, 1, 2) in keys
    assert (0, 3, 4) in keys


def test_count_respects_min_vertices():
    indtri = np.array([[0, 1, 1], [2, 2, 3], [0, 1, 2]])
    cluster_ntriad = [0, 1, 2]
    keys, count = count_unique_tri_footprints(cluster_ntriad, indtri, n_stations=4, min_unique_vertices=2)
    # all with >=2 unique vertices should count
    assert count == 3
