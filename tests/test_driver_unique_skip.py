import os, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from lib.triad_utils import count_unique_tri_footprints
import numpy as np


def test_underconstrained_cluster_skips_by_unique_triads():
    # Simulate a cluster with 3 triad rows but only two unique footprints
    indtri = np.array([
        [0, 1, 2],  # tri 0
        [0, 1, 2],  # tri 1 duplicate of 0
        [3, 4, 5],  # tri 2 unique
    ])
    cluster_ntriad = [0, 1, 2]
    _, num_unique = count_unique_tri_footprints(cluster_ntriad, indtri, n_stations=6)
    # Driver sets effective_min_ntri = max(min_ntri, 3).
    effective_min_ntri = max(2, 3)
    # num_unique (2) < effective_min_ntri (3) -> under-constrained -> should be skipped
    assert num_unique < effective_min_ntri
