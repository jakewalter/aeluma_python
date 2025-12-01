import numpy as np


def normalize_tri_indices(raw_idx, n_stations):
    """Return sorted tuple of unique valid station indices from raw triad index array.

    raw_idx: array-like of ints (may include invalid indices)
    n_stations: int
    Returns: tuple(sorted_unique_valid_indices)
    """
    try:
        tri_idx = np.array(raw_idx, dtype=int)
    except Exception:
        return tuple()
    if tri_idx.size == 0:
        return tuple()
    valid_mask = (tri_idx >= 0) & (tri_idx < n_stations)
    tri_valid = tri_idx[valid_mask]
    tri_unique = np.unique(tri_valid)
    if tri_unique.size == 0:
        return tuple()
    return tuple(sorted(tri_unique.tolist()))


def count_unique_tri_footprints(cluster_ntriad, indtri, n_stations, min_unique_vertices=3):
    """Count unique triad footprints given a list/array of triad indices.

    - cluster_ntriad: iterable of triad indices (ints)
    - indtri: array-like of triad->station-index mapping (ntri x 3)
    - n_stations: number of stations in stalats
    - min_unique_vertices: minimum unique station count to consider a triad valid

    Returns: set of unique triad keys (tuples), and the count.
    """
    keys = set()
    for nt in cluster_ntriad:
        try:
            tri_id = int(nt)
            if tri_id < 0 or tri_id >= np.array(indtri).shape[0]:
                continue
            key = normalize_tri_indices(indtri[tri_id], n_stations)
            if len(key) >= min_unique_vertices:
                keys.add(key)
        except Exception:
            continue
    return keys, len(keys)
