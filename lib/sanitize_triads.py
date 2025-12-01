import numpy as np
from typing import Tuple, Dict, Any
try:
    from pyproj import Geod
    _GEOD_AVAILABLE = True
except Exception:
    _GEOD_AVAILABLE = False

def _triangle_area_m2(stalats, stalons, idx_triplet):
    """Return area in m^2 of triangle via geodetic polygon area if pyproj available.
    Expects idx_triplet as length-3 list or array of station indices.
    """
    if not _GEOD_AVAILABLE:
        return 0.0
    geod = Geod(ellps='WGS84')
    lats = [stalats[i] for i in idx_triplet]
    lons = [stalons[i] for i in idx_triplet]
    # polygon_area_perimeter requires full polygon; include the first vertex again
    area, _ = geod.polygon_area_perimeter(lons + [lons[0]], lats + [lats[0]])
    return abs(area)

def sanitize_triads(indtri: np.ndarray, nsta: int, stalats: np.ndarray = None, stalons: np.ndarray = None,
                    min_area_m2: float = 0.0) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Sanitize triad list.

    Steps:
    - Ensure indtri is numpy int array
    - Keep only rows with valid indices (0 <= idx < nsta)
    - Remove degenerate rows (duplicate station indices within a triad)
    - Remove unordered duplicates (rows that are permutations of another row)
    - Optionally remove very small triangles by area (min_area_m2)

    Returns: sanitized indtri, report dict with counts and indices removed
    """
    report = {
        'original_count': 0,
        'after_range_check': 0,
        'after_degenerate_removal': 0,
        'after_dedupe': 0,
        'after_area_filter': 0,
        'removed_indices': []
    }
    if indtri is None:
        return np.empty((0,3), dtype=int), report

    arr = np.array(indtri, dtype=int)
    report['original_count'] = arr.shape[0]

    if arr.size == 0:
        report['after_range_check'] = 0
        report['after_degenerate_removal'] = 0
        report['after_dedupe'] = 0
        report['after_area_filter'] = 0
        return np.empty((0,3), dtype=int), report

    # Range check
    mask_range = np.all((arr >= 0) & (arr < nsta), axis=1)
    if not np.all(mask_range):
        report['removed_indices'].append({'reason': 'out_of_range', 'rows': np.where(~mask_range)[0].tolist()})
    arr = arr[mask_range]
    report['after_range_check'] = arr.shape[0]

    # Degenerate check (rows with duplicates)
    mask_degenerate = np.array([len(set(row)) == 3 for row in arr.tolist()])
    if not np.all(mask_degenerate):
        report['removed_indices'].append({'reason': 'degenerate', 'rows': np.where(~mask_degenerate)[0].tolist()})
    arr = arr[mask_degenerate]
    report['after_degenerate_removal'] = arr.shape[0]

    # Remove unordered duplicates by sorting rows and uniqueness
    if arr.shape[0] > 0:
        sorted_rows = np.sort(arr, axis=1)
        uniq_sorted, uniq_idx = np.unique(sorted_rows, axis=0, return_index=True)
        if uniq_idx.size != arr.shape[0]:
            removed = sorted(set(range(arr.shape[0])) - set(uniq_idx.tolist()))
            report['removed_indices'].append({'reason': 'duplicate_unordered', 'rows': removed})
        arr = arr[sorted(uniq_idx), :]
    # Track kept row indices through dedupe step
    if arr.shape[0] > 0:
        # uniq_idx are indices into sorted_rows; need to map to original arr indices
        # but we already sorted uniq_idx to keep consistent ordering
        kept_after_dedupe_idx = uniq_idx.tolist()
    else:
        kept_after_dedupe_idx = []
    report['after_dedupe'] = arr.shape[0]

    # Area filter: compute area if stalats/stalons provided and pyproj available
    if min_area_m2 > 0 and _GEOD_AVAILABLE and stalats is not None and stalons is not None and arr.shape[0] > 0:
        areas = np.array([_triangle_area_m2(stalats, stalons, row) for row in arr.tolist()])
        keep_area_mask = areas >= float(min_area_m2)
        if not np.all(keep_area_mask):
            report['removed_indices'].append({'reason': 'small_area', 'rows': np.where(~keep_area_mask)[0].tolist()})
        kept_after_area_idx = np.where(keep_area_mask)[0].tolist()
        arr = arr[keep_area_mask]
        report['after_area_filter'] = arr.shape[0]
    else:
        kept_after_area_idx = list(range(arr.shape[0]))
        report['after_area_filter'] = arr.shape[0]

    report['final_count'] = arr.shape[0]
    # kept_rows: indices of original input rows that were kept after all filters
    # We can reconstruct from the intermediate steps: start from original valid rows and map through steps
    # For now, provide best effort: compute mapping by testing membership in original array
    kept_rows = []
    if report['final_count'] > 0:
        # Build set of sanitized rows (sorted) and find matching rows in original array
        sanitized_sorted = np.sort(arr, axis=1)
        orig_sorted = np.sort(np.array(indtri, dtype=int), axis=1)
        for i, row in enumerate(orig_sorted):
            # find equivalent in sanitized_sorted
            matches = np.all(sanitized_sorted == row, axis=1)
            if np.any(matches):
                kept_rows.append(i)
    report['kept_rows'] = kept_rows
    return arr, report
