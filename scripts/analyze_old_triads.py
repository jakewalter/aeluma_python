#!/usr/bin/env python3
"""
Analyze triad geometry and detection quality for the old detection file NPZ produced earlier

Usage:
  python scripts/analyze_old_triads.py 20210309/detectv_compare_20210309_flag5_old.npz

This script prints a per-triad summary and an assessment whether each triad should be removed.
"""
import sys
import numpy as np
from pyproj import Geod

if __name__ == '__main__':
    if len(sys.argv) < 2:
        print("Usage: python scripts/analyze_old_triads.py <old_detectv_npz>")
        sys.exit(1)

    npzfile = sys.argv[1]
    if not npzfile or not npzfile.endswith('.npz'):
        print('Please supply path to NPZ saved by dump_detectv_compare.py')
        sys.exit(1)

    data = np.load(npzfile)
    detectv = data['detectv']
    indtri = data['indtri']
    ntri = int(data['ntri'])
    stalats = data['stalats']
    stalons = data['stalons']

    # Map detectv indices to triad ids (ntriad field is 1-based in code)
    tri_id_field = detectv[10, :].astype(int)

    geod = Geod(ellps='WGS84')

    # compute triad geometry area for each triad
    def triad_area_km2(irow):
        # indices may be 1-based in old files; try to convert
        row = np.array(irow).astype(int)
        # If any negative or out-of-range index, return 0
        nsta = len(stalats)
        if np.any(row < 0) or np.any(row >= nsta) and not (np.all(row>=1) and np.all(row<=nsta)):
            return 0.0
        # ensure 0-based indexing
        if np.min(row) >= 1 and np.max(row) <= nsta:
            row0 = row - 1
        else:
            row0 = row
        lat1, lon1 = stalats[row0[0]], stalons[row0[0]]
        lat2, lon2 = stalats[row0[1]], stalons[row0[1]]
        lat3, lon3 = stalats[row0[2]], stalons[row0[2]]
        # Use geod to compute polygon area in m^2 and convert to km^2
        lons = [lon1, lon2, lon3]
        lats = [lat1, lat2, lat3]
        area, per = geod.polygon_area_perimeter(lons, lats)
        return abs(area) / 1e6

    # compute per-triad stats
    from collections import defaultdict
    tri_groups = defaultdict(list)
    for i in range(detectv.shape[1]):
        tid = int(tri_id_field[i])
        tri_groups[tid].append(i)

    print("TriadID count mean_xc med_xc mean_vel med_vel mean_rms med_rms area_km2 degenerate invalid_idx")

    for tid in range(1, ntri + 1):
        idxs = tri_groups.get(tid, [])
        if len(idxs) == 0:
            count = 0
            mean_xc = med_xc = mean_vel = med_vel = mean_rms = med_rms = np.nan
        else:
            count = len(idxs)
            xcs = detectv[4, idxs]
            vels = detectv[5, idxs]
            rms = detectv[7, idxs]
            mean_xc = np.nanmean(xcs)
            med_xc = np.nanmedian(xcs)
            mean_vel = np.nanmean(vels)
            med_vel = np.nanmedian(vels)
            mean_rms = np.nanmean(rms)
            med_rms = np.nanmedian(rms)
        row = indtri[tid - 1] if tid - 1 < indtri.shape[0] else None
        degenerate = False
        invalid_idx = False
        area_km2 = 0.0
        if row is not None:
            # Check if duplicates or negative entries
            # If 1-based, convert
            if np.min(row) >= 1 and np.max(row) <= len(stalats):
                row0 = row - 1
            else:
                row0 = row
            if np.any(row0 < 0) or np.any(row0 >= len(stalats)):
                invalid_idx = True
            if len(set(row.tolist())) < 3:
                degenerate = True
            try:
                area_km2 = triad_area_km2(row)
            except Exception as e:
                area_km2 = 0.0
        print(f"{tid:6d} {count:6d} {mean_xc:8.3f} {med_xc:8.3f} {mean_vel:9.4f} {med_vel:9.4f} {mean_rms:9.3f} {med_rms:9.3f} {area_km2:10.3f} {degenerate!s:>9} {invalid_idx!s:>11}")

    # Aggregate stats for triads that were removed in current sanitized read vs those kept
    # Identify triad IDs used in old
    old_ids = sorted(list(tri_groups.keys()))
    print('\nOld triad IDs:', old_ids)

    # now assess 'removed' triads vs kept triads using detectv comparison
    print('\nRunning aggregate comparisons for triads with many detections...')
    # e.g., if triad has many detections but degenerate or invalid indices or very small area, it's likely bad

    # Compute some thresholds
    area_threshold_km2 = 0.1

    print('\nTriads with small area < {0} km^2:'.format(area_threshold_km2))
    for tid in old_ids:
        row = indtri[tid - 1]
        a = triad_area_km2(row)
        if a < area_threshold_km2:
            print('  Triad', tid, 'area', a, 'row', row.tolist())

    print('\nDone analysis.')
