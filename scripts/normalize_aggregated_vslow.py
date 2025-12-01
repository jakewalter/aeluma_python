#!/usr/bin/env python3
"""Normalize vslow values in aggregated_sources CSV files to s/km.

This script scans a project folder for files named like
aggregated_sources_flag*.csv (and _filtered/_unique variants) and writes
normalized copies with an extra column `vslow_s_per_km` and `vslow_units`.

Rules:
- If the vslow values are all < 0.01, they are assumed to be s/m and are
  multiplied by 1000 to convert to s/km.
- Otherwise, keep as-is and mark units as 's/km'.

Usage: python3 scripts/normalize_aggregated_vslow.py /scratch2/time/day_volumes
"""
import sys
import os
import glob
import numpy as np

def normalize_file(fn):
    print('Processing', fn)
    data = None
    import csv
    with open(fn, 'r', newline='') as fh:
        reader = csv.DictReader(fh)
        if 'vslow' not in reader.fieldnames:
            print('  no vslow column found, skipping')
            return
        rows = list(reader)

    # Convert vslow column values to floats and detect unit
    v = np.array([float(r['vslow']) if r.get('vslow') not in (None, '') else np.nan for r in rows], dtype=float)
    median = np.nanmedian(np.abs(v[~np.isnan(v)])) if v.size>0 else np.nan
    converted = False
    if np.isfinite(median) and median < 0.01:
        vkm = v * 1000.0
        units = 'converted_s/m->s/km'
        converted = True
    else:
        vkm = v
        units = 's/km'

    outfn = fn.replace('.csv', '_normalized.csv')
    newnames = reader.fieldnames + ['vslow_s_per_km', 'vslow_units']
    with open(outfn, 'w', newline='') as fh:
        writer = csv.writer(fh)
        writer.writerow(newnames)
        for r, vs in zip(rows, vkm):
            row = [r.get(fnm, '') for fnm in reader.fieldnames]
            row.append(f"{vs:.6f}" if not np.isnan(vs) else '')
            row.append(units)
            writer.writerow(row)
    print('  wrote', outfn, '(converted=%s)' % converted)

def main():
    if len(sys.argv) < 2:
        print('Usage: normalize_aggregated_vslow.py <project_folder>')
        return
    project = sys.argv[1]
    pattern = os.path.join(project, 'aggregated_sources_flag*.csv')
    files = glob.glob(pattern)
    if not files:
        print('No aggregated_sources files found in', project)
        return
    for fn in files:
        normalize_file(fn)

if __name__ == '__main__':
    main()
