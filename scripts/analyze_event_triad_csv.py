#!/usr/bin/env python3
"""Analyze per-event triad CSVs created by plot_best_event.py

Usage:
  python3 scripts/analyze_event_triad_csv.py /scratch2/time/day_volumes/20210107_event_triad_summary.csv

Prints high-level diagnostics: triad count, average detections, percent degenerate, rep_az circular stats.
"""
import sys
import math
import numpy as np
from collections import Counter


def circular_mean_std(degs):
    if len(degs)==0:
        return (None, None)
    rads = np.deg2rad(np.array(degs))
    C = np.mean(np.cos(rads)); S = np.mean(np.sin(rads))
    R = math.hypot(C,S)
    mean = math.degrees(math.atan2(S,C))
    if mean < 0: mean += 360
    # circular std (approx) = sqrt(-2 ln R) in radians -> deg
    if R <= 0:
        std = None
    else:
        std = math.degrees(math.sqrt(-2.0 * math.log(max(R, 1e-12))))
    return mean, std


def analyze(path):
    with open(path,'r') as fh:
        header = fh.readline().strip().split(',')
        rows = [l.strip() for l in fh if l.strip()]

    print('Analyzing', path)
    total = len(rows)
    print('Total triad rows:', total)

    n_det_vals = []
    rep_azs = []
    degenerate_count = 0
    triid_counts = Counter()

    for r in rows:
        parts = r.split(',')
        if len(parts) < 6:
            continue
        tri_key = parts[0]
        try:
            cen_lat = float(parts[1]); cen_lon = float(parts[2])
            n_det = int(parts[3])
            rep_az = float(parts[4]) if parts[4] not in ('', 'None') else None
        except Exception:
            continue
        n_det_vals.append(n_det)
        if rep_az is not None:
            rep_azs.append(rep_az)
        # count unique station indices in tri_key (semicolon separated)
        try:
            ids = [int(x) for x in tri_key.split(';') if x.strip()]
            if len(set(ids)) < 3:
                degenerate_count += 1
            triid_counts[len(set(ids))] += 1
        except Exception:
            triid_counts[0] += 1

    print('n_det: mean {:.2f}, median {:.1f}, min {}, max {}'.format(np.mean(n_det_vals) if n_det_vals else np.nan, np.median(n_det_vals) if n_det_vals else np.nan, min(n_det_vals) if n_det_vals else None, max(n_det_vals) if n_det_vals else None))
    mean, std = circular_mean_std(rep_azs)
    print('Representative azimuths: count {}, circular mean {:.1f} deg, circular std {:.2f} deg'.format(len(rep_azs), mean if mean is not None else float('nan'), std if std is not None else float('nan')))
    print('Degenerate triad rows (<3 unique members): {} ({:.1f}%)'.format(degenerate_count, 100.0*degenerate_count/total if total else 0.0))
    print('Triad member counts distribution sample (unique-members -> rows):')
    for k in sorted(triid_counts.keys()):
        print('  {:2d} -> {}'.format(k, triid_counts[k]))


def main():
    if len(sys.argv) < 2:
        print('Usage: analyze_event_triad_csv.py <triad_summary.csv> [more files]')
        return
    for p in sys.argv[1:]:
        analyze(p)
        print('---')


if __name__ == '__main__':
    main()
