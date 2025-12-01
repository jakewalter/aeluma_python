#!/usr/bin/env python3
"""Compute bin-based correction table (mean bias) from aggregated sweep CSV.

Output CSV: synthetic_correction_table_flag<flag>.csv
Columns: r_true_km, az_center_deg, mean_bias_km, std_bias_km, n_samples

Usage:
  python3 scripts/compute_correction_table.py --project_folder /scratch2/time/day_volumes --flag 5 --az_bins 36
"""
import argparse
import os
import numpy as np


def aggregate_bins(data, az_bins=36):
    r = data[:, 0].astype(int)
    az = data[:, 1].astype(float)
    rec = data[:, 2].astype(float)
    bias = rec - r

    radii = np.unique(r)
    radii.sort()

    az_edges = np.linspace(0, 360, az_bins + 1)
    az_centers = 0.5 * (az_edges[:-1] + az_edges[1:])

    rows = []
    for rv in radii:
        maskr = (r == rv)
        if not np.any(maskr):
            continue
        azr = az[maskr]
        biasr = bias[maskr]
        inds = np.digitize(azr % 360.0, az_edges) - 1
        inds = np.clip(inds, 0, az_bins - 1)
        for j in range(az_bins):
            m = inds == j
            if np.any(m):
                arr = biasr[m]
                rows.append((rv, az_centers[j], float(np.nanmean(arr)), float(np.nanstd(arr)), int(len(arr))))
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--project_folder', required=True)
    parser.add_argument('--flag', type=int, default=5)
    parser.add_argument('--az_bins', type=int, default=36)
    args = parser.parse_args()

    agg_file = os.path.join(args.project_folder, f'synthetic_range_sweep_flag{args.flag}.csv')
    if not os.path.exists(agg_file):
        raise FileNotFoundError(agg_file)
    data = np.loadtxt(agg_file, delimiter=',', skiprows=1)

    rows = aggregate_bins(data, az_bins=args.az_bins)

    out = os.path.join(args.project_folder, f'synthetic_correction_table_flag{args.flag}.csv')
    with open(out, 'w') as fh:
        fh.write('r_true_km,az_center_deg,mean_bias_km,std_bias_km,n_samples\n')
        for r, azc, m, s, n in rows:
            fh.write(f'{r},{azc:.2f},{m:.6f},{s:.6f},{n}\n')

    print('Wrote correction table:', out)


if __name__ == '__main__':
    main()
