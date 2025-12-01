#!/usr/bin/env python3
"""Summarize synthetic sweep by azimuth/radius bins and write sorted CSV.

Produces a CSV listing (radius_km, az_center_deg, mean_bias_km, std_bias_km, n_samples)
sorted by absolute mean bias descending.

Usage:
  python3 scripts/summarize_synthetic_bias_bins.py --project_folder /scratch2/time/day_volumes --flag 5 --az_bins 36 --out top_bias_bins_flag5.csv
"""
import argparse
import os
import numpy as np


def load_agg(project_folder, flag):
    f = os.path.join(project_folder, f'synthetic_range_sweep_flag{flag}.csv')
    if not os.path.exists(f):
        raise FileNotFoundError(f)
    data = np.loadtxt(f, delimiter=',', skiprows=1)
    return data


def compute_bins(data, az_bins=36):
    r = data[:,0].astype(int)
    az = data[:,1].astype(float) % 360.0
    rec = data[:,2].astype(float)
    bias = rec - r

    radii = np.unique(r)
    radii.sort()
    az_edges = np.linspace(0, 360, az_bins+1)
    az_centers = 0.5*(az_edges[:-1]+az_edges[1:])

    rows = []
    for rv in radii:
        maskr = r==rv
        if not np.any(maskr):
            continue
        azr = az[maskr]
        biasr = bias[maskr]
        inds = np.digitize(azr, az_edges)-1
        inds = np.clip(inds,0,az_bins-1)
        for j in range(az_bins):
            m = inds==j
            if not np.any(m):
                continue
            arr = biasr[m]
            rows.append((rv, az_centers[j], float(np.nanmean(arr)), float(np.nanstd(arr)), int(len(arr))))
    return rows


def write_sorted(rows, outpath):
    # rows: list of (radius, az_center, mean_bias, std_bias, count)
    rows_sorted = sorted(rows, key=lambda x: abs(x[2]), reverse=True)
    with open(outpath, 'w') as fh:
        fh.write('radius_km,az_center_deg,mean_bias_km,std_bias_km,n_samples\n')
        for r,a,m,s,n in rows_sorted:
            fh.write(f'{r},{a:.1f},{m:.4f},{s:.4f},{n}\n')
    return rows_sorted


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--project_folder', required=True)
    parser.add_argument('--flag', type=int, default=5)
    parser.add_argument('--az_bins', type=int, default=36)
    parser.add_argument('--out', default=None)
    args = parser.parse_args()

    data = load_agg(args.project_folder, args.flag)
    rows = compute_bins(data, az_bins=args.az_bins)
    if args.out is None:
        outpath = os.path.join(args.project_folder, f'top_bias_bins_flag{args.flag}.csv')
    else:
        outpath = args.out
    rows_sorted = write_sorted(rows, outpath)
    print('Wrote', outpath)
    # Print top 20 to stdout
    print('\nTop 20 bins by bias magnitude:')
    for tup in rows_sorted[:20]:
        print(f'r={tup[0]}km az={tup[1]:.1f}° mean_bias={tup[2]:.3f} std={tup[3]:.3f} n={tup[4]}')


if __name__ == '__main__':
    main()
