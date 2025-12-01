#!/usr/bin/env python3
"""Inspect top bias bins: compute per-day bias distributions and generate plots.

For each top bin (radius, az_center) this script scans per-day files
`synthetic_range_bias_<YYYYMMDD>_flag<flag>.csv`, collects matching rows,
and writes a per-bin summary CSV `bin_<i>_r<R>_az<A>_summary.csv` plus
plots: histogram of bias and timeseries of mean bias by date.

Usage:
  python3 scripts/inspect_top_bias_bins.py --project_folder /scratch2/time/day_volumes --top_bins /scratch2/time/day_volumes/top_bias_bins_flag5.csv --flag 5 --top_n 10
"""
import argparse
import os
import glob
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from datetime import datetime


def load_top_bins(path, top_n=10):
    data = np.loadtxt(path, delimiter=',', skiprows=1, ndmin=2)
    # columns: radius_km,az_center_deg,mean_bias_km,std_bias_km,n_samples
    rows = [(int(r), float(az), float(mean), float(std), int(n)) for r,az,mean,std,n in data]
    return rows[:top_n]


def find_day_files(project_folder, flag):
    pat = os.path.join(project_folder, f'synthetic_range_bias_*_flag{flag}.csv')
    files = sorted(glob.glob(pat))
    return files


def extract_date_from_fname(fname):
    base = os.path.basename(fname)
    # pattern: synthetic_range_bias_<YYYYMMDD>_flag{N}.csv
    parts = base.split('_')
    if len(parts) < 4:
        return None
    return parts[3]


def az_in_bin(az_val, az_center, bin_width):
    # handle wrap-around, bin width is full width (e.g., 10 deg)
    half = bin_width / 2.0
    diff = (az_val - az_center + 180.0) % 360.0 - 180.0
    return np.abs(diff) <= half


def inspect_bin(project_folder, flag, radius, az_center, az_bins=36):
    files = find_day_files(project_folder, flag)
    # compute width
    bin_width = 360.0 / az_bins
    records = []  # list of (date_str, bias_value)

    for f in files:
        date = extract_date_from_fname(f)
        try:
            arr = np.loadtxt(f, delimiter=',', skiprows=1, ndmin=2)
        except Exception:
            continue
        # columns: r_true_km,az_true,r_rec_km,bestlat,bestlon
        # filter by radius and az bucket
        mask_r = (arr[:,0].astype(int) == int(radius))
        if not np.any(mask_r):
            continue
        azs = arr[mask_r, 1]
        recs = arr[mask_r, 2]
        # evaluate az_in_bin for each
        keep_mask = np.array([az_in_bin(a, az_center, bin_width) for a in azs])
        if not np.any(keep_mask):
            continue
        kept_recs = recs[keep_mask]
        biases = kept_recs - radius
        for b in biases:
            records.append((date, float(b)))

    # aggregate per-day stats
    per_day = {}
    for date, b in records:
        per_day.setdefault(date, []).append(b)

    per_day_rows = []
    for date in sorted(per_day.keys()):
        arr = np.array(per_day[date])
        per_day_rows.append((date, float(np.nanmean(arr)), float(np.nanstd(arr)), int(len(arr))))

    return records, per_day_rows


def write_bin_outputs(project_folder, idx, radius, az_center, records, per_day_rows, flag):
    safe = f'bin_{idx:02d}_r{radius}_az{int(az_center)}'
    csv_out = os.path.join(project_folder, f'{safe}_details_flag{flag}.csv')
    with open(csv_out, 'w') as fh:
        fh.write('date,bias_km\n')
        for d,b in records:
            fh.write(f'{d},{b:.6f}\n')

    summary_out = os.path.join(project_folder, f'{safe}_summary_flag{flag}.csv')
    with open(summary_out, 'w') as fh:
        fh.write('date,mean_bias_km,std_bias_km,n_samples\n')
        for d, m, s, n in per_day_rows:
            fh.write(f'{d},{m:.6f},{s:.6f},{n}\n')

    # plots
    if records:
        biases = np.array([b for _,b in records])
        fig, ax = plt.subplots(figsize=(6,4))
        ax.hist(biases, bins=40, color='C0', alpha=0.7)
        ax.set_xlabel('Bias (recovered - true) km')
        ax.set_ylabel('Counts')
        ax.set_title(f'Bias histogram r={radius}km az~{az_center}°')
        hist_png = os.path.join(project_folder, f'{safe}_hist_flag{flag}.png')
        fig.tight_layout()
        fig.savefig(hist_png, dpi=150)
        plt.close(fig)

    if per_day_rows:
        dates = [datetime.strptime(d, '%Y%m%d') for d, _, _, _ in per_day_rows]
        means = [m for _, m, _, _ in per_day_rows]
        fig, ax = plt.subplots(figsize=(8,3))
        ax.plot(dates, means, marker='o', linestyle='-')
        ax.set_xlabel('Date')
        ax.set_ylabel('Mean bias (km)')
        ax.set_title(f'Mean bias by date r={radius}km az~{az_center}°')
        ts_png = os.path.join(project_folder, f'{safe}_timeseries_flag{flag}.png')
        fig.tight_layout()
        fig.savefig(ts_png, dpi=150)
        plt.close(fig)

    return csv_out, summary_out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--project_folder', required=True)
    parser.add_argument('--top_bins', required=True)
    parser.add_argument('--flag', type=int, default=5)
    parser.add_argument('--top_n', type=int, default=10)
    parser.add_argument('--az_bins', type=int, default=36)
    args = parser.parse_args()

    top_rows = load_top_bins(args.top_bins, top_n=args.top_n)

    print('Inspecting top', len(top_rows), 'bins...')
    outputs = []
    for i, (r, az, mean, std, n) in enumerate(top_rows, start=1):
        print(f'Bin {i}: r={r} az={az} mean={mean} std={std} n={n}')
        records, per_day_rows = inspect_bin(args.project_folder, args.flag, r, az, az_bins=args.az_bins)
        csv_out, summary_out = write_bin_outputs(args.project_folder, i, r, az, records, per_day_rows, args.flag)
        outputs.append((csv_out, summary_out))

    print('\nFinished. Wrote outputs:')
    for a,b in outputs:
        print(a, b)


if __name__ == '__main__':
    main()
