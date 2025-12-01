#!/usr/bin/env python3
"""Run synthetic_range_bias_test across an evenly-spaced sample of day folders and aggregate results.

Usage:
  python3 scripts/run_wide_synthetic_sweep.py --project_folder /scratch2/time/day_volumes --seismicflag 5 --sample 12

Notes: picks `sample` days evenly from available day folders, runs synthetic_range_bias_test for each,
and aggregates the per-date CSV outputs into a combined summary CSV and simple summary printout.
"""
import argparse
import os
import glob
import subprocess
import numpy as np


def get_day_folders(project_folder):
    days = []
    for it in os.listdir(project_folder):
        p = os.path.join(project_folder, it)
        if os.path.isdir(p) and it.isdigit() and len(it) == 8:
            days.append(it)
    return sorted(days)


def run_for_dates(project_folder, dates, flag):
    created = []
    for date in dates:
        print('Running synthetic for', date)
        cmd = ['python3', 'scripts/synthetic_range_bias_test.py', '--data-dir', project_folder, '--date', date, '--flag', str(flag)]
        p = subprocess.run(cmd, cwd=os.getcwd())
        # synthetic_range_bias_test writes synthetic_range_bias_{date}_flag{flag}.csv
        outcsv = os.path.join(project_folder, f'synthetic_range_bias_{date}_flag{flag}.csv')
        if os.path.exists(outcsv):
            created.append(outcsv)
        else:
            print('Warning: expected output', outcsv, 'not found')
    return created


def aggregate_csvs(csv_list, out_path):
    # Each CSV has header r_true_km,az_true,r_rec_km,bestlat,bestlon
    rows = []
    for f in csv_list:
        try:
            data = np.loadtxt(f, delimiter=',', skiprows=1, ndmin=2)
            for r in data:
                rows.append((int(r[0]), int(r[1]), float(r[2])))
        except Exception as e:
            print('SKIP', f, e)
    # write aggregated
    with open(out_path, 'w') as fh:
        fh.write('r_true_km,az_true,r_rec_km\n')
        for r,az,rec in rows:
            fh.write(f'{r},{az},{rec:.6f}\n')
    print('Wrote aggregated synthetic CSV to', out_path)
    return rows


def summary_stats(rows):
    from collections import defaultdict
    by = defaultdict(list)
    for r,az,rec in rows:
        by[r].append(rec)
    for r in sorted(by.keys()):
        arr = np.array(by[r])
        print(f'r={r} km: mean_rec={arr.mean():.2f} std={arr.std():.2f} n={len(arr)} bias={arr.mean()-r:.2f}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--project_folder', required=True)
    parser.add_argument('--seismicflag', type=int, default=5)
    parser.add_argument('--sample', type=int, default=12)
    args = parser.parse_args()

    days = get_day_folders(args.project_folder)
    if not days:
        print('No day folders found')
        return
    # choose sample evenly spaced
    n = args.sample
    if n >= len(days):
        chosen = days
    else:
        idxs = np.linspace(0, len(days)-1, n).astype(int)
        chosen = [days[i] for i in idxs]
    print('Selected', len(chosen), 'dates:', chosen)

    csvs = run_for_dates(args.project_folder, chosen, args.seismicflag)
    if not csvs:
        print('No synthetic CSV outputs were created')
        return
    outagg = os.path.join(args.project_folder, f'synthetic_range_sweep_flag{args.seismicflag}.csv')
    rows = aggregate_csvs(csvs, outagg)
    summary_stats(rows)


if __name__ == '__main__':
    main()
