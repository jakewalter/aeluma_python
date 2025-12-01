#!/usr/bin/env python3
"""Aggregate all synthetic_range_bias_*_flag<flag>.csv files in a project folder
into a single `synthetic_range_sweep_flag<flag>.csv`.

Usage:
  python3 scripts/aggregate_synthetic_csvs.py --project_folder /scratch2/time/day_volumes --flag 5
"""
import argparse
import os
import glob
import numpy as np


def aggregate(project_folder, flag):
    pattern = os.path.join(project_folder, f'synthetic_range_bias_*_flag{flag}.csv')
    files = sorted(glob.glob(pattern))
    if not files:
        print('No per-day synthetic CSVs found')
        return
    out = os.path.join(project_folder, f'synthetic_range_sweep_flag{flag}.csv')
    # Per-day files contain r_true_km,az_true,r_rec_km,bestlat,bestlon
    header = 'r_true_km,az_true,r_rec_km,bestlat,bestlon\n'
    with open(out, 'w') as fh:
        fh.write(header)
        for f in files:
            with open(f, 'r') as inf:
                next(inf)  # skip header
                for l in inf:
                    fh.write(l)
    print('Wrote aggregated CSV:', out)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--project_folder', required=True)
    parser.add_argument('--flag', type=int, default=5)
    args = parser.parse_args()
    aggregate(args.project_folder, args.flag)


if __name__ == '__main__':
    main()
