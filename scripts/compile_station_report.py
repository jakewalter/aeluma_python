#!/usr/bin/env python3
"""Compile station contributors from per-bin outputs and produce a short report.

This aggregates the CSVs named like
  bin_XX_r<R>_az<A>_station_summary_flag<flag>.csv
produced earlier and writes:
 - combined CSV: combined_station_counts_flag<flag>.csv
 - markdown report: synthetic_bias_station_report_flag<flag>.md
 - bar plot: combined_station_counts_flag<flag>.png

Usage:
  python3 scripts/compile_station_report.py --project_folder /scratch2/time/day_volumes --flag 5 --top_n 10
"""
import argparse
import os
import glob
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def find_station_summary_files(project_folder, flag, top_n):
    pat = os.path.join(project_folder, 'bin_*_station_summary_flag{}.csv'.format(flag))
    files = sorted(glob.glob(pat))
    # prefer first top_n files by bin number
    files = files[:top_n]
    return files


def aggregate(files):
    from collections import defaultdict
    totals = defaultdict(int)
    bias_vals = defaultdict(list)
    bins_seen = []
    for f in files:
        bins_seen.append(os.path.basename(f))
        try:
            with open(f, 'r') as fh:
                rdr = csv.DictReader(fh)
                for row in rdr:
                    sta = row['station']
                    cnt = int(row['count'])
                    mean_bias = float(row['mean_bias_km'])
                    totals[sta] += cnt
                    bias_vals[sta].append(mean_bias)
        except Exception:
            continue
    # compute mean of means per station
    results = []
    for sta, cnt in sorted(totals.items(), key=lambda x: -x[1]):
        mm = np.nan
        arr = np.array(bias_vals[sta]) if bias_vals.get(sta) else np.array([])
        if arr.size:
            mm = float(np.nanmean(arr))
            sstd = float(np.nanstd(arr))
        else:
            sstd = 0.0
        results.append((sta, cnt, mm, sstd))
    return results, bins_seen


def write_combined_csv(results, outcsv):
    with open(outcsv, 'w') as fh:
        fh.write('station,total_count,mean_of_means_km,std_of_means_km\n')
        for sta, cnt, mm, sstd in results:
            fh.write(f'{sta},{cnt},{mm:.4f},{sstd:.4f}\n')


def write_report(results, bins_seen, outmd, outcsv, outpng):
    top3 = results[:3]
    md = []
    md.append('# Synthetic Bias Station Report')
    md.append('')
    md.append('This report summarizes which stations are most frequently the nearest station to recovered solutions for the top biased bins.')
    md.append('')
    md.append('## Top bins inspected')
    md.append('')
    for b in bins_seen:
        md.append(f'- {b}')
    md.append('')
    md.append('## Top stations across inspected bins')
    md.append('')
    md.append('|Rank|Station|Total count|Mean mean-bias (km)|Std mean-bias (km)|')
    md.append('|---:|:---|---:|---:|---:|')
    for i, (sta, cnt, mm, sstd) in enumerate(results[:20], start=1):
        md.append(f'|{i}|`{sta}`|{cnt}|{mm:.2f}|{sstd:.2f}|')
    md.append('')
    md.append('## Notes & next steps')
    md.append('')
    md.append('- The counts reflect how often a recovered location in a biased bin was closest to each station across inspected bins/days.  A station appearing frequently suggests network geometry around that station contributes to recovery bias for those bins.')
    md.append('- Consider station-level geometry corrections or revising triad selection near those stations.')
    md.append('- Optionally apply bin-based corrections or fit a smooth correction surface (I can prepare either).')
    md.append('')
    md.append(f'Full combined CSV: `{os.path.basename(outcsv)}`')
    md.append(f'Bar chart: `{os.path.basename(outpng)}`')

    with open(outmd, 'w') as fh:
        fh.write('\n'.join(md))


def plot_top_stations(results, outpng, maxn=15):
    names = [r[0] for r in results[:maxn]]
    counts = [r[1] for r in results[:maxn]]
    fig, ax = plt.subplots(figsize=(10,4))
    ax.bar(names, counts, color='C3')
    ax.set_xticklabels(names, rotation=45, ha='right')
    ax.set_ylabel('Total count across bins')
    ax.set_title('Top station contributors across inspected bins')
    fig.tight_layout()
    fig.savefig(outpng, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--project_folder', required=True)
    parser.add_argument('--flag', type=int, default=5)
    parser.add_argument('--top_n', type=int, default=10)
    args = parser.parse_args()

    files = find_station_summary_files(args.project_folder, args.flag, args.top_n)
    results, bins_seen = aggregate(files)

    outcsv = os.path.join(args.project_folder, f'combined_station_counts_flag{args.flag}.csv')
    outmd = os.path.join(args.project_folder, f'synthetic_bias_station_report_flag{args.flag}.md')
    outpng = os.path.join(args.project_folder, f'combined_station_counts_flag{args.flag}.png')

    write_combined_csv(results, outcsv)
    write_report(results, bins_seen, outmd, outcsv, outpng)
    plot_top_stations(results, outpng)

    print('Wrote combined CSV:', outcsv)
    print('Wrote markdown report:', outmd)
    print('Wrote plot:', outpng)


if __name__ == '__main__':
    main()
