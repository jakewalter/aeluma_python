#!/usr/bin/env python3
"""Scan a data directory and produce a gallery of best events.

Steps:
 - scan for SourceLocs_*_flag{flag}.txt files under data-dir
 - parse each SourceLocs file and collect (date, epoch or row-index, nTri, Quality)
 - pick top-N events by chosen metric (nTri or Quality)
 - call scripts/plot_best_event.py for each selected event with --epoch or --index

Usage:
  python3 scripts/plot_event_gallery.py --data-dir /scratch2/time/day_volumes --flag 5 --top 10
"""

import argparse
import os
import subprocess
import math


def parse_sourcelocs_file(path):
    # returns list of dicts: {rowIndex, epoch, nTri, Quality}
    out = []
    with open(path) as f:
        lines = [l.rstrip('\n') for l in f if l.strip()]
    if not lines:
        return out
    header = lines[0]
    cols = header.split()
    # try find nTri / Quality indices
    idx_ntri = None
    idx_quality = None
    for i, c in enumerate(cols):
        if 'nTri' in c:
            idx_ntri = i
        if 'Quality' in c:
            idx_quality = i
    # parse rows
    for i, row in enumerate(lines[1:]):
        parts = row.split()
        # detect epoch column: find a token that looks like unix epoch seconds (>= 1e8)
        epoch = None
        if parts:
            try:
                if int(parts[0]) >= 100000000:
                    epoch = int(parts[0])
            except Exception:
                epoch = None
        # fallback: try to compute epoch not available, leave as None and use index
        ntri = None
        quality = None
        try:
            if idx_ntri is not None and idx_ntri < len(parts):
                ntri = int(parts[idx_ntri])
        except Exception:
            ntri = None
        try:
            if idx_quality is not None and idx_quality < len(parts):
                quality = float(parts[idx_quality])
        except Exception:
            quality = None
        out.append({'rowIndex': i, 'epoch': epoch, 'nTri': ntri if ntri is not None else 0, 'Quality': quality if quality is not None else 0.0, 'row': row})
    return cols, out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-dir', default='.', help='root directory with per-day folders')
    parser.add_argument('--flag', type=int, required=True)
    parser.add_argument('--top', type=int, default=10, help='number of top events to pick')
    parser.add_argument('--metric', choices=['nTri', 'Quality'], default='nTri', help='metric to rank events across days')
    parser.add_argument('--min-matched-triads', type=int, default=0, help='require events to have at least this many matched triads (from summary CSV)')
    parser.add_argument('--min-avg-rep-xcorr', type=float, default=0.0, help='require events to have avg_rep_xcorr >= this value (from summary CSV)')
    parser.add_argument('--summary-csv', default=None, help='use a precomputed summary CSV (overrides auto-search)')
    parser.add_argument('--out-dir', default=None, help='where to save plots (default: data-dir/gallery_flag{flag}_topN)')
    parser.add_argument('--az-method', default='xcorr')
    parser.add_argument('--save-triad-csv', action='store_true', help='save per-event per-triad CSV alongside each plot')
    parser.add_argument('--plot-reps-members', action='store_true', help='pass --plot-reps-members to plot_best_event to draw per-member representative arrows')
    parser.add_argument('--member-jitter-km', type=float, default=None, help='when used with --plot-reps-members pass this jitter distance (km)')
    parser.add_argument('--show-degenerate', action='store_true', help='pass --show-degenerate to plot_best_event so degenerate footprints are included')
    parser.add_argument('--time-window', type=float, default=120.0)
    parser.add_argument('--dist-window', type=float, default=500.0)
    parser.add_argument('--arrow-scale', type=float, default=1.0)
    parser.add_argument('--arrow-min', type=float, default=0.2)
    args = parser.parse_args()

    data_dir = args.data_dir
    flag = args.flag
    metric = args.metric

    out_dir = args.out_dir if args.out_dir else os.path.join(data_dir, f'gallery_flag{flag}_top{args.top}')
    os.makedirs(out_dir, exist_ok=True)

    # find SourceLocs files
    candidates = []
    for day in sorted(os.listdir(data_dir)):
        daypath = os.path.join(data_dir, day)
        if not os.path.isdir(daypath):
            continue
        pattern = f'SourceLocs_{day}_flag{flag}.txt'
        fpath = os.path.join(daypath, pattern)
        if os.path.exists(fpath):
            cols, rows = parse_sourcelocs_file(fpath)
            for r in rows:
                candidates.append({'date': day, 'file': fpath, 'cols': cols, 'row': r})

    if not candidates:
        print('No SourceLocs found for flag', flag, 'in', data_dir)
        return

    # Optionally use event summary to filter candidates by matched triads / avg xcorr
    filtered_candidates = candidates
    summary_path = args.summary_csv if args.summary_csv else os.path.join(data_dir, f'event_summary_flag{flag}.csv')
    use_summary = (args.min_matched_triads > 0) or (args.min_avg_rep_xcorr > 0.0)
    if use_summary:
        if not os.path.exists(summary_path):
            # attempt to generate summary automatically
            print('No summary CSV found at', summary_path, '— generating one now (this may take a while)')
            subprocess.run(['python3', 'scripts/summarize_events.py', '--data-dir', data_dir, '--flag', str(flag), '--out', summary_path], check=True)

        # load summary CSV and apply filters
        import csv
        keep_set = set()
        if os.path.exists(summary_path):
            with open(summary_path) as cf:
                r = csv.DictReader(cf)
                for row in r:
                    try:
                        nmatched = int(row.get('nMatchedTriads', 0))
                    except Exception:
                        nmatched = 0
                    try:
                        avg_xc = float(row.get('avg_rep_xcorr', 0.0))
                    except Exception:
                        avg_xc = 0.0
                    if nmatched >= args.min_matched_triads and avg_xc >= args.min_avg_rep_xcorr:
                        # key by date and epoch/index
                        date = row.get('date')
                        epoch = row.get('epoch')
                        ridx = row.get('rowIndex')
                        if epoch and epoch.strip():
                            keep_set.add((date, str(epoch)))
                        else:
                            keep_set.add((date, 'idx' + str(ridx)))
        # filter candidates to those present in keep_set
        newc = []
        for c in candidates:
            date = c['date']
            rk = c['row']
            key1 = (date, str(rk.get('epoch'))) if rk.get('epoch') is not None else (date, 'idx' + str(rk.get('rowIndex')))
            if key1 in keep_set:
                newc.append(c)
        filtered_candidates = newc

    # rank candidates by metric
    candidates_sorted = sorted(filtered_candidates, key=lambda x: x['row'].get(metric, 0) if isinstance(x['row'], dict) else 0, reverse=True)
    topN = candidates_sorted[:args.top]

    print(f'Found {len(candidates)} events; selecting top {len(topN)} by {metric}')

    # call plot_best_event for each selected event
    for entry in topN:
        day = entry['date']
        row = entry['row']
        # prefer epoch if available
        if row.get('epoch'):
            sel_arg = ['--epoch', str(row['epoch'])]
            sel_tag = f'epoch{row["epoch"]}'
        else:
            sel_arg = ['--index', str(row['rowIndex'])]
            sel_tag = f'idx{row["rowIndex"]}'

        outname = os.path.join(out_dir, f'best_{day}_flag{flag}_{sel_tag}.png')
        csvname = os.path.join(out_dir, f'best_{day}_flag{flag}_{sel_tag}.csv')
        cmd = [
            'python3', 'scripts/plot_best_event.py',
            '--data-dir', data_dir,
            '--date', day,
            '--flag', str(flag),
            '--az-method', args.az_method,
            '--time-window', str(args.time_window),
            '--dist-window', str(args.dist_window),
            '--arrow-scale', str(args.arrow_scale),
            '--arrow-min', str(args.arrow_min),
            '--out', outname,
        ] + sel_arg
        if args.save_triad_csv:
            cmd += ['--out-tri-csv', csvname]
        if args.plot_reps_members:
            cmd += ['--plot-reps-members']
            if args.member_jitter_km is not None:
                cmd += ['--member-jitter-km', str(args.member_jitter_km)]
        if args.show_degenerate:
            cmd += ['--show-degenerate']

        print('Running:', ' '.join(cmd))
        subprocess.run(cmd, check=True)

    print('Gallery saved to', out_dir)


if __name__ == '__main__':
    main()
