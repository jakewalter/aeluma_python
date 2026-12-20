#!/usr/bin/env python3
"""Batch wrapper to run `plot_best_event.py` for the best event in each day.

Usage: 
  python3 scripts/batch_plot_best_event.py --project_folder /scratch2/time/day_volumes --seismicflag 6 --max_days 30

Features:
- Finds day directories YYYYMMDD under the project folder
- For each day that has a `SourceLocs_YYYYMMDD_flag{N}.txt` and `triadsraw_YYYYMMDD_flag{N}.out`, calls `plot_best_event.py` to generate an event map
- Supports dry-run and parallel execution
- Writes a CSV summary "batch_best_event_results.csv" under the project root if runs are executed
"""

import argparse
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import csv


def get_day_folders(project_folder):
    days = []
    for item in os.listdir(project_folder):
        path = os.path.join(project_folder, item)
        if os.path.isdir(path) and item.isdigit() and len(item) == 8:
            days.append(item)
    return sorted(days)


def build_cmd(project_folder, day, seismicflag, extra_args, out_dir):
    script = os.path.join(os.path.dirname(os.path.realpath(__file__)), 'plot_best_event.py')
    cmd = [sys.executable, script, '--date', day, '--flag', str(seismicflag), '--data-dir', project_folder, '--out']
    # Determine output filename under out_dir/day
    out_name = os.path.join(out_dir, day, f'best_event_{day}_flag{seismicflag}.png')
    cmd.extend([out_name])
    # append any extra args passed as a string list
    if extra_args:
        if isinstance(extra_args, list):
            cmd.extend(extra_args)
        else:
            # space-split; warn user to quote if necessary
            cmd.extend(str(extra_args).split())
    return cmd, out_name


def run_cmd(cmd, dry_run=False):
    cmd_str = ' '.join(map(str, cmd))
    print(cmd_str)
    if dry_run:
        return 0, '', ''
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    out, err = proc.communicate()
    return proc.returncode, out, err


def main():
    parser = argparse.ArgumentParser(description='Batch plot the best event for each day in a project using plot_best_event.py')
    parser.add_argument('--project_folder', '-p', required=True, help='Project folder (e.g., /scratch2/time/day_volumes)')
    parser.add_argument('--seismicflag', '-s', type=int, default=6, help='Seismic flag to process (default 6)')
    parser.add_argument('--max_days', type=int, default=None, help='Limit to first N days (default: all)')
    parser.add_argument('--out_dir', default=None, help='Base directory to put generated outputs (defaults to project folder)')
    parser.add_argument('--parallel', action='store_true', help='Run jobs in parallel using threads')
    parser.add_argument('--workers', type=int, default=4, help='Threads to use when parallelizing')
    parser.add_argument('--plot-args', default='', help='Additional args forwarded to plot_best_event.py (wrap appropriately)')
    parser.add_argument('--dry-run', action='store_true', help='Show commands but do not execute them')
    args = parser.parse_args()

    project_folder = args.project_folder
    if not os.path.exists(project_folder):
        print(f"Error: project folder not found: {project_folder}")
        return

    days = get_day_folders(project_folder)
    if args.max_days:
        days = days[:int(args.max_days)]

    out_base = args.out_dir if args.out_dir else project_folder

    # Collect runs
    runs = []
    for day in days:
        day_folder = os.path.join(project_folder, day)
        # Check required files exist
        src_file = os.path.join(day_folder, f'SourceLocs_{day}_flag{args.seismicflag}.txt')
        tri_file = os.path.join(day_folder, f'triadsraw_{day}_flag{args.seismicflag}.out')
        if not os.path.exists(src_file) or not os.path.exists(tri_file):
            # skip day if missing required files
            print(f"Skipping {day}: missing necessary SourceLocs or triadsraw files")
            continue
        cmd, out_name = build_cmd(project_folder, day, args.seismicflag, args.plot_args, out_base)
        runs.append((day, cmd, out_name))

    print(f"Generated {len(runs)} runs for seismicflag {args.seismicflag}")
    if len(runs) == 0:
        return

    results = []

    if args.parallel:
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futures = {ex.submit(run_cmd, r[1], args.dry_run): r for r in runs}
            for fut in as_completed(futures):
                day, cmd, out_name = futures[fut]
                try:
                    ret, out, err = fut.result()
                except Exception as e:
                    ret = -1; out = ''; err = str(e)
                print(f"Day {day} -> return {ret}")
                results.append({'day': day, 'cmd': ' '.join(map(str, cmd)), 'ret': ret, 'out': out, 'err': err, 'out_file': out_name})
    else:
        for day, cmd, out_name in runs:
            ret, out, err = run_cmd(cmd, args.dry_run)
            print(f"Day {day} -> return {ret}")
            results.append({'day': day, 'cmd': ' '.join(map(str, cmd)), 'ret': ret, 'out': out, 'err': err, 'out_file': out_name})

    # Write CSV summary if not dry run
    summary_file = os.path.join(project_folder, 'batch_best_event_results.csv')
    with open(summary_file, 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['day', 'ret', 'out_file', 'cmd'])
        for r in results:
            w.writerow([r['day'], r['ret'], r['out_file'], r['cmd']])

    print('Saved batch run summary to', summary_file)


if __name__ == '__main__':
    main()
