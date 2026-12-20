#!/usr/bin/env python3
"""Generate per-day triad plots for flag 6 with numbering options.

This wrapper loops through day folders under a project folder and runs
`scripts/plot_triad_geometry.py` for each day, producing a per-day PNG.

Example:
  python3 scripts/triad_plots_flag6_multi.py --project_folder /scratch2/time/day_volumes --seismicflag 6 --numbering per_file --label_every 1
"""
import os
import sys
import subprocess
import argparse
from pathlib import Path

def get_day_folders(project_folder):
    days = []
    for item in os.listdir(project_folder):
        path = os.path.join(project_folder, item)
        if os.path.isdir(path) and item.isdigit() and len(item) == 8:
            days.append(path)
    return sorted(days)

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--project_folder', '-p', required=True)
    p.add_argument('--seismicflag', '-s', type=int, default=6)
    p.add_argument('--numbering', choices=['none','global','per_file','per_day'], default='per_file')
    p.add_argument('--label_every', type=int, default=1)
    p.add_argument('--max_labels', type=int, default=None)
    p.add_argument('--generate_from_stationlocs', action='store_true')
    p.add_argument('--plot_args', default='', help='Additional args passed to plot_triad_geometry.py')
    args = p.parse_args()

    plot_script = os.path.join(os.path.dirname(os.path.realpath(__file__)), 'plot_triad_geometry.py')
    day_folders = get_day_folders(args.project_folder)
    for df in day_folders:
        day = os.path.basename(df)
        out_prefix = os.path.join(df, f'flag{args.seismicflag}_triads_{day}')
        cmd = [sys.executable, plot_script, '--project_folder', args.project_folder, '--seismicflag', str(args.seismicflag), '--day', day, '--show_indices', '--numbering', args.numbering, '--label_every', str(args.label_every), '--output_prefix', out_prefix]
        if args.max_labels is not None:
            cmd.extend(['--max_labels', str(args.max_labels)])
        if args.generate_from_stationlocs:
            cmd.append('--generate_from_stationlocs')
        if args.plot_args:
            cmd.extend(args.plot_args.split())
        print('Running:', ' '.join(cmd))
        try:
            subprocess.check_call(cmd)
        except subprocess.CalledProcessError as e:
            print('Plotting failed for', day, ':', e)

if __name__ == '__main__':
    main()
