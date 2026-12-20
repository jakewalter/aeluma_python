#!/usr/bin/env python3
"""Wrapper script: run USGS matching for a project and auto-generate flag6 overlay maps.

This script runs `postprocess_usgs_matches.run_usgs_matching(...)` then calls
`final_plotting.py` to overlay the generated CSV on the flag6 final maps.
"""
import argparse
import os
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description='Run USGS matching for a project and optionally plot the results (flag 6).')
    parser.add_argument('--project_folder', '-p', required=True, help='Project folder (e.g., /scratch2/time/day_volumes)')
    parser.add_argument('--seismicflag', '-s', type=int, default=6, help='Seismic flag (default 6)')
    parser.add_argument('--min-magnitude', type=float, default=5.5)
    parser.add_argument('--distance-tol', type=float, default=100.0)
    parser.add_argument('--az-tol', type=float, default=15.0)
    parser.add_argument('--usgs_search_window_hours', type=float, default=6.0, help='Hours for fetching USGS events around source detection times')
    parser.add_argument('--assumed-speed-km-s', type=float, default=3.5)
    parser.add_argument('--phase', type=str, default='SURF', choices=['P', 'S', 'SURF', 'ALL'], help='Phase to use for arrival time matching')
    parser.add_argument('--arrival-tol-sec', type=float, default=120.0)
    parser.add_argument('--usgs-cache', default=None, help='Optional path to cache USGS response JSON')
    parser.add_argument('--output', '-o', default='usgs_matches_flag6.csv', help='Output CSV filename')
    parser.add_argument('--plot', action='store_true', help='Also run `final_plotting.py` to generate overlayed maps')
    parser.add_argument('--plot_args', default='', help='Additional arguments to pass to final_plotting.py')
    parser.add_argument('--per_day', action='store_true', help='Generate per-day overlay maps, one map per day with matched USGS events')
    args = parser.parse_args()

    print(f"Running USGS matching for project {args.project_folder} flag {args.seismicflag} -> output: {args.output}")
    # Build command to call scripts/postprocess_usgs_matches.py
    pp_script = os.path.join(os.path.dirname(os.path.realpath(__file__)), 'postprocess_usgs_matches.py')
    cmd_pp = [sys.executable, pp_script, '--project_folder', args.project_folder, '--seismicflag', str(args.seismicflag), '--min-magnitude', str(args.min_magnitude), '--distance-tol', str(args.distance_tol), '--az-tol', str(args.az_tol), '--usgs_search_window_hours', str(args.usgs_search_window_hours), '--assumed-speed-km-s', str(args.assumed_speed_km_s), '--arrival-tol-sec', str(args.arrival_tol_sec), '--phase', args.phase, '--output', args.output]
    if args.usgs_cache:
        cmd_pp.extend(['--usgs_cache', args.usgs_cache])
    subprocess.check_call(cmd_pp)
    out_csv = args.output
    print(f"USGS match CSV written: {out_csv}")

    if args.plot:
        # Build command to call final_plotting.py as a CLI; pass along usgs_match_csv and project folder
        final_plotter = os.path.join(os.path.dirname(os.path.realpath(__file__)), '..', 'final_plotting.py')
        cmd = [sys.executable, final_plotter, '--project_folder', args.project_folder, '--seismicflag', str(args.seismicflag), '--usgs_match_csv', out_csv]
        if args.plot_args:
            # naive split; user should quote args appropriately
            cmd.extend(args.plot_args.split())
        print('Running final_plotting with:', ' '.join(cmd))
        subprocess.check_call(cmd)
    # per-day plotting: generate a per-day CSV and call final_plotting for each day
    if args.per_day:
        import tempfile
        import shutil
        # Read the aggregated CSV and group rows by day_folder
        day_rows = {}
        with open(out_csv, 'r') as f:
            import csv as _csv
            reader = _csv.DictReader(f)
            for r in reader:
                day = r.get('day_folder')
                if day not in day_rows:
                    day_rows[day] = []
                day_rows[day].append(r)
        # For each day that has at least one matched USGS event, make a temp project folder containing only that day and call final_plotting
        for day, rows in day_rows.items():
            # Only proceed if at least one row has usgs_match True
            has_match = any(str(r.get('usgs_match', '')).lower() in ('true', '1', 't', 'yes', 'y') for r in rows)
            if not has_match:
                continue
            day_basename = os.path.basename(day.rstrip('/'))
            temp_dir = tempfile.mkdtemp(prefix=f'usgs_plot_{day_basename}_')
            try:
                # Create a symlink to the day folder under temp_dir
                link_name = os.path.join(temp_dir, day_basename)
                os.symlink(day, link_name)
                # Write per-day CSV
                day_csv = os.path.join(temp_dir, f'usgs_matches_{day_basename}.csv')
                with open(day_csv, 'w', newline='') as dc:
                    w = _csv.writer(dc)
                    # header same as global output
                    w.writerow(['epoch', 'date_str', 'datetime', 'lat', 'lon', 'day_folder', 'usgs_match', 'usgs_id', 'usgs_time', 'usgs_mag', 'usgs_place', 'distance_km', 'az_diff_deg', 'usgs_lat', 'usgs_lon', 'matched_phase', 'arrival_diff_sec'])
                        for r in rows:
                            w.writerow([r.get(h, '') for h in ['epoch', 'date_str', 'datetime', 'lat', 'lon', 'day_folder', 'usgs_match', 'usgs_id', 'usgs_time', 'usgs_mag', 'usgs_place', 'distance_km', 'az_diff_deg', 'usgs_lat', 'usgs_lon', 'matched_phase', 'arrival_diff_sec']])
                # Call final_plotting for this temp_dir and per-day CSV
                day_prefix = f'flag{args.seismicflag}_usgs_{day_basename}'
                cmd_day = [sys.executable, final_plotter, '--project_folder', temp_dir, '--seismicflag', str(args.seismicflag), '--usgs_match_csv', day_csv, '--output_prefix', day_prefix]
                if args.plot_args:
                    cmd_day.extend(args.plot_args.split())
                print('Running per-day final_plotting for', day, ':', ' '.join(cmd_day))
                subprocess.check_call(cmd_day)
                # move generated PNG back into the day folder for collection
                png_name = os.path.join(temp_dir, f'{day_prefix}_map.png')
                if os.path.exists(png_name):
                    dst_png = os.path.join(day, os.path.basename(png_name))
                    shutil.move(png_name, dst_png)
                    print(f'Moved per-day map to {dst_png}')
            finally:
                try:
                    shutil.rmtree(temp_dir)
                except Exception:
                    pass

if __name__ == '__main__':
    main()
