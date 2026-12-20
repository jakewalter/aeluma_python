#!/usr/bin/env python3
"""Simple sweep wrapper to call final_plotting.py across a parameter grid.

Usage examples:
  # Dry-run: show commands only
  python scripts/sweep_final_plotting.py --project_folder /scratch/time/project --seismicflags 6 --min_ntri_list 3,5 --max_emaj_list 50,200 --dry_run

  # Run for seismic flag 6 with two min_ntri values and one max_emaj
  python scripts/sweep_final_plotting.py --project_folder /scratch/time/project --seismicflags 6 --min_ntri_list 3,5 --max_emaj_list 50

  # Include vslow phase acceptance and exclude grid-edge solutions
  python scripts/sweep_final_plotting.py --project_folder /scratch/time/project --seismicflags 6 --vslow_phase_list NONE,S --exclude_grid_edge

Options include parallel execution with --parallel and number of workers via --workers.
"""

import argparse
import os
import subprocess
import sys
import itertools
from concurrent.futures import ThreadPoolExecutor, as_completed


def parse_csv_list(s, value_type=str):
    """Parse a comma separated list into typed values."""
    if s is None or s == "":
        return []
    return [value_type(x) for x in str(s).split(',') if x != '']


def build_cmd(project_folder, seismicflag, params, final_plotter, base_args=None):
    """Build the command to call final_plotting.py with args derived from params dict."""
    if base_args is None:
        base_args = []
    cmd = [sys.executable, final_plotter, '--project_folder', project_folder, '--seismicflag', str(seismicflag)]
    cmd.extend(base_args)

    # integer and float params
    if 'min_ntri' in params:
        cmd.extend(['--min_ntri', str(params['min_ntri'])])
    if 'max_emaj_km' in params:
        cmd.extend(['--max_emaj_km', str(params['max_emaj_km'])])
    if 'max_emaj_ratio' in params:
        cmd.extend(['--max_emaj_ratio', str(params['max_emaj_ratio'])])
    if 'max_distance_km' in params and params.get('max_distance_km') is not None:
        cmd.extend(['--max_distance_km', str(params['max_distance_km'])])
    if 'array_center' in params and params.get('array_center'):
        cmd.extend(['--array_center', str(params['array_center'])])

    # vslow params
    if 'vslow_phase' in params and params.get('vslow_phase'):
        cmd.extend(['--vslow_accept_phase', str(params['vslow_phase'])])
    if 'vslow_tolerance_frac' in params and params.get('vslow_tolerance_frac') is not None:
        cmd.extend(['--vslow_tolerance_frac', str(params['vslow_tolerance_frac'])])
    if 'vslow_auto_detect_units' in params and params.get('vslow_auto_detect_units'):
        cmd.append('--vslow_auto_detect_units')
    if 'vslow_min' in params and params.get('vslow_min') is not None:
        cmd.extend(['--vslow_min', str(params['vslow_min'])])
    if 'vslow_max' in params and params.get('vslow_max') is not None:
        cmd.extend(['--vslow_max', str(params['vslow_max'])])

    # boolean flags
    if params.get('allow_zero_vslow'):
        cmd.append('--allow_zero_vslow')
    if params.get('color_by_ntri'):
        cmd.append('--color_by_ntri')
    if params.get('no_stations'):
        cmd.append('--no_stations')
    if params.get('plot_filtered_map'):
        cmd.append('--plot_filtered_map')
    if params.get('plot_coarse'):
        cmd.append('--plot_coarse')
    if params.get('exclude_grid_edge'):
        cmd.append('--exclude_grid_edge')

    # Output prefix derived from params for easy identification
    prefix_parts = [f'flag{seismicflag}']
    if 'min_ntri' in params:
        prefix_parts.append(f"ntri{params['min_ntri']}")
    if 'max_emaj_km' in params:
        prefix_parts.append(f"emaj{params['max_emaj_km']}")
    if 'max_emaj_ratio' in params:
        prefix_parts.append(f"ratio{params['max_emaj_ratio']}")
    if 'vslow_phase' in params and params.get('vslow_phase'):
        prefix_parts.append(f"phase{params['vslow_phase']}")
    if params.get('exclude_grid_edge'):
        prefix_parts.append('nogride')
    output_prefix = '_'.join(prefix_parts)
    cmd.extend(['--output_prefix', output_prefix])

    return cmd


def run_cmd(cmd, dry_run=False):
    cmd_str = ' '.join(map(str, cmd))
    print(cmd_str)
    if dry_run:
        return 0
    return subprocess.call(cmd)


def main():
    parser = argparse.ArgumentParser(description='Sweep final_plotting.py across a grid of thresholds and flags.')
    parser.add_argument('--project_folder', '-p', required=True, help='Project folder with day subfolders.')
    parser.add_argument('--seismicflags', default='6', help='Comma-separated list of seismic flags (e.g., 6,5).')
    parser.add_argument('--min_ntri_list', default='3', help='Comma separated min_ntri values to sweep.')
    parser.add_argument('--max_emaj_list', default='200', help='Comma separated max_emaj_km thresholds to sweep.')
    parser.add_argument('--max_emaj_ratio_list', default='6.0', help='Comma separated EMaj/EMin ratio values to sweep.')
    parser.add_argument('--vslow_phase_list', default='NONE', help='Comma separated vslow phase checks (NONE,P,S,SURF).')
    parser.add_argument('--vslow_tolerance_list', default='0.4', help='Comma separated tolerance fractions for vslow acceptance.')
    parser.add_argument('--vslow_auto_detect_units', action='store_true', help='If present set auto-detect units for vslow in all runs.')
    parser.add_argument('--allow_zero_vslow', action='store_true', help='If set, include allow_zero_vslow flag in runs.')
    parser.add_argument('--exclude_grid_edge', action='store_true', help='If set, exclude gridFit=1 events in runs.')
    parser.add_argument('--plot_filtered_map', action='store_true', help='Also request filtered map plotting in calls.')
    parser.add_argument('--plot_coarse', action='store_true', help='Also request coarse map plotting in calls.')
    parser.add_argument('--no_stations', action='store_true', help='Do not plot stations during calls.')
    parser.add_argument('--parallel', action='store_true', help='Run commands in parallel using ThreadPoolExecutor.')
    parser.add_argument('--workers', type=int, default=4, help='Number of worker threads for parallel execution.')
    parser.add_argument('--dry_run', action='store_true', help='Print commands but do not execute them.')
    parser.add_argument('--final_plotter', default=os.path.join(os.path.dirname(os.path.realpath(__file__)), '..', 'final_plotting.py'), help='Path to final_plotting.py')

    args = parser.parse_args()

    seismicflags = parse_csv_list(args.seismicflags, int)
    min_ntri_list = parse_csv_list(args.min_ntri_list, int)
    max_emaj_list = parse_csv_list(args.max_emaj_list, float)
    max_emaj_ratio_list = parse_csv_list(args.max_emaj_ratio_list, float)
    vslow_phase_list = parse_csv_list(args.vslow_phase_list, str)
    vslow_tolerance_list = parse_csv_list(args.vslow_tolerance_list, float)

    base_args = []
    # Add boolean flags that are meant to be present in all runs
    if args.plot_filtered_map:
        base_args.append('--plot_filtered_map')
    if args.plot_coarse:
        base_args.append('--plot_coarse')

    param_grid = []
    for flag in seismicflags:
        for ntri in min_ntri_list:
            for emaj in max_emaj_list:
                for ratio in max_emaj_ratio_list:
                    for phase in vslow_phase_list:
                        for vt in vslow_tolerance_list:
                            p = {
                                'min_ntri': ntri,
                                'max_emaj_km': emaj,
                                'max_emaj_ratio': ratio,
                                'vslow_phase': phase,
                                'vslow_tolerance_frac': vt,
                                'vslow_auto_detect_units': args.vslow_auto_detect_units,
                                'allow_zero_vslow': args.allow_zero_vslow,
                                'exclude_grid_edge': args.exclude_grid_edge,
                                'plot_filtered_map': args.plot_filtered_map,
                                'plot_coarse': args.plot_coarse,
                                'no_stations': args.no_stations,
                            }
                            param_grid.append((flag, p))

    print(f"Generated {len(param_grid)} runs to execute.")

    # Build commands list
    cmds = [build_cmd(args.project_folder, flag, p, args.final_plotter, base_args) for flag, p in param_grid]

    if args.dry_run:
        print("Dry-run mode: the following commands would be executed:")
        for c in cmds:
            print(' '.join(map(str, c)))
        return

    if not args.parallel:
        # Run sequentially
        for c in cmds:
            ret = run_cmd(c, dry_run=False)
            if ret != 0:
                print(f"Command failed with return code {ret}: {' '.join(map(str, c))}")
    else:
        # Run in parallel
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futures = {ex.submit(run_cmd, c, False): c for c in cmds}
            for fut in as_completed(futures):
                c = futures[fut]
                try:
                    ret = fut.result()
                    if ret != 0:
                        print(f"Command failed with return code {ret}: {' '.join(map(str, c))}")
                except Exception as e:
                    print(f"Exception while running {' '.join(map(str, c))}: {e}")

if __name__ == '__main__':
    main()
