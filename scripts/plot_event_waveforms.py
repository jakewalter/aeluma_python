#!/usr/bin/env python3
"""Plot event waveforms for selected origins.

This script accepts a CSV with selected origins (lat,lon,emin,emaj,el_ang,vslow,nTri,gridFit)
-- the same format written by `final_plotting.py` when using --select_out.
For each origin it searches day folders for a matching SourceLocs entry (by lat/lon within a small tolerance)
and then invokes the existing event plotting code in `scripts/event_viewer.py` to produce a waveform + map PNG.

Usage examples:
  python3 scripts/plot_event_waveforms.py --project_folder /scratch2/time/day_volumes --seismicflag 6 --event_csv selection.csv --out_dir /tmp/event_plots

If you prefer to specify a single lat/lon on the CLI:
  python3 scripts/plot_event_waveforms.py --project_folder /scratch2/time/day_volumes --seismicflag 6 --lat  -76.12 --lon -103.45 --out_dir /tmp/event_plots

"""

import argparse
import os
import glob
import csv
import sys
import numpy as np

# Ensure we can import the local scripts/event_viewer.py when running this file directly
this_dir = os.path.dirname(os.path.abspath(__file__))
root_dir = os.path.abspath(os.path.join(this_dir, '..'))
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

try:
    import event_viewer
    parse_sourcelocs_for_day = event_viewer.parse_sourcelocs_for_day
    read_inventory_from_day = event_viewer.read_inventory_from_day
    plot_event = event_viewer.plot_event
except Exception as e:
    raise RuntimeError(f"Could not import local 'event_viewer' module: {e}")


def find_matching_event(project_folder, seismicflag, lat, lon, tol_deg=1e-4, day_hint=None):
    """Search day folders for a SourceLocs event matching lat/lon within tol_deg.
    Returns (event_dict, day_folder) or (None, None) if not found."""
    day_folders = sorted([os.path.join(project_folder, d) for d in os.listdir(project_folder) if os.path.isdir(os.path.join(project_folder, d)) and d.isdigit() and len(d) == 8])
    if day_hint:
        candidates = [os.path.join(project_folder, day_hint)] if os.path.isdir(os.path.join(project_folder, day_hint)) else []
    else:
        candidates = day_folders
    for day_folder in candidates:
        try:
            events = parse_sourcelocs_for_day(day_folder, seismicflag)
        except Exception:
            events = []
        for ev in events:
            try:
                if ev.get('lat') is None or ev.get('lon') is None:
                    continue
                if abs(float(ev['lat']) - float(lat)) <= tol_deg and abs(float(ev['lon']) - float(lon)) <= tol_deg:
                    # Found a match
                    return ev, day_folder
            except Exception:
                continue
    return None, None


def read_selection_csv(event_csv):
    events = []
    with open(event_csv, 'r') as fh:
        reader = csv.DictReader(fh)
        for r in reader:
            try:
                lat = float(r.get('lat'))
                lon = float(r.get('lon'))
            except Exception:
                continue
            events.append({'lat': lat, 'lon': lon, 'meta': r})
    return events


def main():
    parser = argparse.ArgumentParser(description='Plot waveforms for selected origins (from final_plotting selection output).')
    parser.add_argument('--project_folder', required=True, help='Path to project folder containing day subfolders')
    parser.add_argument('--seismicflag', type=int, required=True, choices=[0,1,3,4,5,6], help='Seismic flag')
    parser.add_argument('--event_csv', type=str, default=None, help='CSV file produced by final_plotting --select_out')
    parser.add_argument('--lat', type=float, default=None, help='Latitude of single event (alternative to --event_csv)')
    parser.add_argument('--lon', type=float, default=None, help='Longitude of single event (alternative to --event_csv)')
    parser.add_argument('--out_dir', type=str, default='.', help='Directory to write event PNGs')
    parser.add_argument('--day', type=str, default=None, help='Optional day folder (YYYYMMDD) to restrict search')
    parser.add_argument('--tol_deg', type=float, default=1e-4, help='Tolerance in degrees for matching lat/lon (default 1e-4)')
    parser.add_argument('--max_events', type=int, default=50, help='Maximum number of events to process from the CSV')
    parser.add_argument('--plot_all_stations', action='store_true', help='If set, plot all stations on the event map (faint gray markers)')
    parser.add_argument('--max_stations', type=int, default=20, help='Maximum stations to show per event (passed to plot_event)')
    parser.add_argument('--pre', type=float, default=5.0, help='Pre-arrival time window in seconds (passed to plot_event)')
    parser.add_argument('--post', type=float, default=30.0, help='Post-arrival time window in seconds (passed to plot_event)')
    parser.add_argument('--channel', type=str, default='HHZ', help='Channel pattern to search for per-station MSEED files (passed to plot_event)')
    parser.add_argument('--fmin', type=float, default=None, help='Highpass corner frequency for waveforms (passed to plot_event)')
    parser.add_argument('--fmax', type=float, default=None, help='Lowpass corner frequency for waveforms (passed to plot_event)')
    parser.add_argument('--resample_rate', type=float, default=None, help='Optional resample rate (Hz) for plotting to reduce samples')
    parser.add_argument('--normalize', dest='normalize', action='store_true', help='Normalize waveforms when plotting (default)')
    parser.add_argument('--no-normalize', dest='normalize', action='store_false', help='Do not normalize windows', default=None)
    parser.set_defaults(normalize=True)
    parser.add_argument('--force_spacing', action='store_true', help='Force vertical spacing by index even when not using --stack_by_index')
    parser.add_argument('--stack_by_index', action='store_true', help='If set, stack traces by index instead of radial distance (useful for visualization)')
    parser.add_argument('--align_to_closest', action='store_true', help='If set, shift traces in time so they align to the closest station arrival')
    parser.add_argument('--use_surface_vel', action='store_true', help='If set, compute predicted arrivals using a surface wave velocity (km/s) instead of event vslow')
    parser.add_argument('--surface_vel', type=float, default=3.5, help='Surface wave velocity in km/s used when --use_surface_vel is set (default: 3.5 km/s)')
    parser.add_argument('--trace_spacing', type=float, default=1.5, help='Vertical spacing between stacked traces when using --stack_by_index (default: 1.5)')
    parser.add_argument('--amp_frac', type=float, default=0.12, help='Fraction of the distance span used to scale waveform amplitude when not stacking by index (default: 0.12)')
    parser.add_argument('--stack_amp_frac', type=float, default=0.7, help='Fraction of trace spacing used to scale waveform amplitude when stacking by index (default: 0.7)')
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    selections = []
    if args.event_csv:
        if not os.path.exists(args.event_csv):
            print(f"Event CSV not found: {args.event_csv}")
            return
        selections = read_selection_csv(args.event_csv)
    else:
        if args.lat is None or args.lon is None:
            print('Either --event_csv or --lat and --lon must be provided')
            return
        selections = [{'lat': args.lat, 'lon': args.lon, 'meta': {}}]

    count = 0
    for s in selections:
        if count >= args.max_events:
            break
        lat = s['lat']; lon = s['lon']
        print(f"Searching for event at {lat:.6f}, {lon:.6f} ...")
        ev, day_folder = find_matching_event(args.project_folder, args.seismicflag, lat, lon, tol_deg=args.tol_deg, day_hint=args.day)
        if ev is None:
            print(f"No matching event found for {lat:.6f}, {lon:.6f}")
            continue
        print(f"Found event in {day_folder}: epoch={ev.get('epoch')} lat={ev.get('lat')} lon={ev.get('lon')} nTri={ev.get('nTri')}")
        # load stations for day
        stations = read_inventory_from_day(day_folder)
        out_png = os.path.join(args.out_dir, f"event_{os.path.basename(day_folder)}_{int(ev.get('epoch') or 0)}_{lat:.4f}_{lon:.4f}.png")
        # skip if already exists to avoid reprocessing
        os.makedirs(args.out_dir, exist_ok=True)
        if os.path.exists(out_png):
            print(f"Skipping {out_png} (already exists)")
            count += 1
            continue
        try:
            plot_event(ev, stations, day_folder, out_png, max_stations=args.max_stations, pre=args.pre, post=args.post, channel=args.channel, fmin=args.fmin, fmax=args.fmax, resample_rate=args.resample_rate, seismicflag=args.seismicflag, normalize=args.normalize, plot_all_stations=args.plot_all_stations, stack_by_index=args.stack_by_index, align_to_closest=args.align_to_closest, use_surface_vel=args.use_surface_vel, surface_vel=args.surface_vel, trace_spacing=args.trace_spacing, amp_frac=args.amp_frac, stack_amp_frac=args.stack_amp_frac, force_spacing=args.force_spacing)
            print(f"Wrote event plot to {out_png}")
            count += 1
        except Exception as e:
            print(f"Failed to plot event for {lat},{lon}: {e}")


if __name__ == '__main__':
    main()
