#!/usr/bin/env python3
"""Quick diagnostic: for a given event (day + epoch or lat/lon) check which stations have MSEEDs, which provide usable traces after bandpass, and write a CSV and a small map PNG showing availability.

Usage examples:
  python3 scripts/diagnose_event_traces.py --project_folder /scratch2/time/day_volumes --day 20200228 --event_epoch 1582859435 --seismicflag 6 --fmin 1.0 --fmax 4.0 --out_dir ./diagnostics

Or by lat/lon (tolerance configurable):
  python3 scripts/diagnose_event_traces.py --project_folder /scratch2/time/day_volumes --day 20200228 --lat -74.51 --lon -99.3 --tol_deg 1e-4

"""

import argparse, os, csv
import importlib.machinery, importlib.util
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# import local event_viewer module by path
loader = importlib.machinery.SourceFileLoader('ev','./scripts/event_viewer.py')
spec = importlib.util.spec_from_loader(loader.name, loader)
event_viewer = importlib.util.module_from_spec(spec)
loader.exec_module(event_viewer)


def run_diag(project_folder, day, seismicflag, event_epoch=None, lat=None, lon=None, tol_deg=1e-4, fmin=1.0, fmax=4.0, resample_rate=50.0, out_dir='.'):
    day_folder = os.path.join(project_folder, day)
    events = event_viewer.parse_sourcelocs_for_day(day_folder, seismicflag)
    event = None
    if event_epoch is not None:
        for e in events:
            if e.get('epoch') == event_epoch:
                event = e; break
    if event is None and lat is not None and lon is not None:
        for e in events:
            try:
                if abs(float(e.get('lat')) - lat) <= tol_deg and abs(float(e.get('lon')) - lon) <= tol_deg:
                    event = e; break
            except Exception:
                continue
    if event is None:
        print('Could not find event in SourceLocs for given inputs')
        return
    print('Found event:', event)
    stations = event_viewer.read_inventory_from_day(day_folder)
    os.makedirs(out_dir, exist_ok=True)
    csv_out = os.path.join(out_dir, f'diag_{day}_{int(event.get("epoch") or 0)}.csv')
    png_out = os.path.join(out_dir, f'diag_{day}_{int(event.get("epoch") or 0)}.png')
    rows = []
    for sta,(slat,slon) in stations.items():
        m = event_viewer.find_mseed_for_station(day_folder, sta, 'HHZ')
        if m is None:
            rows.append({'station':sta,'mseed':None,'status':'NO_MSEED'})
            continue
        tr = event_viewer.load_trace_window(m, sta, float(event.get('epoch')), pre=5.0, post=20.0, fmin=fmin, fmax=fmax, resample_rate=resample_rate)
        if tr is None:
            rows.append({'station':sta,'mseed':os.path.basename(m),'status':'NO_TRACE'})
            continue
        data = tr.data
        nonzero = int(np.count_nonzero(np.abs(data) > 1e-12))
        rows.append({'station':sta,'mseed':os.path.basename(m),'status':'OK' if nonzero>0 else 'ALL_ZERO','npts':getattr(tr.stats,'npts',None),'min':float(np.nanmin(data)),'max':float(np.nanmax(data)),'mean':float(np.nanmean(data)),'std':float(np.nanstd(data)),'nonzero':nonzero})

    # Write CSV
    with open(csv_out, 'w', newline='') as fh:
        fieldnames = list(rows[0].keys()) if rows else ['station','mseed','status']
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print('Wrote csv:', csv_out)

    # Plot a simple map showing station availability
    lons_ok = [event_viewer.read_inventory_from_day(day_folder)[s][1] for s in [r['station'] for r in rows if r['status']=='OK'] if event_viewer.read_inventory_from_day(day_folder)[s][1] is not None]
    lats_ok = [event_viewer.read_inventory_from_day(day_folder)[s][0] for s in [r['station'] for r in rows if r['status']=='OK'] if event_viewer.read_inventory_from_day(day_folder)[s][0] is not None]
    lons_no = [event_viewer.read_inventory_from_day(day_folder)[s][1] for s in [r['station'] for r in rows if r['status']!='OK'] if event_viewer.read_inventory_from_day(day_folder)[s][1] is not None]
    lats_no = [event_viewer.read_inventory_from_day(day_folder)[s][0] for s in [r['station'] for r in rows if r['status']!='OK'] if event_viewer.read_inventory_from_day(day_folder)[s][0] is not None]

    plt.figure(figsize=(6,6))
    if lons_ok:
        plt.scatter(lons_ok, lats_ok, c='blue', label='OK (usable trace)', s=40)
    if lons_no:
        plt.scatter(lons_no, lats_no, c='red', label='NO TRACE/NO MSEED', s=30)
    plt.scatter([float(event.get('lon'))], [float(event.get('lat'))], c='magenta', marker='*', s=80, label='event')
    plt.xlabel('Longitude'); plt.ylabel('Latitude'); plt.legend(); plt.title(f'Diagnostic: {day} epoch {event.get("epoch") or "unknown"}')
    plt.savefig(png_out, dpi=200, bbox_inches='tight')
    plt.close()
    print('Wrote PNG:', png_out)

    return csv_out, png_out


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--project_folder', required=True)
    parser.add_argument('--day', required=True)
    parser.add_argument('--seismicflag', type=int, default=6)
    parser.add_argument('--event_epoch', type=int, default=None)
    parser.add_argument('--lat', type=float, default=None)
    parser.add_argument('--lon', type=float, default=None)
    parser.add_argument('--tol_deg', type=float, default=1e-4)
    parser.add_argument('--fmin', type=float, default=1.0)
    parser.add_argument('--fmax', type=float, default=4.0)
    parser.add_argument('--resample_rate', type=float, default=50.0)
    parser.add_argument('--out_dir', type=str, default='./diagnostics')
    args = parser.parse_args()
    run_diag(args.project_folder, args.day, args.seismicflag, event_epoch=args.event_epoch, lat=args.lat, lon=args.lon, tol_deg=args.tol_deg, fmin=args.fmin, fmax=args.fmax, resample_rate=args.resample_rate, out_dir=args.out_dir)
