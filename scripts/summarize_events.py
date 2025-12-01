#!/usr/bin/env python3
"""Summarize candidate events across a dataset.

Produces a table of events with these metrics:
 - date, epoch, rowIndex
 - SourceLocs nTri, nSta, Quality
 - nMatchedTriads (triads that have a detection within time-window of event and within dist-window)
 - fracTriadsMatched (nMatchedTriads / nTri_total)
 - avg_rep_xcorr, avg_rep_amp (averaged over matched triads)

This script reads triad detection files once per day to avoid repeated I/O.

Usage examples:
  python3 scripts/summarize_events.py --data-dir /scratch2/time/day_volumes --flag 5 --out summary_flag5.csv --min-ntri 2

"""

import argparse
import os
import csv
from pyproj import Geod
import math
import sys

# ensure repo root for imports
repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)

from lib.read_rawTriads_simple import read_rawTriads


def parse_sourcelocs(path):
    with open(path) as f:
        lines = [l.rstrip('\n') for l in f if l.strip()]
    if not lines:
        return None, []
    header = lines[0]
    cols = header.split()
    rows = [l.split() for l in lines[1:]]
    return cols, rows


def gc_dist_km(geod, lat1, lon1, lat2, lon2):
    az1, az2, dist_m = geod.inv(lon1, lat1, lon2, lat2)
    return dist_m / 1000.0


def summarize_day(daypath, date, flag, args, geod):
    src_fname = os.path.join(daypath, f'SourceLocs_{date}_flag{flag}.txt')
    tri_fname = os.path.join(daypath, f'triadsraw_{date}_flag{flag}.out')
    if not os.path.exists(src_fname):
        return []
    cols, rows = parse_sourcelocs(src_fname)
    # read triads only once
    if os.path.exists(tri_fname):
        try:
            fid = open(tri_fname, 'rb')
            detectv, stalats, stalons, indtri, ntri = read_rawTriads(fid, 0, 0, 0, 0, 100, 30, 0, 24)
            fid.close()
        except Exception as e:
            print('Failed reading triads', tri_fname, e)
            detectv = None
            stalats = stalons = indtri = None
            ntri = 0
    else:
        detectv = None
        stalats = stalons = indtri = None
        ntri = 0

    results = []

    # helper to find indices of nTri and Quality in columns
    idx_ntri = None
    idx_quality = None
    idx_nsta = None
    for i, c in enumerate(cols):
        if 'nTri' in c:
            idx_ntri = i
        if 'Quality' in c:
            idx_quality = i
        if 'nSta' in c:
            idx_nsta = i

    for rindex, parts in enumerate(rows):
        # parse basics -- allow different file layouts
        try:
            epoch = int(parts[0]) if parts and parts[0].isdigit() and int(parts[0]) > 100000000 else None
        except Exception:
            epoch = None
        # try to parse lat lon safely (typical positions 5,6)
        lat = None; lon = None
        try:
            if len(parts) > 6:
                lat = float(parts[5]); lon = float(parts[6])
        except Exception:
            lat = lon = None

        nTri_val = None
        try:
            if idx_ntri is not None and idx_ntri < len(parts):
                nTri_val = int(parts[idx_ntri])
        except Exception:
            nTri_val = None
        quality_val = None
        try:
            if idx_quality is not None and idx_quality < len(parts):
                quality_val = float(parts[idx_quality])
        except Exception:
            quality_val = None

        # skip if epoch or lat/lon missing (we can't position event)
        if epoch is None or lat is None or lon is None:
            continue

        # skip low nTri events (if user requested filter)
        if args.min_ntri and nTri_val is not None and nTri_val < args.min_ntri:
            continue

        sec_of_day = epoch % 86400

        metrics = {
            'date': date,
            'epoch': epoch,
            'rowIndex': rindex,
            'nTri_src': nTri_val if nTri_val is not None else 0,
            'nSta': int(parts[idx_nsta]) if idx_nsta is not None and idx_nsta < len(parts) else None,
            'Quality': quality_val if quality_val is not None else 0.0,
            'nMatchedTriads': 0,
            'fracTriadsMatched': 0.0,
            'avg_rep_xcorr': 0.0,
            'avg_rep_amp': 0.0,
        }

        # If no triad detection file present, we can't compute matched triads
        if detectv is None or indtri is None or stalats is None:
            results.append(metrics)
            continue

        # compute triad centers
        tri_centers = [(float(detectv[0, j]), float(detectv[1, j]), int(detectv[10, j]) - 1) for j in range(detectv.shape[1])] if detectv.size else []

        # For each triad index, check if any detection time is within time window
        matched_tri = {}
        for j in range(detectv.shape[1]):
            try:
                ttime = float(detectv[2, j])
            except Exception:
                continue
            if abs(ttime - sec_of_day) > args.time_window:
                continue
            tri_id = int(detectv[10, j]) - 1
            if tri_id < 0 or tri_id >= indtri.shape[0]:
                continue
            # distance from event to tri center
            tri_lat = float(detectv[0, j]); tri_lon = float(detectv[1, j])
            dkm = gc_dist_km(geod, lat, lon, tri_lat, tri_lon)
            if dkm <= args.dist_window:
                # record xcorr and amp for this detection
                try:
                    xc = float(detectv[4, j])
                except Exception:
                    xc = 0.0
                try:
                    amp = float(detectv[3, j])
                except Exception:
                    amp = 0.0
                if tri_id not in matched_tri:
                    matched_tri[tri_id] = {'xcs': [], 'amps': []}
                matched_tri[tri_id]['xcs'].append(xc)
                matched_tri[tri_id]['amps'].append(amp)

        nmatched = len(matched_tri)
        metrics['nMatchedTriads'] = nmatched
        metrics['fracTriadsMatched'] = float(nmatched) / float(indtri.shape[0]) if indtri is not None and indtri.shape[0] > 0 else 0.0

        # compute avg rep strengths across matched triads
        rep_xcs = []
        rep_amps = []
        for tid, d in matched_tri.items():
            if d['xcs']:
                rep_xcs.append(max(d['xcs']))
            if d['amps']:
                rep_amps.append(max(d['amps']))

        metrics['avg_rep_xcorr'] = float(sum(rep_xcs) / len(rep_xcs)) if rep_xcs else 0.0
        metrics['avg_rep_amp'] = float(sum(rep_amps) / len(rep_amps)) if rep_amps else 0.0

        results.append(metrics)

    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-dir', default='.', help='root directory with per-day folders')
    parser.add_argument('--flag', type=int, required=True)
    parser.add_argument('--time-window', type=float, default=120.0)
    parser.add_argument('--dist-window', type=float, default=500.0)
    parser.add_argument('--out', default='event_summary.csv')
    parser.add_argument('--min-ntri', type=int, default=1, help='minimum nTri from SourceLocs to include')
    parser.add_argument('--max-days', type=int, default=None, help='optional limit number of days to scan (for quick tests)')
    args = parser.parse_args()

    geod = Geod(ellps='WGS84')

    all_results = []
    days = sorted([d for d in os.listdir(args.data_dir) if os.path.isdir(os.path.join(args.data_dir, d))])
    if args.max_days is not None:
        days = days[:args.max_days]

    for day in days:
        daypath = os.path.join(args.data_dir, day)
        print('Scanning day:', day)
        try:
            res = summarize_day(daypath, day, args.flag, args, geod)
            all_results.extend(res)
        except Exception as e:
            print('Failed summarizing', day, e)

    # write summary CSV
    cols = ['date', 'epoch', 'rowIndex', 'nTri_src', 'nSta', 'Quality', 'nMatchedTriads', 'fracTriadsMatched', 'avg_rep_xcorr', 'avg_rep_amp']
    with open(args.out, 'w', newline='') as outf:
        w = csv.writer(outf)
        w.writerow(cols)
        for r in all_results:
            w.writerow([r.get(c, '') for c in cols])

    print('Wrote event summary to', args.out)

    # produce a quick ranked list (by nMatchedTriads desc, then avg_rep_xcorr desc)
    ranked = sorted(all_results, key=lambda x: (x['nMatchedTriads'], x['avg_rep_xcorr']), reverse=True)
    top = ranked[:50]
    print('\nTop 10 events by matched triads (date, epoch, nMatchedTriads, avg_rep_xcorr):')
    for r in top[:10]:
        print(r['date'], r['epoch'], r['nMatchedTriads'], f"{r['avg_rep_xcorr']:.3f}")


if __name__ == '__main__':
    main()
