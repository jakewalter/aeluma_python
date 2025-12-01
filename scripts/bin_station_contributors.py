#!/usr/bin/env python3
"""Analyze top biased bins to identify station contributors.

For each target bin (radius, az_center) this script finds every row in the
aggregated CSV that falls into that bin, takes the recovered bestlat/bestlon
and reports which station (from that day) is the nearest station to the
recovered location. It aggregates counts by station and produces a small
CSV and a bar plot per bin.

Usage:
  python3 scripts/bin_station_contributors.py --project_folder /scratch2/time/day_volumes --top_bins /scratch2/time/day_volumes/top_bias_bins_flag5.csv --flag 5 --top_n 10 --az_bins 36
"""
import argparse
import os
import numpy as np
import glob
from collections import Counter
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def read_inventory_for_date(daypath):
    try:
        from obspy import read_inventory
    except Exception:
        raise RuntimeError('obspy required')
    xmls = [os.path.join(daypath, f) for f in os.listdir(daypath) if f.endswith('.xml')]
    stations = []
    for xf in xmls:
        try:
            inv = read_inventory(xf)
            for net in inv:
                for sta in net:
                    stations.append((sta.code, sta.latitude, sta.longitude))
        except Exception:
            continue
    return stations


def load_agg(project_folder, flag):
    f = os.path.join(project_folder, f'synthetic_range_sweep_flag{flag}.csv')
    data = np.loadtxt(f, delimiter=',', skiprows=1)
    # columns: r_true_km,az_true,r_rec_km,bestlat,bestlon
    return data


def deg_bin_width(az_bins):
    return 360.0 / az_bins


def az_in_bin_single(az, center, width):
    half = width / 2.0
    diff = (az - center + 180.0) % 360.0 - 180.0
    return abs(diff) <= half


def haversine_km(lat1, lon1, lat2, lon2):
    # basic haversine (km)
    import math
    R = 6371.0
    phi1 = math.radians(lat1); phi2 = math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi/2.0)**2 + math.cos(phi1)*math.cos(phi2)*math.sin(dlambda/2.0)**2
    c = 2*math.atan2(math.sqrt(a), math.sqrt(1-a))
    return R * c


def analyze_bin(project_folder, data, radius, az_center, az_bins):
    width = deg_bin_width(az_bins)
    # select rows that match radius and az bin
    mask_radius = (data[:, 0].astype(int) == int(radius))
    if not np.any(mask_radius):
        return None
    rows = data[mask_radius]
    keep = []
    for r_true, az_true, r_rec, bestlat, bestlon in rows:
        if az_in_bin_single(float(az_true), float(az_center), width):
            keep.append((r_true, az_true, r_rec, bestlat, bestlon))
    if not keep:
        return None

    # find nearest station to each recovered point per day
    per_station_counts = Counter()
    per_station_biases = {}

    # We'll need mapping by date -> stations
    # Prepare daylists
    daypath_template = os.path.join(project_folder, '{date}')

    # We'll also report losses where no station list found
    missed = 0

    # We need to iterate through original per-day files to find bestlat,bestlon rows with date
    # Build a mapping date -> list of (bestlat,bestlon,bias)
    per_date_hits = {}
    files = glob.glob(os.path.join(project_folder, f'synthetic_range_bias_*_flag{int(az_center)/int(az_center)}.csv'))
    # fallback: list all per-day files
    files = glob.glob(os.path.join(project_folder, f'synthetic_range_bias_*_flag*.csv'))
    for f in files:
        base = os.path.basename(f)
        parts = base.split('_')
        if len(parts) < 4:
            continue
        date = parts[3]
        try:
            arr = np.loadtxt(f, delimiter=',', skiprows=1, ndmin=2)
        except Exception:
            continue
        # arr: r_true, az_true, r_rec, bestlat, bestlon
        maskr = (arr[:,0].astype(int) == int(radius))
        if not np.any(maskr):
            continue
        azs = arr[maskr,1]
        recs = arr[maskr,2]
        bestlats = arr[maskr,3]
        bestlons = arr[maskr,4]
        for azv, recv, blat, blon in zip(azs, recs, bestlats, bestlons):
            if az_in_bin_single(azv, az_center, width):
                per_date_hits.setdefault(date, []).append((float(blat), float(blon), float(recv - float(radius))))

    for date, hits in per_date_hits.items():
        daypath = daypath_template.format(date=date)
        if not os.path.isdir(daypath):
            missed += len(hits)
            continue
        try:
            stations = read_inventory_for_date(daypath)
        except Exception:
            missed += len(hits)
            continue
        if not stations:
            missed += len(hits)
            continue
        # for each hit find nearest station and accumulate
        for blat, blon, bias in hits:
            mind = float('inf'); chosen = None
            for code, slat, slon in stations:
                d = haversine_km(blat, blon, slat, slon)
                if d < mind:
                    mind = d; chosen = code
            if chosen is None:
                missed += 1
                continue
            per_station_counts[chosen] += 1
            per_station_biases.setdefault(chosen, []).append(bias)

    # Prepare summary: station, count, mean_bias, std_bias
    out_rows = []
    for sta, cnt in per_station_counts.most_common():
        arr = np.array(per_station_biases[sta])
        out_rows.append((sta, int(cnt), float(arr.mean()), float(arr.std())))

    return out_rows, missed, len(per_date_hits)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--project_folder', required=True)
    parser.add_argument('--top_bins', required=True)
    parser.add_argument('--flag', type=int, default=5)
    parser.add_argument('--top_n', type=int, default=10)
    parser.add_argument('--az_bins', type=int, default=36)
    args = parser.parse_args()

    # load top bins
    top = np.loadtxt(args.top_bins, delimiter=',', skiprows=1, ndmin=2)
    top = top[:args.top_n]

    agg = load_agg(args.project_folder, args.flag)

    outputs = []
    for i, (radius, az_center, mean, std, n) in enumerate(top, start=1):
        print('Analyzing bin', i, f'r={int(radius)} az={az_center} mean={mean}')
        res = analyze_bin(args.project_folder, agg, radius, az_center, args.az_bins)
        if res is None:
            print('  No rows matched for this bin')
            continue
        out_rows, missed, ndays = res
        if not out_rows:
            print('  No station contributors found')
            continue
        # write CSV
        csv_out = os.path.join(args.project_folder, f'bin_{i:02d}_r{int(radius)}_az{int(az_center)}_station_summary_flag{args.flag}.csv')
        with open(csv_out, 'w') as fh:
            fh.write('station,count,mean_bias_km,std_bias_km\n')
            for sta, cnt, mb, sb in out_rows:
                fh.write(f'{sta},{cnt},{mb:.4f},{sb:.4f}\n')

        # quick barplot of top 10 stations
        st_names = [r[0] for r in out_rows[:10]]
        counts = [r[1] for r in out_rows[:10]]
        fig, ax = plt.subplots(figsize=(8,4))
        ax.bar(st_names, counts, color='C2')
        ax.set_xlabel('Station')
        ax.set_ylabel('Count of recovered locations nearest')
        ax.set_title(f'Station contributors for bin {i}: r={int(radius)} az~{int(az_center)}°')
        fig.autofmt_xdate(rotation=45)
        png_out = os.path.join(args.project_folder, f'bin_{i:02d}_r{int(radius)}_az{int(az_center)}_stations_flag{args.flag}.png')
        fig.tight_layout(); fig.savefig(png_out, dpi=150); plt.close(fig)

        print('  Wrote', csv_out, 'and', png_out, ' - days matched:', ndays, 'missed hits:', missed)
        outputs.append((csv_out, png_out))

    print('\nDone. Per-bin station summaries written.')


if __name__ == '__main__':
    main()
