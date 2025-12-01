#!/usr/bin/env python3
"""Compute per-station mean biases and apply station-based corrections.

Outputs (for flag X):
 - station_bias_table_flagX.csv
 - corrected CSVs: synthetic_range_sweep_flagX_corrected_station_topK.csv
                   synthetic_range_sweep_flagX_corrected_station_all.csv
 - metrics CSV: station_correction_summary_flagX.csv
 - plots: station_correction_before_after_flagX.png

Usage:
  python3 scripts/station_based_correction.py --project_folder /scratch2/time/day_volumes --flag 5 --top_k 3
"""
import argparse
import os
import glob
import numpy as np
from collections import defaultdict
import math

def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0
    phi1 = math.radians(lat1); phi2 = math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi/2.0)**2 + math.cos(phi1)*math.cos(phi2)*math.sin(dlambda/2.0)**2
    c = 2*math.atan2(math.sqrt(a), math.sqrt(1-a))
    return R * c

def read_inventory_xml(daypath):
    xmls = [os.path.join(daypath, f) for f in os.listdir(daypath) if f.endswith('.xml')]
    if not xmls:
        return []
    try:
        from obspy import read_inventory
    except Exception:
        raise RuntimeError('obspy required to read station XML')
    stations = []
    for xf in xmls:
        try:
            inv = read_inventory(xf)
            for net in inv:
                for sta in net:
                    stations.append((sta.code, float(sta.latitude), float(sta.longitude)))
        except Exception:
            continue
    return stations

def find_perday_files(project_folder, flag):
    return sorted(glob.glob(os.path.join(project_folder, f'synthetic_range_bias_*_flag{flag}.csv')))

def extract_date(fname):
    return os.path.basename(fname).split('_')[3]

def build_station_biases(project_folder, flag):
    files = find_perday_files(project_folder, flag)
    station_biases = defaultdict(list)
    station_counts = defaultdict(int)
    total_hits = 0

    for f in files:
        date = extract_date(f)
        daypath = os.path.join(project_folder, date)
        stations = read_inventory_xml(daypath)
        if len(stations) == 0:
            continue
        try:
            data = np.loadtxt(f, delimiter=',', skiprows=1, ndmin=2)
        except Exception:
            continue
        # data columns: r_true_km,az_true,r_rec_km,bestlat,bestlon
        for r_true,az,r_rec,blat,blon in data:
            # find nearest station
            mind = float('inf'); chosen = None
            for code, slat, slon in stations:
                d = haversine_km(blat, blon, slat, slon)
                if d < mind:
                    mind = d; chosen = code
            if chosen is None:
                continue
            bias = float(r_rec) - float(r_true)
            station_biases[chosen].append(bias)
            station_counts[chosen] += 1
            total_hits += 1

    # compute means
    station_table = []
    for sta, arr in station_biases.items():
        vals = np.array(arr)
        station_table.append((sta, station_counts[sta], float(vals.mean()), float(vals.std())))

    # sort by count desc
    station_table.sort(key=lambda x: -x[1])
    return station_table, total_hits

def write_station_table(project_folder, flag, station_table):
    out = os.path.join(project_folder, f'station_bias_table_flag{flag}.csv')
    with open(out, 'w') as fh:
        fh.write('station,count,mean_bias_km,std_bias_km\n')
        for sta,cnt,mean,std in station_table:
            fh.write(f'{sta},{cnt},{mean:.6f},{std:.6f}\n')
    return out

def apply_station_correction(project_folder, flag, station_table, top_k=3):
    # build lookup
    lookup = {sta: mean for sta, cnt, mean, std in station_table}
    topk = [sta for sta, cnt, mean, std in station_table[:top_k]]

    files = find_perday_files(project_folder, flag)
    all_rows = []
    all_rows_topk = []
    for f in files:
        date = extract_date(f)
        daypath = os.path.join(project_folder, date)
        stations = read_inventory_xml(daypath)
        if len(stations) == 0:
            continue
        try:
            data = np.loadtxt(f, delimiter=',', skiprows=1, ndmin=2)
        except Exception:
            continue
        for r_true,az,r_rec,blat,blon in data:
            # find nearest station
            mind = float('inf'); chosen = None
            for code, slat, slon in stations:
                d = haversine_km(blat, blon, slat, slon)
                if d < mind:
                    mind = d; chosen = code
            # baseline row
            all_rows.append((int(r_true), float(az), float(r_rec), float(blat), float(blon), chosen))
            # apply top-k correction
            corr = float(r_rec)
            if chosen in lookup and chosen in topk:
                corr = float(r_rec) - float(lookup[chosen])
            all_rows_topk.append((int(r_true), float(az), float(r_rec), float(corr), float(blat), float(blon), chosen))

    # convert to numpy arrays
    orig = np.array(all_rows, dtype=object)
    topk_corr = np.array(all_rows_topk, dtype=object)
    # for all-station correction, apply lookup to all
    all_corr_rows = []
    for r_true,az,r_rec,blat,blon,chosen in orig:
        corr = float(r_rec)
        if chosen in lookup:
            corr = float(r_rec) - float(lookup[chosen])
        all_corr_rows.append((int(r_true), float(az), float(r_rec), float(corr), float(blat), float(blon), chosen))
    all_corr = np.array(all_corr_rows, dtype=object)

    # Save CSVs
    out_topk = os.path.join(project_folder, f'synthetic_range_sweep_flag{flag}_corrected_station_top{top_k}.csv')
    out_all = os.path.join(project_folder, f'synthetic_range_sweep_flag{flag}_corrected_station_all.csv')

    with open(out_topk, 'w') as fh:
        fh.write('r_true_km,az_true,r_rec_km,r_rec_km_corrected,bestlat,bestlon,nearest_station\n')
        for row in topk_corr:
            fh.write(f"{int(row[0])},{row[1]:.3f},{float(row[2]):.6f},{float(row[3]):.6f},{row[4]:.6f},{row[5]:.6f},{row[6]}\n")

    with open(out_all, 'w') as fh:
        fh.write('r_true_km,az_true,r_rec_km,r_rec_km_corrected,bestlat,bestlon,nearest_station\n')
        for row in all_corr:
            fh.write(f"{int(row[0])},{row[1]:.3f},{float(row[2]):.6f},{float(row[3]):.6f},{row[4]:.6f},{row[5]:.6f},{row[6]}\n")

    return out_topk, out_all, orig, topk_corr, all_corr

def evaluate(orig, corrected):
    # orig and corrected are numpy arrays of shape (n, ...) with r_true at col0 and r_rec at col2, corrected rec at col3
    r_true = np.array([float(x[0]) for x in orig])
    r_rec = np.array([float(x[2]) for x in orig])
    r_corr = np.array([float(x[3]) for x in corrected])
    before = r_rec - r_true
    after = r_corr - r_true
    rmse_before = float(np.sqrt(np.mean(before**2)))
    rmse_after = float(np.sqrt(np.mean(after**2)))
    return {
        'n_samples': len(r_true),
        'mean_bias_before': float(np.mean(before)),
        'std_bias_before': float(np.std(before)),
        'rmse_before': rmse_before,
        'mean_bias_after': float(np.mean(after)),
        'std_bias_after': float(np.std(after)),
        'rmse_after': rmse_after
    }

def save_metrics(project_folder, flag, table_all, metrics_topk, metrics_all):
    out = os.path.join(project_folder, f'station_correction_summary_flag{flag}.csv')
    with open(out, 'w') as fh:
        fh.write('station,count,mean_bias_km,std_bias_km\n')
        for sta,cnt,mean,std in table_all:
            fh.write(f'{sta},{cnt},{mean:.6f},{std:.6f}\n')
        fh.write('\nmetric,topk,all\n')
        for k in ['n_samples','mean_bias_before','std_bias_before','rmse_before','mean_bias_after','std_bias_after','rmse_after']:
            fh.write(f'{k},{metrics_topk.get(k)},{metrics_all.get(k)}\n')
    return out

def plot_comparison(project_folder, flag, orig, corr_topk, corr_all):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    r_true = np.array([float(x[0]) for x in orig])
    r_rec = np.array([float(x[2]) for x in orig])
    r_topk = np.array([float(x[3]) for x in corr_topk])
    r_all = np.array([float(x[3]) for x in corr_all])

    fig, ax = plt.subplots(figsize=(6,6))
    ax.scatter(r_true, r_rec, alpha=0.2, s=5, label='before')
    ax.scatter(r_true, r_topk, alpha=0.2, s=5, label='top-k corrected')
    ax.scatter(r_true, r_all, alpha=0.2, s=5, label='allstations corrected')
    mn = min(r_true.min(), r_rec.min(), r_topk.min(), r_all.min())
    mx = max(r_true.max(), r_rec.max(), r_topk.max(), r_all.max())
    ax.plot([mn, mx], [mn, mx], 'k--')
    ax.set_xlabel('True radius (km)')
    ax.set_ylabel('Recovered radius (km)')
    ax.legend()
    out = os.path.join(project_folder, f'station_correction_before_after_flag{flag}.png')
    fig.tight_layout(); fig.savefig(out, dpi=150); plt.close(fig)
    return out

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--project_folder', required=True)
    parser.add_argument('--flag', type=int, default=5)
    parser.add_argument('--top_k', type=int, default=3)
    args = parser.parse_args()

    print('Building per-station biases (this may take a minute)...')
    station_table, total_hits = build_station_biases(args.project_folder, args.flag)
    table_file = write_station_table(args.project_folder, args.flag, station_table)
    print('Wrote station bias table:', table_file, 'total matched rows:', total_hits)

    print('Applying station-based corrections for top_k and all stations...')
    out_topk, out_all, orig, corr_topk, corr_all = apply_station_correction(args.project_folder, args.flag, station_table, top_k=args.top_k)

    metrics_topk = evaluate(orig, corr_topk)
    metrics_all = evaluate(orig, corr_all)

    metrics_file = save_metrics(args.project_folder, args.flag, station_table, metrics_topk, metrics_all)
    print('Wrote metrics:', metrics_file)

    plotfile = plot_comparison(args.project_folder, args.flag, orig, corr_topk, corr_all)
    print('Wrote comparison plot:', plotfile)


if __name__ == '__main__':
    main()
