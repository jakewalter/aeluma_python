#!/usr/bin/env python3
"""Apply station-based correction and evaluate impact.

Two schemes supported:
 - topN: only apply station bias correction if nearest station is in the top-N contributors
 - all: apply station bias correction for any station that has a computed bias

Outputs are written to project_folder as:
 - synthetic_range_sweep_flag{flag}_station_corrected_top{N}.csv
 - synthetic_range_sweep_flag{flag}_station_corrected_all.csv
 - station_correction_summary_flag{flag}.csv
 - station_correction_scatter_top{N}_flag{flag}.png
 - station_correction_scatter_all_flag{flag}.png

Usage:
  python3 scripts/apply_station_correction.py --project_folder /scratch2/time/day_volumes --flag 5 --top_n 3
"""
import argparse
import os
import glob
import numpy as np

def haversine_km(lat1, lon1, lat2, lon2):
    import math
    R = 6371.0
    phi1 = math.radians(lat1); phi2 = math.radians(lat2)
    dphi = math.radians(lat2 - lat1); dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi/2.0)**2 + math.cos(phi1)*math.cos(phi2)*math.sin(dlambda/2.0)**2
    c = 2*math.atan2(math.sqrt(a), math.sqrt(1-a))
    return R * c


def build_stations_index(project_folder):
    # scan day folders and read XML inventories to build station coords
    try:
        from obspy import read_inventory
    except Exception:
        raise RuntimeError('obspy required for station extraction')

    stations = {}
    days = [d for d in os.listdir(project_folder) if os.path.isdir(os.path.join(project_folder, d)) and d.isdigit() and len(d)==8]
    for d in days:
        p = os.path.join(project_folder, d)
        xmls = [os.path.join(p, f) for f in os.listdir(p) if f.endswith('.xml')]
        for xf in xmls:
            try:
                inv = read_inventory(xf)
                for net in inv:
                    for sta in net:
                        code = sta.code
                        lat = float(sta.latitude); lon = float(sta.longitude)
                        if code not in stations:
                            stations[code] = (lat, lon)
            except Exception:
                continue
    return stations


def load_station_biases(project_folder, flag):
    f = os.path.join(project_folder, f'combined_station_counts_flag{flag}.csv')
    if not os.path.exists(f):
        raise FileNotFoundError(f)
    out = {}
    data = np.loadtxt(f, delimiter=',', skiprows=1, dtype=str)
    for row in data:
        sta = row[0]
        cnt = int(row[1])
        mean_bias = float(row[2])
        out[sta] = {'count': cnt, 'mean_bias': mean_bias}
    return out


def nearest_station_to_point(lat, lon, stations_index):
    best = None; bestd = 1e9
    for code, (slat, slon) in stations_index.items():
        d = haversine_km(lat, lon, slat, slon)
        if d < bestd:
            bestd = d; best = code
    return best, bestd


def apply_scheme(data, stations_index, station_biases, top_stations=None):
    # data columns: r_true_km,az_true,r_rec_km,bestlat,bestlon
    corrected = np.zeros((data.shape[0], 6), dtype=float)
    corrected[:,0] = data[:,0]  # r_true
    corrected[:,1] = data[:,1]  # az
    corrected[:,2] = data[:,2]  # r_rec
    corrected[:,3] = data[:,2]  # default corrected == original
    corrected[:,4] = data[:,3]  # bestlat
    corrected[:,5] = data[:,4]  # bestlon

    applied = 0
    missing_bias = 0
    for i in range(data.shape[0]):
        lat = float(data[i,3]); lon = float(data[i,4])
        sta, dist = nearest_station_to_point(lat, lon, stations_index)
        if sta is None:
            missing_bias += 1
            continue
        if top_stations is not None and sta not in top_stations:
            # skip
            continue
        # if station bias exists, apply
        if sta in station_biases:
            bias = float(station_biases[sta]['mean_bias'])
            corrected[i,3] = float(data[i,2]) - bias
            applied += 1
        else:
            missing_bias += 1

    return corrected, applied, missing_bias


def compute_metrics(orig, corr):
    r_true = orig[:,0]
    r_rec = orig[:,2]
    r_corr = corr[:,3]
    before = r_rec - r_true
    after = r_corr - r_true
    def rmse(x):
        return float(np.sqrt(np.mean(x**2)))
    metrics = {
        'n_samples': int(len(r_true)),
        'mean_bias_before': float(np.mean(before)),
        'std_before': float(np.std(before)),
        'rmse_before': rmse(before),
        'mean_bias_after': float(np.mean(after)),
        'std_after': float(np.std(after)),
        'rmse_after': rmse(after),
    }
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--project_folder', required=True)
    parser.add_argument('--flag', type=int, default=5)
    parser.add_argument('--top_n', type=int, default=3)
    args = parser.parse_args()

    proj = args.project_folder
    agg_f = os.path.join(proj, f'synthetic_range_sweep_flag{args.flag}.csv')
    if not os.path.exists(agg_f):
        raise FileNotFoundError(agg_f)
    data = np.loadtxt(agg_f, delimiter=',', skiprows=1)

    stations_index = build_stations_index(proj)
    station_biases = load_station_biases(proj, args.flag)

    # pick top stations by count
    top_list = sorted([(s, v['count']) for s, v in station_biases.items()], key=lambda x: -x[1])
    top3 = [s for s,_ in top_list[:args.top_n]]

    # apply topN scheme
    corr_top3, applied_t3, missing_t3 = apply_scheme(data, stations_index, station_biases, top_stations=set(top3))
    out_top3 = os.path.join(proj, f'synthetic_range_sweep_flag{args.flag}_station_corrected_top{args.top_n}.csv')
    with open(out_top3, 'w') as fh:
        fh.write('r_true_km,az_true,r_rec_km,r_rec_km_corrected,bestlat,bestlon\n')
        for row in corr_top3:
            fh.write(f'{int(row[0])},{row[1]:.3f},{row[2]:.6f},{row[3]:.6f},{row[4]:.6f},{row[5]:.6f}\n')

    metrics_top3 = compute_metrics(data, corr_top3)

    # apply all-station scheme
    corr_all, applied_all, missing_all = apply_scheme(data, stations_index, station_biases, top_stations=None)
    out_all = os.path.join(proj, f'synthetic_range_sweep_flag{args.flag}_station_corrected_all.csv')
    with open(out_all, 'w') as fh:
        fh.write('r_true_km,az_true,r_rec_km,r_rec_km_corrected,bestlat,bestlon\n')
        for row in corr_all:
            fh.write(f'{int(row[0])},{row[1]:.3f},{row[2]:.6f},{row[3]:.6f},{row[4]:.6f},{row[5]:.6f}\n')

    metrics_all = compute_metrics(data, corr_all)

    # write summary
    summary_f = os.path.join(proj, f'station_correction_summary_flag{args.flag}.csv')
    with open(summary_f, 'w') as fh:
        fh.write('scheme,applied,missing,n_samples,mean_bias_before,std_before,rmse_before,mean_bias_after,std_after,rmse_after\n')
        fh.write(f'top{args.top_n},{applied_t3},{missing_t3},{metrics_top3["n_samples"]},{metrics_top3["mean_bias_before"]:.6f},{metrics_top3["std_before"]:.6f},{metrics_top3["rmse_before"]:.6f},{metrics_top3["mean_bias_after"]:.6f},{metrics_top3["std_after"]:.6f},{metrics_top3["rmse_after"]:.6f}\n')
        fh.write(f'all,{applied_all},{missing_all},{metrics_all["n_samples"]},{metrics_all["mean_bias_before"]:.6f},{metrics_all["std_before"]:.6f},{metrics_all["rmse_before"]:.6f},{metrics_all["mean_bias_after"]:.6f},{metrics_all["std_after"]:.6f},{metrics_all["rmse_after"]:.6f}\n')

    # basic plots
    import matplotlib.pyplot as plt
    r_true = data[:,0]
    r_rec = data[:,2]
    r_corr_top3 = corr_top3[:,3]
    r_corr_all = corr_all[:,3]

    fig, ax = plt.subplots(figsize=(6,6))
    ax.scatter(r_true, r_rec, alpha=0.2, s=6, label='before')
    ax.scatter(r_true, r_corr_top3, alpha=0.2, s=6, label=f'top{args.top_n}')
    ax.scatter(r_true, r_corr_all, alpha=0.2, s=6, label='all')
    mn = min(r_true.min(), r_rec.min(), r_corr_all.min())
    mx = max(r_true.max(), r_rec.max(), r_corr_all.max())
    ax.plot([mn,mx],[mn,mx],'k--')
    ax.legend()
    ax.set_xlabel('True radius (km)'); ax.set_ylabel('Recovered radius (km)')
    scatter_top = os.path.join(proj, f'station_correction_scatter_top{args.top_n}_flag{args.flag}.png')
    scatter_all = os.path.join(proj, f'station_correction_scatter_all_flag{args.flag}.png')
    fig.tight_layout(); fig.savefig(scatter_top, dpi=150); plt.close(fig)

    # single plot for all also
    fig, ax = plt.subplots(figsize=(6,6))
    ax.scatter(r_true, r_rec, alpha=0.2, s=6, label='before')
    ax.scatter(r_true, r_corr_all, alpha=0.2, s=6, label='all')
    ax.plot([mn,mx],[mn,mx],'k--')
    ax.legend(); ax.set_xlabel('True (km)'); ax.set_ylabel('Recovered (km)')
    fig.tight_layout(); fig.savefig(scatter_all, dpi=150); plt.close(fig)

    print('Wrote topN-corrected:', out_top3)
    print('Wrote all-corrected:', out_all)
    print('Wrote summary:', summary_f)
    print('Wrote plots:', scatter_top, scatter_all)


if __name__ == '__main__':
    main()
