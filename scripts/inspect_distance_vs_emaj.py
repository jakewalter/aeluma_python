#!/usr/bin/env python3
"""Inspect distance vs. error ellipse major-axis to check range resolution.

Usage: python3 scripts/inspect_distance_vs_emaj.py --project_folder /scratch2/time/day_volumes --seismicflag 5

Produces a scatter plot and prints simple statistics and correlations.
"""
import argparse
import os
import numpy as np
import math
import glob
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def get_day_folders(project_folder):
    days = []
    for item in os.listdir(project_folder):
        path = os.path.join(project_folder, item)
        if os.path.isdir(path) and item.isdigit() and len(item) == 8:
            days.append(path)
    return sorted(days)


def read_station_centroid(day_folders, seismicflag):
    # Use same parsing logic as other scripts
    stations = []
    import glob
    for df in day_folders:
        for fn in glob.glob(os.path.join(df, f"StationLocs_*_flag{seismicflag}.txt")):
            try:
                with open(fn, 'r') as fh:
                    lines = [l.strip() for l in fh.readlines() if l.strip()]
                if len(lines) <= 1:
                    continue
                for line in lines[1:]:
                    toks = line.split()
                    if len(toks) < 2:
                        continue
                    try:
                        f0 = float(toks[0]); f1 = float(toks[1])
                        if abs(f0) > 1e5 and len(toks) >= 3:
                            lat = float(toks[1]); lon = float(toks[2])
                        else:
                            lon = f0; lat = f1
                    except Exception:
                        if len(toks) >= 3:
                            try:
                                lat = float(toks[1]); lon = float(toks[2])
                            except Exception:
                                continue
                        else:
                            continue
                    stations.append((lon, lat))
            except Exception:
                continue
    if not stations:
        return None
    stations = np.array(stations)
    return np.mean(stations[:, 0]), np.mean(stations[:, 1])


def load_sources(project_folder, seismicflag):
    fn = os.path.join(project_folder, f'aggregated_sources_unique_flag{seismicflag}.csv')
    if not os.path.exists(fn):
        fn = os.path.join(project_folder, f'aggregated_sources_flag{seismicflag}.csv')
    if not os.path.exists(fn):
        raise FileNotFoundError('No aggregated sources CSV found')
    data = np.loadtxt(fn, delimiter=',', skiprows=1, ndmin=2)
    return data


def dist_km(lon0, lat0, lon1, lat1):
    # equirectangular approx
    dx = (lon1 - lon0) * math.cos(math.radians((lat0 + lat1) / 2.0)) * 111.0
    dy = (lat1 - lat0) * 111.0
    return math.hypot(dx, dy)


def run_inspect(project_folder, seismicflag):
    days = get_day_folders(project_folder)
    centroid = read_station_centroid(days, seismicflag)
    if centroid is None:
        print('No station files found; using event mean as centroid')
    sources = load_sources(project_folder, seismicflag)
    print(f'Loaded {sources.shape[0]} aggregated rows')

    if centroid is None:
        centroid = (np.mean(sources[:, 1]), np.mean(sources[:, 0]))
    clons, clats = centroid
    dists = np.array([dist_km(clons, clats, row[1], row[0]) for row in sources])
    emaj = sources[:, 3]  # EMajAx is column 3 per final_plotting

    # Scatter: distance vs EMaj
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(dists, emaj, s=6, alpha=0.4)
    ax.set_xlabel('Distance from station centroid (km)')
    ax.set_ylabel('EMajAx (km)')
    ax.set_title(f'Distance vs EMajAx (flag {seismicflag})')
    out = os.path.join(project_folder, f'dist_vs_emaj_flag{seismicflag}.png')
    fig.tight_layout(); fig.savefig(out, dpi=150)
    plt.close(fig)
    print('Scatter plot saved to', out)

    # Correlation
    valid = ~np.isnan(emaj) & (emaj > 0)
    if np.any(valid):
        import scipy.stats as ss
        r = np.corrcoef(dists[valid], emaj[valid])[0, 1]
        print(f'Pearson r(distance, EMajAx) = {r:.3f}')
    else:
        print('No valid EMajAx values to correlate')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--project_folder', required=True)
    parser.add_argument('--seismicflag', type=int, default=5)
    args = parser.parse_args()
    run_inspect(args.project_folder, args.seismicflag)


if __name__ == '__main__':
    main()
