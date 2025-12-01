#!/usr/bin/env python3
"""Synthetic injection test: place idealized sources around the station/triad geometry and run lib.grid_Search

This will load triad centroids for a chosen day and flag, simulate azimuth + arrival times
for synthetic sources at various radii and bearings, call lib.grid_Search, and report recovered
distance bias statistics and produce a summary plot.

Usage: python3 scripts/synthetic_range_bias_test.py --date 20210107 --flag 5 --data-dir /scratch2/time/day_volumes
"""
import argparse
import os
import numpy as np
import math
from pyproj import Geod

proj_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
import sys
if proj_root not in sys.path:
    sys.path.insert(0, proj_root)

from lib.grid_Search import grid_Search
from lib.read_rawTriads_simple import read_rawTriads


def get_tri_centroids(data_dir, date, flag):
    fname_tri = os.path.join(data_dir, date, f'triadsraw_{date}_flag{flag}.out')
    if not os.path.exists(fname_tri):
        raise FileNotFoundError(fname_tri)
    with open(fname_tri, 'rb') as fh:
        detectv, stalats, stalons, indtri, ntri = read_rawTriads(fh, 0, 0, 0, 0, 100, 30, 0, 24)

    # build centroid arrays: for each tri row in indtri, compute mean of unique station coords
    cent_lats = []
    cent_lons = []
    for i in range(indtri.shape[0]):
        ids = np.array(indtri[i], dtype=int)
        # filter invalid indices
        ids = ids[(ids >= 0) & (ids < len(stalats))]
        if ids.size == 0:
            continue
        latc = np.mean(stalats[ids])
        lonc = np.mean(stalons[ids])
        cent_lats.append(latc)
        cent_lons.append(lonc)
    return np.array(cent_lats), np.array(cent_lons)


def run_synthetic(data_dir, date, flag, radii_km=(50,100,200,400,800,1600), azs=(0,45,90,135,180,225,270,315)):
    clats, clons = get_tri_centroids(data_dir, date, flag)
    if clats.size == 0:
        raise RuntimeError('No triad centroids found')
    geod = Geod(ellps='WGS84')
    # compute centroid of triads to use as network center
    centroid_lon = np.mean(clons); centroid_lat = np.mean(clats)
    print(f'Synthetic test using triad centroid lon={centroid_lon:.3f}, lat={centroid_lat:.3f} with {len(clats)} triads')

    results = []
    origin_time = 1_000_000  # arbitrary epoch seconds
    velocity_km_s = 0.1  # assumed propagation speed (km/s) -> slowness = sec/km
    slowness = 1.0 / velocity_km_s

    for r in radii_km:
        for az in azs:
            # compute true source location from centroid
            lon_src, lat_src, _ = geod.fwd(centroid_lon, centroid_lat, az, r * 1000.0)
            # compute azimuths and distances from each triad centroid to source
            az12, az21, kmdist = geod.inv(clons, clats, np.full_like(clons, lon_src), np.full_like(clats, lat_src))
            # normalize az12 to 0..360
            az12 = (az12 + 360.0) % 360.0
            # add small azimuth noise (1 deg std)
            az_obs = az12 + np.random.normal(scale=1.0, size=az12.shape)
            # arrival times as origin + distance*slowness + small noise
            ttsig = origin_time + kmdist * slowness + np.random.normal(scale=0.5, size=kmdist.shape)

            # make a test grid around the true source (±2 degrees, step 0.05 deg)
            testlat = np.linspace(lat_src - 1.5, lat_src + 1.5, 61)
            testlon = np.linspace(lon_src - 1.5, lon_src + 1.5, 61)

            # use all triads
            iii = np.arange(len(clats))

            try:
                out = grid_Search(clats, clons, az_obs, ttsig, testlat, testlon, 360.0, iii)
                bestlat, bestlon = out[0], out[1]
                # compute recovered distance from centroid
                _, _, recdist = geod.inv(centroid_lon, centroid_lat, bestlon, bestlat)
                recdist_km = recdist / 1000.0
                results.append({'r_true_km': r, 'az_true': az, 'r_rec_km': recdist_km, 'bestlat': bestlat, 'bestlon': bestlon})
            except Exception as e:
                print('grid_Search failed for r',r,'az',az,':',e)

    # summarise
    import statistics
    outpath = os.path.join(data_dir, f'synthetic_range_bias_{date}_flag{flag}.csv')
    with open(outpath, 'w') as fh:
        fh.write('r_true_km,az_true,r_rec_km,bestlat,bestlon\n')
        for r in results:
            fh.write(f"{r['r_true_km']},{r['az_true']},{r['r_rec_km']:.3f},{r['bestlat']:.6f},{r['bestlon']:.6f}\n")
    print('Wrote synthetic summary to', outpath)

    # basic statistics by radius
    from collections import defaultdict
    byr = defaultdict(list)
    for r in results:
        byr[r['r_true_km']].append(r['r_rec_km'])
    for r in sorted(byr):
        recs = np.array(byr[r])
        print(f'r={r} km: mean_rec={np.mean(recs):.1f} std={np.std(recs):.1f} n={len(recs)} bias_km={(np.mean(recs)-r):.1f}')

    # make simple plot
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(8, 5))
        xs = [r['r_true_km'] for r in results]
        ys = [r['r_rec_km'] for r in results]
        ax.scatter(xs, ys, alpha=0.7)
        ax.plot([min(xs), max(xs)], [min(xs), max(xs)], 'r--', label='1:1')
        ax.set_xlabel('true radius (km)')
        ax.set_ylabel('recovered radius (km)')
        ax.set_title(f'Synthetic recovery (date={date} flag={flag})')
        ax.legend()
        outplot = os.path.join(data_dir, f'synthetic_range_recovery_{date}_flag{flag}.png')
        fig.savefig(outplot, dpi=150)
        print('Saved synthetic plot to', outplot)
    except Exception as e:
        print('Could not make plot:', e)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-dir', required=True)
    parser.add_argument('--date', required=True)
    parser.add_argument('--flag', type=int, default=5)
    args = parser.parse_args()
    run_synthetic(args.data_dir, args.date, args.flag)


if __name__ == '__main__':
    main()
