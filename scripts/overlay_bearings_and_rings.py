#!/usr/bin/env python3
"""Overlay aggregated events with station centroid, dominant bearings and range rings.

Usage:
  python3 scripts/overlay_bearings_and_rings.py --project_folder /scratch2/time/day_volumes --seismicflag 5

Writes: *_overlay_with_rings_flag{N}.png to project folder.
"""
import argparse
import os
import numpy as np
import math
import glob
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from pyproj import Geod


def load_aggregated(project_folder, flag):
    fn = os.path.join(project_folder, f'aggregated_sources_unique_flag{flag}.csv')
    if not os.path.exists(fn):
        fn = os.path.join(project_folder, f'aggregated_sources_flag{flag}.csv')
    if not os.path.exists(fn):
        raise FileNotFoundError('No aggregated_sources CSV in project folder')
    return np.loadtxt(fn, delimiter=',', skiprows=1, ndmin=2)


def read_stations(day_folders, flag):
    stations = []
    for df in day_folders:
        for fn in glob.glob(os.path.join(df, f'StationLocs_*_flag{flag}.txt')):
            try:
                with open(fn) as fh:
                    lines=[l.strip() for l in fh if l.strip()]
                for line in lines[1:]:
                    toks=line.split()
                    if len(toks) < 2:
                        continue
                    try:
                        f0=float(toks[0]); f1=float(toks[1])
                        if abs(f0) > 1e5 and len(toks) >=3:
                            lat=float(toks[1]); lon=float(toks[2])
                        else:
                            lon=f0; lat=f1
                    except Exception:
                        if len(toks) >= 3:
                            try:
                                lat=float(toks[1]); lon=float(toks[2])
                            except Exception:
                                continue
                        else:
                            continue
                    stations.append((lon, lat))
            except Exception:
                pass
    if not stations:
        return np.empty((0,2))
    arr = np.array(sorted(set(stations)))
    return arr


def get_day_folders(project_folder):
    days=[]
    for it in os.listdir(project_folder):
        p=os.path.join(project_folder,it)
        if os.path.isdir(p) and it.isdigit() and len(it)==8:
            days.append(p)
    return sorted(days)


def compute_dominant_azimuths(sources, centroid_lon, centroid_lat, nbins=36):
    geod = Geod(ellps='WGS84')
    azs=[]
    for s in sources:
        lat, lon = s[0], s[1]
        az1, az2, d = geod.inv(centroid_lon, centroid_lat, lon, lat)
        az = (az1 + 360) % 360
        azs.append(az)
    azs=np.array(azs)
    counts, edges = np.histogram(azs, bins=nbins, range=(0,360))
    centers = (edges[:-1] + edges[1:]) / 2.0
    # top few bins
    top_idx = np.argsort(counts)[::-1][:6]
    return centers[top_idx], counts[top_idx]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--project_folder', required=True)
    parser.add_argument('--seismicflag', type=int, default=5)
    parser.add_argument('--rings', nargs='*', type=float, default=[50,100,200,400,800])
    args = parser.parse_args()

    sources = load_aggregated(args.project_folder, args.seismicflag)
    days = get_day_folders(args.project_folder)
    stations = read_stations(days, args.seismicflag)

    # centroid
    if stations.size > 0:
        centroid_lon = np.mean(stations[:,0]); centroid_lat = np.mean(stations[:,1])
    else:
        centroid_lon = np.mean(sources[:,1]); centroid_lat = np.mean(sources[:,0])

    # compute dominant az bins
    centers, counts = compute_dominant_azimuths(sources, centroid_lon, centroid_lat)

    # Setup map
    lons = sources[:,1]; lats = sources[:,0]
    min_lon, max_lon = np.min(lons), np.max(lons)
    min_lat, max_lat = np.min(lats), np.max(lats)
    lon_pad = max((max_lon-min_lon)*0.02, 0.1); lat_pad = max((max_lat-min_lat)*0.02, 0.1)

    proj = ccrs.PlateCarree()
    fig = plt.figure(figsize=(12,8))
    ax = fig.add_subplot(1,1,1, projection=proj)
    ax.set_extent([min_lon-lon_pad, max_lon+lon_pad, min_lat-lat_pad, max_lat+lat_pad], ccrs.PlateCarree())
    ax.coastlines(); ax.add_feature(cfeature.LAND, color='lightgray', alpha=0.6)
    ax.add_feature(cfeature.OCEAN, color='lightblue', alpha=0.3)

    # plot events and stations
    ax.scatter(lons, lats, c='k', s=6, transform=ccrs.PlateCarree(), label='Events')
    if stations.size > 0:
        ax.scatter(stations[:,0], stations[:,1], c='red', marker='^', s=40, transform=ccrs.PlateCarree(), label=f'Stations ({len(stations)})')

    ax.scatter([centroid_lon], [centroid_lat], c='lime', s=80, marker='*', transform=ccrs.PlateCarree(), label='Station centroid')

    # draw rings
    geod = Geod(ellps='WGS84')
    for r in args.rings:
        # draw rough circle at r km around centroid with many points
        thetas = np.linspace(0,360,181)
        pts_lon=[]; pts_lat=[]
        for t in thetas:
            lon2, lat2, _ = geod.fwd(centroid_lon, centroid_lat, t, r*1000.0)
            pts_lon.append(lon2); pts_lat.append(lat2)
        ax.plot(pts_lon, pts_lat, '--', color='blue', transform=ccrs.PlateCarree(), alpha=0.6)
        # label ring at top
        top_lon, top_lat, _ = geod.fwd(centroid_lon, centroid_lat, 0, r*1000.0)
        ax.text(top_lon, top_lat, f'{int(r)} km', color='blue', transform=ccrs.PlateCarree())

    # draw dominant bearings as lines outward and annotate counts
    for cen, count in zip(centers, counts):
        # draw a line 2000 km long
        lon2, lat2, _ = geod.fwd(centroid_lon, centroid_lat, cen, 2000*1000.0)
        ax.plot([centroid_lon, lon2], [centroid_lat, lat2], '-', color='orange', linewidth=1.2, transform=ccrs.PlateCarree())
        # count label
        lonl, latl, _ = geod.fwd(centroid_lon, centroid_lat, cen, 2200*1000.0)
        ax.text(lonl, latl, f'{int(cen)}° ({int(count)})', color='orange', transform=ccrs.PlateCarree())

    ax.legend(loc='upper left')
    out = os.path.join(args.project_folder, f'aggregated_overlay_with_rings_flag{args.seismicflag}.png')
    fig.tight_layout(); fig.savefig(out, dpi=200)
    print('Saved overlay map to', out)


if __name__ == '__main__':
    main()
