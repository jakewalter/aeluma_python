#!/usr/bin/env python3
"""Diagnostics: analyze azimuth distribution of aggregated sources relative to station cluster(s).

Usage:
  python3 scripts/diagnose_azimuth_bias.py --project_folder /scratch2/time/day_volumes --seismicflag 5

This script will:
 - load aggregated_sources_unique_flag{N}.csv (prefers unique file)
 - find station centroid(s) from StationLocs_*_flag{N}.txt files under project day folders
 - compute bearing (azimuth) from station centroid to each event
 - plot and save histogram and polar rose plots and print statistics

This is a lightweight diagnostic to help determine whether an azimuthal clustering is due to
station geometry or real source concentration.
"""
import argparse
import os
import glob
import numpy as np
import math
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


def read_station_locations(day_folders, seismicflag):
    """Collect unique stations (lon, lat) rounded to 6 decimals from StationLocs_*_flagN.txt."""
    stations = set()
    for df in day_folders:
        pattern = os.path.join(df, f"StationLocs_*_flag{seismicflag}.txt")
        for fn in glob.glob(pattern):
            try:
                with open(fn, 'r') as fh:
                    lines = [l.strip() for l in fh.readlines() if l.strip()]
                if len(lines) <= 1:
                    continue
                for line in lines[1:]:
                    toks = line.split()
                    if len(toks) < 2:
                        continue
                    lon_val = None
                    lat_val = None
                    # permissive parsing similar to final_plotting
                    try:
                        f0 = float(toks[0]); f1 = float(toks[1])
                        if abs(f0) > 1e5 and len(toks) >= 3:
                            lat_val = float(toks[1]); lon_val = float(toks[2])
                        else:
                            lon_val = f0; lat_val = f1
                    except Exception:
                        if len(toks) >= 3:
                            try:
                                lat_val = float(toks[1]); lon_val = float(toks[2])
                            except Exception:
                                continue
                        else:
                            continue
                    if lon_val is None or lat_val is None:
                        continue
                    stations.add((round(float(lon_val), 6), round(float(lat_val), 6)))
            except Exception:
                continue
    if not stations:
        return np.empty((0, 2))
    return np.array(sorted(list(stations), key=lambda x: (x[0], x[1])))


def load_sources(project_folder, seismicflag):
    # prefer unique aggregated file for clearer diagnostics
    fn_unique = os.path.join(project_folder, f"aggregated_sources_unique_flag{seismicflag}.csv")
    fn_all = os.path.join(project_folder, f"aggregated_sources_flag{seismicflag}.csv")
    path = None
    if os.path.exists(fn_unique):
        path = fn_unique
    elif os.path.exists(fn_all):
        path = fn_all
    else:
        raise FileNotFoundError("No aggregated_sources CSV found in project folder")

    data = np.loadtxt(path, delimiter=',', skiprows=1, ndmin=2)
    return data


def bearing_deg(lon0, lat0, lon1, lat1):
    """Return bearing (degrees clockwise from north) from (lon0,lat0) -> (lon1,lat1).
    Uses simple equirectangular approximations for performance; accurate enough for diagnostics."""
    # Compute azimuth = atan2(dlon, dlat) in degrees, measured from north
    dlon = (lon1 - lon0) * math.cos(math.radians((lat0 + lat1) / 2.0))
    dlat = lat1 - lat0
    az = math.degrees(math.atan2(dlon, dlat))  # -180..180 where 0 = north
    if az < 0:
        az += 360
    return az


def run_diagnostic(project_folder, seismicflag, out_prefix='azdiag'):
    day_folders = get_day_folders(project_folder)
    stations = read_station_locations(day_folders, seismicflag)
    print(f"Found {len(stations)} unique stations across day folders")

    src = load_sources(project_folder, seismicflag)
    print(f"Loaded {src.shape[0]} source rows from aggregated CSV")

    # If no station s found, try to compute station centroid from first-day station files via project folder
    if stations.size == 0:
        print("No station files found in day folders; computing centroid from bounding box of sources instead")
        center_lon = np.mean(src[:, 1])
        center_lat = np.mean(src[:, 0])
        stations = np.array([[center_lon, center_lat]])

    # Compute cluster centroid (average of station coords)
    # Also attempt to find multiple clusters by k-means if many stations exist (k=2) -- quick heuristic
    centroid_lon = np.mean(stations[:, 0])
    centroid_lat = np.mean(stations[:, 1])
    print(f"Station centroid: lon={centroid_lon:.4f}, lat={centroid_lat:.4f}")

    azs = []
    dists = []
    for row in src:
        lat, lon = row[0], row[1]
        az = bearing_deg(centroid_lon, centroid_lat, lon, lat)
        azs.append(az)
        # approximate distance using equirectangular (km)
        dx = (lon - centroid_lon) * math.cos(math.radians((lat + centroid_lat) / 2.0)) * 111.0
        dy = (lat - centroid_lat) * 111.0
        d = math.hypot(dx, dy)
        dists.append(d)

    azs = np.array(azs)
    dists = np.array(dists)

    # Basic statistics
    def circular_stats(angles_deg):
        radians = np.deg2rad(angles_deg)
        C = np.mean(np.cos(radians))
        S = np.mean(np.sin(radians))
        R = math.hypot(C, S)
        mean_angle = math.degrees(math.atan2(S, C))
        if mean_angle < 0:
            mean_angle += 360
        return mean_angle, R

    mean_az, R = circular_stats(azs)
    print(f"Mean azimuth: {mean_az:.1f} deg   concentration(R)={R:.3f}")

    # Plot histogram
    fig, ax = plt.subplots(figsize=(8, 4))
    bins = np.arange(0, 361, 10)
    ax.hist(azs, bins=bins, color='C0', alpha=0.8, edgecolor='black')
    ax.set_xlabel('Azimuth (deg from station centroid; 0=north, clockwise)')
    ax.set_ylabel('Event count')
    ax.set_title(f'Azimuth distribution (flag {seismicflag}) mean={mean_az:.1f} R={R:.3f}')
    out_hist = os.path.join(project_folder, f'{out_prefix}_hist_flag{seismicflag}.png')
    fig.tight_layout(); fig.savefig(out_hist, dpi=150)
    plt.close(fig)
    print(f"Saved azimuth histogram to {out_hist}")

    # Polar (rose) plot: convert to radians and count
    fig = plt.figure(figsize=(6, 6))
    ax = fig.add_subplot(111, polar=True)
    theta = np.deg2rad(azs)
    # Use 36 bins of 10 degrees
    bins = np.linspace(0, 2 * np.pi, 37)
    counts, _ = np.histogram(theta, bins=bins)
    widths = np.diff(bins)
    ax.bar(bins[:-1], counts, width=widths, bottom=0.0, color='C1', edgecolor='black', align='edge')
    ax.set_theta_zero_location('N')
    ax.set_theta_direction(-1)
    out_rose = os.path.join(project_folder, f'{out_prefix}_rose_flag{seismicflag}.png')
    fig.savefig(out_rose, dpi=150)
    plt.close(fig)
    print(f"Saved polar-rose azimuth plot to {out_rose}")

    # Print top azimuth bins by count
    deg_centers = (np.deg2rad(np.linspace(0, 350, 36)) + np.deg2rad(5))
    top_idx = np.argsort(counts)[::-1][:5]
    print("Top azimuth bins (deg center -> count):")
    for i in top_idx:
        center_deg = (i * 10 + 5) % 360
        print(f"  {center_deg:3.0f} deg -> {counts[i]} events")

    # Quick correlation: are nearby events concentrated more strongly? (bin by distance)
    try:
        close = azs[dists <= np.percentile(dists, 25)]
        far = azs[dists >= np.percentile(dists, 75)]
        mean_close, R_close = circular_stats(close) if close.size else (np.nan, np.nan)
        mean_far, R_far = circular_stats(far) if far.size else (np.nan, np.nan)
        print(f"Distance-split: close(mean={mean_close:.1f},R={R_close:.3f}), far(mean={mean_far:.1f},R={R_far:.3f})")
    except Exception:
        pass


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--project_folder', required=True)
    parser.add_argument('--seismicflag', type=int, default=5)
    args = parser.parse_args()

    run_diagnostic(args.project_folder, args.seismicflag)


if __name__ == '__main__':
    main()
