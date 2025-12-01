#!/usr/bin/env python3
"""Plot recovery bias maps from aggregated synthetic sweep CSV.

Produces:
 - synthetic_bias_heatmap_flag{flag}.png  (azimuth x radius heatmap of mean bias)
 - synthetic_bias_polar_flag{flag}.png    (per-radius polar plots of mean bias vs azimuth)

Usage: python3 scripts/plot_synthetic_bias_map.py --project_folder /scratch2/time/day_volumes --flag 5
"""
import argparse
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def load_data(path):
    data = np.loadtxt(path, delimiter=',', skiprows=1)
    # columns: r_true_km,az_true,r_rec_km,bestlat,bestlon
    return data


def aggregate_bins(data, az_bins=36):
    r = data[:, 0].astype(int)
    az = data[:, 1].astype(float)
    rec = data[:, 2].astype(float)
    bias = rec - r

    radii = np.unique(r)
    radii.sort()

    az_edges = np.linspace(0, 360, az_bins + 1)
    az_centers = 0.5 * (az_edges[:-1] + az_edges[1:])

    matrix = np.full((len(radii), az_bins), np.nan)
    count = np.zeros_like(matrix, dtype=int)

    for i, rv in enumerate(radii):
        maskr = (r == rv)
        if not np.any(maskr):
            continue
        azr = az[maskr]
        biasr = bias[maskr]
        inds = np.digitize(azr % 360.0, az_edges) - 1
        inds = np.clip(inds, 0, az_bins - 1)
        for j in range(az_bins):
            m = inds == j
            if np.any(m):
                matrix[i, j] = np.nanmean(biasr[m])
                count[i, j] = int(np.sum(m))

    return radii, az_centers, matrix, count


def plot_heatmap(radii, az_centers, matrix, outpath):
    fig, ax = plt.subplots(figsize=(10, 6))
    # X axis: azimuth, Y axis: radius (km)
    im = ax.imshow(matrix, aspect='auto', origin='lower',
                   extent=[az_centers[0]- (az_centers[1]-az_centers[0])/2.0,
                           az_centers[-1]+(az_centers[1]-az_centers[0])/2.0,
                           radii[0] - 0.5*(radii[1]-radii[0]) if len(radii)>1 else 0,
                           radii[-1] + 0.5*(radii[1]-radii[0]) if len(radii)>1 else radii[-1]+1],
                   cmap='RdBu_r')
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label('Mean recovered radius - true radius (km)')
    ax.set_xlabel('Azimuth (deg)')
    ax.set_ylabel('True radius (km)')
    ax.set_title('Synthetic recovery bias (mean) by azimuth and radius')
    ax.set_xticks(np.arange(0, 361, 45))
    fig.tight_layout()
    fig.savefig(outpath, dpi=150)
    plt.close(fig)


def plot_polar_per_radius(radii, az_centers, matrix, outpath):
    n = len(radii)
    ncols = 3
    nrows = int(np.ceil(n / ncols))
    fig = plt.figure(figsize=(4*ncols, 3*nrows))
    for i, r in enumerate(radii):
        ax = fig.add_subplot(nrows, ncols, i+1, projection='polar')
        theta = np.deg2rad(np.append(az_centers, az_centers[0]))
        vals = matrix[i, :]
        vals = np.append(vals, vals[0])
        ax.plot(theta, vals, color='C0')
        ax.fill_between(theta, vals, alpha=0.2, color='C0')
        ax.set_title(f'r = {r} km')
        ax.set_ylim(np.nanmin(matrix) if np.isfinite(np.nanmin(matrix)) else -50, np.nanmax(matrix) if np.isfinite(np.nanmax(matrix)) else 50)
        ax.set_theta_zero_location('N')
        ax.set_theta_direction(-1)
    fig.suptitle('Bias (recovered - true) by azimuth for each radius', fontsize=14)
    fig.tight_layout(rect=[0, 0.03, 1, 0.95])
    fig.savefig(outpath, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--project_folder', required=True)
    parser.add_argument('--flag', type=int, default=5)
    parser.add_argument('--az_bins', type=int, default=36)
    args = parser.parse_args()

    agg = os.path.join(args.project_folder, f'synthetic_range_sweep_flag{args.flag}.csv')
    if not os.path.exists(agg):
        raise FileNotFoundError(agg)

    data = load_data(agg)
    radii, az_centers, matrix, count = aggregate_bins(data, az_bins=args.az_bins)

    out_heat = os.path.join(args.project_folder, f'synthetic_bias_heatmap_flag{args.flag}.png')
    out_pol = os.path.join(args.project_folder, f'synthetic_bias_polar_flag{args.flag}.png')

    plot_heatmap(radii, az_centers, matrix, out_heat)
    print('Wrote heatmap:', out_heat)
    plot_polar_per_radius(radii, az_centers, matrix, out_pol)
    print('Wrote polar plots:', out_pol)


if __name__ == '__main__':
    main()
