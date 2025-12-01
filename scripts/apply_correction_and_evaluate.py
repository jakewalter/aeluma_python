#!/usr/bin/env python3
"""Apply bin-based correction table to aggregated synthetic sweep and evaluate.

Outputs:
 - synthetic_range_sweep_flag{flag}_corrected.csv
 - correction_summary_flag{flag}.csv
 - before_after_scatter_flag{flag}.png
 - per_radius_comparison_flag{flag}.png

Usage:
  python3 scripts/apply_correction_and_evaluate.py --project_folder /scratch2/time/day_volumes --flag 5 --az_bins 36
"""
import argparse
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def load_agg(project_folder, flag):
    f = os.path.join(project_folder, f'synthetic_range_sweep_flag{flag}.csv')
    data = np.loadtxt(f, delimiter=',', skiprows=1)
    return data


def load_correction(project_folder, flag):
    f = os.path.join(project_folder, f'synthetic_correction_table_flag{flag}.csv')
    if not os.path.exists(f):
        raise FileNotFoundError(f)
    arr = np.loadtxt(f, delimiter=',', skiprows=1, ndmin=2)
    # columns: r_true_km,az_center_deg,mean_bias_km,std_bias_km,n_samples
    return arr


def build_lookup(corr_array):
    # key: (r_true, az_center) -> mean_bias
    d = {}
    for r, azc, m, s, n in corr_array:
        d[(int(r), float(azc))] = float(m)
    return d


def az_bin_center(az, az_bins):
    az_edges = np.linspace(0, 360, az_bins + 1)
    inds = np.digitize(az % 360.0, az_edges) - 1
    inds = np.clip(inds, 0, az_bins - 1)
    centers = 0.5 * (az_edges[:-1] + az_edges[1:])
    return centers[inds]


def apply_correction(data, lookup, az_bins):
    # data: columns r_true, az_true, r_rec, bestlat, bestlon
    corrected = []
    for r_true, az_true, r_rec, bestlat, bestlon in data:
        az_center = float(az_bin_center(float(az_true), az_bins))
        key = (int(r_true), float(az_center))
        mean_bias = lookup.get(key, 0.0)
        corrected_rec = float(r_rec) - mean_bias
        corrected.append((int(r_true), float(az_true), float(r_rec), float(corrected_rec), float(bestlat), float(bestlon)))
    return np.array(corrected, dtype=float)


def compute_metrics(original, corrected):
    # original: n x 3 where cols r_true, r_rec? We'll use arrays of shape (n, )
    r_true = original[:, 0]
    r_rec = original[:, 2]
    r_corr = corrected[:, 3]

    before_bias = r_rec - r_true
    after_bias = r_corr - r_true

    def rmse(x):
        return float(np.sqrt(np.mean(x**2)))

    metrics = {
        'n_samples': int(len(r_true)),
        'mean_bias_before': float(np.mean(before_bias)),
        'std_bias_before': float(np.std(before_bias)),
        'rmse_before': rmse(before_bias),
        'mean_bias_after': float(np.mean(after_bias)),
        'std_bias_after': float(np.std(after_bias)),
        'rmse_after': rmse(after_bias)
    }
    # per-radius breakdown
    import collections
    per_radius = collections.OrderedDict()
    uniqr = np.unique(r_true.astype(int))
    for r in uniqr:
        mask = (r_true.astype(int) == int(r))
        bb = before_bias[mask]
        aa = after_bias[mask]
        per_radius[int(r)] = {
            'mean_before': float(np.mean(bb)), 'std_before': float(np.std(bb)), 'n': int(np.sum(mask)),
            'mean_after': float(np.mean(aa)), 'std_after': float(np.std(aa))
        }
    return metrics, per_radius


def save_corrected_csv(project_folder, flag, corrected):
    out = os.path.join(project_folder, f'synthetic_range_sweep_flag{flag}_corrected.csv')
    with open(out, 'w') as fh:
        fh.write('r_true_km,az_true,r_rec_km,r_rec_km_corrected,bestlat,bestlon\n')
        for row in corrected:
            fh.write(f'{int(row[0])},{row[1]:.3f},{row[2]:.6f},{row[3]:.6f},{row[4]:.6f},{row[5]:.6f}\n')
    return out


def save_metrics_csv(project_folder, flag, metrics, per_radius):
    out = os.path.join(project_folder, f'correction_summary_flag{flag}.csv')
    with open(out, 'w') as fh:
        fh.write('key,value\n')
        for k, v in metrics.items():
            fh.write(f'{k},{v}\n')
        fh.write('\nradius,mean_before,std_before,n,mean_after,std_after\n')
        for r, d in per_radius.items():
            fh.write(f'{r},{d["mean_before"]:.6f},{d["std_before"]:.6f},{d["n"]},{d["mean_after"]:.6f},{d["std_after"]:.6f}\n')
    return out


def make_plots(project_folder, flag, original, corrected, per_radius):
    # scatter recovered vs true before/after
    r_true = original[:, 0]
    r_rec = original[:, 2]
    r_corr = corrected[:, 3]

    fig, ax = plt.subplots(figsize=(6,6))
    ax.scatter(r_true, r_rec, alpha=0.3, label='before', s=6)
    ax.scatter(r_true, r_corr, alpha=0.3, label='after', s=6)
    mn = min(r_true.min(), r_rec.min(), r_corr.min())
    mx = max(r_true.max(), r_rec.max(), r_corr.max())
    ax.plot([mn, mx], [mn, mx], 'k--', label='1:1')
    ax.set_xlabel('True radius (km)')
    ax.set_ylabel('Recovered radius (km)')
    ax.set_title('Recovered vs True: before & after correction')
    ax.legend()
    out_scatter = os.path.join(project_folder, f'before_after_scatter_flag{flag}.png')
    fig.tight_layout(); fig.savefig(out_scatter, dpi=150); plt.close(fig)

    # per-radius comparison plot (mean before vs after)
    radii = sorted(per_radius.keys())
    mean_before = [per_radius[r]['mean_before'] for r in radii]
    mean_after = [per_radius[r]['mean_after'] for r in radii]

    fig, ax = plt.subplots(figsize=(8,3))
    ax.plot(radii, mean_before, marker='o', label='mean bias before')
    ax.plot(radii, mean_after, marker='o', label='mean bias after')
    ax.set_xlabel('True radius (km)')
    ax.set_ylabel('Mean bias (km)')
    ax.set_title('Mean bias before vs after correction by radius')
    ax.legend()
    out_pr = os.path.join(project_folder, f'per_radius_comparison_flag{flag}.png')
    fig.tight_layout(); fig.savefig(out_pr, dpi=150); plt.close(fig)

    return out_scatter, out_pr


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--project_folder', required=True)
    parser.add_argument('--flag', type=int, default=5)
    parser.add_argument('--az_bins', type=int, default=36)
    args = parser.parse_args()

    orig = load_agg(args.project_folder, args.flag)
    corr = load_correction(args.project_folder, args.flag)
    lookup = build_lookup(corr)

    corrected = apply_correction(orig, lookup, args.az_bins)
    out_corrected = save_corrected_csv(args.project_folder, args.flag, corrected)

    metrics, per_radius = compute_metrics(orig, corrected)
    out_metrics = save_metrics_csv(args.project_folder, args.flag, metrics, per_radius)

    fig1, fig2 = make_plots(args.project_folder, args.flag, orig, corrected, per_radius)

    print('Wrote corrected CSV:', out_corrected)
    print('Wrote metrics CSV:', out_metrics)
    print('Wrote scatter:', fig1)
    print('Wrote per-radius plot:', fig2)


if __name__ == '__main__':
    main()
