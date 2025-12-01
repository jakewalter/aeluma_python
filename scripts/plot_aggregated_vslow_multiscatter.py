#!/usr/bin/env python3
"""Create a multi-panel summary (scatter/hist) of aggregated_sources_flag5.csv.

Usage: python3 scripts/plot_aggregated_vslow_multiscatter.py /scratch2/time/day_volumes/aggregated_sources_flag5.csv /tmp/aggregated_sources_flag5_multiscatter.png
"""
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def load_csv(fn):
    data = np.genfromtxt(fn, delimiter=',', names=True, dtype=float)
    return data

def main():
    if len(sys.argv) < 3:
        print('Usage: plot_aggregated_vslow_multiscatter.py <input_csv> <output_png>')
        return
    inp = sys.argv[1]
    out = sys.argv[2]
    data = load_csv(inp)
    # columns: lat, lon, emin_ax, emaj_ax, el_ang, vslow, nTri
    vslow = data['vslow']
    emin = data['emin_ax']
    emaj = data['emaj_ax']
    ntri = data['nTri'] if 'nTri' in data.dtype.names else np.full_like(vslow, -1)

    # Compute ratio and safe values
    ratio = np.where((emin > 0), emaj / emin, np.nan)
    valid = np.isfinite(vslow) & (vslow > 0)

    # Create figure
    fig, axs = plt.subplots(2, 3, figsize=(18, 10))

    axs = axs.flatten()
    # scatter vslow vs emaj
    axs[0].scatter(emaj[valid], vslow[valid], s=6, c=ntri[valid], cmap='viridis', alpha=0.6)
    axs[0].set_xlabel('EMaj (km)')
    axs[0].set_ylabel('vslow (s/km)')
    axs[0].set_title('vslow vs EMaj (color=nTri)')

    # scatter vslow vs emin
    axs[1].scatter(emin[valid], vslow[valid], s=6, c=ntri[valid], cmap='plasma', alpha=0.6)
    axs[1].set_xlabel('EMin (km)')
    axs[1].set_ylabel('vslow (s/km)')
    axs[1].set_title('vslow vs EMin (color=nTri)')

    # scatter vslow vs ratio
    axs[2].scatter(ratio[valid], vslow[valid], s=6, c=ntri[valid], cmap='inferno', alpha=0.6)
    axs[2].set_xlabel('EMaj/EMin')
    axs[2].set_ylabel('vslow (s/km)')
    axs[2].set_title('vslow vs EMaj/EMin')

    # scatter vslow vs nTri
    axs[3].scatter(ntri[valid], vslow[valid], s=6, c=emaj[valid], cmap='cividis', alpha=0.6)
    axs[3].set_xlabel('nTri')
    axs[3].set_ylabel('vslow (s/km)')
    axs[3].set_title('vslow vs nTri (color=EMaj)')

    # histogram of vslow (linear)
    axs[4].hist(vslow[valid], bins=100, color='tab:blue', alpha=0.7)
    axs[4].set_xlabel('vslow (s/km)')
    axs[4].set_title('vslow distribution (linear)')

    # histogram of vslow (log scale, positive values)
    axs[5].hist(vslow[valid], bins=np.logspace(np.log10(max(vslow[valid].min(), 1e-6)), np.log10(vslow[valid].max()+1e-6), 100), color='tab:orange', alpha=0.7)
    axs[5].set_xscale('log')
    axs[5].set_xlabel('vslow (s/km) [log scale]')
    axs[5].set_title('vslow distribution (log)')

    plt.tight_layout()
    plt.savefig(out, dpi=200, bbox_inches='tight')
    print(f'Wrote multiscatter plot to {out}')

if __name__ == '__main__':
    main()
