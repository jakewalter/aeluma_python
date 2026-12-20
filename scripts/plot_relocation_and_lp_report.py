#!/usr/bin/env python3
"""
Generate 4 publication-quality figures synthesizing:
  1. Calibration & validation of the 3C Joint P+S+Azimuth relocator vs. Pham (2025)
  2. Before-vs-After relocation map of all 704 Gold-Standard & Offshore Flag 6 events
  3. 3-Component P + S record sections with picks overlaid for showcase PIG/Thwaites/Offshore events
  4. 2020-2021 Continuous Long-Period (0.04-0.15 Hz) Glacial Earthquake Scan vs. Pham (2025) & Flag 6
"""

import argparse
import glob
import math
import os
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.lines import Line2D
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from obspy import read, UTCDateTime
from pyproj import Geod
from scipy.stats import gaussian_kde

warnings.filterwarnings('ignore')

GEOD = Geod(ellps='WGS84')
SUB_N = ['BAUM', 'DRSC', 'EPJZ', 'FRST', 'JULA', 'OKGS', 'WICH']
SUB_S = ['DEEJ', 'ELZA', 'LILA', 'LOUS', 'OTIS', 'SQIG', 'TJTJ']

LANDMARKS = [
    ('Thwaites\nGlacier', -75.55, -106.7, (-6, 6)),
    ('Pine Island\nGlacier', -75.15, -99.6, (8, -4)),
    ('Pine Island\nBay', -74.30, -102.8, (0, 4)),
    ('Thurston\nIsland', -72.10, -99.0, (4, 2)),
    ('Amundsen Sea', -72.25, -109.5, (0, 0)),
    ('Dotson /\nCrosson', -74.85, -112.2, (-6, 0)),
    ('Cosgrove\nIce Shelf', -73.55, -100.2, (8, -2)),
]


def load_stations(project_folder='/scratch2/time/day_volumes'):
    fn = os.path.join(project_folder, '20200904', 'StationLocs_20200904_flag6.txt')
    rows = []
    seen = set()
    with open(fn) as f:
        f.readline()
        for line in f:
            p = line.split()
            if len(p) >= 3 and p[0] not in seen:
                seen.add(p[0])
                rows.append({'station': p[0], 'lat': float(p[1]), 'lon': float(p[2])})
    return pd.DataFrame(rows)


def style_antarctic_ax(ax, proj, cx, cy, hw_km, hh_km, stations_df, array_xy, rings=(150, 300, 500)):
    ax.set_extent([cx - hw_km * 1000, cx + hw_km * 1000, cy - hh_km * 1000, cy + hh_km * 1000], crs=proj)
    ax.add_feature(cfeature.OCEAN.with_scale('50m'), facecolor='#d8eaf6', zorder=0)
    ax.add_feature(cfeature.LAND.with_scale('50m'), facecolor='#eceff1', edgecolor='#607d8b', linewidth=0.5, zorder=1)
    try:
        ax.add_feature(cfeature.NaturalEarthFeature('physical', 'antarctic_ice_shelves_polys', '50m',
                                                    facecolor='#ffffff', edgecolor='#90a4ae', linewidth=0.5), zorder=2)
    except Exception:
        pass
    ax.add_feature(cfeature.COASTLINE.with_scale('50m'), edgecolor='#455a64', linewidth=0.7, zorder=3)
    gl = ax.gridlines(draw_labels=True, dms=False, x_inline=False, y_inline=False,
                      color='#78909c', linestyle=':', linewidth=0.6, alpha=0.35, zorder=4)
    gl.top_labels = False
    gl.right_labels = False
    gl.xlabel_style = {'size': 8.5, 'color': '#37474f'}
    gl.ylabel_style = {'size': 8.5, 'color': '#37474f'}

    theta = np.linspace(0, 2 * np.pi, 360)
    for r_km in rings:
        rx = array_xy[0] + r_km * 1000 * np.cos(theta)
        ry = array_xy[1] + r_km * 1000 * np.sin(theta)
        ax.plot(rx, ry, color='#546e7a', linestyle='--', linewidth=0.7, alpha=0.5, zorder=4)

    for name, llat, llon, (dx, dy) in LANDMARKS:
        px, py = proj.transform_point(llon, llat, ccrs.PlateCarree())
        if (cx - hw_km * 940 < px < cx + hw_km * 940) and (cy - hh_km * 940 < py < cy + hh_km * 940):
            ax.annotate(name, xy=(px, py), xytext=(dx, dy), textcoords='offset points',
                        fontsize=7.5, fontweight='semibold', color='#263238', ha='center', va='center',
                        bbox=dict(boxstyle='round,pad=0.14', facecolor='white', edgecolor='none', alpha=0.6), zorder=9)

    ax.scatter(stations_df['lon'], stations_df['lat'], marker='^', s=34,
               facecolor='#00e5ff', edgecolor='black', linewidth=0.8,
               transform=ccrs.PlateCarree(), zorder=14)


def plot_01_benchmark(bench_df, cal_df, pham_df, f6_df, stations_df, proj, array_xy, out_path):
    """Plot 1: Pham (2025) Calibration & Blind Relocation Validation."""
    fig = plt.figure(figsize=(18.2, 6.8), dpi=220)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.25, 0.95, 0.85], wspace=0.26)

    # Panel A: Map of Matched Events (AELUMA -> Relocated -> Pham Truth)
    ax1 = fig.add_subplot(gs[0, 0], projection=proj)
    style_antarctic_ax(ax1, proj, array_xy[0] - 20_000, array_xy[1] + 150_000, 390, 380,
                       stations_df, array_xy, rings=(100, 200, 350))

    # Plot all 48 blindly relocated Pham events + Pham truth
    ok = bench_df[bench_df['reloc_ok'] == True].copy()
    ax1.scatter(ok['true_lon'], ok['true_lat'], marker='*', s=95, facecolor='#ffd600', edgecolor='#3e2723',
                linewidth=0.6, transform=ccrs.PlateCarree(), zorder=11, label=f'Phạm (2025) Truth (n={len(ok)})')
    ax1.scatter(ok['reloc_lon'], ok['reloc_lat'], marker='o', s=32, facecolor='#00897b', edgecolor='white',
                linewidth=0.45, alpha=0.88, transform=ccrs.PlateCarree(), zorder=10, label='3C Joint P+S Relocated')

    # Draw arrows for the directly matched Flag 6 events: AELUMA (red square) -> Relocated (teal) -> Pham (gold star)
    f6_dt = pd.to_datetime(f6_df['datetime'])
    f6_arr = f6_dt + pd.to_timedelta(np.where((f6_df['Vslow'] > 0) & (f6_df['Vslow'] < 1.5),
                                              f6_df['minR_km'] * f6_df['Vslow'], 0.0), unit='s')
    f6_ts = f6_dt.astype('int64').to_numpy() / 1e9
    f6_ats = f6_arr.astype('int64').to_numpy() / 1e9

    matched_errs_ael, matched_errs_rel = [], []
    for _, r in ok.iterrows():
        prow = pham_df[pham_df['evcode'] == r['evcode']]
        if len(prow) == 0:
            continue
        pt = pd.to_datetime(prow.iloc[0]['relocated_time'], utc=True).tz_localize(None).timestamp()
        _, _, dm = GEOD.inv(-101.9, -76.93, r['true_lon'], r['true_lat'])
        p_arr = pt + abs(dm) / 1000.0 / 3.0
        dmin = np.minimum(np.abs(f6_ts - pt), np.abs(f6_ats - p_arr))
        k = int(np.argmin(dmin))
        if dmin[k] <= 60.0:
            fr = f6_df.iloc[k]
            _, _, ea = GEOD.inv(r['true_lon'], r['true_lat'], fr['lon'], fr['lat'])
            matched_errs_ael.append(abs(ea) / 1000.0)
            matched_errs_rel.append(float(r['dist_err_km']))
            # Draw AELUMA -> Pham dashed red line, Relocated -> Pham solid teal line
            p_ael = proj.transform_point(fr['lon'], fr['lat'], ccrs.PlateCarree())
            p_rel = proj.transform_point(r['reloc_lon'], r['reloc_lat'], ccrs.PlateCarree())
            p_tru = proj.transform_point(r['true_lon'], r['true_lat'], ccrs.PlateCarree())
            ax1.plot([p_ael[0], p_tru[0]], [p_ael[1], p_tru[1]], color='#e53935', linestyle='--', lw=1.0, alpha=0.7, zorder=7)
            ax1.plot([p_rel[0], p_tru[0]], [p_rel[1], p_tru[1]], color='#00695c', linestyle='-', lw=1.1, alpha=0.85, zorder=8)
            ax1.scatter([p_ael[0]], [p_ael[1]], marker='s', s=42, facecolor='#e53935', edgecolor='white', lw=0.5, zorder=9)

    handles = [
        Line2D([0], [0], marker='*', color='w', markerfacecolor='#ffd600', markeredgecolor='#3e2723', markersize=11, label=f'Phạm (2025) Truth (n={len(ok)})'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='#00897b', markeredgecolor='white', markersize=7, label='3C Joint P+S Relocated'),
        Line2D([0], [0], marker='s', color='w', markerfacecolor='#e53935', markeredgecolor='white', markersize=7, label=f'Original AELUMA (n={len(matched_errs_ael)} matched)'),
        Line2D([0], [0], marker='^', color='w', markerfacecolor='#00e5ff', markeredgecolor='black', markersize=7, label='TIME Array (14 stations)'),
    ]
    leg = ax1.legend(handles=handles, loc='lower left', fontsize=8, framealpha=0.95)
    leg.set_zorder(25)
    ax1.set_title('A. Blind Validation on Phạm (2025) Events\nRed dashed = AELUMA error | Teal = Joint P+S', fontsize=10.5, fontweight='bold')

    # Panel B: S-P vs Distance Calibration Curve
    ax2 = fig.add_subplot(gs[0, 1])
    for grp, dcol, col, mk, lbl in [('N', 'dN_km', '#1565c0', 'o', 'Subarray N (d ≈ 152 km)'),
                                     ('S', 'dS_km', '#ef6c00', '^', 'Subarray S (d ≈ 257 km)')]:
        sub = cal_df[cal_df[f'tp_{grp}'].notna() & cal_df[f'ts_{grp}'].notna() &
                     (cal_df[f'snr_p_{grp}'] >= 4.0) & (cal_df[f'snr_s_{grp}'] >= 4.0)].copy()
        sub['sp'] = sub[f'ts_{grp}'] - sub[f'tp_{grp}']
        sub = sub[(sub['sp'] > 5) & (sub['sp'] < 60)]
        ax2.scatter(sub[dcol], sub['sp'], c=col, marker=mk, s=42, alpha=0.82, edgecolors='white', lw=0.4, label=f'{lbl} (n={len(sub)})')

    r_line = np.linspace(0, 340, 100)
    ax2.plot(r_line, 0.129 * r_line, color='#263238', lw=2.0, linestyle='-',
             label='Calibrated Crustal Model\n(S−P)/R = 0.129 s/km (Vp=5.75, Vs=3.28)')
    ax2.fill_between(r_line, 0.115 * r_line, 0.143 * r_line, color='#90a4ae', alpha=0.18)
    ax2.set_xlim(40, 330)
    ax2.set_ylim(5, 48)
    ax2.set_xlabel('True Distance to Sub-array  R (km)', fontsize=10)
    ax2.set_ylabel('Measured  S − P  Interval (s)', fontsize=10)
    ax2.set_title('B. Empirical S − P Calibration\nSubN & SubS agree to 2% across 105 km', fontsize=10.5, fontweight='bold')
    ax2.grid(True, linestyle=':', alpha=0.5)
    ax2.legend(loc='upper left', fontsize=8.2, framealpha=0.92)

    # Panel C: Error Reduction Summary
    ax3 = fig.add_subplot(gs[0, 2])
    bp_data = [matched_errs_ael, matched_errs_rel, ok['dist_err_km'].dropna().to_numpy()]
    bp_labels = [f'AELUMA\nOrig.\n(n={len(matched_errs_ael)})',
                 f'Joint P+S\nMatched\n(n={len(matched_errs_rel)})',
                 f'Joint P+S\nAll Blind\n(n={len(ok)})']
    bp = ax3.boxplot(bp_data, labels=bp_labels, patch_artist=True, widths=0.52,
                     medianprops=dict(color='black', lw=2.0), showfliers=False)
    for patch, col in zip(bp['boxes'], ['#ef5350', '#26a69a', '#42a5f5']):
        patch.set_facecolor(col)
        patch.set_alpha(0.82)
    for i, vals in enumerate(bp_data, start=1):
        med = float(np.median(vals)) if len(vals) else 0
        ax3.text(i, med + 8, f'med:\n{med:.0f} km', ha='center', va='bottom', fontsize=8.5, fontweight='bold', color='#1a1a1a')
    ax3.set_ylabel('Epicentral Error vs. Phạm (2025) Truth (km)', fontsize=10)
    ax3.set_ylim(0, max(280, max(matched_errs_ael) * 1.12 if matched_errs_ael else 280))
    ratio_drop = (float(np.median(matched_errs_ael)) / max(float(np.median(matched_errs_rel)), 1e-6)) if matched_errs_rel else 1.0
    ax3.set_title(f'C. Location Error Reduction\n{ratio_drop:.1f}× median drop on matched events', fontsize=10.5, fontweight='bold')
    ax3.grid(True, axis='y', linestyle=':', alpha=0.5)

    fig.suptitle('3-Component Joint P + S + Azimuth Relocator: Calibration & Validation vs. Phạm (2025)',
                 fontsize=13.5, fontweight='bold', y=1.01)
    plt.savefig(out_path, dpi=220, bbox_inches='tight', facecolor='white')
    plt.close(fig)


def plot_02_before_after(rel_df, pham_df, stations_df, proj, array_xy, out_path):
    """Plot 2: Before-vs-After Relocation Map of 704 Gold-Standard + Offshore Flag 6 events."""
    fig = plt.figure(figsize=(17.6, 8.4), dpi=220)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.0], wspace=0.14)
    ax1 = fig.add_subplot(gs[0, 0], projection=proj)
    ax2 = fig.add_subplot(gs[0, 1], projection=proj)

    cx, cy, hw, hh = array_xy[0], array_xy[1] + 135_000, 620, 600
    style_antarctic_ax(ax1, proj, cx, cy, hw, hh, stations_df, array_xy, rings=(150, 300, 500))
    style_antarctic_ax(ax2, proj, cx, cy, hw, hh, stations_df, array_xy, rings=(150, 300, 500))

    well = rel_df[(rel_df['reloc_ok'] == True) & (rel_df['n_constraints'] >= 3) & (rel_df['reloc_err_km'] <= 95.0)].copy()
    orig_on = well[well['orig_lat'] <= -74.5]
    orig_off = well[well['orig_lat'] > -74.5]

    # Offshore reference line
    lons_ref = np.linspace(-135, -75, 200)
    lats_ref = np.full_like(lons_ref, -74.5)
    for ax in (ax1, ax2):
        ax.plot(lons_ref, lats_ref, color='#00695c', linestyle='-.', lw=1.0, alpha=0.75,
                transform=ccrs.PlateCarree(), zorder=5)

    # Panel A: BEFORE (AELUMA Azimuth-Only)
    ax1.scatter(orig_on['orig_lon'], orig_on['orig_lat'], s=22, facecolor='#1e88e5', edgecolor='#0d47a1',
                lw=0.35, alpha=0.78, transform=ccrs.PlateCarree(), zorder=7,
                label=f'Originally Onshore Gold-Std (n={len(orig_on)})')
    ax1.scatter(orig_off['orig_lon'], orig_off['orig_lat'], s=26, facecolor='#ff7043', edgecolor='#bf360c',
                lw=0.45, alpha=0.88, transform=ccrs.PlateCarree(), zorder=8,
                label=f'Originally "Offshore" Lat>-74.5° (n={len(orig_off)})')

    # Overlay Pham (2025) PIG & Thwaites full 2010-2023 cluster footprints
    pham_pt = pham_df[pham_df['location_cluster'].isin(['Thwaites', 'Pine Island'])]
    for ax in (ax1, ax2):
        ax.scatter(pham_pt['relocated_longitude'], pham_pt['relocated_latitude'], marker='*', s=36,
                   facecolor='#ffd600', edgecolor='#4e342e', lw=0.35, alpha=0.72,
                   transform=ccrs.PlateCarree(), zorder=11, label=f'Phạm (2025) PIG+Thwaites (n={len(pham_pt)})')

    # Panel B: AFTER (3C Joint P+S+Azimuth Relocated)
    # Add subtle KDE contours of ALL relocated events to show sharpened clusters
    pts = proj.transform_points(ccrs.PlateCarree(), well['reloc_lon'].to_numpy(), well['reloc_lat'].to_numpy())
    xs, ys = pts[:, 0], pts[:, 1]
    in_b = (xs > cx - hw * 1000) & (xs < cx + hw * 1000) & (ys > cy - hh * 1000) & (ys < cy + hh * 1000)
    if in_b.sum() >= 30:
        gx = np.linspace(cx - hw * 1000, cx + hw * 1000, 180)
        gy = np.linspace(cy - hh * 1000, cy + hh * 1000, 180)
        GX, GY = np.meshgrid(gx, gy)
        kde = gaussian_kde(np.vstack([xs[in_b] / 1000.0, ys[in_b] / 1000.0]), bw_method=0.16)
        Z = kde(np.vstack([GX.ravel() / 1000.0, GY.ravel() / 1000.0])).reshape(GX.shape)
        lvls = np.linspace(np.percentile(Z[Z > 0], 60), np.percentile(Z[Z > 0], 99.5), 7)
        ax2.contour(GX, GY, Z, levels=lvls, colors='#263238', linewidths=0.7, alpha=0.55, zorder=6)

    ax2.scatter(orig_on['reloc_lon'], orig_on['reloc_lat'], s=22, facecolor='#1e88e5', edgecolor='#0d47a1',
                lw=0.35, alpha=0.75, transform=ccrs.PlateCarree(), zorder=7)
    ax2.scatter(orig_off['reloc_lon'], orig_off['reloc_lat'], s=28, facecolor='#ff7043', edgecolor='#bf360c',
                lw=0.45, alpha=0.90, transform=ccrs.PlateCarree(), zorder=9)

    n_stay = int((orig_off['reloc_lat'] > -74.5).sum())
    n_deep = int((orig_off['reloc_lat'] > -73.5).sum())
    n_collapse = int((orig_off['reloc_lat'] <= -74.5).sum())

    ax1.set_title(f'A. BEFORE: Original AELUMA Azimuth-Only Locations (n={len(well)})\n'
                  f'Thwaites pulled inward to SubN | Pine Island / Offshore flung to ~500 km',
                  fontsize=10.5, fontweight='bold', pad=10)
    ax2.set_title(f'B. AFTER: 3C Joint P + S + Azimuth Relocated (n={len(well)})\n'
                  f'Orig. "Offshore": {n_collapse} ({100*n_collapse/max(len(orig_off),1):.0f}%) snapped south ≤-74.5° | '
                  f'{n_stay} stay >-74.5° ({n_deep} >-73.5°)',
                  fontsize=10.5, fontweight='bold', pad=10)

    leg1 = ax1.legend(loc='lower left', fontsize=8.3, framealpha=0.95)
    leg1.set_zorder(25)
    # Add color-key note on Panel B
    handles2 = [
        Line2D([0], [0], marker='o', color='w', markerfacecolor='#1e88e5', markeredgecolor='#0d47a1', markersize=7, label='Relocated (originally Onshore Gold-Std)'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='#ff7043', markeredgecolor='#bf360c', markersize=7, label='Relocated (originally "Offshore" Lat>-74.5°)'),
        Line2D([0], [0], marker='*', color='w', markerfacecolor='#ffd600', markeredgecolor='#4e342e', markersize=9, label='Phạm (2025) PIG & Thwaites Catalog'),
        Line2D([0], [0], color='#263238', lw=1.0, label='Relocated Event Density Contours'),
    ]
    leg2 = ax2.legend(handles=handles2, loc='lower left', fontsize=8.3, framealpha=0.95)
    leg2.set_zorder(25)

    fig.suptitle('Impact of 3-Component Joint P + S Relocation on Pine Island, Thwaites, & "Offshore" Clusters',
                 fontsize=13.5, fontweight='bold', y=0.98)
    plt.savefig(out_path, dpi=220, bbox_inches='tight', facecolor='white')
    plt.close(fig)


def plot_03_record_sections(rel_df, project_folder, out_path):
    """Plot 3: 3-Component P (3-10 Hz HHZ) + S (1-4 Hz HH1/HH2) Record Sections for 3 showcase events."""
    # Pick 3 crystal-clear showcase events: (1) Matched Pham Thwaites 2020-02-12, (2) Top PIG, (3) Top Orig-Offshore
    cases = []
    # 1) 2020-02-12 05:03 matched Pham Thwaites
    c1 = rel_df[(rel_df['date_str'].astype(str) == '20200212') & (rel_df['datetime'].astype(str).str.contains('05:0'))]
    if len(c1):
        cases.append(('A. Matched Phạm (2025) Thwaites Glacial EQ (Ms 2.68)', c1.iloc[0]))
    # 2) Top PIG event with strong P & S on both subarrays
    c2 = rel_df[(rel_df['reloc_ok'] == True) & (rel_df['orig_lat'] <= -74.5) & (rel_df['orig_lon'] > -102.5) &
                (rel_df['snr_p_N'] >= 8) & (rel_df['snr_s_N'] >= 15) & (rel_df['sp_S'].notna())].sort_values('snr_p_N', ascending=False)
    if len(c2):
        cases.append(('B. Pine Island Glacier Gold-Standard Event', c2.iloc[0]))
    # 3) Top Originally-Offshore event with strong P & S
    c3 = rel_df[(rel_df['reloc_ok'] == True) & (rel_df['orig_lat'] > -74.5) &
                (rel_df['snr_p_N'] >= 6) & (rel_df['snr_s_N'] >= 15)].sort_values(['snr_p_N', 'snr_s_N'], ascending=False)
    if len(c3):
        cases.append(('C. Originally "Offshore" (~500 km) Event Relocated by S−P', c3.iloc[0]))

    fig, axes = plt.subplots(len(cases), 1, figsize=(15.5, 4.1 * len(cases)), dpi=220)
    if len(cases) == 1:
        axes = [axes]
    plt.subplots_adjust(hspace=0.42)

    for ax, (title, row) in zip(axes, cases):
        t_anc = UTCDateTime(row['t_anchor'])
        t_start = t_anc - 150.0
        t_end = t_anc + 130.0
        dstr = str(row['date_str'])
        folder = os.path.join(project_folder, dstr)

        # Plot 4 traces stacked vertically: SubN HHZ (3-10 Hz P), SubN HH1/HH2 (1-4 Hz S),
        # SubS HHZ (3-10 Hz P), SubS HH1/HH2 (1-4 Hz S)
        y_offsets = [3.0, 2.0, 1.0, 0.0]
        labels = []
        colors = ['#1565c0', '#00897b', '#6a1b9a', '#ef6c00']
        specs = [
            ('BAUM', 'HHZ', 3.0, 10.0, 'SubN (BAUM) HHZ 3–10 Hz [P]'),
            ('BAUM', 'HH1', 1.0, 4.0,  'SubN (BAUM) HH1 1–4 Hz [S/Surf]'),
            ('LILA', 'HHZ', 3.0, 10.0, 'SubS (LILA) HHZ 3–10 Hz [P]'),
            ('LILA', 'HH1', 1.0, 4.0,  'SubS (LILA) HH1 1–4 Hz [S/Surf]'),
        ]
        # Center x-axis around SubN S onset (ts_N)
        t_ref = float(row['ts_N']) if np.isfinite(row['ts_N']) else 150.0
        for y0, col, (sta, cha, f1, f2, lbl) in zip(y_offsets, colors, specs):
            m = glob.glob(os.path.join(folder, f'2E.{sta}..{cha}__*.mseed'))
            if not m:
                # fallback station in subarray
                alt = 'FRST' if sta == 'BAUM' else 'LOUS'
                m = glob.glob(os.path.join(folder, f'2E.{alt}..{cha}__*.mseed'))
                lbl = lbl.replace(sta, alt)
            labels.append(lbl)
            if not m:
                continue
            st = read(m[0], starttime=t_start, endtime=t_end).merge(fill_value=0)
            tr = st[0].copy()
            tr.data = tr.data.astype(np.float64)
            tr.trim(t_start, t_end, pad=True, fill_value=0.0)
            tr.detrend('demean'); tr.taper(0.03)
            if tr.stats.sampling_rate >= 150.0:
                tr.decimate(4, no_filter=False)
            tr.filter('bandpass', freqmin=f1, freqmax=f2, corners=4, zerophase=True)
            t_axis = np.arange(len(tr.data)) / tr.stats.sampling_rate - t_ref
            # Normalize within [-55, +65]s window
            vis = (t_axis >= -55) & (t_axis <= 65)
            d = tr.data / (np.max(np.abs(tr.data[vis])) + 1e-12) * 0.42
            ax.plot(t_axis[vis], d[vis] + y0, color=col, lw=0.75, alpha=0.92)

        # Draw picked P & S markers
        if np.isfinite(row['tp_N']):
            ax.vlines(row['tp_N'] - t_ref, 2.55, 3.45, color='#d50000', lw=2.0, linestyle='-', zorder=10)
            ax.text(row['tp_N'] - t_ref - 0.8, 3.38, f"P_N", color='#d50000', fontsize=8.5, fontweight='bold', ha='right')
        if np.isfinite(row['ts_N']):
            ax.vlines(0.0, 1.55, 2.45, color='#004d40', lw=2.0, linestyle='-', zorder=10)
            ax.text(0.8, 2.38, f"S_N (S−P={row['sp_N']:.1f}s)" if np.isfinite(row['sp_N']) else "S_N",
                    color='#004d40', fontsize=8.5, fontweight='bold', ha='left')
        if np.isfinite(row['tp_S']):
            ax.vlines(row['tp_S'] - t_ref, 0.55, 1.45, color='#d50000', lw=2.0, linestyle='--', zorder=10)
            ax.text(row['tp_S'] - t_ref - 0.8, 1.38, f"P_S", color='#d50000', fontsize=8.5, fontweight='bold', ha='right')
        if np.isfinite(row['ts_S']):
            dt_s_plot = row['ts_S'] - t_ref
            ax.vlines(dt_s_plot, -0.45, 0.45, color='#e65100', lw=2.0, linestyle='--', zorder=10)
            ax.text(dt_s_plot + 0.8, 0.36, f"S_S (Δt_S={row['dt_S_obs']:+.1f}s)",
                    color='#e65100', fontsize=8.5, fontweight='bold', ha='left')

        ax.set_yticks(y_offsets)
        ax.set_yticklabels(labels, fontsize=8.8, fontweight='semibold')
        ax.set_xlim(-50, 62)
        ax.set_ylim(-0.55, 3.60)
        ax.grid(True, axis='x', linestyle=':', alpha=0.5)
        ax.set_title(
            f"{title}  —  {row['datetime']}\n"
            f"Orig AELUMA: ({row['orig_lat']:.2f}, {row['orig_lon']:.2f}, minR={row['orig_minR_km']:.0f} km)  →  "
            f"Relocated: ({row['reloc_lat']:.2f}, {row['reloc_lon']:.2f}, dN={row['reloc_dN_km']:.0f} km, ±{row['reloc_err_km']:.0f} km)",
            fontsize=10.2, fontweight='bold'
        )
    axes[-1].set_xlabel('Time Relative to SubN S/Surface Onset (seconds)', fontsize=10.5)
    fig.suptitle('3-Component Waveform Verification: Direct High-Frequency P (3–10 Hz) & Horizontal S/Surface (1–4 Hz) Picks',
                 fontsize=13, fontweight='bold', y=0.98)
    plt.savefig(out_path, dpi=220, bbox_inches='tight', facecolor='white')
    plt.close(fig)


def plot_04_lp_scan(lp_df, pham_df, out_path):
    """Plot 4: 2020-2021 Long-Period (0.04-0.15 Hz) Glacial Earthquake Scan Dashboard."""
    fig = plt.figure(figsize=(17.2, 11.8), dpi=220)
    gs = fig.add_gridspec(2, 2, hspace=0.38, wspace=0.28, top=0.87)

    pham = pham_df.copy()
    pham['dt'] = pd.to_datetime(pham['relocated_time'], utc=True).dt.tz_localize(None)
    p_win = pham[(pham['dt'] >= '2019-12-30') & (pham['dt'] <= '2021-12-26')].copy()

    lp = lp_df.copy()
    lp['dt'] = pd.to_datetime(lp['datetime'], format='mixed')
    cands = lp[lp['is_glacial_eq_candidate'] == True].copy()
    usgs_lp = lp[lp['usgs_match'] == True].copy()

    # Panel A: Monthly Timeline (2020-01 to 2021-12): Pham (2025) vs TIME LP Glacial EQ Candidates
    ax1 = fig.add_subplot(gs[0, 0])
    months = pd.period_range('2020-01', '2021-12', freq='M')
    x = np.arange(len(months))
    p_cnt = [int((p_win['dt'].dt.to_period('M') == m).sum()) for m in months]
    c_all = [int((cands['dt'].dt.to_period('M') == m).sum()) for m in months]
    c_new = [int(((cands['dt'].dt.to_period('M') == m) & (~cands['pham_match'])).sum()) for m in months]

    w = 0.40
    ax1.bar(x - w / 2, p_cnt, width=w, color='#ffd600', edgecolor='#5d4037', lw=0.6,
            label=f'Phạm (2025) Catalog (n={len(p_win)}: 50 in 2020, 5 in 2021)')
    ax1.bar(x + w / 2, c_all, width=w, color='#00897b', edgecolor='#004d40', lw=0.6, alpha=0.88,
            label=f'TIME LP 0.04–0.15 Hz Candidates (n={len(cands)}: {sum(c_all[:12])} in 2020, {sum(c_all[12:])} in 2021)')
    ymax_a = max(max(p_cnt), max(c_all), 5)
    ax1.set_ylim(0, ymax_a * 1.32)
    ax1.axvline(11.5, color='#37474f', linestyle='--', lw=1.2, alpha=0.7)
    ax1.text(2.5, ymax_a * 1.03, '2020', ha='center', fontsize=10, fontweight='bold', color='#455a64')
    ax1.text(14.5, ymax_a * 1.03, '2021', ha='center', fontsize=10, fontweight='bold', color='#455a64')
    ax1.set_xticks(x[::2])
    ax1.set_xticklabels([str(m) for m in months[::2]], rotation=30, ha='right', fontsize=8.5)
    ax1.set_ylabel('Events / Month', fontsize=10)
    ax1.set_title('A. Monthly Long-Period Glacial EQ Detections (2020–2021)', fontsize=11, fontweight='bold')
    ax1.grid(True, axis='y', linestyle=':', alpha=0.5)
    ax1.legend(loc='upper right', fontsize=8.2, framealpha=0.92)

    # Panel B: Polar Back-Azimuth vs Phase Velocity of LP Detections
    ax2 = fig.add_subplot(gs[0, 1], projection='polar')
    ax2.set_theta_zero_location('N')
    ax2.set_theta_direction(-1)
    ax2.set_rlim(1.5, 6.0)
    ax2.set_rticks([2.0, 3.0, 4.0, 5.0])
    ax2.set_yticklabels(['2 km/s', '3 km/s', '4 km/s', '5 km/s'], fontsize=8, color='#455a64')
    if len(usgs_lp):
        u_v = np.clip(usgs_lp['vel_lp_km_s'].to_numpy(), 1.6, 5.8)
        ax2.scatter(np.radians(usgs_lp['baz_lp']), u_v, marker='*', s=28, facecolor='#e53935',
                    edgecolor='none', alpha=0.45, zorder=3, label=f'USGS Teleseisms (n={len(usgs_lp)})')
    if len(cands):
        sc = ax2.scatter(np.radians(cands['baz_lp']), cands['vel_lp_km_s'],
                         c=np.clip(cands['amp_ratio_N_over_S'], 1.0, 4.0), cmap='viridis',
                         s=36, edgecolor='#1a1a1a', lw=0.4, alpha=0.88, zorder=6,
                         label=f'Regional LP Glacial-EQ Cands (n={len(cands)})')
        cb = fig.colorbar(sc, ax=ax2, fraction=0.055, pad=0.10)
        cb.set_label('SubN / SubS Amp Ratio', fontsize=8.5)
    # Mark Pham-matched LP events
    p_hit = lp[lp['pham_match'] == True]
    if len(p_hit):
        ax2.scatter(np.radians(p_hit['baz_lp']), np.clip(p_hit['vel_lp_km_s'], 1.6, 5.8),
                    marker='o', s=85, facecolor='none', edgecolor='#ffd600', lw=1.6, zorder=8,
                    label=f'Phạm (2025) Recovered (n={len(p_hit)})')
    ax2.set_title('B. 14-Station LP Beamforming: Back-Azimuth vs. Phase Velocity', fontsize=11, fontweight='bold', pad=10)
    ax2.legend(loc='lower left', bbox_to_anchor=(-0.22, -0.14), fontsize=8, framealpha=0.92)

    # Panel C: Spectral Regime Classification (LP SNR vs HF SNR)
    ax3 = fig.add_subplot(gs[1, 0])
    if len(cands):
        p_c = cands[cands['pham_match'] == True]
        f6_c = cands[(~cands['pham_match']) & (cands['flag6_match'] == True)]
        pure_c = cands[(~cands['pham_match']) & (~cands['flag6_match'])]
        ax3.scatter(pure_c['snr_hf_N'], pure_c['snr_lp_N'], s=34, facecolor='#00897b', edgecolor='white', lw=0.4,
                    alpha=0.85, label=f'NEW LP-Only / Uncataloged (n={len(pure_c)})', zorder=5)
        ax3.scatter(f6_c['snr_hf_N'], f6_c['snr_lp_N'], s=36, facecolor='#1e88e5', edgecolor='white', lw=0.4,
                    alpha=0.88, label=f'Hybrid LP + Flag 6 (n={len(f6_c)})', zorder=6)
        ax3.scatter(p_c['snr_hf_N'], p_c['snr_lp_N'], marker='*', s=110, facecolor='#ffd600', edgecolor='#3e2723', lw=0.6,
                    alpha=0.95, label=f'Matched Phạm (2025) (n={len(p_c)})', zorder=8)
    ax3.set_xscale('log')
    ax3.set_yscale('log')
    ax3.set_ylim(3.6, 52.0)
    ax3.axvline(5.0, color='#546e7a', linestyle='--', lw=0.9, alpha=0.7)
    ax3.text(1.75, 44.0, 'Pure Long-Period\nGlacial Earthquakes\n(Weak 1–4 Hz)', fontsize=8.5, fontweight='bold', color='#004d40', ha='center', va='top')
    ax3.text(30.0, 44.0, 'Hybrid Broadband\n(Strong LP + HF)', fontsize=8.5, fontweight='bold', color='#0d47a1', ha='center', va='top')
    ax3.set_xlabel('Concurrent High-Frequency SNR  (1–4 Hz, SubN)', fontsize=10)
    ax3.set_ylabel('Long-Period Rayleigh SNR  (0.04–0.15 Hz, SubN)', fontsize=10)
    ax3.set_title('C. Spectral Classification: Pure LP Glacial Quakes vs. Hybrid Events', fontsize=11, fontweight='bold')
    ax3.grid(True, which='both', linestyle=':', alpha=0.45)
    ax3.legend(loc='lower right', fontsize=8.3, framealpha=0.93)

    # Panel D: Catalog Cross-Comparison Bar Chart
    ax4 = fig.add_subplot(gs[1, 1])
    cats = [
        'Phạm (2025)\nin 2020–2021',
        'TIME LP Scan\nCandidates',
        'TIME LP in\n2021 Alone',
        'Phạm Recovered\nby TIME LP',
        'LP + Flag 6\nHybrid Overlap',
        'NEW LP-Only\n(Not Phạm/F6)',
    ]
    vals = [
        len(p_win),
        len(cands),
        int(cands['date_str'].astype(str).str.startswith('2021').sum()),
        int(lp['pham_match'].sum()),
        int(cands['flag6_match'].sum()),
        int((~cands['pham_match'] & ~cands['flag6_match']).sum()),
    ]
    cols = ['#ffd600', '#00897b', '#26a69a', '#fb8c00', '#1e88e5', '#7b1fa2']
    y_p = np.arange(len(cats))[::-1]
    bars = ax4.barh(y_p, vals, color=cols, edgecolor='#263238', lw=0.6, alpha=0.9)
    ax4.set_yticks(y_p)
    ax4.set_yticklabels(cats, fontsize=9)
    ax4.set_xlabel('Event Count', fontsize=10)
    ax4.set_xlim(0, max(vals + [10]) * 1.25)
    ax4.set_title('D. 2020–2021 Long-Period Catalog Overlap Summary', fontsize=11, fontweight='bold')
    ax4.grid(True, axis='x', linestyle=':', alpha=0.5)
    for bar, v in zip(bars, vals):
        ax4.text(v + max(vals + [10]) * 0.02, bar.get_y() + bar.get_height() / 2, f'{v}',
                 va='center', ha='left', fontsize=9.5, fontweight='bold', color='#263238')

    fig.suptitle('Continuous Long-Period (0.04–0.15 Hz) Glacial Earthquake Scan on TIME (2020–2021)',
                 fontsize=13.5, fontweight='bold', y=0.965)
    plt.savefig(out_path, dpi=220, bbox_inches='tight', facecolor='white')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--project_folder', default='/scratch2/time/day_volumes')
    parser.add_argument('--pham_csv', default='/home/jwalter/.gemini/antigravity/brain/8df1323d-0ddd-4e1e-8ce3-6fa1419b7500/scratch/pham2025/TableS1.csv')
    parser.add_argument('--cal_csv', default='/home/jwalter/.gemini/antigravity/brain/8df1323d-0ddd-4e1e-8ce3-6fa1419b7500/scratch/pham2025/pham_time_calibration.csv')
    parser.add_argument('--bench_csv', default='/home/jwalter/.gemini/antigravity/brain/8df1323d-0ddd-4e1e-8ce3-6fa1419b7500/scratch/pham2025/pham_reloc_benchmark.csv')
    parser.add_argument('--reloc_csv', default='/scratch2/time/day_volumes/flag6_relocated_ps_catalog.csv')
    parser.add_argument('--flag6_csv', default='/scratch2/time/day_volumes/flag6_rerun_high_confidence_catalog.csv')
    parser.add_argument('--lp_csv', default='/scratch2/time/day_volumes/longperiod_glacial_eq_scan_2020_2021.csv')
    parser.add_argument('--output_dir', default='/home/jwalter/aeluma_python/plots_reloc_and_lp')
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    stations_df = load_stations(args.project_folder)
    array_lat = float(stations_df['lat'].mean())
    array_lon = float(stations_df['lon'].mean())
    proj = ccrs.SouthPolarStereo(central_longitude=array_lon)
    array_xy = proj.transform_point(array_lon, array_lat, ccrs.PlateCarree())

    pham_df = pd.read_csv(args.pham_csv)
    cal_df = pd.read_csv(args.cal_csv)
    bench_df = pd.read_csv(args.bench_csv)
    rel_df = pd.read_csv(args.reloc_csv)
    f6_df = pd.read_csv(args.flag6_csv)
    lp_df = pd.read_csv(args.lp_csv)

    print("Generating 01_pham_benchmark_calibration.png...")
    plot_01_benchmark(bench_df, cal_df, pham_df, f6_df, stations_df, proj, array_xy,
                      os.path.join(args.output_dir, '01_pham_benchmark_calibration.png'))
    print("Generating 02_before_after_relocation_map.png...")
    plot_02_before_after(rel_df, pham_df, stations_df, proj, array_xy,
                         os.path.join(args.output_dir, '02_before_after_relocation_map.png'))
    print("Generating 03_3c_ps_record_sections.png...")
    plot_03_record_sections(rel_df, args.project_folder,
                            os.path.join(args.output_dir, '03_3c_ps_record_sections.png'))
    print("Generating 04_longperiod_glacial_eq_scan.png...")
    plot_04_lp_scan(lp_df, pham_df, os.path.join(args.output_dir, '04_longperiod_glacial_eq_scan.png'))
    print("All 4 figures generated successfully!")


if __name__ == '__main__':
    main()
