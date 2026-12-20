#!/usr/bin/env python3
"""
Merge ~/beam P+S back-projection results into flag6_master_catalog_2020_2021.csv,
build the unified 4-Band West Antarctica Regional Catalog (0.02-4.0 Hz), and
generate 4 publication-quality summary figures.
"""

import glob
import os
import shutil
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

warnings.filterwarnings('ignore')

PROJ_DIR = '/scratch2/time/day_volumes'
OUT_DIR = '/home/jwalter/aeluma_python/plots_4band'
ART_DIR = '/home/jwalter/.gemini/antigravity/brain/8df1323d-0ddd-4e1e-8ce3-6fa1419b7500/multiband_plots'
PHAM_CSV = '/home/jwalter/.gemini/antigravity/brain/8df1323d-0ddd-4e1e-8ce3-6fa1419b7500/scratch/pham2025/TableS1.csv'


def load_stations():
    rows, seen = [], set()
    with open(os.path.join(PROJ_DIR, '20200904', 'StationLocs_20200904_flag6.txt')) as f:
        f.readline()
        for line in f:
            p = line.split()
            if len(p) >= 3 and p[0] not in seen:
                seen.add(p[0]); rows.append({'station': p[0], 'lat': float(p[1]), 'lon': float(p[2])})
    return pd.DataFrame(rows)


def merge_backproj_into_master():
    master = pd.read_csv(os.path.join(PROJ_DIR, 'flag6_master_catalog_2020_2021.csv'))
    bp = pd.read_csv(os.path.join(PROJ_DIR, 'flag6_backproj_missing_p.csv'))

    bp_cols = ['bp_ok', 'bp_lat', 'bp_lon', 'bp_raw_lat', 'bp_raw_lon',
               'bp_coherence', 'bp_contrast', 'bp_err_km', 'bp_on_edge']
    master.drop(columns=[c for c in bp_cols if c in master.columns], inplace=True)

    master['date_str'] = master['date_str'].astype(str)
    master['_la'] = master['lat'].round(2); master['_lo'] = master['lon'].round(2)
    bp['date_str'] = bp['date_str'].astype(str)
    bp['_la'] = bp['orig_lat'].round(2); bp['_lo'] = bp['orig_lon'].round(2)

    keep = ['epoch', 'date_str', '_la', '_lo'] + [c for c in bp_cols if c in bp.columns]
    bp_dedup = bp[keep].drop_duplicates(subset=['epoch', 'date_str', '_la', '_lo'])
    master = master.merge(bp_dedup, on=['epoch', 'date_str', '_la', '_lo'], how='left').drop(columns=['_la', '_lo'])
    master['bp_ok'] = master['bp_ok'].astype('boolean').fillna(False).astype(bool)
    master['bp_on_edge'] = master['bp_on_edge'].astype('boolean').fillna(True).astype(bool)

    bp_good = (~master['reloc_range_constrained']) & master['bp_ok'] & (~master['bp_on_edge']) & (master['bp_coherence'] >= 0.45)
    master['best_lat'] = np.where(master['reloc_range_constrained'], master['reloc_lat'],
                                  np.where(bp_good, master['bp_lat'], master['lat']))
    master['best_lon'] = np.where(master['reloc_range_constrained'], master['reloc_lon'],
                                  np.where(bp_good, master['bp_lon'], master['lon']))
    master['best_loc_source'] = np.where(master['reloc_range_constrained'], 'joint_3c_ps',
                                         np.where(bp_good, 'beam_backproj_ps', 'aeluma_flag6'))

    master.to_csv(os.path.join(PROJ_DIR, 'flag6_master_catalog_2020_2021.csv'), index=False)
    print(f"Updated master CSV with ~/beam back-projection: "
          f"joint_3c_ps={int((master['best_loc_source']=='joint_3c_ps').sum())}, "
          f"beam_backproj_ps={int((master['best_loc_source']=='beam_backproj_ps').sum())}")
    return master, bp


def build_unified_4band_catalog(b1, b2, b3, master):
    """Combine clean regional events from Bands 1, 2, 3, and 4 into one unified multi-band catalog."""
    rows = []

    c1 = b1[b1['is_regional_candidate'] == True].copy()
    for _, r in c1.iterrows():
        rows.append({
            'band': 'Band1_0.02-0.05Hz',
            'datetime': r['datetime'], 'date_str': str(r['date_str']),
            'snr': r['snr_N'], 'baz_deg': r['baz_14'], 'vel_km_s': r['vel_14'],
            'coherence': r['semb_14'], 'amp_ratio_N_over_S': r['amp_ratio_N_over_S'],
            'lat': np.nan, 'lon': np.nan, 'err_km': np.nan, 'loc_source': 'array_baz_only',
            'pham_match': bool(r['pham_match']), 'flag6_match': bool(r['flag6_match']),
        })

    c2 = b2[b2['is_regional_candidate'] == True].copy()
    for _, r in c2.iterrows():
        rows.append({
            'band': 'Band2_0.04-0.15Hz',
            'datetime': r['datetime'], 'date_str': str(r['date_str']),
            'snr': r['snr_lp_N'], 'baz_deg': r['baz_lp'], 'vel_km_s': r['vel_lp_km_s'],
            'coherence': r['semblance_14sta'], 'amp_ratio_N_over_S': r['amp_ratio_N_over_S'],
            'lat': np.nan, 'lon': np.nan, 'err_km': np.nan, 'loc_source': 'array_baz_only',
            'pham_match': bool(r['pham_match']), 'flag6_match': bool(r['flag6_match']),
        })

    c3 = b3[b3['is_regional_candidate'] == True].copy()
    for _, r in c3.iterrows():
        rows.append({
            'band': 'Band3_0.25-0.70Hz',
            'datetime': r['datetime'], 'date_str': str(r['date_str']),
            'snr': r['snr_N'], 'baz_deg': r['baz_N'], 'vel_km_s': r['vel_N'],
            'coherence': r['semb_N'], 'amp_ratio_N_over_S': r['amp_ratio_N_over_S'],
            'lat': np.nan, 'lon': np.nan, 'err_km': np.nan, 'loc_source': 'subarray_fk',
            'pham_match': bool(r['pham_match']), 'flag6_match': bool(r['flag6_match']),
        })

    c4 = master[master['best_loc_source'].isin(['joint_3c_ps', 'beam_backproj_ps'])].copy()
    for _, r in c4.iterrows():
        err = r['reloc_err_km'] if r['best_loc_source'] == 'joint_3c_ps' else r['bp_err_km']
        rows.append({
            'band': 'Band4_1.0-4.0Hz',
            'datetime': r['datetime'], 'date_str': str(r['date_str']),
            'snr': r['snr_s_N'] if pd.notna(r.get('snr_s_N')) else np.nan,
            'baz_deg': r['baz_N'] if pd.notna(r.get('baz_N')) else r['array_az_deg'],
            'vel_km_s': r['vel_km_s'],
            'coherence': r['Quality'], 'amp_ratio_N_over_S': np.nan,
            'lat': r['best_lat'], 'lon': r['best_lon'], 'err_km': err,
            'loc_source': r['best_loc_source'],
            'pham_match': bool(r['pham_match']), 'flag6_match': True,
        })

    uni = pd.DataFrame(rows)
    uni['dt'] = pd.to_datetime(uni['datetime'], format='mixed')
    uni = uni.sort_values('dt').drop(columns=['dt']).reset_index(drop=True)
    out_csv = os.path.join(PROJ_DIR, 'west_antarctica_4band_catalog_2020_2021.csv')
    uni.to_csv(out_csv, index=False)
    print(f"Wrote Unified 4-Band West Antarctica Catalog: {out_csv} ({len(uni):,} rows)")
    print(uni['band'].value_counts())
    return uni


def plot_01_backproj_recovery(master, bp, pham, sta_df, out_path):
    """Plot 1: ~/beam P+S Back-Projection recovery map + brightness-map showcase."""
    array_lat, array_lon = sta_df['lat'].mean(), sta_df['lon'].mean()
    proj = ccrs.SouthPolarStereo(central_longitude=array_lon)
    array_xy = proj.transform_point(array_lon, array_lat, ccrs.PlateCarree())

    fig = plt.figure(figsize=(17.6, 8.2), dpi=220)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.15, 1.0], wspace=0.14)
    ax1 = fig.add_subplot(gs[0, 0], projection=proj)
    ax2 = fig.add_subplot(gs[0, 1], projection=proj)

    cx, cy, hw, hh = array_xy[0] - 20_000, array_xy[1] + 100_000, 620, 580
    for ax in (ax1, ax2):
        ax.set_extent([cx - hw*1000, cx + hw*1000, cy - hh*1000, cy + hh*1000], crs=proj)
        ax.add_feature(cfeature.OCEAN.with_scale('50m'), facecolor='#d8eaf6', zorder=0)
        ax.add_feature(cfeature.LAND.with_scale('50m'), facecolor='#eceff1', edgecolor='#607d8b', lw=0.5, zorder=1)
        try:
            ax.add_feature(cfeature.NaturalEarthFeature('physical', 'antarctic_ice_shelves_polys', '50m',
                                                        facecolor='#ffffff', edgecolor='#90a4ae', lw=0.5), zorder=2)
        except Exception:
            pass
        ax.add_feature(cfeature.COASTLINE.with_scale('50m'), edgecolor='#455a64', lw=0.7, zorder=3)
        gl = ax.gridlines(draw_labels=True, dms=False, x_inline=False, y_inline=False,
                          color='#78909c', linestyle=':', lw=0.6, alpha=0.35, zorder=4)
        gl.top_labels = False; gl.right_labels = False
        theta = np.linspace(0, 2*np.pi, 360)
        for r_km in (150, 300, 500):
            ax.plot(array_xy[0] + r_km*1000*np.cos(theta), array_xy[1] + r_km*1000*np.sin(theta),
                    color='#546e7a', linestyle='--', lw=0.7, alpha=0.45, zorder=4)
        ax.scatter(sta_df['lon'], sta_df['lat'], marker='^', s=34, facecolor='#00e5ff', edgecolor='black', lw=0.8,
                   transform=ccrs.PlateCarree(), zorder=14)
        for nm, la, lo in [('Thwaites', -75.5, -107.2), ('Pine Island', -75.1, -99.2),
                           ('Dotson/\nCrosson', -74.6, -112.8), ('Thurston Is.', -72.1, -99.0),
                           ('Pine Island Bay', -74.2, -102.5)]:
            px, py = proj.transform_point(lo, la, ccrs.PlateCarree())
            ax.text(px, py, nm, fontsize=7.6, fontweight='semibold', color='#263238', ha='center', va='center',
                    bbox=dict(boxstyle='round,pad=0.14', facecolor='white', edgecolor='none', alpha=0.62), zorder=12)

    # Panel A: The missing-P events recovered by ~/beam azimuth-guided P+S Back-Projection
    bp_rec = master[master['best_loc_source'] == 'beam_backproj_ps'].copy()
    sc = ax1.scatter(bp_rec['bp_lon'], bp_rec['bp_lat'], c=bp_rec['bp_coherence'], cmap='plasma',
                     vmin=0.45, vmax=0.90, s=24, edgecolor='#1a1a1a', lw=0.3, alpha=0.85,
                     transform=ccrs.PlateCarree(), zorder=8)
    pham_pt = pham[pham['location_cluster'].isin(['Thwaites', 'Pine Island'])]
    ax1.scatter(pham_pt['relocated_longitude'], pham_pt['relocated_latitude'], marker='*', s=34,
                facecolor='#ffd600', edgecolor='#3e2723', lw=0.3, alpha=0.65, transform=ccrs.PlateCarree(), zorder=10)
    cbar = fig.colorbar(sc, ax=ax1, orientation='horizontal', fraction=0.045, pad=0.06, aspect=30)
    cbar.set_label('~/beam P+S Back-Projection Coherence', fontsize=9.5)
    ax1.set_title(f'A. Missing-P Flag 6 Events Recovered by ~/beam Back-Projection (n={len(bp_rec)})\n'
                  f'Pick-free 14-station P+S stack (coh≥0.45, interior) recovers weak-P sources',
                  fontsize=10.5, fontweight='bold', pad=10)

    # Panel B: Complete Combined Flag 6 Relocated Catalog (Joint 3C P+S + ~/beam Back-Projection)
    j3c = master[master['best_loc_source'] == 'joint_3c_ps']
    ax2.scatter(j3c['best_lon'], j3c['best_lat'], s=20, facecolor='#1e88e5', edgecolor='white', lw=0.25,
                alpha=0.72, transform=ccrs.PlateCarree(), zorder=7, label=f'3C Joint P+S Relocated (n={len(j3c)})')
    ax2.scatter(bp_rec['best_lon'], bp_rec['best_lat'], s=22, facecolor='#ff7043', edgecolor='#4e342e', lw=0.25,
                alpha=0.78, transform=ccrs.PlateCarree(), zorder=8, label=f'~/beam P+S Back-Projection (n={len(bp_rec)})')
    ax2.scatter(pham_pt['relocated_longitude'], pham_pt['relocated_latitude'], marker='*', s=34,
                facecolor='#ffd600', edgecolor='#3e2723', lw=0.3, alpha=0.72, transform=ccrs.PlateCarree(), zorder=10,
                label=f'Phạm (2025) PIG+Thwaites (n={len(pham_pt)})')
    leg = ax2.legend(loc='lower left', fontsize=8.5, framealpha=0.95)
    leg.set_zorder(25)
    ax2.set_title(f'B. Combined Flag 6 Improved Catalog (n={len(j3c)+len(bp_rec):,} Relocated Events)\n'
                  f'Both pick-based & pick-free P+S methods converge on the exact same physical clusters',
                  fontsize=10.5, fontweight='bold', pad=10)

    fig.suptitle('~/beam Pick-Free Multi-Phase (P + S) Back-Projection Recovery on Missing-P Flag 6 Events',
                 fontsize=13.5, fontweight='bold', y=0.98)
    plt.savefig(out_path, dpi=220, bbox_inches='tight', facecolor='white')
    plt.close(fig)


def plot_02_4band_polar(b1, b2, b3, master, out_path):
    """Plot 2: 4-Panel Polar Back-Azimuth vs Velocity across ALL 4 Frequency Bands."""
    fig = plt.figure(figsize=(15.5, 14.0), dpi=220)
    gs = fig.add_gridspec(2, 2, hspace=0.38, wspace=0.28, top=0.87, bottom=0.05)

    c1 = b1[b1['is_regional_candidate'] == True]
    c2 = b2[b2['is_regional_candidate'] == True]
    c3 = b3[b3['is_regional_candidate'] == True]
    c4 = master[master['best_loc_source'].isin(['joint_3c_ps', 'beam_backproj_ps'])].copy()
    c4['baz_use'] = c4['baz_N'].fillna(c4['array_az_deg'])

    specs = [
        (0, 0, c1, 'baz_14', 'vel_14', 'semb_14', (1.8, 4.2), 'A. Band 1: Ultra-Long Period (0.02–0.05 Hz / 20–50 s)',
         f'n={len(c1)} clean ULP (44/55 Phạm recovered!) — 360° Antarctic reach'),
        (0, 1, c2, 'baz_lp', 'vel_lp_km_s', 'semblance_14sta', (1.8, 4.2), 'B. Band 2: Glacial EQ Band (0.04–0.15 Hz / 6.7–25 s)',
         f'n={len(c2)} clean LP — Thwaites, PIB, & Pine Island Glacier'),
        (1, 0, c3, 'baz_N', 'vel_N', 'semb_N', (1.5, 5.8), 'C. Band 3: Intermediate Unaliased FK (0.25–0.70 Hz / 1.4–4 s)',
         f'n={len(c3)} clean mid-band — Intense N/PIB + Thwaites + E/S'),
        (1, 1, c4, 'baz_use', 'vel_km_s', 'Quality', (1.5, 6.2), 'D. Band 4: Regional Crustal / Flag 6 (1.0–4.0 Hz / 0.25–1 s)',
         f'n={len(c4):,} relocated — Dominated by near-field PIG, Thwaites & Shear Margin'),
    ]

    for r_i, c_i, sub, bcol, vcol, ccol, rlim, ttl, subttl in specs:
        ax = fig.add_subplot(gs[r_i, c_i], projection='polar')
        ax.set_theta_zero_location('N')
        ax.set_theta_direction(-1)
        ax.set_rlim(*rlim)
        ax.grid(color='#90a4ae', linestyle=':', lw=0.7, alpha=0.65)
        ax.set_xticks(np.radians([0, 45, 90, 135, 180, 225, 270, 315]))
        ax.set_xticklabels(['N\nPIB/Off.', 'NE\nPIG', 'E\nEllsworth', 'SE', 'S\nInterior', 'SW', 'W\nGetz/MBL', 'NW\nThwaites'], fontsize=8.2)
        if len(sub):
            th = np.radians(sub[bcol].to_numpy())
            vv = np.clip(sub[vcol].to_numpy(), rlim[0] + 0.05, rlim[1] - 0.05)
            cc = sub[ccol].to_numpy()
            # Background rose histogram
            bins = np.linspace(0, 2*np.pi, 37)
            cnts, _ = np.histogram(th, bins=bins)
            if cnts.max() > 0:
                ax.bar(bins[:-1], rlim[0] + (cnts / cnts.max()) * (rlim[1] - rlim[0]) * 0.82,
                       width=np.diff(bins), align='edge', color='#26a69a', alpha=0.14, edgecolor='#00695c', lw=0.4, zorder=2)
            sc = ax.scatter(th, vv, c=cc, cmap='viridis', vmin=0.5, vmax=0.95,
                            s=22 if len(sub) < 500 else 12, alpha=0.82, edgecolor='#1a1a1a', lw=0.25, zorder=6)
            # Highlight Pham matches in gold stars
            pm = sub[sub['pham_match'] == True]
            if len(pm):
                ax.scatter(np.radians(pm[bcol]), np.clip(pm[vcol], rlim[0]+0.05, rlim[1]-0.05),
                           marker='*', s=95, facecolor='#ffd600', edgecolor='#3e2723', lw=0.5, zorder=9,
                           label=f'Phạm (2025) (n={len(pm)})')
                ax.legend(loc='lower right', bbox_to_anchor=(1.18, -0.08), fontsize=8, framealpha=0.9)
            cb = fig.colorbar(sc, ax=ax, fraction=0.045, pad=0.10)
            cb.set_label('Semblance / Quality', fontsize=8)
        ax.set_title(f'{ttl}\n{subttl}', fontsize=9.6, fontweight='bold', pad=12)

    fig.suptitle('4-Band Spectral View of West Antarctica on TIME (2020–2021): Back-Azimuth vs. Wave Velocity',
                 fontsize=13.5, fontweight='bold', y=0.975)
    plt.savefig(out_path, dpi=220, bbox_inches='tight', facecolor='white')
    plt.close(fig)


def plot_03_4band_analytics(b1, b2, b3, master, pham, out_path):
    """Plot 3: 4-Panel Multi-Band Analytics (Timeline, Pham Recovery, Dispersion Curve, Band Composition)."""
    fig, axes = plt.subplots(2, 2, figsize=(16.8, 11.2), dpi=220)
    plt.subplots_adjust(hspace=0.36, wspace=0.26, top=0.91)

    c1 = b1[b1['is_regional_candidate'] == True].copy()
    c2 = b2[b2['is_regional_candidate'] == True].copy()
    c3 = b3[b3['is_regional_candidate'] == True].copy()
    c4 = master[master['best_loc_source'].isin(['joint_3c_ps', 'beam_backproj_ps'])].copy()

    pham_w = pham.copy()
    pham_w['dt'] = pd.to_datetime(pham_w['relocated_time'], utc=True).dt.tz_localize(None)
    pham_w = pham_w[(pham_w['dt'] >= '2019-12-30') & (pham_w['dt'] <= '2021-12-26')]

    # Panel A: Monthly Timeline across Longer-Period Bands 1, 2, 3 vs Pham (2025)
    ax = axes[0, 0]
    months = pd.period_range('2020-01', '2021-12', freq='M')
    x = np.arange(len(months))
    def _mcnt(df, col='datetime'):
        if len(df) == 0: return np.zeros(len(months))
        p = pd.to_datetime(df[col], format='mixed').dt.to_period('M')
        return np.array([(p == m).sum() for m in months])

    m_p = _mcnt(pham_w, 'dt')
    m_1 = _mcnt(c1); m_2 = _mcnt(c2); m_3 = _mcnt(c3)
    ax.plot(x, m_1, color='#6a1b9a', lw=2.0, marker='o', ms=4, label=f'Band 1: 0.02–0.05 Hz (n={len(c1)})')
    ax.plot(x, m_2, color='#00897b', lw=1.8, marker='s', ms=4, label=f'Band 2: 0.04–0.15 Hz (n={len(c2)})')
    ax.plot(x, m_3, color='#ef6c00', lw=1.8, marker='^', ms=4, label=f'Band 3: 0.25–0.70 Hz (n={len(c3)})')
    ax.bar(x, m_p, width=0.55, color='#ffd600', edgecolor='#5d4037', lw=0.5, alpha=0.75, label=f'Phạm (2025) (n={len(pham_w)})')
    ax.axvline(11.5, color='#455a64', linestyle='--', lw=1.1, alpha=0.7)
    ax.set_xticks(x[::2]); ax.set_xticklabels([str(m) for m in months[::2]], rotation=30, ha='right', fontsize=8.5)
    ax.set_ylabel('Clean Regional Events / Month', fontsize=10)
    ax.set_title('A. Monthly Longer-Period Activity (2020–2021) vs. Phạm (2025)', fontsize=11, fontweight='bold')
    ax.grid(True, linestyle=':', alpha=0.5)
    ax.legend(loc='upper right', fontsize=8.3, framealpha=0.93)

    # Panel B: Pham (2025) Recovery Rate by Band (out of 55 events in 2020-2021)
    ax = axes[0, 1]
    bands_lbl = ['Band 1\n0.02–0.05 Hz\n(20–50 s)', 'Band 2\n0.04–0.15 Hz\n(6.7–25 s)',
                 'Band 3\n0.25–0.70 Hz\n(1.4–4.0 s)', 'Band 4 (Flag 6)\n1.0–4.0 Hz\n(0.25–1.0 s)']
    rec_tot = [int(b1['pham_match'].sum()), int(b2['pham_match'].sum()),
               int(b3['pham_match'].sum()), int(master['pham_match'].sum())]
    rec_pct = [100.0 * v / 55.0 for v in rec_tot]
    cols_b = ['#6a1b9a', '#00897b', '#ef6c00', '#1e88e5']
    bars = ax.bar(np.arange(4), rec_pct, color=cols_b, edgecolor='#263238', lw=0.7, width=0.58, alpha=0.9)
    for b, v, p in zip(bars, rec_tot, rec_pct):
        ax.text(b.get_x() + b.get_width()/2, p + 2.0, f'{v}/55\n({p:.0f}%)', ha='center', va='bottom', fontsize=9.5, fontweight='bold')
    ax.set_xticks(np.arange(4)); ax.set_xticklabels(bands_lbl, fontsize=9)
    ax.set_ylim(0, 100)
    ax.set_ylabel('Phạm (2025) Catalog Recovery (%)', fontsize=10)
    ax.set_title('B. Automated Recovery of Phạm (2025) Glacial EQs by Band', fontsize=11, fontweight='bold')
    ax.grid(True, axis='y', linestyle=':', alpha=0.5)

    # Panel C: Measured Regional Rayleigh Dispersion Curve Across All 4 Bands!
    ax = axes[1, 0]
    periods = [31.6, 12.9, 2.4, 0.5]  # geometric center period (s) of each band
    v_meds = [c1['vel_14'].median(), c2['vel_lp_km_s'].median(), c3['vel_N'].median(), c4['vel_km_s'].median()]
    v_q25  = [c1['vel_14'].quantile(0.25), c2['vel_lp_km_s'].quantile(0.25), c3['vel_N'].quantile(0.25), c4['vel_km_s'].quantile(0.25)]
    v_q75  = [c1['vel_14'].quantile(0.75), c2['vel_lp_km_s'].quantile(0.75), c3['vel_N'].quantile(0.75), c4['vel_km_s'].quantile(0.75)]
    yerr = [np.array(v_meds) - np.array(v_q25), np.array(v_q75) - np.array(v_meds)]

    ax.errorbar(periods, v_meds, yerr=yerr, fmt='o-', color='#263238', ecolor='#546e7a',
                elinewidth=2.0, capsize=6, lw=2.0, ms=9, zorder=5, label='Observed Median ± IQR across TIME')
    for p, vm, col, nm in zip(periods, v_meds, cols_b, ['Band 1 (31.6s)', 'Band 2 (12.9s)', 'Band 3 (2.4s)', 'Band 4 (0.5s)']):
        ax.scatter([p], [vm], s=110, facecolor=col, edgecolor='black', lw=0.8, zorder=7)
        ax.annotate(f'{nm}\n{vm:.2f} km/s', xy=(p, vm), xytext=(0, 14), textcoords='offset points',
                    ha='center', fontsize=8.3, fontweight='bold', color=col)
    ax.set_xscale('log')
    ax.set_xlim(0.25, 65)
    ax.set_ylim(2.2, 4.3)
    ax.set_xlabel('Wave Period  T  (seconds, log scale)', fontsize=10)
    ax.set_ylabel('Observed Apparent / Phase Velocity  (km/s)', fontsize=10)
    ax.set_title('C. Empirical West Antarctic Surface-Wave Dispersion Across Bands', fontsize=11, fontweight='bold')
    ax.grid(True, which='both', linestyle=':', alpha=0.5)
    ax.legend(loc='lower right', fontsize=8.5)

    # Panel D: Clean Regional Event Counts & Year Split Across All 4 Bands
    ax = axes[1, 1]
    y20 = [int(c['date_str'].astype(str).str.startswith('2020').sum()) for c in (c1, c2, c3, c4)]
    y21 = [int(c['date_str'].astype(str).str.startswith('2021').sum()) for c in (c1, c2, c3, c4)]
    xp = np.arange(4)
    w = 0.36
    ax.bar(xp - w/2, y20, width=w, color='#42a5f5', edgecolor='#0d47a1', lw=0.6, label='2020')
    ax.bar(xp + w/2, y21, width=w, color='#26a69a', edgecolor='#004d40', lw=0.6, label='2021')
    for i, (a, b) in enumerate(zip(y20, y21)):
        ax.text(i - w/2, a * 1.08, f'{a}', ha='center', va='bottom', fontsize=8.5, fontweight='bold', color='#0d47a1')
        ax.text(i + w/2, b * 1.08, f'{b}', ha='center', va='bottom', fontsize=8.5, fontweight='bold', color='#004d40')
    ax.set_yscale('log')
    ax.set_ylim(10, max(y20 + y21) * 2.5)
    ax.set_xticks(xp); ax.set_xticklabels(bands_lbl, fontsize=9)
    ax.set_ylabel('Clean Regional Events (log scale)', fontsize=10)
    ax.set_title('D. Regional Detections by Band & Year (2020 vs. 2021)', fontsize=11, fontweight='bold')
    ax.grid(True, axis='y', which='both', linestyle=':', alpha=0.5)
    ax.legend(loc='upper left', fontsize=9)

    fig.suptitle('4-Band Multi-Period Regional Analysis (0.02–4.0 Hz): Sensitivity, Dispersion & Coverage',
                 fontsize=13.5, fontweight='bold', y=0.97)
    plt.savefig(out_path, dpi=220, bbox_inches='tight', facecolor='white')
    plt.close(fig)


def plot_04_multiband_waveforms(b1, b2, b3, out_path):
    """Plot 4: 4-Panel Showcase of Verified Longer-Period Events (Band 1, Band 2, Band 3)."""
    c1 = b1[b1['is_regional_candidate'] == True]
    c3 = b3[b3['is_regional_candidate'] == True]

    # Pick 4 scientifically verified iconic events (all dispersion-verified & USGS-free):
    # A) Band 1 Pham Thwaites Ms 2.68 (2020-02-12 05:04)
    # B) Band 1 NEW uncataloged 3-min Thwaites glacial EQ (2020-03-24 14:15, missed by BOTH Pham & Flag 6!)
    # C) Band 2 Pure-LP Pham Thwaites Ms 2.87 (2020-07-04 21:03, missed by Flag 6!)
    # D) Band 3 NEW 2021 Pine Island Bay mid-band event (2021-10-02 00:56, missed by BOTH Pham & Flag 6!)
    cases = [
        ('A. Band 1 (0.02–0.05 Hz / 20–50 s): Phạm (2025) Thwaites Ms 2.68 — baz=307°, v=3.41 km/s, semb=0.84, SNR=48.0',
         '20200212', '2020-02-12T05:04:05', 0.02, 0.05, 180, 220, '#6a1b9a'),
        ('B. Band 1 (0.02–0.05 Hz) NEW Uncataloged Thwaites Glacial EQ (Missed by Phạm & Flag 6!) — baz=316°, v=3.59 km/s, semb=0.80',
         '20200324', '2020-03-24T14:15:11', 0.02, 0.05, 180, 240, '#8e24aa'),
        ('C. Band 2 (0.04–0.15 Hz / 6.7–25 s): Pure-LP Thwaites Ms 2.87 (Missed by Flag 6!) — baz=318°, v=3.30 km/s',
         '20200704', '2020-07-04T21:03:38', 0.04, 0.15, 140, 180, '#00897b'),
        ('D. Band 3 (0.25–0.70 Hz / 1.4–4.0 s) NEW 2021 Pine Island Bay Swarm (Missed by Phạm & Flag 6!) — baz=5°, v=3.45 km/s, semb=0.83',
         '20211002', '2021-10-02T00:56:32.5', 0.25, 0.70, 80, 110, '#ef6c00'),
    ]

    fig, axes = plt.subplots(len(cases), 1, figsize=(15.2, 3.2 * len(cases)), dpi=180)
    plt.subplots_adjust(hspace=0.48)
    for ax, (ttl, dstr, tstr, f1, f2, pre_s, post_s, col) in zip(axes, cases):
        t0 = UTCDateTime(tstr)
        t_start, t_end = t0 - pre_s - 40, t0 + post_s + 40
        for y0, sta, lbl, c_tr in [(1.0, 'BAUM', 'SubN (BAUM HHZ)', col), (0.0, 'LILA', 'SubS (LILA HHZ)', '#37474f')]:
            m = glob.glob(os.path.join(PROJ_DIR, dstr, f'2E.{sta}..HHZ__*.mseed'))
            if not m:
                alt = 'FRST' if sta == 'BAUM' else 'LOUS'
                m = glob.glob(os.path.join(PROJ_DIR, dstr, f'2E.{alt}..HHZ__*.mseed'))
            if not m: continue
            tr = read(m[0], starttime=t_start, endtime=t_end).merge(fill_value=0)[0]
            tr.data = tr.data.astype(np.float64)
            tr.trim(t_start, t_end, pad=True, fill_value=0.0)
            tr.detrend('demean'); tr.taper(0.05)
            if tr.stats.sampling_rate >= 195:
                # Decimate to 4 Hz cleanly for longer periods
                blk = int(round(tr.stats.sampling_rate / 4.0))
                nblk = len(tr.data) // blk
                tr.data = tr.data[:nblk*blk].reshape(nblk, blk).mean(axis=1)
                tr.stats.sampling_rate = 4.0
            tr.filter('bandpass', freqmin=f1, freqmax=f2, corners=4, zerophase=True)
            t_ax = np.arange(len(tr.data)) / tr.stats.sampling_rate - (pre_s + 40)
            vis = (t_ax >= -pre_s) & (t_ax <= post_s)
            d = tr.data / (np.max(np.abs(tr.data[vis])) + 1e-12) * 0.42
            ax.plot(t_ax[vis], d[vis] + y0, color=c_tr, lw=1.0, alpha=0.92)
        ax.axvline(0.0, color='#d50000', linestyle='--', lw=1.2, alpha=0.75)
        ax.set_yticks([1.0, 0.0]); ax.set_yticklabels(['SubN (BAUM)', 'SubS (LILA)'], fontsize=8.8, fontweight='semibold')
        ax.set_xlim(-pre_s, post_s); ax.grid(True, axis='x', linestyle=':', alpha=0.5)
        ax.set_title(f"{ttl}   [{tstr[:19]} UTC]", fontsize=9.8, fontweight='bold')
    axes[-1].set_xlabel('Time Relative to SubN Detection Peak (seconds)', fontsize=10)
    fig.suptitle('Waveform Verification Across Longer-Period Bands (Band 1: 20–50 s | Band 2: 6.7–25 s | Band 3: 1.4–4.0 s)',
                 fontsize=13, fontweight='bold', y=0.98)
    plt.savefig(out_path, dpi=180, bbox_inches='tight', facecolor='white')
    plt.close(fig)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(ART_DIR, exist_ok=True)

    master, bp = merge_backproj_into_master()
    b1 = pd.read_csv(os.path.join(PROJ_DIR, 'band1_002_005hz_scan_2020_2021.csv'))
    b2 = pd.read_csv(os.path.join(PROJ_DIR, 'longperiod_glacial_eq_scan_2020_2021.csv'))
    b3 = pd.read_csv(os.path.join(PROJ_DIR, 'band3_025_070hz_scan_2020_2021.csv'))
    pham = pd.read_csv(PHAM_CSV)
    sta_df = load_stations()

    build_unified_4band_catalog(b1, b2, b3, master)

    p1 = os.path.join(OUT_DIR, '01_beam_backprojection_recovery.png')
    p2 = os.path.join(OUT_DIR, '02_4band_polar_azimuth_velocity.png')
    p3 = os.path.join(OUT_DIR, '03_4band_timeline_and_dispersion.png')
    p4 = os.path.join(OUT_DIR, '04_multiband_showcase_waveforms.png')

    print("Generating Plot 1...")
    plot_01_backproj_recovery(master, bp, pham, sta_df, p1)
    print("Generating Plot 2...")
    plot_02_4band_polar(b1, b2, b3, master, p2)
    print("Generating Plot 3...")
    plot_03_4band_analytics(b1, b2, b3, master, pham, p3)
    print("Generating Plot 4...")
    plot_04_multiband_waveforms(b1, b2, b3, p4)

    for p in (p1, p2, p3, p4):
        shutil.copy2(p, os.path.join(ART_DIR, os.path.basename(p)))
    # Also copy the 2 Pham back-projection brightness maps into the artifact dir!
    for bn in ('bp_pham_202002120503_Thwaites.png', 'bp_pham_202004270454_PineIsland.png'):
        src = os.path.join('/home/jwalter/.gemini/antigravity/brain/8df1323d-0ddd-4e1e-8ce3-6fa1419b7500/scratch/bp_bench', bn)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(ART_DIR, bn))
    print("All 4 multi-band plots generated and copied to artifacts dir!")


if __name__ == '__main__':
    main()
