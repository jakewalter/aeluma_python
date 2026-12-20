#!/usr/bin/env python3
"""
Generate all 6 publication-quality figures for Manuscript #1 in the exact
~/FakeQuake/analysis/figstyle.py journal aesthetic (grayscale-first, boxed axes,
inward ticks on all 4 sides, Helvetica/Nimbus Sans 7-8 pt, no in-figure titles,
(a)/(b)/(c) panel labels, 7.2 in two-column width, vector PDF + 300 DPI PNG + captions).
"""

import glob
import os
import shutil
import sys
import warnings

sys.path.insert(0, '/home/jwalter/FakeQuake/analysis')
import figstyle as fs

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from obspy import read, UTCDateTime
from obspy.clients.fdsn import Client
from scipy.signal import butter, sosfiltfilt, spectrogram

warnings.filterwarnings('ignore')
fs.apply()

PROJ_DIR = '/scratch2/time/day_volumes'
MS_DATA = '/home/jwalter/.gemini/antigravity/brain/8df1323d-0ddd-4e1e-8ce3-6fa1419b7500/scratch/manuscript_data'
PHAM_CSV = '/home/jwalter/.gemini/antigravity/brain/8df1323d-0ddd-4e1e-8ce3-6fa1419b7500/scratch/pham2025/TableS1.csv'
FIG_DIR = '/home/jwalter/aeluma_python/manuscript_overleaf/figures'
ART_FIG_DIR = '/home/jwalter/.gemini/antigravity/brain/8df1323d-0ddd-4e1e-8ce3-6fa1419b7500/manuscript_figures'

os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(ART_FIG_DIR, exist_ok=True)


def load_time_stations():
    rows, seen = [], set()
    with open(os.path.join(PROJ_DIR, '20200904', 'StationLocs_20200904_flag6.txt')) as f:
        f.readline()
        for line in f:
            p = line.split()
            if len(p) >= 3 and p[0] not in seen:
                seen.add(p[0])
                rows.append({'station': p[0], 'lat': float(p[1]), 'lon': float(p[2])})
    df = pd.DataFrame(rows)
    df['array'] = np.where(df['lat'] > -76.9, 'T2', 'T1')
    return df.sort_values('lat', ascending=False).reset_index(drop=True)


def load_t2_beam(dt_str, t_pre, t_post, fmin, fmax, fs_target, sta_df):
    t_ev = UTCDateTime(dt_str)
    ds = t_ev.strftime('%Y%m%d')
    day_dir = os.path.join(PROJ_DIR, ds)
    files = sorted(glob.glob(os.path.join(day_dir, '*HHZ*.mseed')) + glob.glob(os.path.join(day_dir, '*HHZ')))
    if not files:
        files = sorted([f for f in glob.glob(os.path.join(day_dir, '*')) if 'HHZ' in os.path.basename(f)])
    t2_s = set(sta_df[sta_df['array'] == 'T2']['station'])
    sos = butter(4, [fmin, fmax], btype='bandpass', fs=fs_target, output='sos')
    pad = 120.0 if fmin < 0.1 else 30.0
    tp0, tp1 = t_ev - t_pre - pad, t_ev + t_post + pad
    n_want = int(round((t_pre + t_post) * fs_target))
    i0 = int(round(pad * fs_target))
    vecs = []
    for fp in files:
        try:
            st = read(fp, starttime=tp0, endtime=tp1)
            if not len(st): continue
            st.merge(method=1, fill_value=0.0)
            tr = st[0]
            if tr.stats.station not in t2_s: continue
            tr.data = tr.data.astype(np.float64)
            tr.trim(tp0, tp1, pad=True, fill_value=0.0)
            sr = float(tr.stats.sampling_rate)
            blk = max(1, int(round(sr / fs_target)))
            nb = len(tr.data) // blk
            x = tr.data[:nb * blk].reshape(nb, blk).mean(axis=1)
            x = sosfiltfilt(sos, x - np.mean(x))
            seg = x[i0:i0 + n_want]
            if len(seg) == n_want and np.max(np.abs(seg)) > 0:
                vecs.append(seg / np.max(np.abs(seg)))
        except Exception:
            continue
    t_rel = np.arange(n_want) / fs_target - t_pre
    return t_rel, (np.mean(vecs, axis=0) if vecs else np.zeros(n_want))


def save_both(fig, name, caption):
    base = os.path.join(FIG_DIR, name)
    fs.save(fig, base, caption=caption, exts=('png', 'pdf'))
    shutil.copy2(f"{base}.png", os.path.join(ART_FIG_DIR, f"{name}.png"))


# ==============================================================================
# FIGURE 1: Study Area Overview + Enlarged 10m Ice-Shelf Zoom + Dispersion & Recall
# ==============================================================================
def make_fig1(sta_df):
    f6 = pd.read_csv(os.path.join(PROJ_DIR, 'flag6_master_catalog_2020_2021.csv'))
    b1c = pd.read_csv(os.path.join(PROJ_DIR, 'band1_002_005hz_curved_2020_2021.csv'))
    b2 = pd.read_csv(os.path.join(PROJ_DIR, 'longperiod_glacial_eq_scan_2020_2021.csv'))
    b3 = pd.read_csv(os.path.join(PROJ_DIR, 'band3_classified_2020_2021.csv'))
    pham = pd.read_csv(PHAM_CSV)
    pham['dt'] = pd.to_datetime(pham['relocated_time'], utc=True).dt.tz_localize(None)
    ph_w = pham[(pham['dt'] >= '2019-12-29') & (pham['dt'] <= '2021-12-27')]
    codet_csv = '/home/jwalter/.gemini/antigravity/brain/8df1323d-0ddd-4e1e-8ce3-6fa1419b7500/scratch/b1_b4_codetected_events.csv'
    codet = pd.read_csv(codet_csv) if os.path.exists(codet_csv) else pd.DataFrame()

    array_lat, array_lon = sta_df['lat'].mean(), sta_df['lon'].mean()
    proj = ccrs.SouthPolarStereo(central_longitude=array_lon)
    arr_xy = proj.transform_point(array_lon, array_lat, ccrs.PlateCarree())

    f6_r = f6[f6['best_loc_source'].isin(['joint_3c_ps', 'beam_backproj_ps'])]
    nf = b1c[(b1c['is_regional_curved'] == True) & (b1c['range_km_curved'] < 650) & (b1c['semb_curved'] >= 0.72)]
    ph_pt = ph_w[ph_w['location_cluster'].isin(['Pine Island', 'Thwaites'])]
    yt_pts = [('DNTW', -76.46, -107.78), ('BEAR', -74.55, -111.88), ('THUR', -72.53, -97.56),
              ('WAIS', -79.42, -111.78), ('BYRD', -80.02, -119.47), ('HOWD', -77.53, -86.77)]

    # Figure 1 layout: Top row = (a) Regional Overview + (b) Enlarged 10m Ice-Shelf Zoom;
    #                  Bottom row = (c) Dispersion + (d) Recall Progression
    fig = plt.figure(figsize=(fs.WIDTH, 5.45))
    gs_top = fig.add_gridspec(1, 2, top=0.96, bottom=0.35, left=0.07, right=0.98,
                              width_ratios=[0.88, 1.38], wspace=0.14)
    gs_bot = fig.add_gridspec(1, 2, top=0.25, bottom=0.07, left=0.08, right=0.98,
                              width_ratios=[1.0, 1.0], wspace=0.28)
    ax_ov = fig.add_subplot(gs_top[0, 0], projection=proj)
    ax_zm = fig.add_subplot(gs_top[0, 1], projection=proj)
    ax_d = fig.add_subplot(gs_bot[0, 0])
    ax_r = fig.add_subplot(gs_bot[0, 1])

    # Shared Zoom extent (centered on PIG, Thwaites, Crosson/Dotson ice shelves & T1/T2!)
    zm_cx, zm_cy = arr_xy[0] - 55_000, arr_xy[1] + 150_000
    zm_hw, zm_hh = 290_000, 225_000
    zm_ext = [zm_cx - zm_hw, zm_cx + zm_hw, zm_cy - zm_hh, zm_cy + zm_hh]

    # --- Panel (a): Regional Amundsen Sea Embayment Overview ---
    ov_cx, ov_cy, ov_hw, ov_hh = arr_xy[0] - 40_000, arr_xy[1] + 95_000, 680_000, 660_000
    ax_ov.set_extent([ov_cx - ov_hw, ov_cx + ov_hw, ov_cy - ov_hh, ov_cy + ov_hh], crs=proj)
    ax_ov.add_feature(cfeature.OCEAN.with_scale('50m'), facecolor='0.91', zorder=0)
    ax_ov.add_feature(cfeature.LAND.with_scale('50m'), facecolor='white', edgecolor='0.45', lw=0.45, zorder=1)
    try:
        ax_ov.add_feature(cfeature.NaturalEarthFeature('physical', 'antarctic_ice_shelves_polys', '50m',
                                                       facecolor='0.80', edgecolor='0.35', lw=0.4), zorder=2)
    except Exception:
        pass
    ax_ov.add_feature(cfeature.COASTLINE.with_scale('50m'), edgecolor='0.30', lw=0.5, zorder=3)
    gl_o = ax_ov.gridlines(draw_labels=True, dms=False, x_inline=False, y_inline=False,
                           color='0.78', linestyle=':', lw=0.4, zorder=4)
    gl_o.top_labels = False; gl_o.right_labels = False
    gl_o.xlabel_style = {'size': 5.6}; gl_o.ylabel_style = {'size': 5.6}

    th = np.linspace(0, 2*np.pi, 360)
    for rkm in (200, 400):
        ax_ov.plot(arr_xy[0] + rkm*1000*np.cos(th), arr_xy[1] + rkm*1000*np.sin(th),
                   color='0.65', linestyle='--', lw=0.5, zorder=4)
    ax_ov.text(arr_xy[0] + 405_000*np.cos(np.radians(-42)), arr_xy[1] + 405_000*np.sin(np.radians(-42)),
               '400 km', fontsize=5.2, color='0.40', zorder=5)

    ax_ov.scatter(f6_r['best_lon'], f6_r['best_lat'], s=3, facecolor='0.60', edgecolor='none', alpha=0.45,
                  transform=ccrs.PlateCarree(), zorder=6)
    ax_ov.scatter([p[2] for p in yt_pts], [p[1] for p in yt_pts], marker='v', s=18,
                  facecolor='white', edgecolor='black', lw=0.65, transform=ccrs.PlateCarree(), zorder=9)
    for nm, la, lo in yt_pts:
        px, py = proj.transform_point(lo, la, ccrs.PlateCarree())
        dx = 26_000 if nm != 'BYRD' else -26_000
        ha = 'left' if nm != 'BYRD' else 'right'
        ax_ov.text(px + dx, py - 14_000, nm, fontsize=5.1, color='0.25', ha=ha, zorder=10)
    ax_ov.scatter(sta_df['lon'], sta_df['lat'], marker='^', s=14, facecolor='black', edgecolor='white', lw=0.35,
                  transform=ccrs.PlateCarree(), zorder=11)

    # Dashed box marking exact extent of enlarged ice-shelf zoom Panel (b)!
    bx = [zm_ext[0], zm_ext[1], zm_ext[1], zm_ext[0], zm_ext[0]]
    by = [zm_ext[2], zm_ext[2], zm_ext[3], zm_ext[3], zm_ext[2]]
    ax_ov.plot(bx, by, 'k--', lw=1.0, zorder=12)
    ax_ov.text(zm_ext[1] - 12_000, zm_ext[3] - 18_000, '(b)', fontsize=6.5, fontweight='bold',
               ha='right', va='top', zorder=13,
               bbox=dict(boxstyle='square,pad=0.08', facecolor='white', edgecolor='none', alpha=0.8))
    fs.panel_label(ax_ov, 'a', x=-0.02, y=1.02)

    # --- Panel (b): ENLARGED 10m ICE-SHELF & PHENOMENA MAP (PIG, Thwaites, Crosson/Dotson, ESM) ---
    ax_zm.set_extent(zm_ext, crs=proj)
    ax_zm.add_feature(cfeature.OCEAN.with_scale('10m'), facecolor='0.90', zorder=0)
    ax_zm.add_feature(cfeature.LAND.with_scale('10m'), facecolor='white', edgecolor='0.45', lw=0.5, zorder=1)
    # 10m Floating Ice Shelves shaded + lightly hatched so grounded ice vs floating shelf vs ocean is unmistakable!
    try:
        shelves10 = cfeature.NaturalEarthFeature('physical', 'antarctic_ice_shelves_polys', '10m',
                                                 facecolor='0.78', edgecolor='0.18', lw=0.75)
        ax_zm.add_feature(shelves10, hatch='////', zorder=2)
    except Exception:
        pass
    ax_zm.add_feature(cfeature.COASTLINE.with_scale('10m'), edgecolor='0.25', lw=0.55, zorder=3)
    gl_z = ax_zm.gridlines(draw_labels=True, dms=False, x_inline=False, y_inline=False,
                           xlocs=[-115, -110, -105, -100], ylocs=[-77, -76, -75, -74],
                           color='0.76', linestyle=':', lw=0.45, zorder=4)
    gl_z.top_labels = False; gl_z.right_labels = False
    gl_z.xlabel_style = {'size': 5.8}; gl_z.ylabel_style = {'size': 5.8}

    # Band 3 (0.31 Hz) Pine Island Bay harmonic tremor arrival fan from TIME T2 (circular mean 357 deg ± 14 deg)
    t2_x, t2_y = proj.transform_point(-103.28, -76.57, ccrs.PlateCarree())
    for az_deg in (343.0, 357.4, 11.8):
        # Project ray ~230 km along geographic azimuth from T2
        # Compute destination point via spherical geometry
        la0, lo0 = np.radians(-76.57), np.radians(-103.28)
        d_rad = 245.0 / 6371.0
        az_r = np.radians(az_deg)
        la1 = np.arcsin(np.sin(la0)*np.cos(d_rad) + np.cos(la0)*np.sin(d_rad)*np.cos(az_r))
        lo1 = lo0 + np.arctan2(np.sin(az_r)*np.sin(d_rad)*np.cos(la0), np.cos(d_rad) - np.sin(la0)*np.sin(la1))
        ex, ey = proj.transform_point(np.degrees(lo1), np.degrees(la1), ccrs.PlateCarree())
        if abs(az_deg - 357.4) < 1.0:
            ax_zm.annotate('', xy=(ex, ey), xytext=(t2_x, t2_y),
                           arrowprops=dict(arrowstyle='->,head_width=0.22,head_length=0.28',
                                           color='0.35', ls='--', lw=0.95), zorder=5)
        else:
            ax_zm.plot([t2_x, ex], [t2_y, ey], color='0.50', ls=':', lw=0.7, zorder=4)

    # Plot all four seismic populations cleanly on the enlarged ice shelves!
    ax_zm.scatter(f6_r['best_lon'], f6_r['best_lat'], s=7, facecolor='0.58', edgecolor='none', alpha=0.52,
                  transform=ccrs.PlateCarree(), zorder=6, label=f'B4 1\u20134 Hz reloc. (n={len(f6_r):,})')
    ax_zm.scatter(nf['est_lon_curved'], nf['est_lat_curved'], s=18, facecolor='none', edgecolor='black', lw=0.55,
                  alpha=0.80, transform=ccrs.PlateCarree(), zorder=7, label=f'B1 20\u201350 s curved (n={len(nf)})')
    ax_zm.scatter(ph_pt['relocated_longitude'], ph_pt['relocated_latitude'], marker='*', s=36,
                  facecolor='white', edgecolor='black', lw=0.65, transform=ccrs.PlateCarree(), zorder=9,
                  label=f'Pham (2025) (n={len(ph_pt)})')
    if len(codet) > 0:
        ax_zm.scatter(codet['b4_lon'], codet['b4_lat'], marker='D', s=28, facecolor='black', edgecolor='white',
                      lw=0.55, transform=ccrs.PlateCarree(), zorder=11,
                      label=f'B1+B4 co-detected (n={len(codet)})')

    # Stations inside zoom box (TIME T1/T2 + POLENET DNTW & BEAR)
    ax_zm.scatter([p[2] for p in yt_pts[:2]], [p[1] for p in yt_pts[:2]], marker='v', s=26,
                  facecolor='white', edgecolor='black', lw=0.75, transform=ccrs.PlateCarree(), zorder=12,
                  label='POLENET (YT)')
    ax_zm.scatter(sta_df['lon'], sta_df['lat'], marker='^', s=22, facecolor='black', edgecolor='white', lw=0.45,
                  transform=ccrs.PlateCarree(), zorder=13, label='TIME T1 & T2')

    # Add dummy legend handle for floating ice shelves!
    from matplotlib.patches import Patch
    handles, labels = ax_zm.get_legend_handles_labels()
    handles.insert(0, Patch(facecolor='0.78', edgecolor='0.18', hatch='////', lw=0.7, label='Floating ice shelves (10m)'))
    labels.insert(0, 'Floating ice shelves')

    # Crisp geographic labels anchored directly to the real ice shelves & features!
    geo_lbls = [
        ('Pine Island\nIce Shelf',   -75.05, -100.3,  38_000,  22_000, 'left',  False),
        ('Pine Island Bay\n(0.31 Hz tremor)', -74.20, -105.0, -8_000, 12_000, 'center', False),
        ('Thwaites\nIce Shelf',      -75.05, -106.5, -10_000,  36_000, 'center', False),
        ('Crosson &\nDotson Shelves', -74.65, -112.5, -10_000, 32_000, 'center', False),
        ('ESM',                      -76.20, -101.0,  24_000, -10_000, 'left',  False),
        ('T2',                       -76.57, -103.28, -28_000, -16_000, 'right', True),
        ('T1',                       -77.30, -100.47,  24_000, -12_000, 'left',  True),
        ('DNTW',                     -76.46, -107.78, -18_000, -16_000, 'right', False),
        ('BEAR',                     -74.55, -111.88, -16_000, -22_000, 'right', False),
    ]
    for txt, la, lo, dx, dy, ha, is_b in geo_lbls:
        px, py = proj.transform_point(lo, la, ccrs.PlateCarree())
        ax_zm.text(px + dx, py + dy, txt, fontsize=5.8 if not is_b else 6.4,
                   fontweight='bold' if is_b else 'normal', ha=ha, va='center', color='black',
                   bbox=dict(boxstyle='square,pad=0.10', facecolor='white', edgecolor='none', alpha=0.80), zorder=14)

    # Compact 100 km scale bar at lower-right of Panel (b)
    sb_x0, sb_y0 = zm_ext[1] - 125_000, zm_ext[2] + 22_000
    ax_zm.plot([sb_x0, sb_x0 + 100_000], [sb_y0, sb_y0], 'k-', lw=1.8, zorder=20)
    ax_zm.text(sb_x0 + 50_000, sb_y0 + 10_000, '100 km', ha='center', va='bottom', fontsize=5.4,
               bbox=dict(boxstyle='square,pad=0.10', facecolor='white', edgecolor='none', alpha=0.95), zorder=21)

    leg_z = ax_zm.legend(handles, labels, loc='lower left', fontsize=5.2, ncol=2,
                         handletextpad=0.35, columnspacing=0.7, labelspacing=0.22, frameon=True)
    leg_z.set_zorder(25)
    fs.panel_label(ax_zm, 'b', x=-0.02, y=1.02)

    # --- Panel (c): Empirical West Antarctic Rayleigh dispersion across Bands 1-4 ---
    c1 = b1c[b1c['is_regional_candidate'] == True]['vel_14'].dropna()
    c2 = b2[b2['is_regional_candidate'] == True]['vel_lp_km_s'].dropna()
    c3 = b3[b3['is_regional_candidate'] == True]['vel_N'].dropna()
    c4 = f6_r['vel_km_s'].dropna()
    periods = np.array([0.5, 2.4, 12.9, 31.6])  # geometric center periods (s)
    meds = np.array([c4.median(), c3.median(), c2.median(), c1.median()])
    q25 = np.array([c4.quantile(0.25), c3.quantile(0.25), c2.quantile(0.25), c1.quantile(0.25)])
    q75 = np.array([c4.quantile(0.75), c3.quantile(0.75), c2.quantile(0.75), c1.quantile(0.75)])

    ax_d.errorbar(periods, meds, yerr=[meds - q25, q75 - meds], fmt='s-', color='black',
                  mfc='white', mec='black', mew=0.9, ms=4.5, lw=1.0, capsize=2.5, elinewidth=0.8)
    for p, qh, m, lbl in zip(periods, q75, meds, ['B4', 'B3', 'B2', 'B1']):
        ax_d.text(p, qh + 0.08, f'{lbl}: {m:.2f}', ha='center', va='bottom', fontsize=5.8)
    ax_d.set_xscale('log')
    ax_d.set_xlim(0.3, 60); ax_d.set_ylim(2.30, 4.35)
    ax_d.set_xlabel('Wave period (s)')
    ax_d.set_ylabel('Velocity (km/s)')
    fs.panel_label(ax_d, 'c')

    # --- Panel (d): Pham (2025) Recovery Rate Progression across Methods/Bands ---
    labels_r = ['B4\nAELUMA', 'B3\nFK', 'B2\nLP', 'B1\nPlane', 'B1\nTemplate']
    vals_r = [5/55*100, 12/55*100, 12/55*100, 44/55*100, 51/55*100]
    cnts_r = ['5', '12', '12', '44', '51']
    xr = np.arange(len(labels_r))
    ax_r.bar(xr, vals_r, width=0.56, color=['0.82', '0.72', '0.62', '0.38', 'black'],
             edgecolor='black', lw=0.7)
    for xi, vi, ci in zip(xr, vals_r, cnts_r):
        ax_r.text(xi, vi + 3.0, f'{ci}/55', ha='center', va='bottom', fontsize=6.0)
    ax_r.set_xticks(xr); ax_r.set_xticklabels(labels_r, fontsize=6.2)
    ax_r.set_ylim(0, 114)
    ax_r.set_ylabel('Pham (2025) recall (%)')
    fs.panel_label(ax_r, 'd')

    cap = ("Study region, enlarged ice-shelf context, multi-band dispersion, and benchmark recall on the TIME array (2020--2021). "
           "(a) Regional Amundsen Sea Embayment overview showing TIME arrays T1 and T2 (black triangles), regional POLENET "
           "stations (open inverted triangles), 200 and 400 km range rings, and the dashed extent of the enlarged zoom in (b). "
           "(b) High-resolution map distinguishing grounded ice (white), floating ice shelves (10m Natural Earth, shaded hatched "
           "gray: Pine Island, Thwaites, Crosson, and Dotson ice shelves), and open ocean (light gray), with Band 4 (1--4 Hz) "
           "relocated seismicity (gray dots; n = 1,853 clustering on Pine Island, Thwaites, and the Eastern Shear Margin, ESM), "
           "Band 1 (0.02--0.05 Hz) curved-wavefront glacial earthquakes (open circles; semblance >= 0.72), Pham (2025) benchmark "
           "events (open stars; n = 55), independent dual-band B1+B4 co-detected calving events (filled black diamonds; n = 15 "
           "relocated on the Pine Island and Thwaites calving fronts), and the Band 3 (0.31 Hz) Pine Island Bay tremor arrival "
           "sector (dashed arrow, 357 deg +/- 14 deg from T2). (c) Median propagation velocity and interquartile range across "
           "Bands 4--1, tracing West Antarctic Rayleigh dispersion from 3.08 to 3.50 km/s. (d) Recall of the 55 Pham (2025) "
           "2020--2021 glacial earthquakes across each passband and Band 1 template matching (51/55, 93%).")
    save_both(fig, 'fig1_study_area_dispersion', cap)


# ==============================================================================
# FIGURE 2: 4-Stage AELUMA -> beam -> Enhancement Pipeline & Diagnostics
# ==============================================================================
def make_fig2(sta_df):
    from matplotlib.patches import FancyBboxPatch

    f6 = pd.read_csv(os.path.join(PROJ_DIR, 'flag6_master_catalog_2020_2021.csv'))
    b1c = pd.read_csv(os.path.join(PROJ_DIR, 'band1_002_005hz_curved_2020_2021.csv'))

    fig = plt.figure(figsize=(fs.WIDTH, 4.15))
    gs = fig.add_gridspec(2, 3, height_ratios=[0.54, 1.0], hspace=0.28, wspace=0.35)

    # Panel (a): Full-width 4-Stage Progressive Detection -> Diagnosis -> Enhancement Schematic
    ax_p = fig.add_subplot(gs[0, :])
    ax_p.set_xlim(0, 100); ax_p.set_ylim(0, 26)
    ax_p.axis('off')
    stages = [
        (1.0,  'Stage 1: aeluma_python', '1\u20134 Hz triad detection\n1,629 high-conf (9% recall)',
         'Diagnoses: offshore overshoots\n& 872 missing-P events', '0.95'),
        (26.5, 'Stage 2: beam P+S BP',   '3C P+S + pick-free BP\n99.3% relocated (1,617/1,629)',
         'Diagnoses: 1\u20134 Hz misses\n20\u201350 s glacial capsizes', '0.92'),
        (52.0, 'Stage 3: beam Multi-Band', 'Unaliased FK + curved ULP\n0.31 Hz tremor; 90% recall',
         'Fixes >0.75 Hz aliasing &\nPIG wavefront curvature', '0.89'),
        (77.5, 'Stage 4: beam + POLENET', '14-sta template + YT signs\n93% recall \u2192 435 purified',
         'Yields 77-ev PIG swarm &\n1\u20134 Hz fracture precursors', '0.84'),
    ]
    bw, bh = 21.5, 22.0
    for idx_s, (x0, hdr, mid, bot, fc) in enumerate(stages):
        rect = FancyBboxPatch((x0, 2.0), bw, bh, boxstyle='round,pad=0.35,rounding_size=1.0',
                              facecolor=fc, edgecolor='black', lw=0.85, zorder=2)
        ax_p.add_patch(rect)
        # Header band
        ax_p.plot([x0, x0 + bw], [18.3, 18.3], color='0.35', lw=0.55, zorder=3)
        ax_p.text(x0 + bw / 2, 21.1, hdr, ha='center', va='center', fontsize=6.1, fontweight='bold', zorder=4)
        ax_p.text(x0 + bw / 2, 13.6, mid, ha='center', va='center', fontsize=5.4, zorder=4)
        ax_p.text(x0 + bw / 2, 5.7, bot, ha='center', va='center', fontsize=5.1, style='italic', color='0.22', zorder=4)
        if idx_s < 3:
            ax_p.annotate('', xy=(x0 + bw + 3.6, 13.0), xytext=(x0 + bw + 0.4, 13.0),
                          arrowprops=dict(arrowstyle='->,head_width=0.22,head_length=0.28', color='black', lw=1.15), zorder=5)
    fs.panel_label(ax_p, 'a', x=-0.015, y=1.03)

    axes = [fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1]), fig.add_subplot(gs[1, 2])]

    # Panel (b): Latitude shift proving offshore Thurston Island overshoots snap onto PIG/Thwaites!
    ax = axes[0]
    rel = f6[f6['best_loc_source'].isin(['joint_3c_ps', 'beam_backproj_ps'])].copy()
    j3 = rel[rel['best_loc_source'] == 'joint_3c_ps']
    bp = rel[rel['best_loc_source'] == 'beam_backproj_ps']
    ax.scatter(j3['lat'], j3['best_lat'], s=7, facecolor='0.65', edgecolor='none', alpha=0.55,
               label=f'3C joint P+S (n={len(j3)})')
    ax.scatter(bp['lat'], bp['best_lat'], s=8, facecolor='none', edgecolor='black', lw=0.45, alpha=0.65,
               label=f'beam P+S BP (n={len(bp)})')
    ax.plot([-79, -68], [-79, -68], 'k--', lw=0.6)
    ax.axhspan(-75.6, -74.6, color='0.88', zorder=0)
    ax.text(-71.2, -74.35, 'PIG/Thwaites\ncalving fronts', fontsize=6.0, ha='center')
    ax.set_xlim(-78.5, -69.5); ax.set_ylim(-78.5, -71.5)
    ax.set_xlabel('Original AELUMA latitude (°)')
    ax.set_ylabel('Relocated latitude (°)')
    ax.legend(loc='upper left', fontsize=5.6, handletextpad=0.3)
    fs.panel_label(ax, 'b')

    # Panel (c): Band 4 Gold + High-Confidence P+S Relocation Completeness (Before vs After beam BP)
    ax = axes[1]
    tiers = ['Gold\n(n=555)', 'High-conf.\n(n=1,074)', 'Combined\n(n=1,629)']
    j3_pct = [291/555*100, 466/1074*100, 757/1629*100]
    bp_pct = [260/555*100, 600/1074*100, 860/1629*100]
    xb = np.arange(3)
    ax.bar(xb, j3_pct, width=0.55, facecolor='0.62', edgecolor='black', lw=0.7, label='3C joint P+S (pick)')
    ax.bar(xb, bp_pct, width=0.55, bottom=j3_pct, facecolor='black', edgecolor='black', lw=0.7, label='beam P+S BP (pick-free)')
    for i, (a, b) in enumerate(zip(j3_pct, bp_pct)):
        ax.text(i, a + b + 2.5, f'{a+b:.1f}%', ha='center', va='bottom', fontsize=6.5)
    ax.set_xticks(xb); ax.set_xticklabels(tiers, fontsize=6.3)
    ax.set_ylim(0, 118)
    ax.set_ylabel('Range-constrained (%)')
    ax.legend(loc='lower right', fontsize=5.6)
    fs.panel_label(ax, 'c')

    # Panel (d): Band 1 Plane-Wave vs Curved-Wavefront Velocity (Pine Island curvature fix)
    ax = axes[2]
    ev = b1c[(b1c['semb_curved'] >= 0.60) & (~b1c['usgs_match'])].copy()
    is_pig = (ev['baz_14'] >= 340) | (ev['baz_14'] <= 35)
    ax.scatter(ev.loc[~is_pig, 'vel_14'], ev.loc[~is_pig, 'vel_curved'], s=7, facecolor='0.72', edgecolor='none',
               alpha=0.6, label='Other azimuths')
    ax.scatter(ev.loc[is_pig, 'vel_14'], ev.loc[is_pig, 'vel_curved'], s=10, facecolor='none', edgecolor='black',
               lw=0.55, alpha=0.8, label='Pine Island sector')
    p_pig = b1c[(b1c['pham_match'] == True) & (b1c['pham_cluster'] == 'Pine Island')]
    ax.scatter(p_pig['vel_14'], p_pig['vel_curved'], marker='*', s=42, facecolor='black', edgecolor='black',
               lw=0.4, zorder=8, label='Pham PIG')
    ax.plot([2.4, 4.6], [2.4, 4.6], 'k--', lw=0.6)
    ax.axvline(3.72, color='0.45', linestyle=':', lw=0.8)
    ax.set_xlim(2.4, 4.6); ax.set_ylim(2.4, 4.05)
    ax.set_xlabel('Plane-wave velocity (km/s)')
    ax.set_ylabel('Curved-wavefront velocity (km/s)')
    ax.legend(loc='lower right', fontsize=5.5, handletextpad=0.3)
    fs.panel_label(ax, 'd')

    cap = ("Four-stage progressive detection-to-enhancement workflow combining aeluma_python, beam, and POLENET. "
           "(a) Stage-by-stage diagnostic pipeline showing how each failure mode motivates the next algorithmic step "
           "from blind 1--4 Hz triad detection through pick-free P+S back-projection, multi-band curved-wavefront "
           "beamforming, and POLENET-purified array template matching. (b) Original AELUMA latitude versus relocated "
           "latitude for 3C joint P+S events (gray; n = 993) and pick-free beam P+S back-projection events (open black "
           "circles; n = 860); offshore overshoots north of -73.5 deg collapse onto the Pine Island and Thwaites "
           "calving fronts (shaded band). (c) Range-constrained completeness for high-confidence Band 4 detections "
           "rises from 46.5% (pick-based 3C P+S) to 99.3% (1,617/1,629) once beam pick-free P+S back-projection is "
           "added. (d) Band 1 (0.02--0.05 Hz) plane-wave apparent velocity versus curved-wavefront Rayleigh velocity; "
           "near-field Pine Island events (median curved range 178 km) drop below the 3.72 km/s cutoff (dotted line), "
           "lifting non-USGS Pham (2025) recall from 66% to 90%.")
    save_both(fig, 'fig2_aeluma_beam_relocation', cap)


# ==============================================================================
# FIGURE 3: POLENET Purification Diagnostic & Calibrated Ms FMD (FakeQuake style!)
# ==============================================================================
def make_fig3():
    df = pd.read_csv(os.path.join(PROJ_DIR, 'band1_polenet_purified_ms_2020_2021.csv'))
    pham = pd.read_csv(PHAM_CSV)
    pham['dt'] = pd.to_datetime(pham['relocated_time'], utc=True).dt.tz_localize(None)
    ph20 = pham[(pham['dt'] >= '2019-12-29') & (pham['dt'] <= '2021-12-27') & (pham['location_cluster'].isin(['Pine Island', 'Thwaites']))]

    cln = df[df['is_clean_glacial_match'] == True].copy()
    pur = df[df['is_purified_glacial_eq'] == True].copy()
    pur_nc = pur[~pur['usgs_overlap']].copy()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(fs.WIDTH, 2.95))
    plt.subplots_adjust(wspace=0.28)

    # Panel (a): Frequency-Magnitude Distribution modeled directly after FakeQuake qtm_fmd.png!
    bins = np.arange(1.2, 3.21, 0.2)
    ctrs = 0.5 * (bins[:-1] + bins[1:])
    h_all, _ = np.histogram(cln.loc[~cln['usgs_overlap'], 'Ms_cal'].dropna(), bins=bins)
    h_pur, _ = np.histogram(pur_nc['Ms_cal'].dropna(), bins=bins)
    h_ph, _ = np.histogram(ph20['Ms_BB'].dropna(), bins=bins)

    m_a = h_all > 0; m_p = h_pur > 0; m_ph = h_ph > 0
    ax1.plot(ctrs[m_a], h_all[m_a], 'o-', color='0.58', mfc='white', mec='0.58', ms=4.2, lw=1.0,
             label=f'All Band 1 matches ({int(h_all.sum())})')
    ax1.plot(ctrs[m_p], h_pur[m_p], 's-', color='black', mfc='white', mec='black', ms=4.4, lw=1.2,
             label=f'POLENET-purified ({int(h_pur.sum())})')
    ax1.plot(ctrs[m_ph], h_ph[m_ph], '^-', color='black', mfc='black', mec='black', ms=4.2, lw=0.9, ls='--',
             label=f'Pham (2025) PIG+Thw ({int(h_ph.sum())})')
    ax1.set_yscale('log')
    ax1.set_xlim(1.2, 3.2); ax1.set_ylim(0.7, 320)
    ax1.axvline(1.8, color='black', linestyle=':', lw=0.7)
    ax1.axvline(2.2, color='0.55', linestyle=':', lw=0.7)
    ax1.text(1.76, 175, '$M_c\\approx1.8$', ha='right', fontsize=6.3)
    ax1.text(2.24, 150, 'Pham\n$M_c\\approx2.2$', ha='left', fontsize=6.1, color='0.35')
    ax1.set_xlabel('Calibrated surface-wave magnitude ($M_s$)')
    ax1.set_ylabel('Events per 0.2 $M_s$, 2020\u20132021')
    ax1.legend(loc='lower left', fontsize=6.0)
    fs.panel_label(ax1, 'a')

    # Panel (b): POLENET Arrival-Sign Purification Space (yt_dt_BYRD vs SubN/SubS amplitude ratio)
    sub_b = cln[cln['yt_dt_BYRD'].notna()].copy()
    rej = sub_b[sub_b['polenet_status'] == 'polenet_rejected_ridge_tele']
    pig = sub_b[(sub_b['polenet_status'] == 'polenet_confirmed_local') & (sub_b['cluster'] == 'Pine Island')]
    thw = sub_b[(sub_b['polenet_status'] == 'polenet_confirmed_local') & (sub_b['cluster'] == 'Thwaites')]
    dot = sub_b[sub_b['polenet_status'] == 'polenet_confirmed_dotson_getz']

    ax2.axvspan(-240, -30, color='0.91', zorder=0)
    ax2.scatter(rej['yt_dt_BYRD'], np.clip(rej['amp_ratio_N_over_S'], 0.8, 2.9), marker='x', s=18,
                color='0.52', lw=0.8, label=f'Rejected ridge/tele (n={len(rej)})', zorder=3)
    ax2.scatter(thw['yt_dt_BYRD'], np.clip(thw['amp_ratio_N_over_S'], 0.8, 2.9), marker='o', s=16,
                facecolor='white', edgecolor='black', lw=0.65, label=f'Thwaites local (n={len(thw)})', zorder=5)
    ax2.scatter(dot['yt_dt_BYRD'], np.clip(dot['amp_ratio_N_over_S'], 0.8, 2.9), marker='^', s=18,
                facecolor='0.75', edgecolor='black', lw=0.55, label=f'Dotson/Getz (n={len(dot)})', zorder=6)
    ax2.scatter(pig['yt_dt_BYRD'], np.clip(pig['amp_ratio_N_over_S'], 0.8, 2.9), marker='s', s=15,
                facecolor='black', edgecolor='black', lw=0.4, label=f'Pine Island local (n={len(pig)})', zorder=7)
    ax2.axvline(-30, color='black', linestyle='--', lw=0.7)
    ax2.axvline(15, color='black', linestyle=':', lw=0.7)
    ax2.text(-135, 2.90, 'Western ridge /\nteleseisms', ha='center', va='top', fontsize=6.3, color='0.35')
    ax2.text(125, 2.90, 'Outward local\nglacial EQs', ha='center', va='top', fontsize=6.3)
    ax2.set_xlim(-220, 235); ax2.set_ylim(0.95, 3.05)
    ax2.set_xlabel('YT.BYRD arrival relative to TIME T2 (s)')
    ax2.set_ylabel('Near-field amplitude ratio (T2 / T1)')
    ax2.legend(loc='lower left', fontsize=5.7, handletextpad=0.3)
    fs.panel_label(ax2, 'b')

    cap = ("Magnitude completeness and POLENET arrival-sign purification of the Band 1 template-matched catalog. "
           "(a) Non-coda frequency--magnitude distribution in 0.2 Ms bins comparing all Band 1 template matches "
           "(open gray circles), the POLENET-purified catalog (open black squares; n = 413 non-coda, 435 total), "
           "and the Pham (2025) Pine Island and Thwaites benchmark (filled triangles; n = 55). Regional array "
           "matching lowers completeness from Mc ~ 2.2 to Mc ~ 1.8 and adds 173 events below Ms 2.0. "
           "(b) YT.BYRD arrival time relative to TIME T2 versus T2/T1 near-field amplitude ratio for POLENET-detected "
           "matches. Outward-propagating Pine Island (filled squares), Thwaites (open circles), and Dotson/Getz "
           "(gray triangles; YT.BEAR < -50 s) glacial earthquakes arrive at YT.BYRD +15 to +190 s after TIME, "
           "cleanly separating from azimuth-aligned western oceanic-ridge earthquakes arriving at YT.BYRD before TIME (shaded, x).")
    save_both(fig, 'fig3_polenet_fmd_purification', cap)


# ==============================================================================
# FIGURE 4: The Uncataloged Nov-Dec 2020 Pine Island Swarm (4 panels!)
# ==============================================================================
def make_fig4(sta_df):
    df = pd.read_csv(os.path.join(PROJ_DIR, 'band1_polenet_purified_ms_2020_2021.csv'))
    pham = pd.read_csv(PHAM_CSV)
    pham['dt'] = pd.to_datetime(pham['relocated_time'], utc=True).dt.tz_localize(None)
    ph20 = pham[(pham['dt'] >= '2019-12-29') & (pham['dt'] <= '2021-12-27') & (pham['location_cluster'].isin(['Pine Island', 'Thwaites']))]
    rad_obs = pd.read_csv(os.path.join(MS_DATA, 'pig_csf_station_amplitudes.csv'))
    rad_fits = pd.read_csv(os.path.join(MS_DATA, 'pig_csf_radiation_fits.csv'))

    pur = df[df['is_purified_glacial_eq'] == True].copy()
    pur['dt'] = pd.to_datetime(pur['datetime'], format='mixed')

    fig = plt.figure(figsize=(fs.WIDTH, 5.2))
    gs = fig.add_gridspec(2, 2, hspace=0.38, wspace=0.30)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1], projection='polar')

    # Panel (a): 2-Year Monthly Timeline of POLENET-Purified Glacial EQs vs Pham (2025)
    months = pd.period_range('2020-01', '2021-12', freq='M')
    xm = np.arange(len(months))
    pm = pur['dt'].dt.to_period('M')
    m_thw = np.array([((pm == m) & (pur['cluster'] == 'Thwaites')).sum() for m in months])
    m_pig = np.array([((pm == m) & (pur['cluster'] == 'Pine Island')).sum() for m in months])
    ph_m = ph20['dt'].dt.to_period('M')
    m_ph = np.array([(ph_m == m).sum() for m in months])

    ax_a.bar(xm, m_thw, width=0.78, facecolor='0.78', edgecolor='black', lw=0.5, label=f'Thwaites/Dotson (n={int(m_thw.sum())})')
    ax_a.bar(xm, m_pig, width=0.78, bottom=m_thw, facecolor='black', edgecolor='black', lw=0.5, label=f'Pine Island (n={int(m_pig.sum())})')
    ax_a.plot(xm, m_ph, 'o-', color='0.30', mfc='white', mec='black', ms=3.2, lw=0.9, label=f'Pham (2025) (n={len(ph20)})')
    ax_a.axvline(11.5, color='0.55', linestyle='--', lw=0.6)
    ax_a.set_xticks(xm[::4]); ax_a.set_xticklabels([str(m)[2:] for m in months[::4]], fontsize=6.5)
    ax_a.set_ylabel('Purified glacial EQs / month')
    ax_a.set_xlabel('Year\u2013month')
    ax_a.set_ylim(0, 66)
    ax_a.legend(loc='upper right', fontsize=5.8)
    fs.panel_label(ax_a, 'a')

    # Panel (b): Daily Cadence of the Nov-Dec 2020 Pine Island Swarm (n=77 purified)
    pig_w = pur[(pur['cluster'] == 'Pine Island') & (pur['dt'] >= '2020-10-20') & (pur['dt'] <= '2021-01-05')].copy()
    days = pd.date_range('2020-10-20', '2021-01-05', freq='D')
    pd_d = pig_w['dt'].dt.floor('D')
    d_yt = np.array([((pd_d == d) & (pig_w['polenet_status'].str.startswith('polenet_confirmed'))).sum() for d in days])
    d_to = np.array([((pd_d == d) & (pig_w['polenet_status'] == 'time_only_small_local')).sum() for d in days])
    xd = np.arange(len(days))
    i_n11 = int((pd.Timestamp('2020-11-11') - days[0]).days)
    i_n16 = int((pd.Timestamp('2020-11-16') - days[0]).days)
    ax_b.axvspan(i_n11 - 0.5, i_n16 + 0.5, color='0.89', zorder=0)
    ax_b.bar(xd, d_yt, width=0.85, facecolor='black', edgecolor='black', lw=0.4, label='POLENET-confirmed (n=66)')
    ax_b.bar(xd, d_to, width=0.85, bottom=d_yt, facecolor='0.72', edgecolor='black', lw=0.4, label='TIME-only small (n=11)')
    ax_b.text(i_n11 + 2.5, 6.4, 'Nov 11\u201316\n(22 events)', ha='center', va='bottom', fontsize=6.1)
    ax_b.set_xticks(xd[::14]); ax_b.set_xticklabels([d.strftime('%b %d') for d in days[::14]], fontsize=6.4)
    ax_b.set_ylim(0, 7.8)
    ax_b.set_ylabel('Pine Island EQs / day')
    ax_b.set_xlabel('Date (2020\u20132021)')
    ax_b.legend(loc='upper right', fontsize=5.8)
    fs.panel_label(ax_b, 'b')

    # Panel (c): 700-km Independent POLENET Repeating Twin Overlay (pure grayscale FakeQuake style!)
    iris = Client('IRIS', timeout=25)
    yt_ord = [('TIME', 'T2', 0), ('YT', 'DNTW', 15), ('YT', 'THUR', 52), ('YT', 'BEAR', 73),
              ('YT', 'WAIS', 100), ('YT', 'BYRD', 142), ('YT', 'WHIT', 189)]
    sos1 = butter(4, [0.02, 0.05], btype='bandpass', fs=1.0, output='sos')
    ev_p = [('2020-11-12T11:44:57', 'black', 0.9, 'Nov 12 11:44'),
            ('2020-11-24T06:18:30', '0.55', 0.85, 'Nov 24 06:18')]
    yticks, ylbls = [], []
    for k, (net, sta, edt) in enumerate(yt_ord):
        y0 = len(yt_ord) - k
        yticks.append(y0); ylbls.append(f'{sta}' if net == 'YT' else 'TIME T2')
        for dts, col, lw, lbl in ev_p:
            if net == 'TIME':
                tt, ww = load_t2_beam(dts, 50, 270, 0.02, 0.05, 1.0, sta_df)
                if np.max(np.abs(ww)) > 0:
                    ax_c.plot(tt, y0 + ww / np.max(np.abs(ww)) * 0.42, color=col, lw=lw, label=lbl if k == 0 else None)
            else:
                te = UTCDateTime(dts)
                try:
                    st = iris.get_waveforms(net, sta, '*', 'LHZ', te - 170, te + 390)
                    st.merge(method=1, fill_value=0.0)
                    tr = st[0]; tr.data = tr.data.astype(np.float64); tr.detrend('demean')
                    if abs(tr.stats.sampling_rate - 1.0) > 0.05: tr.resample(1.0)
                    tr.trim(te - 170, te + 390, pad=True, fill_value=0.0)
                    x = sosfiltfilt(sos1, tr.data)[120:440]
                    tt = np.arange(len(x)) - 50.0
                    if np.max(np.abs(x)) > 0:
                        ax_c.plot(tt, y0 + x / np.max(np.abs(x)) * 0.42, color=col, lw=lw)
                except Exception:
                    pass
    ax_c.axvline(0, color='0.55', linestyle=':', lw=0.7)
    ax_c.set_yticks(yticks); ax_c.set_yticklabels(ylbls, fontsize=6.5)
    ax_c.set_xlim(-50, 265)
    ax_c.set_xlabel('Time relative to TIME T2 (s)')
    ax_c.legend(loc='upper right', fontsize=5.8)
    fs.panel_label(ax_c, 'c')

    # Panel (d): Azimuthal Single-Force (CSF) Radiation Pattern for Nov 2020 PIG Swarm vs Pham PIG!
    ax_d.set_theta_zero_location('N'); ax_d.set_theta_direction(-1)
    # Normalize each swarm event's A_Z_corr by its fitted peak A0 and plot stacked observed points + model!
    th_grid = np.linspace(0, 2*np.pi, 360)
    phi_med = np.radians(20.0)  # median fitted axis across the 6 Nov 2020 swarm events (16-24 deg / 196-204 deg)
    ax_d.plot(th_grid, np.abs(np.cos(th_grid - phi_med)), 'k-', lw=1.1, label='Single force (20°/200°)')
    # Plot normalized amplitudes from top swarm events & Pham calibration events
    for grp_prefix, mk, col, mfc, lbl in [('Swarm_', 'o', 'black', 'black', 'Nov 2020 swarm (6 evs)'),
                                          ('Pham_', 's', '0.45', 'white', 'Pham Apr 2020 PIG (3 evs)')]:
        evs = [e for e in rad_obs['event'].unique() if e.startswith(grp_prefix)]
        th_p, amp_p = [], []
        for evn in evs:
            sub_e = rad_obs[rad_obs['event'] == evn]
            fr = rad_fits[rad_fits['event'] == evn]
            if not len(fr): continue
            phi_e = np.radians(float(fr.iloc[0]['force_axis_deg']))
            az_r = np.radians(sub_e['az_deg'].to_numpy())
            av = sub_e['A_Z_corr'].to_numpy()
            pred = np.abs(np.cos(az_r - phi_e))
            a0 = np.dot(av, pred) / max(np.dot(pred, pred), 1e-12)
            th_p.extend(az_r); amp_p.extend(np.clip(av / max(a0, 1e-12), 0, 1.35))
        ax_d.scatter(th_p, amp_p, marker=mk, s=16, edgecolor=col, facecolor=mfc, lw=0.65, alpha=0.85, label=lbl, zorder=6)
    ax_d.set_rlim(0, 1.35); ax_d.set_rticks([0.5, 1.0])
    ax_d.tick_params(axis='both', labelsize=6.2)
    ax_d.grid(color='0.80', linestyle=':', lw=0.5)
    ax_d.legend(loc='lower right', bbox_to_anchor=(1.32, -0.14), fontsize=5.6)
    fs.panel_label(ax_d, 'd', x=-0.10, y=1.06)

    cap = ("The uncataloged November--December 2020 Pine Island Glacier glacial-earthquake swarm. "
           "(a) Monthly counts of the POLENET-purified catalog (n = 435; Pine Island in black, Thwaites/Dotson in gray) "
           "versus Pham (2025) (open circles; n = 55). (b) Daily Pine Island counts from 20 October 2020 to 5 January 2021, "
           "showing the 77 purified events (66 POLENET-confirmed) peaking in a 22-event burst on 11--16 November (shaded). "
           "(c) Vertical 0.02--0.05 Hz waveforms across TIME T2 and six POLENET stations spanning 700 km for two swarm events "
           "12 days apart (12 November, black; 24 November, gray), matching in phase and inter-station moveout to +-2 s. "
           "(d) Normalized azimuthal Rayleigh-wave amplitude pattern from Pine Island Glacier for six November 2020 swarm "
           "events (filled circles) and three April 2020 Pham (2025) calibration events (open squares), fitting a consistent "
           "near-horizontal single-force axis oriented NNE--SSW (20/200 deg; solid curve).")
    save_both(fig, 'fig4_pig_nov_dec_2020_swarm', cap)


# ==============================================================================
# FIGURE 5: Dual-Band Calving Physics (1-4 Hz Brittle Precursor -> 20-50 s Capsize)
# ==============================================================================
def make_fig5(sta_df):
    df = pd.read_csv(os.path.join(PROJ_DIR, 'band1_polenet_purified_ms_2020_2021.csv'))
    pur = df[df['is_purified_glacial_eq'] == True].copy()
    pur['dt'] = pd.to_datetime(pur['datetime'], format='mixed')

    fig = plt.figure(figsize=(fs.WIDTH, 3.05))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.25, 1.0], hspace=0.14, wspace=0.30)
    ax_hf = fig.add_subplot(gs[0, 0])
    ax_lp = fig.add_subplot(gs[1, 0], sharex=ax_hf)
    ax_h = fig.add_subplot(gs[:, 1])

    # Panel (a): Dual-band T2 beam for 2020-11-12 11:44:57 (FakeQuake stacked monochrome aesthetic!)
    ev_s = '2020-11-12T11:44:57'
    t_hf, w_hf = load_t2_beam(ev_s, 130, 110, 1.0, 4.0, 20.0, sta_df)
    t_lp, w_lp = load_t2_beam(ev_s, 130, 110, 0.02, 0.05, 4.0, sta_df)
    ax_hf.axvspan(-65, -5, color='0.90', zorder=0)
    ax_hf.plot(t_hf, w_hf / (np.max(np.abs(w_hf)) + 1e-12), 'k-', lw=0.55)
    ax_hf.axvline(0, color='0.45', linestyle=':', lw=0.7)
    ax_hf.set_ylim(-1.15, 1.15); ax_hf.set_ylabel('1\u20134 Hz')
    ax_hf.text(105, 0.85, '2020-11-12 11:44', ha='right', va='top', fontsize=6.3)
    plt.setp(ax_hf.get_xticklabels(), visible=False)
    fs.panel_label(ax_hf, 'a')

    ax_lp.axvspan(-65, -5, color='0.90', zorder=0)
    ax_lp.plot(t_lp, w_lp / (np.max(np.abs(w_lp)) + 1e-12), 'k-', lw=0.95)
    ax_lp.axvline(0, color='0.45', linestyle=':', lw=0.7)
    ax_lp.set_xlim(-130, 110); ax_lp.set_ylim(-1.15, 1.15)
    ax_lp.set_ylabel('0.02\u20130.05 Hz')
    ax_lp.set_xlabel('Time relative to Band 1 peak (s)')

    # Panel (b): Precursor lag histogram (Pine Island vs Thwaites/Dotson)
    m_pre = (pur['hf_T2_snr'] >= 3.5) & (pur['hf_T2_lag_s'] <= 15.0)
    pig_l = pur.loc[m_pre & (pur['cluster'] == 'Pine Island'), 'hf_T2_lag_s'].dropna()
    thw_l = pur.loc[m_pre & (pur['cluster'] == 'Thwaites'), 'hf_T2_lag_s'].dropna()
    bins = np.arange(-120, 21, 10)
    ax_h.hist(pig_l, bins=bins, facecolor='0.25', edgecolor='black', lw=0.6, alpha=0.85,
              label=f'Pine Island ({len(pig_l)}/188, 68%; med {pig_l.median():.1f} s)')
    ax_h.hist(thw_l, bins=bins, facecolor='none', edgecolor='0.50', lw=1.1, hatch='///',
              label=f'Thwaites/Dotson ({len(thw_l)}/247, 34%; med {thw_l.median():.1f} s)')
    ax_h.axvline(0, color='black', linestyle=':', lw=0.7)
    ax_h.axvline(pig_l.median(), color='black', linestyle='--', lw=0.8)
    ax_h.set_xlim(-120, 20); ax_h.set_ylim(0, 68)
    ax_h.set_xlabel('1\u20134 Hz peak minus Band 1 peak (s)')
    ax_h.set_ylabel('Events')
    ax_h.legend(loc='upper left', fontsize=5.7)
    fs.panel_label(ax_h, 'b')

    cap = ("Dual-band calving fracture precursors preceding 20--50 s glacial-earthquake capsize pulses. "
           "(a) Stacked T2 vertical waveforms for a November 2020 Pine Island swarm event (2020-11-12 11:44:57) "
           "filtered at 1--4 Hz (top) and 0.02--0.05 Hz (bottom); an energetic brittle fracture burst (shaded) "
           "ramps up 50--10 s ahead of the long-period Rayleigh wave. (b) Lag between the 1--4 Hz T2 envelope peak "
           "(SNR >= 3.5) and the 0.02--0.05 Hz detection time across the POLENET-purified catalog. Coherent high-frequency "
           "precursors occur in 68% of all Pine Island events (86% during the Nov--Dec 2020 swarm; median lag -16.4 s, "
           "dashed line) and 34% of Thwaites/Dotson events (median lag -4.8 s).")
    save_both(fig, 'fig5_dualband_precursors', cap)


# ==============================================================================
# FIGURE 6: Band 3 (0.25-0.70 Hz) Harmonic Tremor Seasonality & Decomposition
# ==============================================================================
def make_fig6(sta_df):
    b3 = pd.read_csv(os.path.join(MS_DATA, 'band3_clean_seasonality_hv.csv'))

    fig = plt.figure(figsize=(fs.WIDTH, 3.85))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.05], hspace=0.40, wspace=0.28)
    ax_f = fig.add_subplot(gs[0, 0])
    ax_s = fig.add_subplot(gs[0, 1])
    gs_bl = gs[1, 0].subgridspec(2, 1, height_ratios=[0.85, 1.15], hspace=0.08)
    ax_tw = fig.add_subplot(gs_bl[0, 0]); ax_ts = fig.add_subplot(gs_bl[1, 0], sharex=ax_tw)
    gs_br = gs[1, 1].subgridspec(2, 1, height_ratios=[0.85, 1.15], hspace=0.08)
    ax_hw = fig.add_subplot(gs_br[0, 0]); ax_hs = fig.add_subplot(gs_br[1, 0], sharex=ax_hw)

    # Panel (a): Feature space (Crest Factor vs Envelope Excess Kurtosis)
    tr = b3[b3['b3_class'] == 'discrete_transient']
    hm = b3[b3['b3_class'] == 'harmonic_tremor_microseism']
    hy = b3[b3['b3_class'] == 'emergent_hybrid']
    ax_f.scatter(hm['crest_factor'], np.clip(hm['env_kurtosis'], -2, 32), marker='o', s=18,
                 facecolor='white', edgecolor='0.45', lw=0.7, label=f'Harmonic tremor (n={len(hm)})')
    ax_f.scatter(hy['crest_factor'], np.clip(hy['env_kurtosis'], -2, 32), marker='s', s=18,
                 facecolor='0.72', edgecolor='black', lw=0.6, label=f'Hybrid (n={len(hy)})')
    ax_f.scatter(tr['crest_factor'], np.clip(tr['env_kurtosis'], -2, 32), marker='^', s=20,
                 facecolor='black', edgecolor='black', lw=0.5, label=f'Discrete transient (n={len(tr)})')
    ax_f.axvline(3.5, color='0.55', linestyle='--', lw=0.6)
    ax_f.axhline(5.0, color='0.55', linestyle='--', lw=0.6)
    ax_f.set_xlim(1.3, 11.8); ax_f.set_ylim(-2, 33)
    ax_f.set_xlabel('Envelope crest factor')
    ax_f.set_ylabel('Envelope excess kurtosis')
    ax_f.legend(loc='upper left', fontsize=5.7)
    fs.panel_label(ax_f, 'a')

    # Panel (b): Calendar-Month Seasonality (Feb=17 & Oct-Nov=18 open-water/polynya vs Jun-Sep=1 sea-ice!)
    mons = np.arange(1, 13)
    c_hm = np.array([(hm['month'] == m).sum() for m in mons])
    c_tr = np.array([(tr['month'] == m).sum() for m in mons])
    ax_s.axvspan(5.5, 9.5, color='0.90', zorder=0)
    ax_s.bar(mons - 0.18, c_hm, width=0.36, facecolor='black', edgecolor='black', lw=0.5, label='0.31 Hz tremor (med 0.51 hr)')
    ax_s.bar(mons + 0.18, c_tr, width=0.36, facecolor='white', edgecolor='black', lw=0.6, label='Transients (med 0.03 hr)')
    ax_s.text(7.5, 13.5, 'Winter sea-ice\ncover (Jun\u2013Sep)', ha='center', va='top', fontsize=6.0, color='0.30')
    ax_s.set_xticks(mons); ax_s.set_xticklabels(['J', 'F', 'M', 'A', 'M', 'J', 'J', 'A', 'S', 'O', 'N', 'D'], fontsize=6.5)
    ax_s.set_ylim(0, 23.5)
    ax_s.set_xlabel('Calendar month (2020\u20132021 combined)')
    ax_s.set_ylabel('Clean Band 3 events')
    ax_s.legend(loc='upper right', fontsize=5.6)
    fs.panel_label(ax_s, 'b')

    # Panels (c) & (d): Grayscale waveform + spectrogram comparison (Discrete transient vs 0.31 Hz harmonic tremor)
    r_tr = tr.sort_values('snr_N', ascending=False).iloc[0]
    r_hm = hm[hm['semb_N'] >= 0.82].sort_values('snr_N', ascending=False).iloc[0]
    for (aw, as_, r, plbl, tag) in [
        (ax_tw, ax_ts, r_tr, 'c', 'Transient (2021-09-11)'),
        (ax_hw, ax_hs, r_hm, 'd', '0.31 Hz tremor (2021-10-02)'),
    ]:
        t_b3, w_b3 = load_t2_beam(r['datetime'], 135, 135, 0.25, 0.70, 10.0, sta_df)
        _, w_wd = load_t2_beam(r['datetime'], 135, 135, 0.10, 1.40, 10.0, sta_df)
        aw.plot(t_b3, w_b3 / (np.max(np.abs(w_b3)) + 1e-12), 'k-', lw=0.55)
        aw.axvline(0, color='0.55', linestyle=':', lw=0.6)
        aw.set_ylim(-1.15, 1.15); aw.set_yticks([])
        aw.text(130, 0.92, tag, ha='right', va='top', fontsize=6.0,
                bbox=dict(boxstyle='square,pad=0.1', facecolor='white', edgecolor='none', alpha=0.85))
        plt.setp(aw.get_xticklabels(), visible=False)
        fs.panel_label(aw, plbl)

        f_sp, t_sp, Sxx = spectrogram(w_wd, fs=10.0, nperseg=128, noverlap=112)
        t_sp = t_sp - 135.0
        fm = (f_sp >= 0.12) & (f_sp <= 1.15)
        S_db = 10.0 * np.log10(Sxx[fm, :] + 1e-12)
        vm = np.percentile(S_db, 99)
        as_.pcolormesh(t_sp, f_sp[fm], S_db, shading='gouraud', cmap='gray_r', vmin=vm - 24, vmax=vm)
        as_.axhline(0.25, color='0.4', linestyle=':', lw=0.5)
        as_.axhline(0.70, color='0.4', linestyle=':', lw=0.5)
        as_.set_xlim(-135, 135); as_.set_ylim(0.12, 1.12)
        as_.set_xlabel('Time relative to detection (s)')
        if plbl == 'c':
            as_.set_ylabel('Frequency (Hz)')

    cap = ("Decomposition and sea-ice seasonality of Band 3 (0.25--0.70 Hz) unaliased sub-array detections. "
           "(a) Envelope crest factor versus excess kurtosis separating Gaussian harmonic wave-trains (open circles; "
           "n = 48, median kurtosis 0.67) from impulsive regional transients (filled triangles; n = 19, median kurtosis "
           "10.4) and hybrid bursts (gray squares; n = 3). (b) Combined 2020--2021 calendar-month distribution showing "
           "that 0.31 Hz harmonic tremor bursts (77% beamed from Pine Island Bay, circular mean 357 deg; median episode "
           "persistence 0.51 hr, H/V = 1.30) vanish during winter sea-ice cover (Jun--Sep, shaded: 1/48) and peak during "
           "austral open-water/polynya months (Feb: 17; Oct--Nov: 18). (c, d) Stacked T2 waveforms (0.25--0.70 Hz) and "
           "grayscale spectrograms (0.12--1.12 Hz) contrasting a discrete regional transient (c; 2021-09-11) with a "
           "sustained narrowband 0.31 Hz Pine Island Bay microseism/tremor wave-train (d; 2021-10-02).")
    save_both(fig, 'fig6_band3_tremor_seasonality', cap)


def main():
    sta_df = load_time_stations()
    make_fig1(sta_df)
    make_fig2(sta_df)
    make_fig3()
    make_fig4(sta_df)
    make_fig5(sta_df)
    make_fig6(sta_df)
    print("ALL 6 FAKEQUAKE-STYLE MANUSCRIPT FIGURES GENERATED!", flush=True)


if __name__ == '__main__':
    main()
