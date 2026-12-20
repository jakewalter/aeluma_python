#!/usr/bin/env python3
"""
Generate 4 publication-quality figures for the Deep 3-Task Expansion:
  01_band1_template_matching_deep.png  — ~/beam Gibbons & Ringdal Band 1 template matching + waveform mirror & coda rescue
  02_band1_curved_wavefront_fix.png    — Plane-wave vs Curved-wavefront Band 1 PIG recovery & near-field map
  03_antarctic_fdsn_triangulation.png  — Full Antarctic continent POLENET/ANET/IU FDSN cross-location + record sections
  04_band3_transient_vs_tremor.png     — Band 3 discrete transients vs 0.3-0.5 Hz harmonic tremor feature space & spectrograms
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
from obspy import read, UTCDateTime, Stream
from obspy.clients.fdsn import Client
from obspy.geodetics import gps2dist_azimuth
from scipy.signal import butter, sosfiltfilt, spectrogram

warnings.filterwarnings('ignore')

PROJ_DIR = '/scratch2/time/day_volumes'
OUT_DIR = '/home/jwalter/aeluma_python/plots_deep3'
ART_DIR = '/home/jwalter/.gemini/antigravity/brain/8df1323d-0ddd-4e1e-8ce3-6fa1419b7500/deep3_plots'
PHAM_CSV = '/home/jwalter/.gemini/antigravity/brain/8df1323d-0ddd-4e1e-8ce3-6fa1419b7500/scratch/pham2025/TableS1.csv'
TPL_CSV = '/home/jwalter/.gemini/antigravity/brain/8df1323d-0ddd-4e1e-8ce3-6fa1419b7500/scratch/deep_3tasks/templates/band1_template_bank.csv'

os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(ART_DIR, exist_ok=True)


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
    df['subarray'] = np.where(df['lat'] > -76.9, 'SubN', 'SubS')
    return df.sort_values('lat', ascending=False).reset_index(drop=True)


def load_time_window_band1(dt_str, t_pre=60.0, t_post=180.0, sta_df=None):
    """Fast 1 Hz Band 1 (0.02-0.05 Hz) window extractor for plotting."""
    t_ev = UTCDateTime(dt_str)
    ds = t_ev.strftime('%Y%m%d')
    day_dir = os.path.join(PROJ_DIR, ds)
    files = sorted(glob.glob(os.path.join(day_dir, '*HHZ*.mseed')) + glob.glob(os.path.join(day_dir, '*HHZ')))
    if not files:
        files = sorted([f for f in glob.glob(os.path.join(day_dir, '*')) if 'HHZ' in os.path.basename(f)])
    sos = butter(4, [0.02, 0.05], btype='bandpass', fs=4.0, output='sos')
    t0 = t_ev - t_pre
    t1 = t_ev + t_post
    t_pad0 = t0 - 180.0
    t_pad1 = t1 + 180.0
    sta_set = set(sta_df['station']) if sta_df is not None else None
    out = {}
    for fp in files:
        try:
            st = read(fp, starttime=t_pad0, endtime=t_pad1)
            if not len(st):
                continue
            st.merge(method=1, fill_value=0.0)
            tr = st[0]
            sc = tr.stats.station
            if sta_set and sc not in sta_set:
                continue
            tr.data = tr.data.astype(np.float64)
            tr.trim(t_pad0, t_pad1, pad=True, fill_value=0.0)
            sr = float(tr.stats.sampling_rate)
            blk = max(1, int(round(sr / 4.0)))
            nb = len(tr.data) // blk
            x4 = tr.data[:nb * blk].reshape(nb, blk).mean(axis=1)
            x4 = x4 - np.mean(x4)
            x4 = sosfiltfilt(sos, x4)
            i0 = int(round(180.0 * 4.0))
            i1 = i0 + int(round((t_pre + t_post) * 4.0))
            if i1 <= len(x4):
                out[sc] = x4[i0:i1]
        except Exception:
            continue
    t_rel = np.arange(int(round((t_pre + t_post) * 4.0))) / 4.0 - t_pre
    return t_rel, out


def load_time_window_band3(dt_str, t_pre=150.0, t_post=150.0, sta_df=None):
    """Fast 10 Hz Band 3 (0.25-0.70 Hz) window extractor for plotting & spectrograms."""
    t_ev = UTCDateTime(dt_str)
    ds = t_ev.strftime('%Y%m%d')
    day_dir = os.path.join(PROJ_DIR, ds)
    files = sorted(glob.glob(os.path.join(day_dir, '*HHZ*.mseed')) + glob.glob(os.path.join(day_dir, '*HHZ')))
    if not files:
        files = sorted([f for f in glob.glob(os.path.join(day_dir, '*')) if 'HHZ' in os.path.basename(f)])
    sos_b3 = butter(4, [0.25, 0.70], btype='bandpass', fs=10.0, output='sos')
    sos_wide = butter(4, [0.10, 1.50], btype='bandpass', fs=10.0, output='sos')
    t0 = t_ev - t_pre
    t1 = t_ev + t_post
    t_pad0 = t0 - 60.0
    t_pad1 = t1 + 60.0
    sta_set = set(sta_df['station']) if sta_df is not None else None
    out_b3, out_wide = {}, {}
    for fp in files:
        try:
            st = read(fp, starttime=t_pad0, endtime=t_pad1)
            if not len(st):
                continue
            st.merge(method=1, fill_value=0.0)
            tr = st[0]
            sc = tr.stats.station
            if sta_set and sc not in sta_set:
                continue
            tr.data = tr.data.astype(np.float64)
            tr.trim(t_pad0, t_pad1, pad=True, fill_value=0.0)
            sr = float(tr.stats.sampling_rate)
            blk = max(1, int(round(sr / 10.0)))
            nb = len(tr.data) // blk
            x10 = tr.data[:nb * blk].reshape(nb, blk).mean(axis=1)
            x10 = x10 - np.mean(x10)
            xb3 = sosfiltfilt(sos_b3, x10)
            xw = sosfiltfilt(sos_wide, x10)
            i0 = int(round(60.0 * 10.0))
            i1 = i0 + int(round((t_pre + t_post) * 10.0))
            if i1 <= len(xb3):
                out_b3[sc] = xb3[i0:i1]
                out_wide[sc] = xw[i0:i1]
        except Exception:
            continue
    t_rel = np.arange(int(round((t_pre + t_post) * 10.0))) / 10.0 - t_pre
    return t_rel, out_b3, out_wide


def plot_01_template_matching(sta_df, out_path):
    """Plot 1: 2x2 ~/beam Gibbons & Ringdal Band 1 Template Matching Dashboard."""
    tm = pd.read_csv(os.path.join(PROJ_DIR, 'band1_template_matched_2020_2021.csv'))
    tpl_meta = pd.read_csv(TPL_CSV)
    pham = pd.read_csv(PHAM_CSV)
    pham['dt'] = pd.to_datetime(pham['relocated_time'], utc=True).dt.tz_localize(None)
    pham = pham[(pham['dt'] >= '2019-12-29') & (pham['dt'] <= '2021-12-27')]

    clean = tm[tm['is_clean_glacial_match'] == True].copy()
    clean['dt'] = pd.to_datetime(clean['datetime'], format='mixed')

    fig, axes = plt.subplots(2, 2, figsize=(17.2, 11.8), dpi=220)
    plt.subplots_adjust(hspace=0.35, wspace=0.26, top=0.90)

    # Panel A: Monthly Stacked Timeline (Thwaites vs Pine Island vs Pham 2025)
    ax = axes[0, 0]
    months = pd.period_range('2020-01', '2021-12', freq='M')
    x = np.arange(len(months))
    p_m = clean['dt'].dt.to_period('M')
    m_thw = np.array([((p_m == m) & (clean['cluster'] == 'Thwaites')).sum() for m in months])
    m_pig = np.array([((p_m == m) & (clean['cluster'] == 'Pine Island')).sum() for m in months])
    m_coda = np.array([((p_m == m) & (clean['usgs_overlap'] == True)).sum() for m in months])
    ph_m = pham['dt'].dt.to_period('M')
    m_ph = np.array([(ph_m == m).sum() for m in months])

    ax.bar(x, m_thw, width=0.72, color='#1565c0', alpha=0.88, edgecolor='#0d47a1', lw=0.5,
           label=f'Thwaites Matched (n={int((clean["cluster"]=="Thwaites").sum())})')
    ax.bar(x, m_pig, width=0.72, bottom=m_thw, color='#ef6c00', alpha=0.88, edgecolor='#bf360c', lw=0.5,
           label=f'Pine Island Matched (n={int((clean["cluster"]=="Pine Island").sum())})')
    ax.plot(x, m_ph, color='#ffd600', marker='*', ms=9, mec='#3e2723', mew=0.6, lw=1.8,
            label=f'Phạm (2025) Catalog (n={len(pham)})')
    ax.plot(x, m_coda, color='#c62828', linestyle='--', marker='D', ms=4.5, lw=1.4,
            label=f'Rescued from USGS Codas (n={int(clean["usgs_overlap"].sum())})')
    ax.axvline(11.5, color='#455a64', linestyle=':', lw=1.2)
    ax.set_xticks(x[::2]); ax.set_xticklabels([str(m) for m in months[::2]], rotation=30, ha='right', fontsize=8.5)
    ax.set_ylabel('Detected Glacial Earthquakes / Month', fontsize=10)
    n_ph_rec = clean.loc[clean['pham_match'], 'pham_evcode'].nunique()
    n_ph_tot = tm.loc[tm['pham_match'], 'pham_evcode'].nunique()
    ax.set_title(f'A. Deep Band 1 Template-Matched Catalog (n={len(clean)} Clean; {n_ph_tot}/55 Phạm)\n'
                 f'Recovers {int((~clean["pham_match"]).sum())} uncataloged glacial EQs across 2020–2021',
                 fontsize=10.5, fontweight='bold')
    ax.grid(True, linestyle=':', alpha=0.5)
    ax.legend(loc='upper right', fontsize=8.3, framealpha=0.93)

    # Panel B: Array Correlation vs Near-Field Amplitude Ratio (SubN / SubS)
    ax = axes[0, 1]
    rej = tm[~tm['is_clean_glacial_match']]
    if len(rej):
        ax.scatter(rej['array_corr'], np.clip(rej['amp_ratio_N_over_S'], 0.4, 3.5),
                   s=16, c='#b0bec5', alpha=0.45, edgecolor='none', label=f'Teleseism/Coda Suspect (n={len(rej)})', zorder=2)
    for cl, col in [('Thwaites', '#1565c0'), ('Pine Island', '#ef6c00')]:
        sub = clean[(clean['cluster'] == cl) & (~clean['usgs_overlap'])]
        ax.scatter(sub['array_corr'], np.clip(sub['amp_ratio_N_over_S'], 0.4, 3.5),
                   s=26, facecolor=col, edgecolor='#212121', lw=0.35, alpha=0.82, label=f'{cl} Clean (n={len(sub)})', zorder=5)
    coda = clean[clean['usgs_overlap'] == True]
    if len(coda):
        ax.scatter(coda['array_corr'], np.clip(coda['amp_ratio_N_over_S'], 0.4, 3.5),
                   marker='D', s=36, facecolor='#d50000', edgecolor='white', lw=0.5, alpha=0.92,
                   label=f'Coda-Rescued (n={len(coda)})', zorder=7)
    pm = clean[clean['pham_match'] == True]
    if len(pm):
        ax.scatter(pm['array_corr'], np.clip(pm['amp_ratio_N_over_S'], 0.4, 3.5),
                   marker='*', s=95, facecolor='#ffd600', edgecolor='#3e2723', lw=0.5,
                   label=f'Phạm (2025) Match (n={len(pm)})', zorder=9)
    ax.axhline(1.0, color='#546e7a', linestyle='--', lw=1.0, alpha=0.7)
    ax.axvline(0.48, color='#37474f', linestyle=':', lw=1.0, alpha=0.7)
    ax.set_xlabel('14-Station Array Cross-Correlation (Gibbons & Ringdal)', fontsize=10)
    ax.set_ylabel('Near-Field Amplitude Ratio (SubN / SubS)', fontsize=10)
    ax.set_xlim(0.42, 1.03); ax.set_ylim(0.55, 3.55)
    ax.set_title('B. Multi-Station Correlation vs. Near-Field Geometric Spreading\n'
                 'Pine Island (ratio ~2×) & Thwaites (~1.2–1.5×) cleanly separate from distant teleseisms (~1.0)',
                 fontsize=10.5, fontweight='bold')
    ax.grid(True, linestyle=':', alpha=0.5)
    ax.legend(loc='upper left', fontsize=7.9, framealpha=0.93, ncol=2)

    # Panel C & D: Waveform Mirror Overlays (Brand-new uncataloged match + Coda-rescued match)
    new_brand = clean[(~clean['pham_match']) & (~clean['in_blind_band1']) & (~clean['usgs_overlap']) & (clean['array_corr'] < 0.99)].sort_values('array_corr', ascending=False)
    coda_best = clean[(clean['usgs_overlap']) & (clean['array_corr'] < 0.99) & (~clean['pham_match'])].sort_values('array_corr', ascending=False)
    if len(coda_best) == 0:
        coda_best = clean[(clean['usgs_overlap']) & (clean['array_corr'] < 0.99)].sort_values('array_corr', ascending=False)

    tpl_dt_map = dict(zip(tpl_meta['template_id'], tpl_meta['datetime']))
    showcases = []
    if len(new_brand):
        r = new_brand.iloc[0]
        showcases.append((axes[1, 0], r, f'C. BRAND-NEW Uncataloged {r["cluster"]} Glacial EQ ({r["datetime"]})\n'
                                         f'Missed by Phạm & Blind Band 1 | CC={r["array_corr"]:.2f}, G&R={r["gr_scaled_corr"]:.1f}, SNR={r["snr_est"]:.1f}'))
    if len(coda_best):
        r = coda_best.iloc[0]
        showcases.append((axes[1, 1], r, f'D. Coda-Rescued {r["cluster"]} Glacial EQ ({r["datetime"]})\n'
                                         f'Extracted INSIDE USGS Teleseismic Coda | CC={r["array_corr"]:.2f}, G&R={r["gr_scaled_corr"]:.1f}, Ratio={r["amp_ratio_N_over_S"]:.2f}'))

    for ax, r, ttl in showcases:
        t_tpl, tr_tpl = load_time_window_band1(tpl_dt_map[r['template_id']], t_pre=45, t_post=145, sta_df=sta_df)
        t_det, tr_det = load_time_window_band1(r['datetime'], t_pre=45, t_post=145, sta_df=sta_df)
        stas_order = [s for s in sta_df['station'] if s in tr_tpl and s in tr_det]
        yticks, ylbls = [], []
        for k, sc in enumerate(stas_order):
            y0 = len(stas_order) - k
            sub_a = sta_df.loc[sta_df['station'] == sc, 'subarray'].values[0]
            col_d = '#1565c0' if sub_a == 'SubN' else '#e65100'
            w_t = tr_tpl[sc] / (np.max(np.abs(tr_tpl[sc])) + 1e-12) * 0.42
            w_d = tr_det[sc] / (np.max(np.abs(tr_det[sc])) + 1e-12) * 0.42
            ax.plot(t_tpl, y0 + w_t, color='#90a4ae', lw=1.2, alpha=0.85, label='Master Template' if k == 0 else None)
            ax.plot(t_det, y0 + w_d, color=col_d, lw=1.0, alpha=0.92,
                    label='Matched Event (SubN)' if (k == 0 and sub_a == 'SubN') else ('Matched Event (SubS)' if (sub_a == 'SubS' and 'Matched Event (SubS)' not in ax.get_legend_handles_labels()[1]) else None))
            yticks.append(y0); ylbls.append(sc)
        ax.axvline(0, color='#37474f', linestyle='--', lw=0.9, alpha=0.6)
        ax.set_yticks(yticks); ax.set_yticklabels(ylbls, fontsize=8)
        ax.set_xlabel('Time Relative to Detection (s) — Band 1 (0.02–0.05 Hz)', fontsize=9.5)
        ax.set_xlim(-45, 145)
        ax.set_title(ttl, fontsize=10.0, fontweight='bold')
        ax.legend(loc='upper right', fontsize=7.8, framealpha=0.92)
        ax.grid(True, axis='x', linestyle=':', alpha=0.45)

    fig.suptitle('~/beam Gibbons & Ringdal Multi-Station Band 1 Template Matching Across 729 Days on TIME (2020–2021)',
                 fontsize=13.5, fontweight='bold', y=0.97)
    plt.savefig(out_path, dpi=220, bbox_inches='tight', facecolor='white')
    plt.close(fig)


def plot_02_curved_wavefront(sta_df, out_path):
    """Plot 2: Plane-wave vs Curved-wavefront Band 1 Fix + Near-Field Glacial EQ Map."""
    b1 = pd.read_csv(os.path.join(PROJ_DIR, 'band1_002_005hz_curved_2020_2021.csv'))
    pham = pd.read_csv(PHAM_CSV)
    pham['dt'] = pd.to_datetime(pham['relocated_time'], utc=True).dt.tz_localize(None)
    pham = pham[(pham['dt'] >= '2019-12-29') & (pham['dt'] <= '2021-12-27')]

    evald = b1[b1['semb_curved'].notna()].copy()
    c_curv = b1[b1['is_regional_curved'] == True].copy()

    array_lat, array_lon = sta_df['lat'].mean(), sta_df['lon'].mean()
    proj = ccrs.SouthPolarStereo(central_longitude=array_lon)
    array_xy = proj.transform_point(array_lon, array_lat, ccrs.PlateCarree())

    fig = plt.figure(figsize=(17.2, 8.2), dpi=220)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.15], wspace=0.18)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1], projection=proj)

    # Panel A: Plane-Wave Apparent Velocity vs Curved-Wavefront Velocity
    # Color by whether it's in the Pine Island sector (340-35 deg) vs Thwaites (290-340) vs Other
    def sector_c(baz):
        if baz >= 340 or baz <= 35: return 'Pine Island / PIB (340°–35°)'
        elif 285 <= baz < 340: return 'Thwaites (285°–340°)'
        else: return 'Other Azimuths (35°–285°)'
    evald['sec'] = evald['baz_14'].apply(sector_c)

    for sec, col, alp, sz in [('Other Azimuths (35°–285°)', '#90a4ae', 0.45, 18),
                              ('Thwaites (285°–340°)', '#1e88e5', 0.72, 24),
                              ('Pine Island / PIB (340°–35°)', '#ef6c00', 0.85, 28)]:
        s = evald[(evald['sec'] == sec) & (~evald['usgs_match']) & (evald['semb_curved'] >= 0.60)]
        ax1.scatter(s['vel_14'], s['vel_curved'], s=sz, facecolor=col, edgecolor='#212121', lw=0.25, alpha=alp, label=f'{sec} (n={len(s)})', zorder=4)

    p_pig = evald[(evald['pham_match']) & (evald['pham_cluster'] == 'Pine Island')]
    p_thw = evald[(evald['pham_match']) & (evald['pham_cluster'] == 'Thwaites')]
    ax1.scatter(p_pig['vel_14'], p_pig['vel_curved'], marker='*', s=130, facecolor='#ffd600', edgecolor='#bf360c', lw=0.8,
                label=f'Phạm Pine Island (n={len(p_pig)})', zorder=9)
    ax1.scatter(p_thw['vel_14'], p_thw['vel_curved'], marker='*', s=110, facecolor='#00e5ff', edgecolor='#0d47a1', lw=0.7,
                label=f'Phạm Thwaites (n={len(p_thw)})', zorder=8)

    ax1.plot([2.2, 4.6], [2.2, 4.6], color='#37474f', linestyle='--', lw=1.0, alpha=0.6, label='1:1 Plane = Curved')
    ax1.axvline(3.72, color='#c62828', linestyle=':', lw=1.2, alpha=0.8)
    ax1.text(3.76, 3.04, 'Old plane-wave\ncutoff (3.72 km/s)\nrejected near-field PIG!', fontsize=8.3, color='#b71c1c', fontweight='semibold',
             bbox=dict(boxstyle='round,pad=0.2', facecolor='white', edgecolor='#ef9a9a', alpha=0.88))
    ax1.axhspan(2.4, 3.80, color='#43a047', alpha=0.07)
    ax1.set_xlim(2.3, 4.65); ax1.set_ylim(2.35, 4.05)
    ax1.set_xlabel('Plane-Wave Apparent Velocity vel_14 (km/s)', fontsize=10)
    ax1.set_ylabel('Curved-Wavefront Rayleigh Velocity vel_curved (km/s)', fontsize=10)
    ax1.set_title('A. Eliminating Near-Field Wavefront-Curvature Bias\n'
                  'Pine Island events drop from 3.9–4.4 km/s back into physical 3.2–3.8 km/s',
                  fontsize=10.5, fontweight='bold')
    ax1.grid(True, linestyle=':', alpha=0.5)
    ax1.legend(loc='lower right', fontsize=8.0, framealpha=0.94)

    # Panel B: South Polar Map of Curved-Wavefront Band 1 Finite-Range Locations
    cx, cy, hw, hh = array_xy[0] - 20_000, array_xy[1] + 90_000, 620, 580
    ax2.set_extent([cx - hw*1000, cx + hw*1000, cy - hh*1000, cy + hh*1000], crs=proj)
    ax2.add_feature(cfeature.OCEAN.with_scale('50m'), facecolor='#d8eaf6', zorder=0)
    ax2.add_feature(cfeature.LAND.with_scale('50m'), facecolor='#eceff1', edgecolor='#607d8b', lw=0.5, zorder=1)
    try:
        ax2.add_feature(cfeature.NaturalEarthFeature('physical', 'antarctic_ice_shelves_polys', '50m',
                                                     facecolor='#ffffff', edgecolor='#90a4ae', lw=0.5), zorder=2)
    except Exception:
        pass
    ax2.add_feature(cfeature.COASTLINE.with_scale('50m'), edgecolor='#455a64', lw=0.7, zorder=3)
    gl = ax2.gridlines(draw_labels=True, dms=False, x_inline=False, y_inline=False,
                       color='#78909c', linestyle=':', lw=0.6, alpha=0.35, zorder=4)
    gl.top_labels = False; gl.right_labels = False
    theta = np.linspace(0, 2*np.pi, 360)
    for r_km in (180, 300, 500):
        ax2.plot(array_xy[0] + r_km*1000*np.cos(theta), array_xy[1] + r_km*1000*np.sin(theta),
                 color='#546e7a', linestyle='--', lw=0.7, alpha=0.45, zorder=4)

    nf = c_curv[(c_curv['range_km_curved'] < 750.0) & (c_curv['est_lat_curved'].notna()) & (c_curv['semb_curved'] >= 0.65)].copy()
    sc = ax2.scatter(nf['est_lon_curved'], nf['est_lat_curved'], c=nf['semb_curved'], cmap='plasma',
                     vmin=0.65, vmax=0.95, s=26, edgecolor='#1a1a1a', lw=0.3, alpha=0.82,
                     transform=ccrs.PlateCarree(), zorder=7)
    ph_pt = pham[pham['location_cluster'].isin(['Thwaites', 'Pine Island'])]
    ax2.scatter(ph_pt['relocated_longitude'], ph_pt['relocated_latitude'], marker='*', s=55,
                facecolor='#ffd600', edgecolor='#3e2723', lw=0.4, alpha=0.85,
                transform=ccrs.PlateCarree(), zorder=10, label=f'Phạm (2025) PIG+Thwaites (n={len(ph_pt)})')
    ax2.scatter(sta_df['lon'], sta_df['lat'], marker='^', s=36, facecolor='#00e5ff', edgecolor='black', lw=0.8,
                transform=ccrs.PlateCarree(), zorder=14, label='TIME 14-Station Array')
    for nm, la, lo in [('Thwaites', -75.4, -107.2), ('Pine Island', -75.1, -99.2), ('Dotson/\nCrosson', -74.6, -112.8)]:
        px, py = proj.transform_point(lo, la, ccrs.PlateCarree())
        ax2.text(px, py, nm, fontsize=8.0, fontweight='semibold', color='#263238', ha='center', va='center',
                 bbox=dict(boxstyle='round,pad=0.14', facecolor='white', edgecolor='none', alpha=0.7), zorder=12)
    cb = fig.colorbar(sc, ax=ax2, orientation='horizontal', fraction=0.045, pad=0.10, aspect=30)
    cb.set_label('Curved-Wavefront 14-Station Semblance (0.02–0.05 Hz)', fontsize=9.5)
    leg = ax2.legend(loc='lower left', fontsize=8.5, framealpha=0.95)
    leg.set_zorder(25)
    ax2.set_title(f'B. Band 1 Curved-Wavefront Near-Field Locations (n={len(nf)}, r < 750 km)\n'
                  f'20–50 s curved grid recovers 26/29 (90%) non-USGS Phạm + 536 total clean Band 1 events',
                  fontsize=10.5, fontweight='bold', pad=10)

    fig.suptitle('Band 1 (0.02–0.05 Hz) Curved-Wavefront Grid Beamforming on TIME',
                 fontsize=13.5, fontweight='bold', y=0.98)
    plt.savefig(out_path, dpi=220, bbox_inches='tight', facecolor='white')
    plt.close(fig)


def plot_03_antarctic_fdsn(sta_df, out_path):
    """Plot 3: Full Antarctic Continent FDSN Triangulation Map + Continent-Wide Record Sections."""
    fn = pd.read_csv(os.path.join(PROJ_DIR, 'band1_non_nw_fdsn_located_2020_2021.csv'))
    uncat = fn[~fn['usgs_m35_match']].copy()
    tri = uncat[uncat['fdsn_n_det'] >= 2].copy()

    client = Client('IRIS', timeout=25)
    inv_all = client.get_stations(starttime=UTCDateTime('2020-01-01'), endtime=UTCDateTime('2021-12-31'),
                                  maxlatitude=-62.0, channel='LHZ,BHZ', level='station')
    f_stas = []
    seen = set()
    for net in inv_all:
        if net.code in ('7U', '2E'):
            continue
        for sta in net:
            if (net.code, sta.code) not in seen:
                seen.add((net.code, sta.code))
                f_stas.append((net.code, sta.code, sta.latitude, sta.longitude))
    f_df = pd.DataFrame(f_stas, columns=['net', 'sta', 'lat', 'lon'])

    proj = ccrs.SouthPolarStereo(central_longitude=0.0)
    fig = plt.figure(figsize=(17.6, 8.6), dpi=220)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.12, 1.0], wspace=0.18)
    ax1 = fig.add_subplot(gs[0, 0], projection=proj)
    gs_r = gs[0, 1].subgridspec(2, 1, hspace=0.34)
    ax2 = fig.add_subplot(gs_r[0, 0])
    ax3 = fig.add_subplot(gs_r[1, 0])

    # Panel A: Full Antarctic Continent Map (-60S to -90S)
    ax1.set_extent([-180, 180, -90, -60], crs=ccrs.PlateCarree())
    ax1.add_feature(cfeature.OCEAN.with_scale('50m'), facecolor='#d8eaf6', zorder=0)
    ax1.add_feature(cfeature.LAND.with_scale('50m'), facecolor='#eceff1', edgecolor='#607d8b', lw=0.5, zorder=1)
    try:
        ax1.add_feature(cfeature.NaturalEarthFeature('physical', 'antarctic_ice_shelves_polys', '50m',
                                                     facecolor='#ffffff', edgecolor='#90a4ae', lw=0.5), zorder=2)
    except Exception:
        pass
    ax1.add_feature(cfeature.COASTLINE.with_scale('50m'), edgecolor='#455a64', lw=0.6, zorder=3)
    ax1.gridlines(color='#78909c', linestyle=':', lw=0.5, alpha=0.4, zorder=4)

    # Plot FDSN stations & TIME
    ax1.scatter(f_df['lon'], f_df['lat'], marker='^', s=26, facecolor='#26c6da', edgecolor='#004d40', lw=0.5,
                alpha=0.85, transform=ccrs.PlateCarree(), zorder=6, label=f'Antarctic FDSN/POLENET Stations (n={len(f_df)})')
    arr_lat, arr_lon = float(sta_df['lat'].mean()), float(sta_df['lon'].mean())
    ax1.scatter([arr_lon], [arr_lat], marker='*', s=190, facecolor='#d50000', edgecolor='white', lw=0.8,
                transform=ccrs.PlateCarree(), zorder=14, label='TIME 14-Station Array')

    # Draw subtle great-circle arcs from TIME to well-constrained triangulated events
    good_tri = tri[tri['fdsn_n_det'] >= 3].copy()
    for _, r in good_tri.iterrows():
        ax1.plot([arr_lon, r['fdsn_tri_lon']], [arr_lat, r['fdsn_tri_lat']],
                 color='#546e7a', lw=0.7, alpha=0.35, transform=ccrs.Geodetic(), zorder=5)

    # Plot triangulated events: separate tight (RMS < 100s) vs interior WAIS vs regional East/South
    tight = tri[tri['fdsn_tri_rms_s'] <= 80.0]
    other_t = tri[tri['fdsn_tri_rms_s'] > 80.0]
    if len(other_t):
        ax1.scatter(other_t['fdsn_tri_lon'], other_t['fdsn_tri_lat'], s=30 + other_t['fdsn_n_det'] * 4,
                    facecolor='#ff8f00', edgecolor='#3e2723', lw=0.6, alpha=0.82,
                    transform=ccrs.PlateCarree(), zorder=9, label=f'Multi-Station Antarctic ULP (n={len(other_t)})')
    if len(tight):
        ax1.scatter(tight['fdsn_tri_lon'], tight['fdsn_tri_lat'], s=70 + tight['fdsn_n_det'] * 5,
                    facecolor='#6a1b9a', edgecolor='#ffd600', lw=1.1, alpha=0.95,
                    transform=ccrs.PlateCarree(), zorder=12, label=f'Tight FDSN Triangulated (RMS≤80s, n={len(tight)})')

    # Annotate key discoveries!
    for lbl, la, lo, dx, dy in [
        ('Balleny / PAR Cluster\n(20–24 stas, RMS 17–23 s:\n2021-11-25 LP + 2020-04-04 HF)', -66.5, 174.0, 9.5e5, 3.5e5),
        ('Interior WAIS Outward\n(2020-10-24 & 2021-03-01,\n5–15 POLENET/IU stas)', -80.5, -106.0, 6.5e5, -2.5e5),
        ('SBA', -77.85, 166.76, 1.5e5, 1.2e5),
        ('QSPA', -89.9, 0.0, 1.8e5, -1.8e5),
    ]:
        px, py = proj.transform_point(lo, la, ccrs.PlateCarree())
        if len(lbl) > 6:
            ax1.annotate(lbl, xy=(px, py), xytext=(px + dx, py + dy), fontsize=7.8, fontweight='semibold',
                         color='#1a237e', ha='center',
                         bbox=dict(boxstyle='round,pad=0.22', facecolor='white', edgecolor='#3949ab', alpha=0.90, lw=0.7),
                         arrowprops=dict(arrowstyle='->', color='#3949ab', lw=1.0), zorder=16)
        else:
            ax1.text(px + dx, py + dy, lbl, fontsize=7.5, fontweight='bold', color='#004d40', zorder=15)

    leg = ax1.legend(loc='upper left', fontsize=8.0, framealpha=0.94)
    leg.set_zorder(25)
    ax1.set_title(f'A. Antarctic FDSN/POLENET Cross-Location of Non-NW Band 1 ULP Events\n'
                  f'27/34 truly uncataloged events detected on 2–24 independent Antarctic stations!',
                  fontsize=10.5, fontweight='bold', pad=10)

    # Panels B & C: Continent-Wide Real Multi-Station Record Sections for TWO superstar discoveries!
    #   B: 2021-11-25 19:02:44 (24 Antarctic stations, Balleny/Ross LP-dominated giant, RMS=23s!)
    #   C: 2020-10-24 03:07:14 (TIME-first outward-propagating Interior West Antarctic ULP event!)
    showcase_ev = [
        (ax2, '2021-11-25T19:02:44', -66.5, 174.0, -700, 250,
         [('IU', 'SBA'), ('G', 'CCD'), ('YT', 'SILY'), ('YT', 'BYRD'), ('YT', 'BENN'), ('IU', 'QSPA'), ('YT', 'WHIT'), ('YT', 'STEW')],
         'B. 2021-11-25 19:02 (24 Antarctic Stations, RMS=23 s) — Balleny/Ross LP-Dominated Giant\n'
         'Zero USGS M≥4.5 match | 3.7 km/s Rayleigh wave sweeps 3,000 km across Antarctica (IU.SBA → TIME)'),
        (ax3, '2020-10-24T03:07:14', -77.5, -100.0, -180, 420,
         [('YT', 'SILY'), ('YT', 'WAIS'), ('YT', 'UPTW'), ('YT', 'BYRD'), ('IU', 'QSPA')],
         'C. 2020-10-24 03:07 (Outward-Propagating Interior West Antarctica, v=2.96 km/s)\n'
         'TIME arrives FIRST (0 s), then radiates outward to POLENET YT.SILY (+90 s), WAIS (+159 s), BYRD (+223 s)'),
    ]

    sta_coord_map = {(r['net'], r['sta']): (r['lat'], r['lon']) for _, r in f_df.iterrows()}
    sos_1hz = butter(4, [0.02, 0.05], btype='bandpass', fs=1.0, output='sos')

    for ax, dt_s, ela, elo, tw0, tw1, sta_list, ttl in showcase_ev:
        t_ev = UTCDateTime(dt_s)
        # Load TIME beam (median of SubN)
        t_rel_t, tr_t = load_time_window_band1(dt_s, t_pre=-tw0, t_post=tw1, sta_df=sta_df)
        traces_plot = []
        if tr_t:
            subN_s = [s for s in sta_df[sta_df['subarray'] == 'SubN']['station'] if s in tr_t]
            if subN_s:
                beam = np.mean([tr_t[s] / (np.max(np.abs(tr_t[s])) + 1e-12) for s in subN_s], axis=0)
                d_time = gps2dist_azimuth(ela, elo, arr_lat, arr_lon)[0] / 1000.0
                traces_plot.append(('TIME (SubN)', d_time, t_rel_t, beam, '#d50000'))

        bulk = [(n, s, '*', 'LHZ', t_ev + tw0 - 150, t_ev + tw1 + 150) for (n, s) in sta_list]
        try:
            st = client.get_waveforms_bulk(bulk)
            st.merge(method=1, fill_value=0.0)
            seen_k = set()
            for tr in st:
                k = (tr.stats.network, tr.stats.station)
                if k in seen_k or k not in sta_coord_map:
                    continue
                seen_k.add(k)
                tr.data = tr.data.astype(np.float64)
                tr.detrend('demean')
                if abs(tr.stats.sampling_rate - 1.0) > 0.05:
                    tr.resample(1.0)
                tr.trim(t_ev + tw0 - 150, t_ev + tw1 + 150, pad=True, fill_value=0.0)
                x = sosfiltfilt(sos_1hz, tr.data)
                x = x[150:150 + int(tw1 - tw0)]
                tt = np.arange(len(x)) + tw0
                slat, slon = sta_coord_map[k]
                dkm = gps2dist_azimuth(ela, elo, slat, slon)[0] / 1000.0
                traces_plot.append((f"{k[0]}.{k[1]}", dkm, tt, x, '#1565c0'))
        except Exception as e:
            print(f"Plot 3 FDSN fetch note ({dt_s}):", e)

        traces_plot.sort(key=lambda z: z[1])
        yticks, ylbls = [], []
        for idx_p, (nm, dkm, tt, ww, col) in enumerate(traces_plot):
            y0 = idx_p
            wn = ww / (np.max(np.abs(ww)) + 1e-12) * 0.42
            ax.plot(tt, y0 + wn, color=col, lw=1.2 if 'TIME' in nm else 0.95)
            yticks.append(y0); ylbls.append(f"{nm}\n({dkm:.0f} km)")
        ax.axvline(0, color='#d50000', linestyle='--', lw=0.9, alpha=0.6)
        ax.set_yticks(yticks); ax.set_yticklabels(ylbls, fontsize=7.6)
        ax.set_xlim(tw0, tw1)
        ax.set_xlabel('Time Relative to TIME Detection (s) — 0.02–0.05 Hz Vertical (LHZ/HHZ)', fontsize=9.2)
        ax.set_title(ttl, fontsize=9.6, fontweight='bold')
        ax.grid(True, axis='x', linestyle=':', alpha=0.45)

    fig.suptitle('Continent-Wide Antarctic FDSN & POLENET Verification of Non-NW Band 1 (20–50 s) ULP Events',
                 fontsize=13.5, fontweight='bold', y=0.98)
    plt.savefig(out_path, dpi=220, bbox_inches='tight', facecolor='white')
    plt.close(fig)


def plot_04_band3_classified(sta_df, out_path):
    """Plot 4: 2x2 Band 3 (0.25-0.70 Hz) Discrete Transients vs Harmonic Tremor Diagnostic."""
    b3 = pd.read_csv(os.path.join(PROJ_DIR, 'band3_classified_2020_2021.csv'))
    clean = b3[b3['is_regional_candidate'] == True].copy()

    fig = plt.figure(figsize=(17.6, 12.6), dpi=220)
    gs = fig.add_gridspec(2, 2, hspace=0.40, wspace=0.28, top=0.86, bottom=0.05)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1], projection='polar')
    gs_bl = gs[1, 0].subgridspec(2, 1, height_ratios=[1.0, 1.15], hspace=0.12)
    ax3_w = fig.add_subplot(gs_bl[0, 0]); ax3_s = fig.add_subplot(gs_bl[1, 0], sharex=ax3_w)
    gs_br = gs[1, 1].subgridspec(2, 1, height_ratios=[1.0, 1.15], hspace=0.12)
    ax4_w = fig.add_subplot(gs_br[0, 0]); ax4_s = fig.add_subplot(gs_br[1, 0], sharex=ax4_w)

    # Panel A: Feature Space — Crest Factor vs Excess Kurtosis (log-x or linear) colored by class
    cls_styles = [
        ('harmonic_tremor_microseism', '#00897b', 'o', 'Harmonic Tremor / PIB Microseism'),
        ('emergent_hybrid', '#fb8c00', 's', 'Emergent / Hybrid'),
        ('discrete_transient', '#c62828', '^', 'Discrete Regional Transient'),
    ]
    for cls, col, mk, lbl in cls_styles:
        s_all = b3[b3['b3_class'] == cls]
        s_cln = clean[clean['b3_class'] == cls]
        ax1.scatter(s_all['crest_factor'], np.clip(s_all['env_kurtosis'], -2, 35),
                    marker=mk, s=26, facecolor=col, edgecolor='none', alpha=0.28, zorder=3)
        ax1.scatter(s_cln['crest_factor'], np.clip(s_cln['env_kurtosis'], -2, 35),
                    marker=mk, s=48, facecolor=col, edgecolor='#1a1a1a', lw=0.45, alpha=0.9,
                    label=f'{lbl} (clean={len(s_cln)}, all={len(s_all)})', zorder=6)
    pm = b3[b3['pham_match'] == True]
    if len(pm):
        ax1.scatter(pm['crest_factor'], np.clip(pm['env_kurtosis'], -2, 35),
                    marker='*', s=130, facecolor='#ffd600', edgecolor='#3e2723', lw=0.6,
                    label=f'Phạm (2025) Match (n={len(pm)})', zorder=9)
    f6 = b3[b3['flag6_match'] == True]
    if len(f6):
        ax1.scatter(f6['crest_factor'], np.clip(f6['env_kurtosis'], -2, 35),
                    marker='D', s=42, facecolor='none', edgecolor='#1565c0', lw=1.3,
                    label=f'Flag 6 Match (n={len(f6)})', zorder=8)
    ax1.axvline(3.5, color='#37474f', linestyle='--', lw=1.0, alpha=0.7)
    ax1.axhline(5.0, color='#37474f', linestyle='--', lw=1.0, alpha=0.7)
    ax1.set_xlabel('Envelope Crest Factor (Peak / Median in 10-min Window)', fontsize=10)
    ax1.set_ylabel('Envelope Excess Kurtosis (Impulsiveness)', fontsize=10)
    ax1.set_xlim(1.3, 12.5); ax1.set_ylim(-2.5, 36.5)
    ax1.set_title('A. Quantitative Separation of Band 3 (0.25–0.70 Hz) Populations\n'
                  'Sharp split: Gaussian harmonic wave-trains (kurt ~0.7) vs impulsive transients (kurt ~10.4)',
                  fontsize=10.3, fontweight='bold')
    ax1.grid(True, linestyle=':', alpha=0.5)
    ax1.legend(loc='upper left', fontsize=8.0, framealpha=0.94)

    # Panel B: Polar Back-Azimuth vs Peak Frequency (Hz)
    ax2.set_theta_zero_location('N'); ax2.set_theta_direction(-1)
    ax2.set_rlim(0.22, 0.72)
    ax2.set_xticks(np.radians([0, 45, 90, 135, 180, 225, 270, 315]))
    ax2.set_xticklabels(['N\nPIB/Off.', 'NE\nPIG', 'E', 'SE', 'S', 'SW', 'W', 'NW\nThwaites'], fontsize=8.5)
    for cls, col, mk, lbl in cls_styles:
        s = clean[clean['b3_class'] == cls]
        ax2.scatter(np.radians(s['baz_N']), s['f_peak_hz'], marker=mk, s=46,
                    facecolor=col, edgecolor='#1a1a1a', lw=0.4, alpha=0.88, label=f'{lbl} (n={len(s)})', zorder=6)
    ax2.grid(color='#90a4ae', linestyle=':', lw=0.7, alpha=0.65)
    ax2.set_title('B. Back-Azimuth vs. Peak Frequency (Hz)\n'
                  '0.31 Hz harmonic tremor clusters at PIB (N); transients span NW–NE',
                  fontsize=9.8, fontweight='bold', pad=12)
    ax2.legend(loc='lower right', bbox_to_anchor=(1.28, -0.06), fontsize=8.0, framealpha=0.94)

    # Panels C & D: Side-by-side Waveform + Spectrogram of Top Discrete Transient vs Top Harmonic Tremor!
    tr_top = clean[(clean['b3_class'] == 'discrete_transient')].sort_values('snr_N', ascending=False).iloc[0]
    hm_top = clean[(clean['b3_class'] == 'harmonic_tremor_microseism') & (clean['semb_N'] >= 0.82)].sort_values('snr_N', ascending=False).iloc[0]

    for (ax_w, ax_s, r, kind_lbl, col_w) in [
        (ax3_w, ax3_s, tr_top, 'C. Discrete Transient', '#c62828'),
        (ax4_w, ax4_s, hm_top, 'D. Harmonic Tremor / PIB Microseism', '#00695c'),
    ]:
        t_rel, tr_b3, tr_w = load_time_window_band3(r['datetime'], t_pre=140, t_post=140, sta_df=sta_df)
        subN_s = [s for s in sta_df[sta_df['subarray'] == 'SubN']['station'] if s in tr_b3]
        if subN_s:
            # Stack normalized SubN waveforms for crisp visualization
            b3_stack = np.mean([tr_b3[s] / (np.std(tr_b3[s]) + 1e-12) for s in subN_s], axis=0)
            wide_stack = np.mean([tr_w[s] / (np.std(tr_w[s]) + 1e-12) for s in subN_s], axis=0)
            ax_w.plot(t_rel, b3_stack, color=col_w, lw=0.85)
            ax_w.axvline(0, color='#37474f', linestyle='--', lw=0.8, alpha=0.6)
            ax_w.set_ylabel('SubN Beam\n(0.25–0.7 Hz)', fontsize=8.5)
            ax_w.set_title(f'{kind_lbl}: {r["datetime"][:19]} | baz={r["baz_N"]:.0f}°, v={r["vel_N"]:.2f}, semb={r["semb_N"]:.2f}\n'
                           f'Crest={r["crest_factor"]:.1f}, Kurt={r["env_kurtosis"]:.1f}, '
                           f'f_pk={r["f_peak_hz"]:.2f} Hz, T50={r["t50_total_s"]:.0f} s',
                           fontsize=8.9, fontweight='bold')
            ax_w.grid(True, linestyle=':', alpha=0.45)
            plt.setp(ax_w.get_xticklabels(), visible=False)

            f_sp, t_sp, Sxx = spectrogram(wide_stack, fs=10.0, nperseg=128, noverlap=112)
            t_sp = t_sp - 140.0
            f_m = (f_sp >= 0.10) & (f_sp <= 1.25)
            S_db = 10.0 * np.log10(Sxx[f_m, :] + 1e-12)
            vmax = np.percentile(S_db, 99)
            ax_s.pcolormesh(t_sp, f_sp[f_m], S_db, shading='gouraud', cmap='magma', vmin=vmax - 28, vmax=vmax)
            ax_s.axhline(0.25, color='cyan', linestyle=':', lw=0.8, alpha=0.7)
            ax_s.axhline(0.70, color='cyan', linestyle=':', lw=0.8, alpha=0.7)
            ax_s.set_ylabel('Freq (Hz)', fontsize=9)
            ax_s.set_xlabel('Time Relative to Detection (s)', fontsize=9.5)
            ax_s.set_xlim(-140, 140); ax_s.set_ylim(0.10, 1.20)

    fig.suptitle('Band 3 (0.25–0.70 Hz) Decomposition: Discrete Regional Earthquakes vs. Pine Island Bay Harmonic Tremor',
                 fontsize=13.5, fontweight='bold', y=0.975)
    plt.savefig(out_path, dpi=220, bbox_inches='tight', facecolor='white')
    plt.close(fig)


def main():
    sta_df = load_time_stations()
    jobs = [
        ('01_band1_template_matching_deep.png', plot_01_template_matching),
        ('02_band1_curved_wavefront_fix.png', plot_02_curved_wavefront),
        ('03_antarctic_fdsn_triangulation.png', plot_03_antarctic_fdsn),
        ('04_band3_transient_vs_tremor.png', plot_04_band3_classified),
    ]
    for fn, func in jobs:
        out_p = os.path.join(OUT_DIR, fn)
        print(f"Generating {fn}...", flush=True)
        func(sta_df, out_p)
        shutil.copy2(out_p, os.path.join(ART_DIR, fn))
        print(f"  -> Copied to {os.path.join(ART_DIR, fn)}", flush=True)
    print("ALL 4 DEEP-EXPANSION FIGURES COMPLETE!", flush=True)


if __name__ == '__main__':
    main()
