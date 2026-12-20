#!/usr/bin/env python3
"""
Manuscript #2 — Phase 2 Figures (FakeQuake style, PDF + 300 DPI PNG + captions):
  - ms2_fig3_balleny_11yr_population_ssi:
      (a) SSI vs Ms(20 s) scaling law (2015-2025, 114 verified Balleny/PAR earthquakes)
      (b) Magnitude-normalized ΔSSI vs independent 25-50 s / 10-20 s spectral ratio R_spec
      (c) 11-year timeline (2015-2025) of USGS M>=5.0 mainshocks vs 59 newly detected uncataloged events
      (d) Foreshock-mainshock-aftershock zoom (2017-11, 2023-10, 2025-12 sequences on the -64°, +172° patch)
  - ms2_fig4_southern_ocean_pan_antarctic_map:
      (a) Circum-Antarctic South Polar map of Task 1 (Balleny 11-yr) + Task 2 (TIME 2020-2021 uncataloged giants)
      (b) Zoomed Balleny Fracture Zone (-69..-56, 150..190E) highlighting the recurrent -64°, +172° slow asperity
"""

import os
import shutil
import sys
import warnings

sys.path.insert(0, '/home/jwalter/FakeQuake/analysis')
import figstyle as fs

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from obspy import UTCDateTime

warnings.filterwarnings('ignore')
fs.apply()

T1_DIR = '/home/jwalter/.gemini/antigravity/brain/8df1323d-0ddd-4e1e-8ce3-6fa1419b7500/scratch/ms2_phase2/task1_balleny_11yr'
T2_DIR = '/home/jwalter/.gemini/antigravity/brain/8df1323d-0ddd-4e1e-8ce3-6fa1419b7500/scratch/ms2_phase2/task2_time_uncat_giants'
FIG_DIR = '/home/jwalter/aeluma_python/manuscript2_slow_lp/figures'
ART_DIR = '/home/jwalter/.gemini/antigravity/brain/8df1323d-0ddd-4e1e-8ce3-6fa1419b7500/ms2_phase2_figs'
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(ART_DIR, exist_ok=True)

# Load 100%-purified (globally USGS M>=4.0 vetted) catalog!
df1 = pd.read_csv(os.path.join(T1_DIR, 'balleny_11yr_purified_final_catalog.csv'))
df_reg = pd.read_csv(os.path.join(T1_DIR, 'usgs_regional_2015_2025.csv'))
df2 = pd.read_csv(os.path.join(T2_DIR, 'time_uncat_lp_giants_full_audit.csv'))
df1['t0_ep'] = [float(UTCDateTime(s).timestamp) for s in df1['reloc_t0']]

# Fit normal-earthquake SSI(Ms) line cleanly on USGS calibration events
cal = df1[(df1['strict_class'] == 'USGS_REGIONAL') & (df1['P_HF_snr_SBA'] >= 15.0) & (df1['LP_snr_SBA'] >= 15.0)]
b_fit, a_fit = np.polyfit(cal['Ms_20'], cal['SSI_SBA'], 1)
cal_res = cal['SSI_SBA'] - (a_fit + b_fit * cal['Ms_20'])
sig_cal = float(np.median(np.abs(cal_res - np.median(cal_res))) * 1.4826)
df1['SSI_pred'] = a_fit + b_fit * df1['Ms_20']
df1['dSSI'] = df1['SSI_SBA'] - df1['SSI_pred']
df1['z_dSSI'] = df1['dSSI'] / sig_cal
df1.to_csv(os.path.join(T1_DIR, 'balleny_11yr_purified_final_catalog.csv'), index=False)

usgs_df = df1[df1['strict_class'] == 'USGS_REGIONAL']
uncat_df = df1[df1['strict_class'] == 'TRUE_UNCATALOGED']
print(f"Final clean Balleny 11-yr catalog: {len(usgs_df)} USGS + {len(uncat_df)} UNCATALOGED | "
      f"SSI = {a_fit:.3f} + {b_fit:.3f}*Ms (sigma={sig_cal:.3f})")

# =========================================================================
# FIGURE 3: 11-Year Balleny/PAR Slow-Transform Population & Swarms (2x2)
# =========================================================================
fig = plt.figure(figsize=(fs.WIDTH, 4.9))
gs = fig.add_gridspec(2, 2, hspace=0.38, wspace=0.30)

# --- Panel (a): SSI vs Ms(20 s) scaling law ---
ax = fig.add_subplot(gs[0, 0])
ms_g = np.linspace(2.85, 6.25, 100)
ax.fill_between(ms_g, a_fit + b_fit * ms_g - 2 * sig_cal, a_fit + b_fit * ms_g + 2 * sig_cal,
                color='0.91', zorder=0, label=f'$\\pm 2\\sigma$ ($\\sigma={sig_cal:.2f}$)')
ax.plot(ms_g, a_fit + b_fit * ms_g, 'k-', lw=1.0, zorder=2, label=f'USGS fit (${a_fit:.2f}+{b_fit:.2f}\\,M_s$)')
ax.plot(ms_g, a_fit + b_fit * ms_g + 2 * sig_cal, 'k--', lw=0.7, zorder=2)

ax.scatter(usgs_df['Ms_20'], usgs_df['SSI_SBA'], s=22, facecolor='white', edgecolor='0.35', lw=0.7,
           zorder=3, label=f'USGS catalog ($n={len(usgs_df)}$)')
# Split uncataloged into normal/swarm vs slow tail (dSSI >= 2*sigma or SSI >= 2.4)
is_slow = (uncat_df['dSSI'] >= 2 * sig_cal) | ((uncat_df['SSI_SBA'] >= 2.40) & (uncat_df['Ms_20'] <= 4.3))
ax.scatter(uncat_df.loc[~is_slow, 'Ms_20'], uncat_df.loc[~is_slow, 'SSI_SBA'], s=18,
           facecolor='0.35', edgecolor='black', lw=0.4, zorder=4, label=f'Uncat. swarm ($n={(~is_slow).sum()}$)')
ax.scatter(uncat_df.loc[is_slow, 'Ms_20'], uncat_df.loc[is_slow, 'SSI_SBA'], s=55, marker='*',
           facecolor='black', edgecolor='black', lw=0.5, zorder=6, label=f'Uncat. slow ($n={is_slow.sum()}$)')

# Annotate flagship events (pick highest SSI when multiple events share a date)
ann_pts = [
    ('2021-11-25', '2021-11-25', (8, 12)),
    ('2023-10-12', '2023-10-12', (8, 12)),
    ('2019-11-18', '2019-11-18', (-42, 16)),
    ('2023-03-11', '2023-03-11', (10, -14)),
]
for pref, lbl, off in ann_pts:
    sub = uncat_df[uncat_df['reloc_t0'].str.startswith(pref)].sort_values('SSI_SBA', ascending=False)
    if len(sub) > 0:
        r = sub.iloc[0]
        ax.annotate(lbl, (r['Ms_20'], r['SSI_SBA']), xytext=off, textcoords='offset points',
                    fontsize=5.5, arrowprops=dict(arrowstyle='-', lw=0.45, color='0.35'))

ax.set_xlim(2.85, 6.25); ax.set_ylim(0.1, 3.65)
ax.set_xlabel('Surface-wave magnitude $M_s$ (20 s)')
ax.set_ylabel('$\\log_{10}(A_{\\mathrm{LP}} / A_P)$ at IU.SBA')
ax.legend(loc='lower right', fontsize=5.2, frameon=True)
fs.panel_label(ax, 'a')

# --- Panel (b): ΔSSI vs R_spec (25-50 s / 10-20 s) ---
ax = fig.add_subplot(gs[0, 1])
ax.axhline(2 * sig_cal, color='0.45', ls='--', lw=0.7)
ax.axvline(1.0, color='0.45', ls=':', lw=0.7)
ax.scatter(usgs_df['R_spec_25_50_over_10_20'].clip(0.15, 3.9), usgs_df['dSSI'], s=22,
           facecolor='white', edgecolor='0.35', lw=0.7, zorder=3, label='USGS catalog')
ax.scatter(uncat_df.loc[~is_slow, 'R_spec_25_50_over_10_20'].clip(0.15, 3.9), uncat_df.loc[~is_slow, 'dSSI'],
           s=18, facecolor='0.35', edgecolor='black', lw=0.4, zorder=4, label='Uncat. swarm')
ax.scatter(uncat_df.loc[is_slow, 'R_spec_25_50_over_10_20'].clip(0.15, 3.9), uncat_df.loc[is_slow, 'dSSI'],
           s=55, marker='*', facecolor='black', edgecolor='black', lw=0.5, zorder=6, label='Uncat. slow')

for pref, lbl, off in [('2021-11-25', '2021-11-25', (6, 10)), ('2023-03-11', '2023-03-11', (8, -12)),
                       ('2019-11-18', '2019-11-18', (-48, -14))]:
    sub = uncat_df[uncat_df['reloc_t0'].str.startswith(pref)].sort_values('SSI_SBA', ascending=False)
    if len(sub) > 0:
        r = sub.iloc[0]
        ax.annotate(lbl, (min(r['R_spec_25_50_over_10_20'], 3.9), r['dSSI']), xytext=off,
                    textcoords='offset points', fontsize=5.5, arrowprops=dict(arrowstyle='-', lw=0.45, color='0.35'))

ax.text(0.24, 2 * sig_cal + 0.06, '$+2\\sigma$ slow threshold', ha='left', fontsize=5.4, color='0.35')
ax.text(2.4, 0.94, 'Long-duration\nslow ruptures', ha='center', fontsize=5.6, style='italic', color='0.25')
ax.set_xscale('log')
ax.set_xlim(0.22, 4.3); ax.set_ylim(-1.1, 1.18)
ax.set_xlabel('Spectral roll-off $A(25\u201350\\,\\mathrm{s}) / A(10\u201320\\,\\mathrm{s})$')
ax.set_ylabel('$\\Delta\\log_{10}(A_{\\mathrm{LP}} / A_P)$')
fs.panel_label(ax, 'b')

# --- Panel (c): 11-Year Timeline (2015-2025) ---
ax = fig.add_subplot(gs[1, 0])
# Plot USGS M>=5.0 Balleny/PAR events as light gray vertical stems
bal_reg = df_reg[(df_reg['lat'] <= -58) & (df_reg['lat'] >= -68) &
                 ((df_reg['lon'] >= 152) | (df_reg['lon'] <= -165)) & (df_reg['mag'] >= 5.0)].copy()
t_reg = pd.to_datetime(bal_reg['time'])
ax.vlines(t_reg, 2.7, bal_reg['mag'], color='0.78', lw=0.65, zorder=1, label=f'USGS $M\\geq 5.0$ ($n={len(bal_reg)}$)')
ax.scatter(t_reg, bal_reg['mag'], s=8, facecolor='white', edgecolor='0.55', lw=0.5, zorder=2)

t_u = pd.to_datetime(uncat_df['reloc_t0'])
ax.scatter(t_u[~is_slow], uncat_df.loc[~is_slow, 'Ms_20'], s=16, facecolor='0.30', edgecolor='black', lw=0.4,
           zorder=4, label=f'Uncat. swarm ($n={(~is_slow).sum()}$)')
ax.scatter(t_u[is_slow], uncat_df.loc[is_slow, 'Ms_20'], s=48, marker='*', facecolor='black', edgecolor='black',
           lw=0.4, zorder=6, label='Uncat. slow')

# Highlight recurrent swarms on the -64°, +172° asperity
for dt_s, lbl, y_p in [('2017-11-12', 'Nov 17', 4.55), ('2020-07-15', 'Jul 20', 4.45),
                       ('2021-11-25', 'Nov 21*', 4.50), ('2023-10-12', 'Oct 23', 4.70),
                       ('2025-12-20', 'Dec 25', 4.35)]:
    ax.text(pd.Timestamp(dt_s), y_p, lbl, ha='center', fontsize=5.2, color='0.2', rotation=0)

ax.set_xlim(pd.Timestamp('2015-01-01'), pd.Timestamp('2026-04-01'))
ax.set_ylim(2.75, 7.2)
ax.xaxis.set_major_locator(mdates.YearLocator(2))
ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
ax.set_xlabel('Year')
ax.set_ylabel('Magnitude ($M$ or $M_s$)')
ax.legend(loc='upper left', fontsize=5.1, frameon=True, ncol=1)
fs.panel_label(ax, 'c')

# --- Panel (d): High-Res ±10-Day Foreshock-Mainshock-Aftershock Cascades (CC >= 0.85, same polarity) ---
ax = fig.add_subplot(gs[1, 1])
seq_csv = '/home/jwalter/.gemini/antigravity/brain/8df1323d-0ddd-4e1e-8ce3-6fa1419b7500/scratch/ms2_phase4/balleny_4sequences_highres_repeaters.csv'
df_seq = pd.read_csv(seq_csv)
# Strict quality filter: same-polarity high-similarity repeaters (CC >= 0.85, cc_sba > 0, dt in [215, 285] s)
df_sq = df_seq[(df_seq['mean_cc'] >= 0.85) & (df_seq['cc_sba'] > 0) & (df_seq['dt_snzo_sba'].between(215, 285))].copy()

seqs = [
    ('Seq4_Dec2025_M56',    'Dec 2025 ($M_w\\,5.6/5.3$)\n12F / 12A', 3.0),
    ('Seq3_Oct2023_M57',    'Oct 2023 ($M_w\\,5.7$)\n0F / 4A',     2.0),
    ('Seq2_Nov2021_Slow42', 'Nov 2021* ($M_s\\,4.17$)\n0F / 0A',   1.0),
    ('Seq1_Nov2017_M49',    'Nov 2017 ($M_w\\,5.0$)\n2F / 2A',     0.0),
]
ax.axvline(0, color='black', ls=':', lw=0.8, zorder=1)
for key, lbl, y0 in seqs:
    ax.axhline(y0, color='0.82', lw=0.6, zorder=0)
    g = df_sq[df_sq['sequence'] == key]
    gu = g[g['is_usgs']]
    gn = g[~g['is_usgs']]
    gu_w = gu[gu['dt_main_hr'].between(-20, 36)]
    gn_w = gn[gn['dt_main_hr'].between(-20, 36)]
    ax.scatter(gu_w['dt_main_hr'], np.full(len(gu_w), y0) + 0.16,
               s=np.clip((gu_w['Ms_rel'] - 2.6) * 24, 16, 70),
               facecolor='white', edgecolor='black', lw=0.8, zorder=4)
    ax.scatter(gn_w['dt_main_hr'], np.full(len(gn_w), y0) - 0.16,
               s=np.clip((gn_w['Ms_rel'] - 2.6) * 18, 14, 52), marker='D',
               facecolor='black', edgecolor='white', lw=0.3, zorder=5)

ax.set_yticks([3.0, 2.0, 1.0, 0.0])
ax.set_yticklabels([s[1] for s in seqs], fontsize=5.3)
ax.set_xlim(-20, 36.5); ax.set_ylim(-0.58, 3.60)
ax.set_xlabel('Time relative to mainshock (hours)')
ax.scatter([], [], s=30, facecolor='white', edgecolor='black', lw=0.8, label='USGS ($\\mathrm{CC}\\geq 0.85$)')
ax.scatter([], [], s=22, marker='D', facecolor='black', edgecolor='black', label='Uncat. repeaters ($\\mathrm{CC}\\geq 0.85$)')
ax.legend(loc='lower right', fontsize=4.8, frameon=True)
ax.text(-19, 3.34, 'Foreshocks (8 in 2.1 hr)', fontsize=5.1, color='0.25', style='italic')
ax.text(2.5, 3.34, 'Aftershocks', fontsize=5.1, color='0.25', style='italic')
fs.panel_label(ax, 'd')

cap3 = ("Eleven-year (2015--2025) Balleny Fracture Zone and western Pacific--Antarctic Ridge seismicity and slow-rupture "
        "scaling. (a) Broadband amplitude ratio log10(A_LP / A_P) at IU.SBA versus surface-wave magnitude Ms (20 s) "
        f"for {len(usgs_df)} USGS-cataloged earthquakes (open circles; linear fit 0.61 + 0.39 Ms, "
        f"sigma = {sig_cal:.2f}, shaded +-2 sigma band) and {len(uncat_df)} globally uncataloged events "
        "(filled circles = swarm events; black stars = slow-rupture outliers). (b) Magnitude-normalized residual "
        "Delta-log10(A_LP / A_P) versus independent 25--50 s / 10--20 s Rayleigh spectral roll-off at IU.SBA. "
        "(c) Eleven-year timeline comparing USGS M >= 5.0 Balleny/PAR events (gray stems) against the 49 uncataloged "
        "events. (d) High-resolution foreshock--mainshock--aftershock timelines (CC >= 0.85 same-polarity repeaters) "
        "for all four sequences on the -64 deg, +172 deg asperity (with +-10-day foreshock/aftershock counts F/A at right), "
        "revealing 8 accelerating uncataloged foreshocks in the final 2.1 hours before the Dec 2025 Mw 5.6 mainshock "
        "(14 foreshocks vs. 18 aftershocks combined, F/A = 0.78) contrasted with the isolated Nov 2021 slow rupture (0F/0A).")
base3 = os.path.join(FIG_DIR, 'ms2_fig3_balleny_11yr_population_ssi')
fs.save(fig, base3, caption=cap3, exts=('png', 'pdf'))
shutil.copy2(f"{base3}.png", os.path.join(ART_DIR, 'ms2_fig3_balleny_11yr_population_ssi.png'))


# =========================================================================
# FIGURE 4: Pan-Antarctic & Balleny FZ Uncataloged Slow-Transform Map (1x2)
# =========================================================================
fig = plt.figure(figsize=(fs.WIDTH, 3.65))
gs = fig.add_gridspec(1, 2, width_ratios=[1.15, 1.0], wspace=0.14)

# --- Panel (a): South Polar Circum-Antarctic Synthesis Map (Task 1 + Task 2) ---
ax1 = fig.add_subplot(gs[0, 0], projection=ccrs.SouthPolarStereo())
ax1.set_extent([-180, 180, -90, -38], ccrs.PlateCarree())
ax1.add_feature(cfeature.LAND, facecolor='0.93', edgecolor='0.45', lw=0.45, zorder=1)
ax1.add_feature(cfeature.COASTLINE, linewidth=0.45, edgecolor='0.35', zorder=2)
ax1.gridlines(draw_labels=False, color='0.82', ls=':', lw=0.45, xlocs=np.arange(-180, 181, 60), ylocs=[-75, -60, -45])

# Plot USGS global M>=4.8 Southern Hemisphere background seismicity (dotting the plate boundaries!)
df_g = pd.read_csv(os.path.join(T1_DIR, 'usgs_global_m48_2015_2025.csv'))
df_gs = df_g[df_g['lat'] <= -38]
ax1.scatter(df_gs['lon'], df_gs['lat'], s=1.2, color='0.76', alpha=0.6, transform=ccrs.PlateCarree(),
            zorder=2, rasterized=True, label='Plate boundaries (USGS $M\\geq 4.8$)')

# Plot Task 1 uncataloged Balleny/PAR events (59)
ax1.scatter(uncat_df['reloc_lon'], uncat_df['reloc_lat'], s=15, facecolor='0.35', edgecolor='black', lw=0.35,
            transform=ccrs.PlateCarree(), zorder=5, label=f'Task 1 Balleny uncat. ($n={len(uncat_df)}$)')

# Plot Task 2 cleanly relocated uncataloged TIME giants (non-USGS, MAD<=12s, n_inliers>=10, lat<=-40, plus 2020-11-09 SEIR!)
t2_clean = df2[((df2['usgs_match'].isna()) & (df2['n_inliers'] >= 10) & (df2['mad_inl_s'] <= 12.0) & (df2['lat'] <= -40.0)) |
               (df2['name'] == 'EAnt_20201109_Giant')].copy()
t2_ocean = t2_clean[t2_clean['lat'] > -72.0]
t2_ice = t2_clean[t2_clean['lat'] <= -72.0]

ax1.scatter(t2_ocean['lon'], t2_ocean['lat'], s=30, marker='s', facecolor='white', edgecolor='black', lw=0.85,
            transform=ccrs.PlateCarree(), zorder=6, label=f'Task 2 TIME oceanic ($n={len(t2_ocean)}$)')
ax1.scatter(t2_ice['lon'], t2_ice['lat'], s=46, marker='^', facecolor='black', edgecolor='white', lw=0.6,
            transform=ccrs.PlateCarree(), zorder=7, label='Task 2 glacial CSF (Thwaites)')

# Plot flagship slow-rupture transforms as black stars!
ax1.scatter([169.0, -145.5, 167.0], [-64.0, -57.5, -70.0], s=72, marker='*', facecolor='black',
            edgecolor='white', lw=0.45, transform=ccrs.PlateCarree(), zorder=8, label='Flagship slow transforms')

# Plot TIME array & key backbone stations
ax1.scatter([-101.9], [-76.9], s=32, marker='D', facecolor='white', edgecolor='black', lw=0.9,
            transform=ccrs.PlateCarree(), zorder=9)
ax1.text(-95, -78.5, 'TIME', fontsize=5.6, fontweight='bold', transform=ccrs.PlateCarree(), zorder=10)

# Label key plate boundaries
for lo, la, txt in [(168, -57, 'Balleny\nFZ'), (-145, -51, 'Udintsev\nFZ'), (-123, -49, 'Eltanin\nFZ'),
                    (-80, -43, 'Chile\nRise'), (74, -39.5, 'SEIR\n(2020-11-09)')]:
    ax1.text(lo, la, txt, fontsize=5.3, ha='center', color='0.2', transform=ccrs.PlateCarree(), zorder=10,
             bbox=dict(boxstyle='square,pad=0.08', facecolor='white', edgecolor='none', alpha=0.72))

ax1.legend(loc='lower left', bbox_to_anchor=(-0.06, -0.22), fontsize=5.1, ncol=2, frameon=True)
fs.panel_label(ax1, 'a', x=-0.04, y=1.02)

# --- Panel (b): Zoomed Balleny Fracture Zone Map ---
proj_b = ccrs.Mercator(central_longitude=170)
ax2 = fig.add_subplot(gs[0, 1], projection=proj_b)
ax2.set_extent([148, 192, -72.5, -52.5], ccrs.PlateCarree())
ax2.add_feature(cfeature.LAND, facecolor='0.93', edgecolor='0.45', lw=0.5, zorder=1)
ax2.add_feature(cfeature.COASTLINE, linewidth=0.5, edgecolor='0.35', zorder=2)
gl = ax2.gridlines(draw_labels=True, color='0.84', ls=':', lw=0.45, xlocs=[150, 160, 170, 180, -170], ylocs=[-70, -65, -60, -55])
gl.top_labels = False; gl.right_labels = False; gl.xlabel_style = {'size': 5.8}; gl.ylabel_style = {'size': 5.8}

# Background USGS 2015-2025 Balleny/PAR seismicity
ax2.scatter(df_reg['lon'], df_reg['lat'], s=7, facecolor='0.82', edgecolor='0.60', lw=0.3,
            transform=ccrs.PlateCarree(), zorder=2, label=f'USGS 2015\u201325 ($n={len(df_reg)}$)')
# Verified USGS M>=5.5 mainshocks
big_b = df_reg[df_reg['mag'] >= 5.5]
ax2.scatter(big_b['lon'], big_b['lat'], s=26, facecolor='white', edgecolor='black', lw=0.75,
            transform=ccrs.PlateCarree(), zorder=4, label='USGS $M\\geq 5.5$')

# Our 59 uncataloged events (colored/marked by normal swarm vs slow tail!)
ax2.scatter(uncat_df.loc[~is_slow, 'reloc_lon'], uncat_df.loc[~is_slow, 'reloc_lat'], s=18,
            facecolor='0.35', edgecolor='black', lw=0.4, transform=ccrs.PlateCarree(), zorder=5, label='Uncat. swarm')
ax2.scatter(uncat_df.loc[is_slow, 'reloc_lon'], uncat_df.loc[is_slow, 'reloc_lat'], s=65, marker='*',
            facecolor='black', edgecolor='white', lw=0.45, transform=ccrs.PlateCarree(), zorder=7, label='Uncat. slow ($>+2\\sigma$)')

# Highlight the recurrent -64°, +172° Balleny slow-transform asperity with dashed box
bx_lo = [168.5, 176.5, 176.5, 168.5, 168.5]
bx_la = [-65.8, -65.8, -62.5, -62.5, -65.8]
ax2.plot(bx_lo, bx_la, 'k--', lw=0.95, transform=ccrs.PlateCarree(), zorder=8)
ax2.text(177.5, -68.4, 'Recurrent slow asperity\n(Nov 17, Nov 21*, Oct 23, Dec 25)', ha='center', fontsize=5.2,
         transform=ccrs.PlateCarree(), zorder=9, bbox=dict(boxstyle='square,pad=0.14', facecolor='white', edgecolor='0.4', lw=0.4, alpha=0.92))
ax2.text(163.5, -55.0, 'Macquarie\nRidge', fontsize=5.4, color='0.3', transform=ccrs.PlateCarree())
ax2.text(184, -60.0, 'Western\nPAR', fontsize=5.4, color='0.3', transform=ccrs.PlateCarree())
ax2.text(161.5, -67.8, 'Balleny Is.', fontsize=5.1, color='0.35', ha='right', transform=ccrs.PlateCarree())

ax2.legend(loc='upper center', bbox_to_anchor=(0.5, -0.14), fontsize=5.1, ncol=2, frameon=True)
fs.panel_label(ax2, 'b', x=-0.04, y=1.02)

cap4 = ("Geographic distribution of uncataloged Southern Ocean long-period events from Tasks 1 and 2. "
        "(a) Circum-Antarctic South Polar projection showing global plate boundaries (USGS M >= 4.8, light gray), "
        f"the {len(uncat_df)} uncataloged 2015--2025 Balleny/PAR events from Task 1 (dark circles), and the "
        f"{len(t2_clean)} cleanly relocated 2020--2021 uncataloged TIME array detections from Task 2 (open squares = "
        "oceanic transform faults along Udintsev FZ, Eltanin FZ, Chile Rise, and Southeast Indian Ridge; black triangle = "
        "Thwaites glacial single-force control; black stars = flagship slow-rupture transform earthquakes at Balleny, "
        "Udintsev, and western PAR). (b) Zoomed Balleny Fracture Zone (-71 to -55 deg, 148 to 192 deg E) showing the "
        "59 uncataloged events aligned along the active transform fault, with the dashed box marking the recurrent "
        "-64 deg, +172 deg slow-transform asperity hosting the Nov 2017, Nov 2021, Oct 2023, and Dec 2025 sequences.")
base4 = os.path.join(FIG_DIR, 'ms2_fig4_southern_ocean_pan_antarctic_map')
fs.save(fig, base4, caption=cap4, exts=('png', 'pdf'))
shutil.copy2(f"{base4}.png", os.path.join(ART_DIR, 'ms2_fig4_southern_ocean_pan_antarctic_map.png'))
print("MS2 PHASE 2 FIGURES COMPLETE!", flush=True)
