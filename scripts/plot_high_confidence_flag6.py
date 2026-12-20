#!/usr/bin/env python3
"""
High-Confidence Visualization Suite for AELUMA Flag 6 Antarctic Catalog.

Reads all 21 columns directly from SourceLocs_*_flag6.txt files, merges optional
USGS catalog matches, exports a full-metadata high-confidence catalog CSV, and
generates 5 complementary publication-quality visualizations:
  01_map_velocity_clean.png          - Clean Antarctic + Amundsen Sea zoom maps colored by velocity (no ellipse clutter) + USGS overlay
  02_map_spatial_density_hotspots.png - 2D KDE contour & hexbin density hotspot maps in projected km
  03_map_gold_standard_ellipses.png  - Tight-uncertainty Gold Standard catalog with legible true-km translucent ellipses
  04_polar_azimuth_distance.png      - Array-centered polar back-azimuth vs distance (Uncataloged vs USGS-matched)
  05_temporal_velocity_dashboard.png - 4-panel temporal rate, seasonality, velocity-vs-distance, and catalog funnel dashboard
"""

import argparse
import glob
import math
import os
import warnings
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.dates as mdates
from matplotlib.patches import Ellipse, Patch
from matplotlib.lines import Line2D
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from pyproj import Geod
from scipy.stats import gaussian_kde

warnings.filterwarnings('ignore', category=UserWarning)

# Geographic reference landmarks in West Antarctica / Amundsen Sea Embayment
LANDMARKS = [
    ('Thwaites\nGlacier', -75.55, -106.7, (-4, 4)),
    ('Pine Island\nGlacier', -75.15, -100.0, (4, -4)),
    ('Pine Island\nBay', -74.35, -102.5, (0, 6)),
    ('Thurston\nIsland', -72.10, -99.0, (6, 2)),
    ('Amundsen Sea', -72.20, -109.5, (0, 0)),
    ('Dotson /\nCrosson', -74.85, -112.2, (-8, 0)),
    ('Cosgrove\nIce Shelf', -73.55, -100.2, (8, -2)),
    ('Getz\nIce Shelf', -74.25, -123.0, (0, 6)),
]


def load_full_catalog(project_folder, seismicflag=6):
    """Load all 21 columns from SourceLocs_*_flag{N}.txt files."""
    pattern = os.path.join(project_folder, '*', f'SourceLocs_*_flag{seismicflag}.txt')
    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(f"No SourceLocs files found matching {pattern}")

    rows = []
    active_days = set()
    for fn in files:
        day_name = os.path.basename(os.path.dirname(fn))
        try:
            active_days.add(datetime.strptime(day_name, '%Y%m%d'))
        except Exception:
            pass
        with open(fn, 'r') as f:
            header = f.readline().strip().split()
            hmap = {tok.lower(): idx for idx, tok in enumerate(header)}
            for line in f:
                parts = line.strip().split()
                if len(parts) < 18:
                    continue
                try:
                    epoch_id = int(parts[0])
                    date_str = parts[1]
                    hh = int(parts[2])
                    mm = int(parts[3])
                    ss = float(parts[4])
                    dt = datetime.strptime(date_str, '%Y%m%d') + timedelta(hours=hh, minutes=mm, seconds=int(ss))

                    def _f(name, default=np.nan):
                        idx = hmap.get(name)
                        if idx is not None and idx < len(parts):
                            return float(parts[idx])
                        return default

                    lat = float(parts[5])
                    lon = float(parts[6])
                    emin = _f('eminax')
                    emaj = _f('emajax')
                    elangl = _f('elangl')
                    azfit = _f('azfit')
                    vslow = _f('vslow')
                    vslow_err = _f('vslowerr')
                    rval = _f('rval')
                    nfit = _f('nfit')
                    quality = _f('quality')
                    ntri = _f('ntri')
                    nsta = _f('nsta')
                    min_r = _f('minr(km)')
                    azmths = _f('azmths')
                    gridfit = _f('gridfit', 0.0)
                    rows.append({
                        'epoch': epoch_id,
                        'date_str': date_str,
                        'datetime': dt,
                        'utc_hour': hh,
                        'month': dt.month,
                        'lat': lat,
                        'lon': lon,
                        'EMinAx': emin,
                        'EMajAx': emaj,
                        'ElAngl': elangl,
                        'Azfit': azfit,
                        'Vslow': vslow,
                        'VslowErr': vslow_err,
                        'rVal': rval,
                        'nFit': nfit,
                        'Quality': quality,
                        'nTri': ntri,
                        'nSta': nsta,
                        'minR_km': min_r,
                        'Azmths': azmths,
                        'gridFit': gridfit,
                        'day_folder': os.path.dirname(fn),
                    })
                except Exception:
                    continue

    df = pd.DataFrame(rows)
    df['vel_km_s'] = np.where((df['Vslow'] > 0) & np.isfinite(df['Vslow']), 1.0 / df['Vslow'], np.nan)
    df['ellipse_ratio'] = np.where(df['EMinAx'] > 1e-6, df['EMajAx'] / df['EMinAx'], np.inf)
    return df, sorted(active_days)


def load_stations(project_folder, seismicflag=6):
    """Collect unique station coordinates from StationLocs files."""
    pattern = os.path.join(project_folder, '*', f'StationLocs_*_flag{seismicflag}.txt')
    files = sorted(glob.glob(pattern))
    sta = {}
    for fn in files[:40]:  # sample across days to gather all stations quickly
        with open(fn, 'r') as f:
            f.readline()
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 3:
                    try:
                        name = parts[0]
                        lat, lon = float(parts[1]), float(parts[2])
                        if name not in sta:
                            sta[name] = (lat, lon)
                    except Exception:
                        continue
    if not sta:
        return pd.DataFrame(columns=['station', 'lat', 'lon'])
    return pd.DataFrame([{'station': k, 'lat': v[0], 'lon': v[1]} for k, v in sorted(sta.items())])


def merge_usgs(df, usgs_csv):
    """Merge USGS match CSV onto the full SourceLocs DataFrame."""
    df = df.copy()
    if not usgs_csv or not os.path.exists(usgs_csv):
        df['usgs_match'] = False
        df['usgs_mag'] = np.nan
        df['usgs_place'] = ''
        df['usgs_id'] = ''
        df['usgs_dist_km'] = np.nan
        df['usgs_az_diff'] = np.nan
        df['usgs_phase'] = ''
        df['usgs_arr_diff'] = np.nan
        return df

    u = pd.read_csv(usgs_csv)
    # Match on (epoch, date_str, lat, lon) rounded to avoid float mismatch
    u['date_str'] = u['date_str'].astype(str)
    u['lat_r'] = u['lat'].round(2)
    u['lon_r'] = u['lon'].round(2)
    df['date_str'] = df['date_str'].astype(str)
    df['lat_r'] = df['lat'].round(2)
    df['lon_r'] = df['lon'].round(2)

    u_dedup = u.drop_duplicates(subset=['epoch', 'date_str', 'lat_r', 'lon_r'])
    cols_keep = ['epoch', 'date_str', 'lat_r', 'lon_r', 'usgs_match', 'usgs_id',
                 'usgs_mag', 'usgs_place', 'distance_km', 'az_diff_deg',
                 'matched_phase', 'arrival_diff_sec']
    cols_keep = [c for c in cols_keep if c in u_dedup.columns]
    merged = df.merge(u_dedup[cols_keep], on=['epoch', 'date_str', 'lat_r', 'lon_r'], how='left')
    merged['usgs_match'] = merged['usgs_match'].fillna(False).astype(bool)
    merged.rename(columns={
        'distance_km': 'usgs_dist_km',
        'az_diff_deg': 'usgs_az_diff',
        'matched_phase': 'usgs_phase',
        'arrival_diff_sec': 'usgs_arr_diff',
    }, inplace=True)
    merged.drop(columns=['lat_r', 'lon_r'], inplace=True)
    return merged


def add_array_geometry(df, array_lat, array_lon):
    """Compute back-azimuth and great-circle distance from array centroid to each event."""
    geod = Geod(ellps='WGS84')
    az_fwd, _, dist_m = geod.inv(
        np.full(len(df), array_lon),
        np.full(len(df), array_lat),
        df['lon'].to_numpy(),
        df['lat'].to_numpy(),
    )
    df = df.copy()
    df['array_az_deg'] = (az_fwd + 360.0) % 360.0
    df['array_dist_km'] = np.abs(dist_m) / 1000.0
    return df


def setup_antarctic_ax(ax, proj, center_x, center_y, half_w_km, half_h_km, stations_df,
                       show_rings=(150, 300, 500), array_xy=(0, 0), show_landmarks=True,
                       grid_alpha=0.35):
    """Style a SouthPolarStereo axis centered on the Amundsen Sea / TIME array."""
    ax.set_extent([
        center_x - half_w_km * 1000.0,
        center_x + half_w_km * 1000.0,
        center_y - half_h_km * 1000.0,
        center_y + half_h_km * 1000.0,
    ], crs=proj)

    ax.add_feature(cfeature.OCEAN.with_scale('50m'), facecolor='#d8eaf6', zorder=0)
    ax.add_feature(cfeature.LAND.with_scale('50m'), facecolor='#eceff1', edgecolor='#607d8b', linewidth=0.5, zorder=1)
    try:
        ice = cfeature.NaturalEarthFeature(
            'physical', 'antarctic_ice_shelves_polys', '50m',
            facecolor='#ffffff', edgecolor='#90a4ae', linewidth=0.5
        )
        ax.add_feature(ice, zorder=2)
    except Exception:
        pass
    ax.add_feature(cfeature.COASTLINE.with_scale('50m'), edgecolor='#455a64', linewidth=0.7, zorder=3)

    gl = ax.gridlines(draw_labels=True, dms=False, x_inline=False, y_inline=False,
                      color='#78909c', linestyle=':', linewidth=0.6, alpha=grid_alpha, zorder=4)
    gl.top_labels = False
    gl.right_labels = False
    gl.xlabel_style = {'size': 8.5, 'color': '#37474f'}
    gl.ylabel_style = {'size': 8.5, 'color': '#37474f'}

    # Range rings around TIME array centroid in projected km
    if show_rings:
        theta = np.linspace(0, 2 * np.pi, 360)
        for r_km in show_rings:
            rx = array_xy[0] + r_km * 1000.0 * np.cos(theta)
            ry = array_xy[1] + r_km * 1000.0 * np.sin(theta)
            ax.plot(rx, ry, color='#546e7a', linestyle='--', linewidth=0.7, alpha=0.55, zorder=4)
            # Label at 45 deg NE
            lx = array_xy[0] + r_km * 1000.0 * math.cos(math.radians(55))
            ly = array_xy[1] + r_km * 1000.0 * math.sin(math.radians(55))
            if (center_x - half_w_km * 1000.0 < lx < center_x + half_w_km * 1000.0 and
                    center_y - half_h_km * 1000.0 < ly < center_y + half_h_km * 1000.0):
                ax.text(lx, ly, f'{r_km} km', fontsize=7.5, color='#37474f',
                        ha='left', va='bottom', alpha=0.8,
                        bbox=dict(boxstyle='round,pad=0.12', facecolor='white', edgecolor='none', alpha=0.65),
                        zorder=9)

    if show_landmarks:
        for name, llat, llon, (dx, dy) in LANDMARKS:
            px, py = proj.transform_point(llon, llat, ccrs.PlateCarree())
            if (center_x - half_w_km * 950.0 < px < center_x + half_w_km * 950.0 and
                    center_y - half_h_km * 950.0 < py < center_y + half_h_km * 950.0):
                ax.annotate(
                    name, xy=(px, py), xytext=(dx, dy), textcoords='offset points',
                    fontsize=7.5, fontweight='semibold', color='#263238',
                    ha='center', va='center', alpha=0.85,
                    bbox=dict(boxstyle='round,pad=0.15', facecolor='white', edgecolor='none', alpha=0.55),
                    zorder=9,
                )

    # Plot TIME stations on top
    if len(stations_df) > 0:
        ax.scatter(
            stations_df['lon'], stations_df['lat'],
            marker='^', s=32, facecolor='#00e5ff', edgecolor='#000000', linewidth=0.8,
            transform=ccrs.PlateCarree(), zorder=12, label='TIME Stations (14)'
        )


def plot_01_velocity_clean(df, hc_reg, usgs_df, stations_df, proj, array_xy, out_path):
    """Plot 1: Two-panel clean map (Regional + Amundsen Sea Zoom) colored by apparent velocity + USGS overlay."""
    fig = plt.figure(figsize=(17.5, 8.2), dpi=220)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.0], wspace=0.14)

    ax1 = fig.add_subplot(gs[0, 0], projection=proj)
    ax2 = fig.add_subplot(gs[0, 1], projection=proj)

    # Left panel: full regional view centered slightly north of array to show offshore Amundsen Sea
    setup_antarctic_ax(ax1, proj, array_xy[0], array_xy[1] + 90_000, 680, 660,
                       stations_df, show_rings=(150, 300, 500), array_xy=array_xy)
    # Right panel: zoomed Amundsen Sea / Thwaites / Pine Island margin
    zoom_cx, zoom_cy = array_xy[0] + 10_000, array_xy[1] + 185_000
    setup_antarctic_ax(ax2, proj, zoom_cx, zoom_cy, 380, 370,
                       stations_df, show_rings=(100, 200, 350), array_xy=array_xy)

    # Draw zoom box on left panel
    bx = [zoom_cx - 380_000, zoom_cx + 380_000, zoom_cx + 380_000, zoom_cx - 380_000, zoom_cx - 380_000]
    by = [zoom_cy - 370_000, zoom_cy - 370_000, zoom_cy + 370_000, zoom_cy + 370_000, zoom_cy - 370_000]
    ax1.plot(bx, by, color='#1565c0', linestyle='-', linewidth=1.4, alpha=0.85, zorder=10)

    # Sort so higher-quality points draw on top
    hc_sorted = hc_reg.sort_values('Quality', ascending=True)
    norm = mcolors.Normalize(vmin=1.7, vmax=7.5)
    cmap = plt.get_cmap('turbo')

    # Also filter USGS-matched events with reasonable plotting quality (rVal >= 0.5, nTri >= 5)
    usgs_plot = usgs_df[(usgs_df['rVal'].abs() >= 0.5) & (usgs_df['nTri'] >= 5)].copy()

    sc = None
    for ax, size_scale in [(ax1, 1.0), (ax2, 1.45)]:
        sizes = np.clip((hc_sorted['nTri'] - 4) * 3.8, 12, 90) * size_scale
        sc = ax.scatter(
            hc_sorted['lon'], hc_sorted['lat'],
            c=hc_sorted['vel_km_s'], cmap=cmap, norm=norm,
            s=sizes, alpha=0.82, edgecolors='#1a1a1a', linewidths=0.35,
            transform=ccrs.PlateCarree(), zorder=7,
            label=f'Uncataloged High-Conf Regional (n={len(hc_sorted)})'
        )
        if len(usgs_plot) > 0:
            ax.scatter(
                usgs_plot['lon'], usgs_plot['lat'],
                marker='*', s=95 * size_scale, facecolor='#ff1744', edgecolor='white', linewidth=0.5,
                alpha=0.92, transform=ccrs.PlateCarree(), zorder=11,
                label=f'USGS-Matched Events (n={len(usgs_plot)})'
            )

    # Offshore latitude reference line (-74.5 deg)
    lons_ref = np.linspace(-135, -75, 200)
    lats_ref = np.full_like(lons_ref, -74.5)
    for ax in (ax1, ax2):
        ax.plot(lons_ref, lats_ref, color='#00695c', linestyle='-.', linewidth=1.0, alpha=0.75,
                transform=ccrs.PlateCarree(), zorder=5)

    n_offshore = int((hc_reg['lat'] > -74.5).sum())
    ax1.set_title(
        f'A. Regional High-Confidence Non-USGS Events (n={len(hc_reg)})\n'
        f'Vslow 0.12–0.60 s/km | Q≥0.75 | rVal≥0.70 | nTri≥6 | EMaj≤max(120, 0.45·minR)',
        fontsize=10.5, fontweight='bold', pad=10
    )
    ax2.set_title(
        f'B. Amundsen Sea & Thwaites–Pine Island Zoom\n'
        f'Offshore (Lat > -74.5°): {n_offshore} uncataloged high-conf events | Teal line = -74.5°S',
        fontsize=11, fontweight='bold', pad=10
    )

    # Colorbar at bottom
    cbar = fig.colorbar(sc, ax=[ax1, ax2], orientation='horizontal', fraction=0.042, pad=0.06, aspect=42)
    cbar.set_label('Apparent Wave Velocity  1 / Vslow  (km/s)   [Ice/Surface ~2–3.5 | Crustal S/P ~3.5–7.5]', fontsize=10.5)

    # Custom legend on ax1
    handles = [
        Line2D([0], [0], marker='o', color='w', markerfacecolor='#29b6f6', markeredgecolor='#1a1a1a',
               markersize=7, label=f'Uncataloged High-Conf Regional (n={len(hc_reg)})'),
        Line2D([0], [0], marker='*', color='w', markerfacecolor='#ff1744', markeredgecolor='white',
               markersize=11, label=f'USGS-Matched (n={len(usgs_plot)} w/ rVal≥0.5)'),
        Line2D([0], [0], marker='^', color='w', markerfacecolor='#00e5ff', markeredgecolor='black',
               markersize=8, label='TIME Seismic Array (14 stations)'),
        Line2D([0], [0], color='#00695c', linestyle='-.', linewidth=1.2, label='Offshore Boundary (-74.5°S)'),
    ]
    leg = ax1.legend(handles=handles, loc='lower left', fontsize=8.5, framealpha=0.95, edgecolor='#b0bec5')
    leg.set_zorder(25)

    fig.suptitle('Flag 6 High-Confidence Seismicity (2020–2021): Clean Epicenter Map & USGS Comparison',
                 fontsize=13.5, fontweight='bold', y=0.98)
    plt.savefig(out_path, dpi=220, bbox_inches='tight', facecolor='white')
    plt.close(fig)


def plot_02_density_hotspots(hc_reg, stations_df, proj, array_xy, out_path):
    """Plot 2: 2D KDE Density Contours & Hexbin Hotspots (eliminates overplotting)."""
    fig = plt.figure(figsize=(17.5, 8.2), dpi=220)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.0], wspace=0.14)
    ax1 = fig.add_subplot(gs[0, 0], projection=proj)
    ax2 = fig.add_subplot(gs[0, 1], projection=proj)

    cx, cy = array_xy[0], array_xy[1] + 90_000
    hw, hh = 640, 620
    setup_antarctic_ax(ax1, proj, cx, cy, hw, hh, stations_df, show_rings=(150, 300, 500), array_xy=array_xy)
    setup_antarctic_ax(ax2, proj, cx, cy, hw, hh, stations_df, show_rings=(150, 300, 500), array_xy=array_xy)

    pts = proj.transform_points(ccrs.PlateCarree(), hc_reg['lon'].to_numpy(), hc_reg['lat'].to_numpy())
    xs, ys = pts[:, 0], pts[:, 1]
    in_box = (
        (xs >= cx - hw * 1000) & (xs <= cx + hw * 1000) &
        (ys >= cy - hh * 1000) & (ys <= cy + hh * 1000)
    )
    xs_in, ys_in = xs[in_box], ys[in_box]

    # Left panel: Gaussian KDE in km
    if len(xs_in) >= 20:
        gx = np.linspace(cx - hw * 1000, cx + hw * 1000, 220)
        gy = np.linspace(cy - hh * 1000, cy + hh * 1000, 220)
        GX, GY = np.meshgrid(gx, gy)
        # Convert to km for clean bandwidth control (~30 km smoothing)
        data_km = np.vstack([xs_in / 1000.0, ys_in / 1000.0])
        kde = gaussian_kde(data_km, bw_method=0.14)
        Z = kde(np.vstack([GX.ravel() / 1000.0, GY.ravel() / 1000.0])).reshape(GX.shape)
        # Convert PDF to approximate events per (50 km x 50 km) cell
        Z_events = Z * len(xs_in) * (50.0 * 50.0)
        z_max = np.percentile(Z_events[Z_events > 0], 99.7)
        levels = np.linspace(max(1.5, z_max * 0.04), z_max, 14)

        cmap = plt.get_cmap('magma_r')
        cf = ax1.contourf(GX, GY, Z_events, levels=levels, cmap=cmap, alpha=0.80, extend='max', zorder=6)
        ax1.contour(GX, GY, Z_events, levels=levels[::2], colors='#3e2723', linewidths=0.45, alpha=0.6, zorder=7)
        cbar1 = fig.colorbar(cf, ax=ax1, orientation='horizontal', fraction=0.042, pad=0.06, aspect=30)
        cbar1.set_label('Smoothed Event Density  (events per 50×50 km)', fontsize=9.5)

    # Also plot faint scatter of offshore events on KDE so isolated offshore clusters stand out
    off = hc_reg[hc_reg['lat'] > -74.5]
    if len(off) > 0:
        ax1.scatter(off['lon'], off['lat'], s=11, facecolor='#00bcd4', edgecolor='#004d40',
                    linewidth=0.35, alpha=0.85, transform=ccrs.PlateCarree(), zorder=8,
                    label=f'Offshore events (Lat > -74.5°, n={len(off)})')
        ax1.legend(loc='lower left', fontsize=8.5, framealpha=0.9)

    # Right panel: Hexbin log-count map in projected meters
    hb = ax2.hexbin(
        xs_in, ys_in, gridsize=34, mincnt=1,
        extent=[cx - hw * 1000, cx + hw * 1000, cy - hh * 1000, cy + hh * 1000],
        cmap='YlOrRd', norm=mcolors.LogNorm(vmin=1, vmax=max(10, len(xs_in) // 12)),
        alpha=0.86, edgecolors='#5d4037', linewidths=0.25, zorder=6
    )
    cbar2 = fig.colorbar(hb, ax=ax2, orientation='horizontal', fraction=0.042, pad=0.06, aspect=30)
    cbar2.set_label('Events per Hexagonal Bin  (log scale)', fontsize=9.5)

    # Offshore latitude boundary line
    lons_ref = np.linspace(-135, -75, 200)
    lats_ref = np.full_like(lons_ref, -74.5)
    for ax in (ax1, ax2):
        ax.plot(lons_ref, lats_ref, color='#00695c', linestyle='-.', linewidth=1.0, alpha=0.8,
                transform=ccrs.PlateCarree(), zorder=8)

    ax1.set_title(f'A. Spatial Kernel Density Contours (n={len(xs_in)} in view)\nCyan dots highlight offshore shelf/margin events',
                  fontsize=11, fontweight='bold', pad=10)
    ax2.set_title('B. Log-Scale Hexbin Count Map\nReveals both intense local glacier sources & sparse offshore clusters',
                  fontsize=11, fontweight='bold', pad=10)

    fig.suptitle('Spatial Hotspot Structure of Uncataloged High-Confidence Flag 6 Events (No Overplotting)',
                 fontsize=13.5, fontweight='bold', y=0.98)
    plt.savefig(out_path, dpi=220, bbox_inches='tight', facecolor='white')
    plt.close(fig)


def plot_03_gold_standard_ellipses(gold_df, stations_df, proj, array_xy, out_path):
    """Plot 3: Gold-Standard Tight-Uncertainty Catalog with translucent true-km ellipses."""
    fig = plt.figure(figsize=(17.5, 8.2), dpi=220)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.0], wspace=0.14)
    ax1 = fig.add_subplot(gs[0, 0], projection=proj)
    ax2 = fig.add_subplot(gs[0, 1], projection=proj)

    # Left: Regional view of all Gold Standard events (shifted north to include Thurston Island / Amundsen Sea)
    setup_antarctic_ax(ax1, proj, array_xy[0], array_xy[1] + 130_000, 620, 600,
                       stations_df, show_rings=(150, 300, 500), array_xy=array_xy)
    # Right: Offshore + Coastal Margin Zoom covering Pine Island, Thwaites, Pine Island Bay, AND Thurston Island (-77.2 to -71.0S)
    zoom_cx, zoom_cy = array_xy[0] + 5_000, array_xy[1] + 250_000
    zoom_hw, zoom_hh = 390, 380
    setup_antarctic_ax(ax2, proj, zoom_cx, zoom_cy, zoom_hw, zoom_hh,
                       stations_df, show_rings=(150, 300, 500), array_xy=array_xy)

    norm = mcolors.Normalize(vmin=0.85, vmax=1.00)
    cmap = plt.get_cmap('viridis')

    pts = proj.transform_points(ccrs.PlateCarree(), gold_df['lon'].to_numpy(), gold_df['lat'].to_numpy())
    gx, gy = pts[:, 0], pts[:, 1]

    # Sort by Quality so highest-confidence draw last
    order = np.argsort(gold_df['Quality'].to_numpy())

    for ax, e_alpha, edge_lw, pt_s in [(ax1, 0.10, 0.50, 22), (ax2, 0.14, 0.65, 34)]:
        for idx in order:
            row = gold_df.iloc[idx]
            ex, ey = gx[idx], gy[idx]
            # Convert semi-axes (km -> meters) for full width/height (2 * axis)
            # In SourceLocs, ElAngl is orientation clockwise from North (or azimuth of major axis);
            # matplotlib Ellipse angle is CCW from +x (East): angle_mpl = 90 - ElAngl
            maj_m = float(row['EMajAx']) * 2000.0
            min_m = float(row['EMinAx']) * 2000.0
            ang_mpl = 90.0 - float(row['ElAngl'])
            col = cmap(norm(row['Quality']))
            ell = Ellipse(
                xy=(ex, ey), width=maj_m, height=min_m, angle=ang_mpl,
                facecolor=col, edgecolor=col, alpha=e_alpha, linewidth=0.0, zorder=5
            )
            ell_edge = Ellipse(
                xy=(ex, ey), width=maj_m, height=min_m, angle=ang_mpl,
                facecolor='none', edgecolor=col, alpha=0.45, linewidth=edge_lw, zorder=6
            )
            ax.add_patch(ell)
            ax.add_patch(ell_edge)

        sc = ax.scatter(
            gx[order], gy[order],
            c=gold_df['Quality'].to_numpy()[order], cmap=cmap, norm=norm,
            s=pt_s, edgecolors='#111111', linewidths=0.4, zorder=8
        )

    # Annotate top 6 offshore Gold Standard events (Lat > -74.5) that lie inside Panel B's extent
    off_gold_all = gold_df[gold_df['lat'] > -74.5].sort_values(['Quality', 'nTri'], ascending=[False, False])
    off_in_zoom = []
    for _, row in off_gold_all.iterrows():
        px, py = proj.transform_point(row['lon'], row['lat'], ccrs.PlateCarree())
        if (zoom_cx - zoom_hw * 940.0 < px < zoom_cx + zoom_hw * 940.0 and
                zoom_cy - zoom_hh * 940.0 < py < zoom_cy + zoom_hh * 940.0):
            off_in_zoom.append((row, px, py))
        if len(off_in_zoom) >= 6:
            break
    # Sort annotated points by x so left/right offsets stay completely separated
    off_in_zoom.sort(key=lambda item: item[1])
    offsets = [(-16, 16), (-14, -18), (-10, 22), (10, -20), (14, 18), (14, -16)]
    for rank, (row, px, py) in enumerate(off_in_zoom, start=1):
        ax2.scatter([px], [py], s=85, facecolor='none', edgecolor='#d50000', linewidth=1.6, zorder=11)
        label = f"#{rank} {row['date_str'][2:]} ({row['vel_km_s']:.1f} km/s)"
        dx, dy = offsets[(rank - 1) % len(offsets)]
        ha = 'left' if dx > 0 else 'right'
        ax2.annotate(
            label, xy=(px, py), xytext=(dx, dy), textcoords='offset points',
            fontsize=7.3, fontweight='bold', color='#b71c1c', ha=ha,
            bbox=dict(boxstyle='round,pad=0.18', facecolor='#fff8e1', edgecolor='#d50000', linewidth=0.6, alpha=0.93),
            arrowprops=dict(arrowstyle='->', color='#d50000', lw=0.75),
            zorder=14
        )

    lons_ref = np.linspace(-135, -75, 200)
    lats_ref = np.full_like(lons_ref, -74.5)
    for ax in (ax1, ax2):
        ax.plot(lons_ref, lats_ref, color='#00695c', linestyle='-.', linewidth=1.0, alpha=0.75,
                transform=ccrs.PlateCarree(), zorder=7)

    cbar = fig.colorbar(sc, ax=[ax1, ax2], orientation='horizontal', fraction=0.042, pad=0.06, aspect=42)
    cbar.set_label('Event Quality Score  (Q ≥ 0.85)', fontsize=10.5)

    n_off_gold = int((gold_df['lat'] > -74.5).sum())
    ax1.set_title(
        f'A. Gold-Standard Catalog with Translucent True-km Ellipses (n={len(gold_df)})\n'
        f'Non-USGS | Vslow 0.12–0.60 | Q≥0.85 | rVal≥0.90 | nTri≥8 | EMaj≤max(80, 0.38·minR)',
        fontsize=10.5, fontweight='bold', pad=10
    )
    ax2.set_title(
        f'B. Amundsen Sea & Margin Zoom ({n_off_gold} Gold-Standard Offshore Events)\n'
        f'Red rings mark top {len(off_in_zoom)} offshore Gold-Standard events in view',
        fontsize=10.5, fontweight='bold', pad=10
    )

    fig.suptitle('Gold-Standard Tight-Uncertainty Regional Events (True-Scale Projected Ellipses)',
                 fontsize=13.5, fontweight='bold', y=0.98)
    plt.savefig(out_path, dpi=220, bbox_inches='tight', facecolor='white')
    plt.close(fig)


def plot_04_polar_azimuth_distance(hc_reg, usgs_df, out_path):
    """Plot 4: Polar Back-Azimuth vs Distance centered on TIME array (Uncataloged vs USGS)."""
    fig = plt.figure(figsize=(16.8, 8.6), dpi=220)
    plt.subplots_adjust(top=0.80, bottom=0.10, left=0.05, right=0.95, wspace=0.22)
    ax1 = fig.add_subplot(1, 2, 1, projection='polar')
    ax2 = fig.add_subplot(1, 2, 2, projection='polar')

    for ax in (ax1, ax2):
        ax.set_theta_zero_location('N')
        ax.set_theta_direction(-1)
        ax.set_rlim(0, 680)
        ax.set_rticks([150, 300, 450, 600])
        ax.set_yticklabels(['150 km', '300 km', '450 km', '600 km'], fontsize=8, color='#455a64')
        ax.grid(color='#90a4ae', linestyle=':', linewidth=0.7, alpha=0.65)
        ax.set_xticks(np.radians([0, 45, 90, 135, 180, 225, 270, 315]))
        ax.set_xticklabels(['N (0°)\nAmundsen\nOffshore', 'NE (45°)\nPine Island /\nS. Sandwich',
                            'E (90°)', 'SE (135°)', 'S (180°)\nInterior', 'SW (225°)',
                            'W (270°)\nMarie Byrd', 'NW (315°)\nThwaites /\nDotson'], fontsize=8.5)

    # Panel A: Uncataloged high-confidence regional
    hc_p = hc_reg[hc_reg['array_dist_km'] <= 680].sort_values('Quality')
    theta1 = np.radians(hc_p['array_az_deg'].to_numpy())
    r1 = hc_p['array_dist_km'].to_numpy()
    norm1 = mcolors.Normalize(vmin=1.7, vmax=7.5)
    sc1 = ax1.scatter(
        theta1, r1, c=hc_p['vel_km_s'], cmap='turbo', norm=norm1,
        s=np.clip((hc_p['nTri'] - 4) * 3.5, 12, 75),
        alpha=0.78, edgecolors='#1a1a1a', linewidths=0.3, zorder=5
    )
    # Highlight offshore azimuth cone (325° to 35°)
    cone_th = np.radians(np.linspace(-35, 35, 80))
    ax1.fill_between(cone_th, 220, 680, color='#00acc1', alpha=0.09, zorder=1)
    cbar1 = fig.colorbar(sc1, ax=ax1, orientation='horizontal', fraction=0.05, pad=0.11, aspect=28)
    cbar1.set_label('Apparent Velocity  1 / Vslow  (km/s)', fontsize=9.5)
    ax1.set_title(f'A. Uncataloged High-Conf Regional (n={len(hc_p)})\nShaded N cone = Offshore Amundsen Sea corridor',
                  fontsize=11, fontweight='bold', pad=22)

    # Panel B: USGS-matched events (all quality-passing or all matched)
    usgs_p = usgs_df[usgs_df['array_dist_km'] <= 680].copy()
    if len(usgs_p) > 0:
        theta2 = np.radians(usgs_p['array_az_deg'].to_numpy())
        r2 = usgs_p['array_dist_km'].to_numpy()
        mags = usgs_p['usgs_mag'].fillna(5.0).to_numpy()
        norm2 = mcolors.Normalize(vmin=4.0, vmax=7.5)
        sc2 = ax2.scatter(
            theta2, r2, c=mags, cmap='plasma', norm=norm2,
            s=np.clip((mags - 3.5) * 28, 22, 160),
            marker='*', alpha=0.88, edgecolors='#1a1a1a', linewidths=0.35, zorder=6
        )
        cbar2 = fig.colorbar(sc2, ax=ax2, orientation='horizontal', fraction=0.05, pad=0.11, aspect=28)
        cbar2.set_label('Matched USGS Earthquake Magnitude (M)', fontsize=9.5)

        # Overlay histogram rose of USGS back-azimuths in background
        bins = np.linspace(0, 2 * np.pi, 37)
        counts, _ = np.histogram(theta2, bins=bins)
        if counts.max() > 0:
            widths = np.diff(bins)
            ax2.bar(bins[:-1], counts / counts.max() * 620, width=widths, align='edge',
                    color='#ff1744', alpha=0.14, edgecolor='#c62828', linewidth=0.4, zorder=2)

    ax2.set_title(f'B. USGS-Matched Flag 6 Detections (n={len(usgs_p)})\nRose bars show dominant teleseismic/Southern Ocean corridors',
                  fontsize=11, fontweight='bold', pad=22)

    fig.suptitle('TIME Array Polar Back-Azimuth vs. Projected Distance: Uncataloged Regional vs. USGS Earthquakes',
                 fontsize=13.5, fontweight='bold', y=0.97)
    plt.savefig(out_path, dpi=220, bbox_inches='tight', facecolor='white')
    plt.close(fig)


def plot_05_dashboard(df_all, hc_reg, gold_df, usgs_df, active_days, out_path):
    """Plot 5: 4-Panel Physical, Seasonal, Velocity-Distance, and Catalog Funnel Dashboard."""
    fig, axes = plt.subplots(2, 2, figsize=(17.6, 11.4), dpi=220)
    plt.subplots_adjust(hspace=0.34, wspace=0.42, top=0.91)

    # --- Panel A: Weekly Time Series (2020-2021) ---
    ax = axes[0, 0]
    onshore = hc_reg[hc_reg['lat'] <= -74.5].copy()
    offshore = hc_reg[hc_reg['lat'] > -74.5].copy()

    date_min = datetime(2020, 1, 1)
    date_max = datetime(2021, 12, 26)
    week_edges = pd.date_range(date_min, date_max, freq='7D')

    def _weekly_counts(sub):
        if len(sub) == 0:
            return np.zeros(len(week_edges) - 1)
        ts = pd.to_datetime(sub['datetime'])
        c, _ = np.histogram(ts, bins=week_edges)
        return c

    w_centers = week_edges[:-1] + (week_edges[1:] - week_edges[:-1]) / 2
    c_on = _weekly_counts(onshore)
    c_off = _weekly_counts(offshore)
    c_usgs = _weekly_counts(usgs_df)

    ax.fill_between(w_centers, 0, c_on, color='#1e88e5', alpha=0.30, label=f'Onshore High-Conf (n={len(onshore)})')
    ax.plot(w_centers, c_on, color='#1565c0', linewidth=1.4)
    ax.plot(w_centers, c_off, color='#00897b', linewidth=1.6, label=f'Offshore High-Conf, Lat>-74.5° (n={len(offshore)})')
    ax.plot(w_centers, c_usgs, color='#e53935', linewidth=1.2, linestyle='--', alpha=0.85,
            label=f'USGS-Matched (n={len(usgs_df)})')

    # Shade Austral Summer (Dec-Feb)
    for yr in (2020, 2021):
        ax.axvspan(datetime(yr, 1, 1), datetime(yr, 3, 1), color='#fff59d', alpha=0.25, zorder=0)
        ax.axvspan(datetime(yr, 12, 1), min(datetime(yr, 12, 31), date_max), color='#fff59d', alpha=0.25, zorder=0)

    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
    plt.setp(ax.get_xticklabels(), rotation=25, ha='right', fontsize=8.5)
    ax.set_ylabel('Events / Week', fontsize=10)
    ax.set_title('A. Weekly Detection Rate (Yellow = Austral Summer DJF)', fontsize=11, fontweight='bold')
    ax.grid(True, linestyle=':', alpha=0.5)
    ax.legend(loc='upper right', fontsize=8.5, framealpha=0.9)

    # --- Panel B: Seasonality Normalized by Active Recording Days ---
    ax = axes[0, 1]
    months = np.arange(1, 13)
    month_labels = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
    active_per_month = np.array([sum(1 for d in active_days if d.month == m) for m in months], dtype=float)
    active_per_month = np.maximum(active_per_month, 1.0)

    on_m = np.array([(onshore['month'] == m).sum() for m in months]) / active_per_month
    off_m = np.array([(offshore['month'] == m).sum() for m in months]) / active_per_month

    w = 0.38
    b1 = ax.bar(months - w / 2, on_m, width=w, color='#1e88e5', edgecolor='#0d47a1', alpha=0.85,
                label='Onshore High-Conf (events/day)')
    ax2 = ax.twinx()
    b2 = ax2.bar(months + w / 2, off_m, width=w, color='#00897b', edgecolor='#004d40', alpha=0.85,
                 label='Offshore High-Conf (events/day, right axis)')

    ax.set_xticks(months)
    ax.set_xticklabels(month_labels, fontsize=9)
    ax.set_ylabel('Onshore Rate (events / active day)', color='#0d47a1', fontsize=10)
    ax2.set_ylabel('Offshore Rate (events / active day)', color='#004d40', fontsize=10)
    ax.tick_params(axis='y', labelcolor='#0d47a1')
    ax2.tick_params(axis='y', labelcolor='#004d40')
    ax.set_title('B. Seasonal Cycle (Normalized by Active Recording Days)', fontsize=11, fontweight='bold')
    ax.grid(True, axis='y', linestyle=':', alpha=0.5)
    lines = [b1, b2]
    labels = [l.get_label() for l in lines]
    ax.legend(lines, labels, loc='upper left', fontsize=8.5, framealpha=0.93)

    # --- Panel C: Apparent Velocity vs Distance (Physical Regime Separation) ---
    ax = axes[1, 0]
    q_pass = df_all[
        (df_all['Vslow'] > 0.02) & (df_all['Vslow'] < 1.2) &
        (df_all['Quality'] >= 0.75) & (df_all['rVal'] >= 0.70) &
        (df_all['nTri'] >= 6) & (df_all['EMajAx'] <= 200)
    ].copy()
    q_uncat = q_pass[~q_pass['usgs_match']]
    q_usgs = q_pass[q_pass['usgs_match']]

    sc = ax.scatter(
        q_uncat['minR_km'], q_uncat['vel_km_s'],
        c=q_uncat['Quality'], cmap='viridis', vmin=0.75, vmax=1.0,
        s=14, alpha=0.68, edgecolors='none', zorder=4,
        label=f'Uncataloged Q≥0.75 (n={len(q_uncat)})'
    )
    if len(q_usgs) > 0:
        ax.scatter(
            q_usgs['minR_km'], q_usgs['vel_km_s'],
            marker='*', s=65, facecolor='#ff1744', edgecolor='black', linewidth=0.35,
            alpha=0.92, zorder=7, label=f'USGS-Matched Q≥0.75 (n={len(q_usgs)})'
        )
    # Physical velocity band guides
    ax.axhspan(1.67, 3.6, color='#4dd0e1', alpha=0.12, zorder=1)
    ax.axhspan(3.6, 8.3, color='#ffb74d', alpha=0.10, zorder=1)
    ax.axhline(8.33, color='#d32f2f', linestyle='--', linewidth=1.0, alpha=0.8)
    ax.axhline(1.67, color='#00796b', linestyle='--', linewidth=1.0, alpha=0.8)
    ax.text(640, 2.3, 'Ice / Surface\n(1.7–3.6 km/s)', fontsize=8, ha='right', color='#006064', fontweight='bold')
    ax.text(640, 5.4, 'Crustal S / P\n(3.6–8.3 km/s)', fontsize=8, ha='right', color='#e65100', fontweight='bold')
    ax.text(640, 12.5, 'Teleseismic (>8.3 km/s)', fontsize=8, ha='right', color='#b71c1c', fontweight='bold')

    ax.set_yscale('log')
    ax.set_xlim(0, 660)
    ax.set_ylim(0.9, 30.0)
    ax.set_yticks([1, 2, 3, 5, 8, 12, 20])
    ax.get_yaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_xlabel('Minimum Distance to Array  minR (km)', fontsize=10)
    ax.set_ylabel('Apparent Velocity  1 / Vslow  (km/s, log)', fontsize=10)
    ax.set_title('C. Velocity vs. Distance: Ice, Crustal, & Teleseismic Regimes', fontsize=11, fontweight='bold')
    ax.grid(True, which='both', linestyle=':', alpha=0.45)
    ax.legend(loc='lower right', fontsize=8.5, framealpha=0.92)
    cbar = fig.colorbar(sc, ax=ax, fraction=0.045, pad=0.02)
    cbar.set_label('Quality', fontsize=9)

    # --- Panel D: Confidence Tier Funnel & Diurnal Sanity Check ---
    ax = axes[1, 1]
    n_tot = len(df_all)
    n_pos = int((df_all['Vslow'] > 0).sum())
    n_reg = int(((df_all['Vslow'] >= 0.12) & (df_all['Vslow'] <= 0.60)).sum())
    n_hc_all = int((
        (df_all['Vslow'] >= 0.12) & (df_all['Vslow'] <= 0.60) &
        (df_all['Quality'] >= 0.75) & (df_all['rVal'] >= 0.70) &
        (df_all['nTri'] >= 6) &
        (df_all['EMajAx'] <= np.maximum(120.0, 0.45 * df_all['minR_km'])) &
        (df_all['ellipse_ratio'] <= 8.0)
    ).sum())
    n_hc_uncat = len(hc_reg)
    n_gold = len(gold_df)
    n_off_hc = int((hc_reg['lat'] > -74.5).sum())

    tiers = [
        'All Flag 6',
        'Vslow > 0',
        'Regional Vslow',
        'High-Conf (all)',
        'High-Conf Non-USGS',
        'Gold Non-USGS',
        'Offshore High-Conf',
    ]
    counts = [n_tot, n_pos, n_reg, n_hc_all, n_hc_uncat, n_gold, n_off_hc]
    colors = ['#90a4ae', '#64b5f6', '#42a5f5', '#1e88e5', '#00897b', '#fbc02d', '#e64a19']

    y_pos = np.arange(len(tiers))[::-1]
    bars = ax.barh(y_pos, counts, color=colors, edgecolor='#263238', linewidth=0.6, alpha=0.9)
    ax.set_xscale('log')
    ax.set_yticks(y_pos)
    ax.set_yticklabels(tiers, fontsize=9)
    ax.set_xlabel('Event Count (log scale)', fontsize=10)
    ax.set_xlim(10, n_tot * 2.8)
    ax.set_title('D. Confidence Filtering Funnel (2020–2021 Flag 6)', fontsize=11, fontweight='bold')
    ax.grid(True, axis='x', which='both', linestyle=':', alpha=0.5)

    for bar, cnt in zip(bars, counts):
        pct = 100.0 * cnt / max(n_tot, 1)
        ax.text(cnt * 1.15, bar.get_y() + bar.get_height() / 2, f'{cnt:,} ({pct:.1f}%)',
                va='center', ha='left', fontsize=8.8, fontweight='bold', color='#263238')

    fig.suptitle('Flag 6 Antarctic Catalog Analytics: Temporal Stability, Seasonality, & Wave Regimes',
                 fontsize=13.5, fontweight='bold', y=0.97)
    plt.savefig(out_path, dpi=220, bbox_inches='tight', facecolor='white')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description='Generate high-confidence Flag 6 visualizations')
    parser.add_argument('--project_folder', default='/scratch2/time/day_volumes')
    parser.add_argument('--seismicflag', type=int, default=6)
    parser.add_argument('--usgs_csv', default='/scratch2/time/day_volumes/usgs_matches_flag6_rerun_m5_teleseismic.csv')
    parser.add_argument('--output_dir', default='/home/jwalter/aeluma_python/plots_flag6_high_conf')
    parser.add_argument('--export_csv', default='/scratch2/time/day_volumes/flag6_rerun_high_confidence_catalog.csv')
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    print("Loading full 21-column Flag 6 catalog...")
    df, active_days = load_full_catalog(args.project_folder, args.seismicflag)
    stations_df = load_stations(args.project_folder, args.seismicflag)
    array_lat = float(stations_df['lat'].mean()) if len(stations_df) else -76.93
    array_lon = float(stations_df['lon'].mean()) if len(stations_df) else -101.90

    df = merge_usgs(df, args.usgs_csv)
    df = add_array_geometry(df, array_lat, array_lon)

    # Define physically distance-scaled confidence tiers (range uncertainty scales linearly with minR for fixed array baseline)
    reg_mask = (df['Vslow'] >= 0.12) & (df['Vslow'] <= 0.60)
    hc_mask = (
        reg_mask &
        (df['Quality'] >= 0.75) &
        (df['rVal'] >= 0.70) &
        (df['nTri'] >= 6) &
        (df['EMajAx'] <= np.maximum(120.0, 0.45 * df['minR_km'])) &
        (df['ellipse_ratio'] <= 8.0)
    )
    hc_uncat = df[hc_mask & (~df['usgs_match'])].copy()
    gold_uncat = df[
        reg_mask &
        (~df['usgs_match']) &
        (df['Quality'] >= 0.85) &
        (df['rVal'] >= 0.90) &
        (df['nTri'] >= 8) &
        (df['EMajAx'] <= np.maximum(80.0, 0.38 * df['minR_km'])) &
        (df['ellipse_ratio'] <= 6.0)
    ].copy()
    usgs_df = df[df['usgs_match']].copy()

    # Label tier column for exported CSV
    df['tier'] = 'other'
    df.loc[reg_mask, 'tier'] = 'regional'
    df.loc[hc_mask & (~df['usgs_match']), 'tier'] = 'high_conf_uncat'
    df.loc[gold_uncat.index, 'tier'] = 'gold_standard_uncat'
    df.loc[df['usgs_match'], 'tier'] = 'usgs_matched'

    if args.export_csv:
        df.to_csv(args.export_csv, index=False)
        print(f"Exported full merged catalog ({len(df)} rows) to {args.export_csv}")

    # Summary statistics
    print("\n=== FLAG 6 CATALOG & USGS MATCH SUMMARY ===")
    print(f"Active days with SourceLocs:        {len(active_days)}")
    print(f"Total Flag 6 detections:            {len(df):,}")
    print(f"Total USGS-matched detections:      {len(usgs_df):,} ({100*len(usgs_df)/len(df):.2f}%)")
    print(f"  - USGS-matched in teleseismic Vslow (<0.12): {int((usgs_df['Vslow'] < 0.12).sum()):,}")
    print(f"  - USGS-matched in regional Vslow (0.12-0.60): {int(((usgs_df['Vslow'] >= 0.12) & (usgs_df['Vslow'] <= 0.60)).sum()):,}")
    print(f"  - USGS-matched with High-Conf regional cuts:  {int((hc_mask & df['usgs_match']).sum()):,}")
    print(f"High-Conf Uncataloged Regional:     {len(hc_uncat):,}")
    print(f"  - Onshore (Lat <= -74.5):         {int((hc_uncat['lat'] <= -74.5).sum()):,}")
    print(f"  - Offshore (Lat > -74.5):         {int((hc_uncat['lat'] > -74.5).sum()):,}")
    print(f"Gold-Standard Uncataloged Regional: {len(gold_uncat):,}")
    print(f"  - Gold Offshore (Lat > -74.5):    {int((gold_uncat['lat'] > -74.5).sum()):,}")

    # Projection centered on TIME array longitude
    proj = ccrs.SouthPolarStereo(central_longitude=array_lon)
    array_xy = proj.transform_point(array_lon, array_lat, ccrs.PlateCarree())

    p1 = os.path.join(args.output_dir, '01_map_velocity_clean.png')
    p2 = os.path.join(args.output_dir, '02_map_spatial_density_hotspots.png')
    p3 = os.path.join(args.output_dir, '03_map_gold_standard_ellipses.png')
    p4 = os.path.join(args.output_dir, '04_polar_azimuth_distance.png')
    p5 = os.path.join(args.output_dir, '05_temporal_velocity_dashboard.png')

    print("Generating 01_map_velocity_clean.png...")
    plot_01_velocity_clean(df, hc_uncat, usgs_df, stations_df, proj, array_xy, p1)
    print("Generating 02_map_spatial_density_hotspots.png...")
    plot_02_density_hotspots(hc_uncat, stations_df, proj, array_xy, p2)
    print("Generating 03_map_gold_standard_ellipses.png...")
    plot_03_gold_standard_ellipses(gold_uncat, stations_df, proj, array_xy, p3)
    print("Generating 04_polar_azimuth_distance.png...")
    plot_04_polar_azimuth_distance(hc_uncat, usgs_df, p4)
    print("Generating 05_temporal_velocity_dashboard.png...")
    plot_05_dashboard(df, hc_uncat, gold_uncat, usgs_df, active_days, p5)
    print("All 5 high-confidence visualizations generated successfully!")


if __name__ == '__main__':
    main()
