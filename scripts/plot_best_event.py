#!/usr/bin/env python3
"""Plot a single 'best' event from a SourceLocs file.

This script is written for the test dataset in this workspace. It:
 - reads SourceLocs_YYYYMMDD_flagX.txt and picks the event with the highest Quality
 - reads StationLocs_YYYYMMDD_flagX.txt for station coordinates of that event
 - reads triadsraw_YYYYMMDD_flagX.out using existing read_rawTriads to get triad definitions
 - selects detections near the event (time window + distance) to determine which triads to plot
 - draws stations, triad triangles, triad centroids with arrows pointing to the source, and the ellipsoid error

Usage (from repo root):
  python scripts/plot_best_event.py --date 20210309 --flag 5

"""

import argparse
import numpy as np
import os
import math
import matplotlib.pyplot as plt
from pyproj import Geod
from matplotlib import transforms
from matplotlib.patches import Patch

# Import helper to read triads from binary detection file
import sys
# ensure the repository root is on sys.path so local imports work when script run from repo root
proj_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if proj_root not in sys.path:
    sys.path.insert(0, proj_root)

from lib.read_rawTriads_simple import read_rawTriads


def parse_sourcelocs(path):
    # read header to identify columns, then parse rows
    with open(path, 'r') as f:
        lines = [l.rstrip('\n') for l in f.readlines() if l.strip()]
    if not lines:
        raise RuntimeError('Empty SourceLocs file')
    header = lines[0]
    cols = header.split()
    body = [l for l in lines[1:]]
    rows = []
    for line in body:
        parts = line.split()
        # keep as list of strings and also numeric
        rows.append(parts)
    return cols, rows


def select_best_event(rows):
    # Quality field is in header; from driver code, 'Quality' value is in column (index known or find by name)
    # We'll assume Quality is numeric and find the max
    best_i = None
    best_q = -1
    for i, parts in enumerate(rows):
        # find Quality by parsing; quality is 16th field if consistent; safer to parse by position
        # common format: epochID Date HH MM SS Lat Lon EMinAx EMajAx ElAngl Azfit Vslow VslowErr rVal nFit Quality nTri nSta minR(km) Azmths gridFit
        if len(parts) < 16:
            continue
        try:
            quality = float(parts[15])
        except Exception:
            quality = 0.0
        if quality > best_q:
            best_q = quality
            best_i = i
    if best_i is None:
        raise RuntimeError('No valid events found')
    return best_i, best_q


def draw_ellipse(ax, latc, lonc, min_ax_km, maj_ax_km, angle_deg, geod, npoints=200, **kwargs):
    # Construct ellipse points in local east/north kilometers, then map to lat/lon via geod
    a = maj_ax_km
    b = min_ax_km
    theta = np.linspace(0, 2 * np.pi, npoints)
    # rotated coordinates
    x = a * np.cos(theta)
    y = b * np.sin(theta)
    # rotate by angle_deg (degrees) where angle is ellipse orientation (ellipse angle in file)
    phi = np.deg2rad(angle_deg)
    xr = x * np.cos(phi) - y * np.sin(phi)
    yr = x * np.sin(phi) + y * np.cos(phi)

    lats = []
    lons = []
    for xi, yi in zip(xr, yr):
        # xi east, yi north in km. Geod.fwd expects azimuth from north clockwise
        # compute az relative to north: az = atan2(east, north)
        az = math.degrees(math.atan2(xi, yi))
        dist_m = math.hypot(xi, yi) * 1000.0
        lon2, lat2, _ = geod.fwd(lonc, latc, az, dist_m)
        lats.append(lat2)
        lons.append(lon2)

    ax.plot(lons, lats, **kwargs)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--date', required=True)
    parser.add_argument('--flag', type=int, required=True)
    parser.add_argument('--data-dir', default='.')
    parser.add_argument('--time-window', type=float, default=120.0, help='seconds around event time to match detections')
    parser.add_argument('--dist-window', type=float, default=500.0, help='km distance window from source to consider triads')
    parser.add_argument('--az-method', type=str, default='xcorr', choices=['xcorr', 'amplitude', 'median'],
                        help='Method to choose single azimuth per triad: xcorr (default), amplitude, or median')
    parser.add_argument('--arrow-scale', type=float, default=1.0, help='global multiplier for arrow lengths')
    parser.add_argument('--arrow-min', type=float, default=0.2, help='minimum arrow strength scale (0..1)')
    parser.add_argument('--out', default=None, help='output filename (png). default to SourceLocs_date_flag_best.png')
    parser.add_argument('--epoch', type=int, default=None, help='choose event by epochID instead of auto-selecting best by Quality')
    parser.add_argument('--index', type=int, default=None, help='choose event by row index (0-based) instead of auto-selecting best by Quality')
    parser.add_argument('--out-tri-csv', default=None, help='if set, write per-triad summary CSV for this plotted event')
    parser.add_argument('--show-degenerate', action='store_true', help='also include degenerate triad footprints (<3 unique vertices) in the plot and CSV (default: hidden)')
    # plotting behavior: dedupe duplicate triad rows that have identical station index sets
    dedup_group = parser.add_mutually_exclusive_group()
    dedup_group.add_argument('--dedup-triads', dest='dedup_triads', action='store_true', help='collapse duplicate triads (identical station index triples) before plotting')
    dedup_group.add_argument('--no-dedup-triads', dest='dedup_triads', action='store_false', help="don't dedupe triads (legacy behaviour)")
    parser.set_defaults(dedup_triads=True)
    parser.add_argument('--plot-reps-all', action='store_true', help='draw representative azimuth arrows for all triads that have detections (default: only for triads selected by time+dist)')
    parser.add_argument('--plot-reps-members', action='store_true', help='draw a representative arrow for every member triad (not only merged footprints) — use with deduping to show members separately')
    parser.add_argument('--member-jitter-km', type=float, default=3.0, help='when --plot-reps-members is used, jitter members (km) around the centroid to avoid exact overlap (default 3.0 km)')
    args = parser.parse_args()

    data_dir = args.data_dir
    date = args.date
    flag = args.flag

    fname_src = os.path.join(data_dir, date, f'SourceLocs_{date}_flag{flag}.txt')
    fname_sta = os.path.join(data_dir, date, f'StationLocs_{date}_flag{flag}.txt')
    fname_tri = os.path.join(data_dir, date, f'triadsraw_{date}_flag{flag}.out')

    if not os.path.exists(fname_src):
        raise FileNotFoundError(fname_src)
    if not os.path.exists(fname_sta):
        raise FileNotFoundError(fname_sta)
    if not os.path.exists(fname_tri):
        raise FileNotFoundError(fname_tri)

    cols, rows = parse_sourcelocs(fname_src)
    # allow selecting particular event by epoch or index
    if args.epoch is not None:
        # find row with matching epochID (first column is epoch in many SourceLocs files)
        match_idx = None
        for i, parts in enumerate(rows):
            try:
                if int(parts[0]) == args.epoch:
                    match_idx = i
                    break
            except Exception:
                continue
        if match_idx is None:
            raise RuntimeError(f'No row with epoch {args.epoch} found in {fname_src}')
        best_idx = match_idx
        # try to read Quality for best_q
        try:
            best_q = float(rows[best_idx][15]) if len(rows[best_idx]) > 15 else 0.0
        except Exception:
            best_q = 0.0
    elif args.index is not None:
        if args.index < 0 or args.index >= len(rows):
            raise RuntimeError(f'Index {args.index} out of range for {fname_src}')
        best_idx = args.index
        try:
            best_q = float(rows[best_idx][15]) if len(rows[best_idx]) > 15 else 0.0
        except Exception:
            best_q = 0.0
    else:
        try:
            best_idx, best_q = select_best_event(rows)
        except RuntimeError as e:
            # If there are no valid events, produce a placeholder image and exit cleanly
            if str(e) == 'No valid events found':
                print(f"[INFO] No valid events found in {fname_src} for date {date} flag {flag}")
                # Read station locations to make a simple plot showing station coverage
                st_lats = []
                st_lons = []
                with open(fname_sta) as f:
                    lines = [l.strip() for l in f.readlines() if l.strip()]
                for line in lines[1:]:
                    parts = line.split()
                    if len(parts) >= 3:
                        try:
                            st_lats.append(float(parts[1])); st_lons.append(float(parts[2]))
                        except Exception:
                            pass

                fig, ax = plt.subplots(figsize=(8, 6))
                if st_lats:
                    ax.scatter(st_lons, st_lats, marker='^', color='C0')
                    ax.set_title(f"No events: station coverage {date} flag{flag}")
                else:
                    ax.text(0.5, 0.5, 'No events and no station locations available', ha='center', va='center', transform=ax.transAxes)
                    ax.set_title(f"No data for {date} flag{flag}")
                ax.set_xlabel('Longitude'); ax.set_ylabel('Latitude')
                outpath = args.out if args.out is not None else os.path.join(data_dir, date, f'best_event_{date}_flag{flag}.png')
                fig.savefig(outpath)
                plt.close(fig)
                # Exit with success so batch runs don't treat 'no events' as an error
                return
            else:
                raise
    best_parts = rows[best_idx]

    # Extract coordinates and ellipse params from the best event line
    epochID = int(best_parts[0])
    hh = int(best_parts[2]); mm = int(best_parts[3]); ss = float(best_parts[4])
    lat = float(best_parts[5]); lon = float(best_parts[6])
    emin = float(best_parts[7]); emax = float(best_parts[8]); ell_ang = float(best_parts[9])

    print(f"Best event {best_idx} epoch {epochID} Quality {best_q:.3f} at {lat:.3f},{lon:.3f} EMin {emin:.3f} EMaj {emax:.3f} angle {ell_ang:.1f}")

    # Read per-event stations: StationLocs file contains a header then blocks of station coords
    st_lats = []
    st_lons = []
    with open(fname_sta) as f:
        lines = [l.strip() for l in f.readlines() if l.strip()]
    # StationLocs format: header row, then blocks where first column is epochID or 'Station' header
    for line in lines[1:]:
        parts = line.split()
        # Some rows start with epochID, others may not; accept rows where first token matches our epochID
        try:
            if int(parts[0]) == epochID:
                # columns: epochID lat lon (3 tokens)
                st_lats.append(float(parts[1])); st_lons.append(float(parts[2]))
        except Exception:
            # skip anything else
            continue

    if not st_lats:
        # Fallback: use all stations in StationLocs if event-specific block not found
        for line in lines[1:]:
            parts = line.split()
            if len(parts) >= 3:
                try:
                    st_lats.append(float(parts[1])); st_lons.append(float(parts[2]))
                except Exception:
                    pass

    # Read triad definitions & detections
    with open(fname_tri, 'rb') as fid:
        detectv, stalats, stalons, indtri, ntri = read_rawTriads(fid, 0, 0, 0, 0, 100, 30, 0, 24)

    # detectv rows: 0=trilat 1=trilon 2=ttsig (seconds), 10=ntriad (1-based)
    # convert event epochID to seconds in day (UTC)
    sec_of_day = epochID % 86400

    # Find detections within time window ± and distance window
    det_times = detectv[2, :] if detectv.size else np.array([])
    tri_centers = np.vstack((detectv[0, :], detectv[1, :])).T if detectv.size else np.empty((0,2))

    # compute geodetic distances from source to each tri center
    geod = Geod(ellps='WGS84')
    def gc_dist_km(lat1, lon1, lat2, lon2):
        az1, az2, dist_m = geod.inv(lon1, lat1, lon2, lat2)
        return dist_m/1000.0

    chosen_tri_idxs = []
    for j in range(tri_centers.shape[0]):
        ttime = det_times[j]
        # ttime is seconds from start of day — compare to sec_of_day
        if abs(ttime - sec_of_day) <= args.time_window:
    # -----------------------------------------------------------------
    # Plot every triad polygon + single representative azimuth per triad.
    # This avoids drawing hundreds of arrows per triad and makes the map
    # show the primary arrival direction for each triangle.
    # -----------------------------------------------------------------
            dkm = gc_dist_km(lat, lon, tri_centers[j,0], tri_centers[j,1])
            if dkm <= args.dist_window:
                # tri index from detectv[10] (1-based)
                tri_id = int(detectv[10, j]) - 1
                if 0 <= tri_id < indtri.shape[0]:
                    chosen_tri_idxs.append(tri_id)

    # Unique triad indices
    chosen_tri_idxs = sorted(set(chosen_tri_idxs))
    print(f"Selected {len(chosen_tri_idxs)} triads for plotting (time+dist filter)")

    # Prepare figure
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.set_title(f'Best event: {date} flag{flag} epoch {epochID} (Quality={best_q:.3f})')

    # plot stations
    if st_lats:
        ax.scatter(st_lons, st_lats, c='k', s=40, zorder=2, label='Stations')

    # annotate station indices (optional)
    # Plot every triad polygon + centroid and compute a single representative azimuth per triad.
    tri_summary = []  # (tri_id, cen_lat, cen_lon, n_det, rep_az, az_list, rep_xc, rep_amp, tri_key)
    # Flags so we can add helpful legend entries for special plot elements
    tri_poly_drawn = False
    chosen_poly_drawn = False
    wedge_plotted = False
    for tri_id in range(indtri.shape[0]):
        tri_sta_idx = np.array(indtri[tri_id], dtype=int)
        # validate indices
        valid_mask = (tri_sta_idx >= 0) & (tri_sta_idx < len(stalats))
        tri_valid = tri_sta_idx[valid_mask]
        tri_unique = np.unique(tri_valid)
        if tri_unique.size == 0:
            continue

        # get vertex coordinates
        lats_poly = stalats[tri_unique]
        lons_poly = stalons[tri_unique]
        cen_lat = float(np.mean(lats_poly))
        cen_lon = float(np.mean(lons_poly))

        # draw polygon for valid triangles
        if tri_unique.size >= 3:
            poly_lons = np.concatenate((lons_poly, [lons_poly[0]]))
            poly_lats = np.concatenate((lats_poly, [lats_poly[0]]))
            ax.plot(poly_lons, poly_lats, '-', color='lightsteelblue', alpha=0.6, linewidth=0.8, zorder=2)
            tri_poly_drawn = True
        else:
            # For degenerate footprints (1 or 2 unique station vertices) we only
            # plot them if the user explicitly asked for degenerate footprints to
            # be shown; otherwise skip drawing a centroid/polygon to avoid
            # cluttering the map with meaningless identical centroids.
            if getattr(args, 'show_degenerate', False):
                ax.scatter(cen_lon, cen_lat, marker='x', color='lightgray', s=30, zorder=2)
            else:
                # mark as degenerate and continue without adding centroid/polygon
                # keep the triad in tri_summary only if degenerate submission was requested later
                pass

        # centroid -- only draw for non-degenerate or when user requested degenerate
        if tri_unique.size >= 3 or getattr(args, 'show_degenerate', False):
            ax.scatter(cen_lon, cen_lat, marker='d', s=30, color='gray', alpha=0.6, zorder=3)

        # collect detections for this triad
        tri_det_idxs = [j for j in range(detectv.shape[1]) if int(detectv[10, j]) - 1 == tri_id]
        azs = []
        xcs = []
        amps = []
        for j in tri_det_idxs:
            try:
                azm = float(detectv[6, j])
            except Exception:
                continue
            if np.isnan(azm) or abs(azm) > 360:
                continue
            azs.append(azm)
            try:
                xcs.append(float(detectv[4, j]))
            except Exception:
                xcs.append(0.0)
            try:
                amps.append(float(detectv[3, j]))
            except Exception:
                amps.append(0.0)

        rep_az = None
        n_det = len(azs)
        if n_det > 0:
            az_method = getattr(args, 'az_method', 'xcorr')
            if az_method == 'xcorr':
                best_idx = int(np.nanargmax(np.array(xcs))) if len(xcs) > 0 else 0
            elif az_method == 'amplitude':
                best_idx = int(np.nanargmax(np.array(amps))) if len(amps) > 0 else 0
            else:  # median
                azarr_mod = (np.array(azs) + 360) % 360
                med = float(np.median(azarr_mod))
                diffs = np.abs(((azarr_mod - med + 180) % 360) - 180)
                best_idx = int(np.argmin(diffs))
            rep_az = azs[best_idx]
            # representative strengths for scaling arrows
            rep_xc = xcs[best_idx] if len(xcs) > 0 else (max(xcs) if len(xcs) > 0 else 0.0)
            rep_amp = amps[best_idx] if len(amps) > 0 else (max(amps) if len(amps) > 0 else 0.0)

        # fill default strengths when none
        if n_det == 0:
            rep_xc = 0.0; rep_amp = 0.0
        # normalized (sorted) key of station indices for deduping identical triads
        tri_key = tuple(sorted(tri_unique.tolist())) if tri_unique.size > 0 else tuple()
        # If triad is degenerate and the user didn't request degenerate footprints,
        # don't include this triad in the tri_summary list (so it won't produce a
        # rep-arrow or CSV entry). Degenerate triads commonly show identical
        # centroids and therefore produce misleading visuals.
        if tri_unique.size < 3 and not getattr(args, 'show_degenerate', False):
            # preserve earlier behaviour of still reporting degenerates when
            # drawing polygons later (the chosen_tri_idxs loop will log skips)
            continue
        tri_summary.append((tri_id, cen_lat, cen_lon, n_det, rep_az, azs, rep_xc, rep_amp, tri_key))

    # Optionally dedupe identical triads (identical station index sets) so charts
    # show a single centroid/arrow per unique triangle footprint instead of repeated
    # overlapping arrows in the same spot. The merge picks the representative azimuth
    # with the highest rep_xc when duplicates are present.
    if args.dedup_triads:
        uniq_map = {}
        for (tid, clat, clon, nd, rep_az, azlist, rep_xc, rep_amp, tri_key) in tri_summary:
            if tri_key not in uniq_map:
                uniq_map[tri_key] = {
                    'tri_ids': [tid], 'cen_lat': clat, 'cen_lon': clon,
                    'n_det': nd, 'rep_az': rep_az, 'az_list': list(azlist),
                    'rep_xc': rep_xc, 'rep_amp': rep_amp, 'count': 1
                }
            else:
                entry = uniq_map[tri_key]
                entry['tri_ids'].append(tid)
                entry['n_det'] += nd
                entry['az_list'].extend(azlist)
                # prefer the detection with the highest rep_xc strength
                if rep_xc is not None and rep_xc > (entry.get('rep_xc') or 0.0):
                    entry['rep_xc'] = rep_xc
                    entry['rep_amp'] = rep_amp
                    entry['rep_az'] = rep_az
                entry['count'] += 1
        # Convert merged summary into list
        tri_summary_merged = []
        for k, v in uniq_map.items():
            tri_summary_merged.append((k, v['cen_lat'], v['cen_lon'], v['n_det'], v['rep_az'], v['az_list'], v['rep_xc'], v['rep_amp'], v['count'], v['tri_ids']))
    else:
        # no dedupe -> create a canonical structure with count=1
        tri_summary_merged = [(t[8], t[1], t[2], t[3], t[4], t[5], t[6], t[7], 1, [t[0]]) for t in tri_summary]

    # If we have fewer than 3 unique triads after dedupe then the event is under-constrained
    if len(tri_summary_merged) < 3:
        print(f"[WARN] Only {len(tri_summary_merged)} unique triad(s) present after deduping — event is likely under-constrained for localization")
    # build lookup from raw tri_id to per-triad info (used for per-member plotting)
    tri_lookup = {t[0]: {'cen_lat': t[1], 'cen_lon': t[2], 'n_det': t[3], 'rep_az': t[4], 'rep_xc': t[6], 'rep_amp': t[7], 'tri_key': t[8]} for t in tri_summary}
    # compute max rep_xc for normalization
    max_xc = max([t[6] for t in tri_summary]) if any(t[6] for t in tri_summary) else 0.0
    # draw small gray arrows for each triad representative azimuth (if present)
    for (tri_key, clat, clon, nd, rep_az, azlist, rep_xc, rep_amp, count, tri_ids) in tri_summary_merged:
        if rep_az is None:
            continue
        # Normalize strength; fall back to 1.0 if no max_xc available
        strength_norm = (rep_xc / max_xc) if max_xc > 0 else 1.0
        # scaled length in degrees with global multiplier and minimum scale
        base_len_deg = 0.35
        smin = max(0.0, min(1.0, getattr(args, 'arrow_min', 0.2)))
        scale_mul = getattr(args, 'arrow_scale', 1.0)
        actual_scale = smin + (strength_norm * (1.0 - smin))
        arrow_len_deg = base_len_deg * scale_mul * actual_scale
        dist_m = arrow_len_deg * 111000.0
        end_lon, end_lat, _ = geod.fwd(clon, clat, rep_az, dist_m)
        # scale linewidth slightly with strength
        lw = 0.6 + 2.0 * strength_norm
        # use annotate so head is drawn cleanly regardless of plotted axis scale
        # If user requested --plot-reps-all draw these bold/green for visibility,
        # otherwise draw a subtle gray arrow (we highlight a smaller subset
        # later in the per-triad plotting loop)
        if getattr(args, 'plot_reps_all', False):
            ax.annotate('', xy=(end_lon, end_lat), xytext=(clon, clat), arrowprops=dict(arrowstyle='->', color='tab:green', linewidth=lw+0.6, alpha=1.0), zorder=6)
            # optional label for clarity - if deduping is on show duplicate count
            label = f'{rep_az:.0f}° ({nd})' if count == 1 else f'{rep_az:.0f}° ({nd}, x{count})'
            ax.text(end_lon, end_lat, label, fontsize=8, color='tab:green', zorder=7)
        else:
            ax.annotate('', xy=(end_lon, end_lat), xytext=(clon, clat), arrowprops=dict(arrowstyle='->', color='gray', linewidth=lw, alpha=0.8), zorder=4)

    # If user requested plotting reps per-member, draw one arrow per member
    # triad (use tri_lookup to get per-raw-triad centroids/rep_az). When
    # multiple members share the same centroid, apply a small radial jitter
    # so arrows are visibly separated.
    if getattr(args, 'plot_reps_members', False):
        jitter_km = max(0.0, float(getattr(args, 'member_jitter_km', 3.0)))
        # for each merged group, expand into member triads
        for (tri_key, clat, clon, nd, rep_az, azlist, rep_xc, rep_amp, count, tri_ids) in tri_summary_merged:
            if not tri_ids:
                continue
            # use per-member info from tri_lookup
            for ii, member_tid in enumerate(tri_ids):
                info = tri_lookup.get(member_tid)
                if info is None:
                    continue
                member_rep_az = info.get('rep_az')
                if member_rep_az is None:
                    continue
                # compute a small jitter offset for this member around centroid
                if jitter_km > 0 and len(tri_ids) > 1:
                    angle = (ii / float(len(tri_ids))) * 360.0
                    # move origin a small distance away from centroid
                    origin_lon, origin_lat, _ = geod.fwd(info['cen_lon'], info['cen_lat'], angle, jitter_km * 1000.0)
                else:
                    origin_lon, origin_lat = info['cen_lon'], info['cen_lat']

                # draw arrow from jittered origin
                # reuse earlier scaling for arrow length calculation
                strength_norm = (info.get('rep_xc', 0.0) / max_xc) if max_xc > 0 else 1.0
                base_len_deg = 0.35
                smin = max(0.0, min(1.0, getattr(args, 'arrow_min', 0.2)))
                scale_mul = getattr(args, 'arrow_scale', 1.0)
                actual_scale = smin + (strength_norm * (1.0 - smin))
                arrow_len_deg = base_len_deg * scale_mul * actual_scale
                dist_m = arrow_len_deg * 111000.0
                end_lon_m, end_lat_m, _ = geod.fwd(origin_lon, origin_lat, member_rep_az, dist_m)
                lw_m = 0.6 + 2.0 * strength_norm
                ax.annotate('', xy=(end_lon_m, end_lat_m), xytext=(origin_lon, origin_lat), arrowprops=dict(arrowstyle='->', color='tab:cyan', linewidth=lw_m, alpha=0.95), zorder=7)
                # label member id small
                ax.text(end_lon_m, end_lat_m, f'{member_tid+1}', fontsize=7, color='tab:cyan', zorder=8)

    # after collecting tri_summary, compute an optional list of triads to draw representative arrows for. By default
    # we only draw green representative arrows for triads selected by time+distance (chosen_tri_idxs). If --plot-reps-all
    # is set, draw rep arrows for all triads which have rep_az set.
    if getattr(args, 'plot_reps_all', False):
        # choose all raw member tri IDs in merged groups which have a rep_az
        rep_tri_list = []
        for entry in tri_summary_merged:
            # tri_summary_merged entries: (tri_key, cen_lat, cen_lon, n_det, rep_az, az_list, rep_xc, rep_amp, count, tri_ids)
            tri_key_e, clat_e, clon_e, nd_e, rep_az_e, azlist_e, rep_xc_e, rep_amp_e, count_e, tri_ids_e = entry
            if rep_az_e is not None and tri_ids_e:
                rep_tri_list.extend(tri_ids_e)
    else:
        rep_tri_list = list(chosen_tri_idxs)

    # helper: validate a raw triad station-index triple and return unique, valid indices
    def _validate_tri_indices(raw_idx, n_stations):
        try:
            tri_idx = np.array(raw_idx, dtype=int)
        except Exception:
            return np.array([], dtype=int)
        # mask out-of-range values
        valid_mask = (tri_idx >= 0) & (tri_idx < n_stations)
        if not np.any(valid_mask):
            return np.array([], dtype=int)
        tri_valid = tri_idx[valid_mask]
        tri_unique = np.unique(tri_valid)
        return tri_unique

    # plot triad triangles & centroids, draw arrows to source and measured azimuths
    # When plotting polygons for chosen triads, avoid drawing the same footprint multiple
    # times when duplicate triad rows exist: track keys already drawn.
    drawn_keys = set()
    for tri_id in chosen_tri_idxs:
        # tri indices in indtri are station indices
        tri_sta_idx = indtri[tri_id]
        tri_unique = _validate_tri_indices(tri_sta_idx, len(stalats))
        if tri_unique.size < 3:
            # skip degenerate triads (not enough unique station vertices to draw a triangle)
            print(f"Skipping degenerate or invalid triad {tri_id}: indices={tri_sta_idx}")
            continue
        tri_key = tuple(sorted(tri_unique.tolist()))
        if args.dedup_triads and tri_key in drawn_keys:
            # already drawn this identical triangle footprint
            continue
        drawn_keys.add(tri_key)
        # now safe to index stalats/stalons with tri_unique
        coords = np.column_stack((stalons[tri_unique], stalats[tri_unique]))
        # close polygon
        poly = coords.tolist() + [coords[0].tolist()]
        poly = np.array(poly)
        ax.plot(poly[:,0], poly[:,1], '-', color='tab:blue', alpha=0.8, zorder=3)
        chosen_poly_drawn = True
        # centroid
        cen_lat = np.mean(stalats[tri_unique]); cen_lon = np.mean(stalons[tri_unique])
        ax.scatter(cen_lon, cen_lat, marker='D', s=120, color='tab:orange', zorder=5)
        ax.text(cen_lon, cen_lat, f'T{tri_id+1}', fontsize=8, color='black', zorder=6, ha='center', va='bottom')
        # draw vector from centroid to source (coarse direction)
        ax.arrow(cen_lon, cen_lat, lon - cen_lon, lat - cen_lat, length_includes_head=True, head_width=0.02, head_length=0.02, color='tab:purple', alpha=0.7, zorder=5)

        # Aggregate measured azimuths for detections belonging to this triad (use detectv[10] == tri_id+1)
        # We will pick a single representative azimuth per triad and plot a wedge representing spread.
        tri_det_idxs = [j for j in range(detectv.shape[1]) if int(detectv[10, j]) - 1 == tri_id]
        azs = []
        xcs = []
        amps = []
        for j in tri_det_idxs:
            try:
                azm = float(detectv[6, j])
            except Exception:
                continue
            # skip invalid placeholder azimuths
            if np.isnan(azm) or azm < -360 or azm > 360:
                continue
            azs.append(azm)
            try:
                xcs.append(float(detectv[4, j]))
            except Exception:
                xcs.append(0.0)
            try:
                amps.append(float(detectv[3, j]))
            except Exception:
                amps.append(0.0)

        if len(azs) > 0:
            # Choose aggregation method (default: pick azimuth with max xcorr)
            # allow CLI override with --az-method
            az_method = getattr(args, 'az_method', 'xcorr')
            if az_method == 'xcorr':
                best_idx = int(np.nanargmax(np.array(xcs))) if len(xcs) > 0 else 0
            elif az_method == 'amplitude':
                best_idx = int(np.nanargmax(np.array(amps))) if len(amps) > 0 else 0
            elif az_method == 'median':
                # choose circular median: approximate with numpy median here
                azvals = np.array(azs)
                # normalize to [0,360) then compute median
                azvals_mod = (azvals + 360) % 360
                med = float(np.median(azvals_mod))
                # find index of closest to median
                diffs = np.abs(((azvals_mod - med + 180) % 360) - 180)
                best_idx = int(np.argmin(diffs))
            else:
                best_idx = 0

            rep_az = azs[best_idx]

            # compute spread (min/max in circular sense)
            azarr = np.array(azs)
            azarr_mod = (azarr + 360) % 360
            # compute circular min/max range via sorting
            az_sorted = np.sort(azarr_mod)
            # compute gaps and choose minimal arc covering all points
            gaps = np.diff(np.concatenate((az_sorted, az_sorted[:1] + 360)))
            max_gap_idx = np.argmax(gaps)
            # the minimal covering interval is everything except the max gap
            start = az_sorted[(max_gap_idx + 1) % len(az_sorted)]
            end = (az_sorted[max_gap_idx] )
            # convert back to -180..180 for plotting
            start_plot = ((start + 180) % 360) - 180
            end_plot = ((end + 180) % 360) - 180

            # draw representative azimuth arrow scaled by rep_xc
            # find rep_xc for this triad (reuse xcs/amps if available above)
            # rep_xc may be 0 if not available
            # rep_xc for this triad — use the xcorr value associated with the picked detection
            # fall back to maximum of xcs if best_idx fails
            rep_xc_val = 0.0
            try:
                rep_xc_val = float(xcs[best_idx]) if len(xcs) > 0 else (max(xcs) if len(xcs) > 0 else 0.0)
            except Exception:
                rep_xc_val = (max(xcs) if len(xcs) > 0 else 0.0)
            strength_norm = (rep_xc_val / max_xc) if max_xc > 0 else 1.0
            base_len_deg = 0.5
            smin = max(0.0, min(1.0, getattr(args, 'arrow_min', 0.2)))
            scale_mul = getattr(args, 'arrow_scale', 1.0)
            actual_scale = smin + (strength_norm * (1.0 - smin))
            dist_m = base_len_deg * scale_mul * actual_scale * 111000.0
            end_lon, end_lat, _ = geod.fwd(cen_lon, cen_lat, rep_az, dist_m)
            lw = 1.0 + 3.0 * strength_norm
            # draw rep arrow/text only for triads in rep_tri_list (but if
            # --plot-reps-all was used we already drew them above so avoid
            # duplicating the same arrows here)
            if tri_id in rep_tri_list and not getattr(args, 'plot_reps_all', False):
                ax.annotate('', xy=(end_lon, end_lat), xytext=(cen_lon, cen_lat), arrowprops=dict(arrowstyle='->', color='tab:green', linewidth=lw, alpha=1.0), zorder=6)
                ax.text(end_lon, end_lat, f'{rep_az:.0f}° ({len(azs)})', fontsize=8, color='tab:green', zorder=7)

            # draw wedge showing spread (as two boundary azimuths)
            # Draw two short lines for start and end boundaries
            # convert start and end to endpoints
            end_lon_s, end_lat_s, _ = geod.fwd(cen_lon, cen_lat, start, dist_m * 0.8)
            end_lon_e, end_lat_e, _ = geod.fwd(cen_lon, cen_lat, end, dist_m * 0.8)
            ax.plot([cen_lon, end_lon_s], [cen_lat, end_lat_s], color='tab:olive', linewidth=1.0, zorder=6)
            ax.plot([cen_lon, end_lon_e], [cen_lat, end_lat_e], color='tab:olive', linewidth=1.0, zorder=6)
            # optionally shade wedge? simple fill via polygon of three points
            try:
                # Compute circular delta and mid-angle consistently across 0/360 wrap
                delta = (end - start) % 360
                mid_az = (start + (delta / 2.0)) % 360
                end_lon_m, end_lat_m, _ = geod.fwd(cen_lon, cen_lat, mid_az, dist_m * 0.8)
                ax.fill([cen_lon, end_lon_s, end_lon_m, end_lon_e], [cen_lat, end_lat_s, end_lat_m, end_lat_e], color='tab:olive', alpha=0.15, zorder=5)
                wedge_plotted = True
            except Exception:
                pass

    # plot source
    ax.scatter([lon], [lat], c='red', s=150, marker='*', zorder=6, label='Source (best)')

    # plot ellipse error in kilometers: EMinAx (min), EMajAx (major) in km
    # draw ellipse scaled to kilometers
    draw_ellipse(ax, lat, lon, emin, emax, ell_ang, geod, color='red', linewidth=1.2)

    ax.set_xlabel('Longitude'); ax.set_ylabel('Latitude')
    # Build the legend so it's explicit about elements that don't have labels
    handles, labels = ax.get_legend_handles_labels()
    extra_handles = []
    if chosen_poly_drawn or tri_poly_drawn:
        extra_handles.append(Patch(facecolor='none', edgecolor='tab:blue', label='Triad footprints (triangles)'))
    if wedge_plotted:
        extra_handles.append(Patch(facecolor='tab:olive', edgecolor='tab:olive', alpha=0.25, label='Representative azimuth spread (measured detections)'))
    if extra_handles:
        handles = handles + extra_handles
    ax.legend(handles=handles)

    outname = args.out if args.out else os.path.join(data_dir, date, f'best_event_{date}_flag{flag}.png')
    plt.savefig(outname, dpi=300, bbox_inches='tight')
    print('Saved plot to', outname)

    # optionally write per-triad summary CSV with representative azimuths and strengths
    if getattr(args, 'out_tri_csv', None):
        import csv
        csvname = args.out_tri_csv
        with open(csvname, 'w', newline='') as cf:
            w = csv.writer(cf)
            # Write merged/unique triad rows if deduping was used. The CSV contains
            # tri_key (sorted station indices), centroid, representative azimuth and
            # strengths, a semicolon-separated az_list, a duplicate-count and list of member tri ids.
            w.writerow(['tri_key', 'cen_lat', 'cen_lon', 'n_det', 'rep_az', 'rep_xcorr', 'rep_amp', 'az_list', 'count', 'member_tri_ids'])
            for entry in tri_summary_merged:
                    # tri_summary_merged entries: (tri_key, cen_lat, cen_lon, n_det, rep_az, az_list, rep_xc, rep_amp, count, tri_ids)
                    tri_key, clat, clon, nd, rep_az, azlist, rep_xc, rep_amp, count, tri_ids = entry
                    azs_str = ';'.join([f'{a:.1f}' for a in azlist]) if azlist else ''
                    tri_key_str = ';'.join(map(str, tri_key)) if tri_key else ''
                    member_str = ';'.join(map(str, tri_ids)) if tri_ids else ''
                    w.writerow([tri_key_str, f'{clat:.6f}', f'{clon:.6f}', int(nd), (f'{rep_az:.2f}' if rep_az is not None else ''), f'{rep_xc:.4f}', f'{rep_amp:.4f}', azs_str, int(count), member_str])
        print('Wrote triad CSV to', csvname)


if __name__ == '__main__':
    main()
