#!/usr/bin/env python3
"""Plot array geometry and triads for a given seismic flag.

Reads triadsraw_YYYYMMDD_flagN.out files under the project day folders and
plots station coordinates and each triad as a polygon. Designed for flag 6
use-cases (distant-source triads).

Usage example:
  python3 scripts/plot_triad_geometry.py --project_folder /scratch2/time/day_volumes --seismicflag 6 --max_days 50 --output_prefix flag6_triads

"""
import os
import glob
import struct
import argparse
import numpy as np
from pathlib import Path
import sys

# Ensure repository root is on sys.path so we can import lib.maketriads and lib.distmatrix
REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from geopy.distance import geodesic
from pyproj import Geod
import math
try:
    from lib.maketriads import maketriads
    from lib.distmatrix import distmatrix
except Exception:
    maketriads = None
    distmatrix = None
import cartopy.crs as ccrs
import cartopy.feature as cfeature


def get_day_folders(project_folder):
    days = []
    for item in os.listdir(project_folder):
        path = os.path.join(project_folder, item)
        if os.path.isdir(path) and item.isdigit() and len(item) == 8:
            days.append(path)
    return sorted(days)


def read_triads_header(filename):
    """Read station coordinates and triad index triples from a triadsraw binary.

    Returns (stalats, stalons, indtri) where stalats/_lons are arrays of length nsta
    and indtri is an (ntri x 3) int array of 0-based station indices.
    """
    with open(filename, 'rb') as fh:
        def _read_floats(count):
            if count == 0:
                return np.array([], dtype=np.float32)
            data = fh.read(int(count) * 4)
            if len(data) != int(count) * 4:
                raise IOError('Unexpected EOF reading floats')
            return np.frombuffer(data, dtype=np.float32)

        def _read_ints(count):
            if count == 0:
                return np.array([], dtype=np.int32)
            data = fh.read(int(count) * 4)
            if len(data) != int(count) * 4:
                raise IOError('Unexpected EOF reading ints')
            return np.frombuffer(data, dtype=np.int32)

        import struct
        nsta_bytes = fh.read(4)
        if len(nsta_bytes) != 4:
            raise IOError('Unexpected EOF reading nsta')
        nsta = int(struct.unpack('f', nsta_bytes)[0])

        stalats = _read_floats(nsta)
        stalons = _read_floats(nsta)

        ntri_bytes = fh.read(4)
        if len(ntri_bytes) != 4:
            raise IOError('Unexpected EOF reading ntri')
        ntri = int(struct.unpack('f', ntri_bytes)[0])

        indtri = np.empty((0, 3), dtype=int)
        if ntri > 0:
            start = fh.tell()
            # Try to read as int32 first
            fh.seek(start)
            try:
                arr = _read_ints(ntri * 3)
                if arr.size == ntri * 3:
                    cand = arr
                else:
                    cand = None
            except Exception:
                cand = None
            # If not good, try float32
            if cand is None:
                fh.seek(start)
                arrf = _read_floats(ntri * 3)
                if arrf.size == ntri * 3:
                    cand = arrf.astype(int)
                else:
                    cand = None
            if cand is None:
                # Try byteswapped float fallback
                fh.seek(start)
                arrf = _read_floats(ntri * 3)
                arrf = arrf.byteswap()
                if arrf.size == ntri * 3:
                    cand = arrf.astype(int)
            if cand is None:
                raise ValueError('Could not parse triad indices in file: ' + filename)

            try:
                indtri = cand.reshape((ntri, 3), order='F')
            except Exception:
                indtri = cand.reshape((ntri, 3), order='C')

            # convert 1-based to 0-based if necessary
            if indtri.size > 0:
                if np.min(indtri) >= 1 and np.max(indtri) <= nsta:
                    indtri = indtri - 1

    return stalats, stalons, indtri


def plot_triad_geometry(project_folder, seismicflag=6, max_days=None, output_prefix=None, show_indices=False, numbering='per_file', label_every=1, max_labels=None, day=None, max_edge_km=None, min_edge_km=None, generate_from_stationlocs=False, focus_station=None, focus_buffer_km=200.0, focus_only_triads=False, rmin=5, rmax=1000, dedupe_tol_m=0):
    day_folders = get_day_folders(project_folder)
    if max_days:
        day_folders = day_folders[:int(max_days)]

    all_stations = []  # list of (lon, lat) tuples
    tri_polygons = []   # list of arrays of shape (3,2) [lon, lat]
    tri_info = []       # (day, filename, tri_idx)

    # If a single day is requested, restrict to that day folder only
    if day:
        day_folders = [os.path.join(project_folder, day)]

    # If requested, generate triads directly from StationLocs for the provided day
    if generate_from_stationlocs:
        if not day:
            raise ValueError('generate_from_stationlocs requires --day YYYYMMDD to be set')
        # build triads from StationLocs using the typical flag6 parameters
        day_folder = os.path.join(project_folder, day)
        stalats, stalons, indtri = generate_triads_from_stationlocs(day_folder, seismicflag=seismicflag, rmin=rmin, icl=1, minang=15, maxang=150, rmax=rmax, icase=2, dedupe_tol_m=dedupe_tol_m)
        # Build stations list and tri_polygons from generated triads
        stations = [(float(lon), float(lat)) for lon, lat in zip(stalons.tolist(), stalats.tolist())]
        # If inventory is present, build an inv_map and map generated stations to inventory codes by nearest neighbor distance
        sta_file = os.path.join(project_folder, day, f'StationLocs_{day}_flag{seismicflag}.txt')
        if os.path.exists(sta_file):
            try:
                inv_map = {}
                with open(sta_file, 'r') as sf:
                    lines = [l.strip() for l in sf if l.strip()]
                for l in lines[1:]:
                    parts = l.split()
                    lat=None; lon=None; code=None
                    numeric_tokens = [tok for tok in parts if any(c.isdigit() for c in tok) and any(c.isdigit() for c in tok.replace('.','').replace('-',''))]
                    if len(numeric_tokens) >= 2:
                        try:
                            f0 = float(numeric_tokens[0]); f1 = float(numeric_tokens[1])
                            if abs(f0) > 1e5 and len(numeric_tokens) >= 3:
                                lat = float(numeric_tokens[1]); lon = float(numeric_tokens[2])
                            else:
                                if -90.0 <= f0 <= 90.0 and -180.0 <= f1 <= 180.0:
                                    lat = float(f0); lon = float(f1)
                                elif -90.0 <= f1 <= 90.0 and -180.0 <= f0 <= 180.0:
                                    lat = float(f1); lon = float(f0)
                                else:
                                    lon = float(f0); lat = float(f1)
                        except Exception:
                            lat=None; lon=None
                    for tok in parts:
                        if all((c.isdigit() or c in '.-') for c in tok):
                            continue
                        code = tok; break
                    if lat is None or lon is None:
                        continue
                    key = (round(lat, 6), round(lon, 6)); inv_map[key] = code
                # Now map generated stations to inventory codes
                print('Generated stations mapping to inventory (closest by distance):')
                for i, (lon, lat) in enumerate(stations):
                    best = None; bestd = 1e12; bestk = None
                    for (klat, klon), kcode in inv_map.items():
                        try:
                            d = geodesic((lat, lon), (klat, klon)).meters
                        except Exception:
                            dlat = math.radians(lat - klat); dlon = math.radians(lon - klon)
                            a = math.sin(dlat/2.0)**2 + math.cos(math.radians(lat))*math.cos(math.radians(klat))*math.sin(dlon/2.0)**2
                            c = 2*math.atan2(math.sqrt(a), math.sqrt(1-a))
                            d = 6371000.0 * c
                        if d < bestd:
                            bestd = d; best = kcode; bestk = (klat, klon)
                    print(f'  gen_idx {i}: {lat:.6f},{lon:.6f} -> {best} ({bestk[0]:.6f},{bestk[1]:.6f}) dist={bestd:.1f} m')
            except Exception:
                pass
        for st in stations:
            if st not in all_stations:
                all_stations.append(st)
        for tidx, tri in enumerate(indtri):
            coords = []
            skip = False
            for vid in tri:
                vid = int(vid)
                if vid < 0 or vid >= len(stations):
                    skip = True; break
                coords.append(stations[vid])
            if skip:
                continue
            poly = np.array(coords + [coords[0]])
            tri_polygons.append(poly)
            tri_info.append((os.path.basename(day_folder), os.path.basename(day_folder), tidx))
        # Now continue to plotting using the tri_polygons we just built
        if not tri_polygons:
            print('No triads were generated from StationLocs for day', day)
            return

    for df in day_folders:
        pattern = os.path.join(df, f"triadsraw_*_flag{seismicflag}.out")
        for fn in glob.glob(pattern):
            try:
                stalats, stalons, indtri = read_triads_header(fn)
            except Exception as e:
                print('WARN: skipping triads file (bad read):', fn, e)
                continue
            if stalats.size == 0 or stalons.size == 0 or indtri.size == 0:
                continue
            # build stations list for this file
            stations = [(float(lon), float(lat)) for lon, lat in zip(stalons.tolist(), stalats.tolist())]
            # accumulate unique station coords globally
            for st in stations:
                if st not in all_stations:
                    all_stations.append(st)
            # build triad polygons
            for tidx, tri in enumerate(indtri):
                try:
                    coords = []
                    for vid in tri:
                        vid = int(vid)
                        if vid < 0 or vid >= len(stations):
                            raise IndexError('tri vertex index out of range')
                        coords.append(stations[vid])
                    # polygon as lon-lat triples (close the polygon)
                    poly = np.array(coords + [coords[0]])
                    # compute edge lengths in km and optionally filter out very long/short triads
                    edges = []
                    for a in range(3):
                        p1 = (poly[a][1], poly[a][0])  # lat, lon
                        p2 = (poly[a+1][1], poly[a+1][0])
                        edges.append(geodesic(p1, p2).km)
                    max_edge = max(edges)
                    min_edge = min(edges)
                    if max_edge_km is not None and max_edge > float(max_edge_km):
                        # skip triad that is too large
                        continue
                    if min_edge_km is not None and min_edge < float(min_edge_km):
                        # skip triad that is too small
                        continue
                    tri_polygons.append(poly)  # Nx2 array
                    tri_info.append((os.path.basename(df), os.path.basename(fn), tidx))
                except Exception:
                    # skip invalid triads
                    continue

    if not tri_polygons:
        print('No triads found for flag', seismicflag)
        return

    # If day is specified, attempt to compare StationLocs inventory vs triads station coords and report missing stations
    if day:
        sta_file = os.path.join(project_folder, day, f'StationLocs_{day}_flag{seismicflag}.txt')
        if os.path.exists(sta_file):
            try:
                # parse StationLocs: build mapping from rounded lat,lon -> station code (best-effort)
                inv_map = {}
                with open(sta_file, 'r') as sf:
                    lines = [l.strip() for l in sf if l.strip()]
                for l in lines[1:]:
                    parts = l.split()
                    # find numeric tokens (lat/lon) and code token
                    lat = None; lon = None; code = None
                    # find the first two numeric tokens as lat/lon
                    numeric_tokens = [tok for tok in parts if any(c.isdigit() for c in tok) and any(c.isdigit() for c in tok.replace('.','').replace('-',''))]
                    # attempt to interpret two consecutive numerics as lon lat or epoch lat lon
                    if len(numeric_tokens) >= 2:
                        try:
                            f0 = float(numeric_tokens[0]); f1 = float(numeric_tokens[1])
                            # If the first token is an epoch-like id, shift
                            if abs(f0) > 1e5 and len(numeric_tokens) >= 3:
                                lat = float(numeric_tokens[1]); lon = float(numeric_tokens[2])
                            else:
                                # determine if tokens are lat lon or lon lat by range checks
                                if -90.0 <= f0 <= 90.0 and -180.0 <= f1 <= 180.0:
                                    lat = float(f0); lon = float(f1)
                                elif -90.0 <= f1 <= 90.0 and -180.0 <= f0 <= 180.0:
                                    lat = float(f1); lon = float(f0)
                                else:
                                    # default: assume lon lat
                                    lon = float(f0); lat = float(f1)
                        except Exception:
                            lat = None; lon = None
                    # code: choose the first token that is non-numeric
                    for tok in parts:
                        if all((c.isdigit() or c in '.-') for c in tok):
                            continue
                        code = tok
                        break
                    if lat is None or lon is None:
                        continue
                    key = (round(lat, 6), round(lon, 6))
                    if key not in inv_map:
                        inv_map[key] = code
                # tri coords in all_stations list are in (lon, lat) tuples. Build a set of rounded coords for comparisons
                tri_coords_set = set((round(lat, 6), round(lon, 6)) for lon, lat in all_stations)
                missing_codes = []
                for coord_key, code in inv_map.items():
                    if coord_key not in tri_coords_set:
                        missing_codes.append((code, coord_key))
                if missing_codes:
                    # If dedupe tolerance provided, report dedup summary for inventory as well
                    if 'dedupe_tol_m' in locals() and dedupe_tol_m and dedupe_tol_m > 0:
                        # build inv coords list
                        inv_coords = [(code, coord[0], coord[1]) for coord, code in inv_map.items()]
                        inv_groups = []
                        for idx, (code, lat, lon) in enumerate(inv_coords):
                            found = False
                            for g in inv_groups:
                                g_code, g_lat, g_lon = g[0]
                                try:
                                    d = geodesic((lat, lon), (g_lat, g_lon)).meters
                                except Exception:
                                    dlat = math.radians(lat - g_lat)
                                    dlon = math.radians(lon - g_lon)
                                    a = math.sin(dlat/2.0)**2 + math.cos(math.radians(lat))*math.cos(math.radians(g_lat))*math.sin(dlon/2.0)**2
                                    c = 2*math.atan2(math.sqrt(a), math.sqrt(1-a))
                                    d = 6371000.0 * c
                                if d <= float(dedupe_tol_m):
                                    g.append((code, lat, lon)); found = True; break
                            if not found:
                                inv_groups.append([(code, lat, lon)])
                        print(f'NOTE: StationLocs contains {len(inv_map)} stations; deduped to {len(inv_groups)} unique within {dedupe_tol_m} m; {len(missing_codes)} not present in triads for day {day}. Missing station codes (code, lat, lon):')
                    else:
                        print(f'NOTE: StationLocs contains {len(inv_map)} stations; {len(missing_codes)} not present in triads for day {day}. Missing station codes (code, lat, lon):')
                    for c, (lat, lon) in missing_codes:
                        print(f'  {c}\t{lat:.6f}\t{lon:.6f}')
                else:
                    print(f'All inventory station coords found in triads for day {day}')
            except Exception as e:
                print('WARN: Could not compare inventory StationLocs to triads:', e)


def generate_triads_from_stationlocs(day_folder, seismicflag=6, rmin=5, icl=1, minang=15, maxang=150, rmax=1000, icase=2, dedupe_tol_m=0):
    """Read StationLocs_{YYYYMMDD}_flag{N}.txt, apply culling, and run maketriads.

    Returns (savelats, savelons, indtri) or raises when maketriads not available.
    """
    if maketriads is None or distmatrix is None:
        raise RuntimeError('lib.maketriads and lib.distmatrix are required but could not be imported')
    fn = os.path.join(day_folder, f'StationLocs_{os.path.basename(day_folder)}_flag{seismicflag}.txt')
    if not os.path.exists(fn):
        raise FileNotFoundError(f'StationLocs file not found: {fn}')

    # Parse station coordinates (robust parsing, supports both 'code lat lon' and 'lon lat' formats)
    coords = []
    with open(fn, 'r') as fh:
        lines = [l.strip() for l in fh if l.strip()]
    for l in lines[1:]:
        toks = l.split()
        lat = None; lon = None
        # Try code-first format (code lat lon)
        if len(toks) >= 3 and not toks[0].replace('.', '').replace('-', '').isdigit():
            try:
                lat = float(toks[1]); lon = float(toks[2])
            except Exception:
                lat = None; lon = None
        # Try numeric-first format (lon lat ...) but detect lat/lon order by range checks
        if lat is None or lon is None:
            try:
                f0 = float(toks[0]); f1 = float(toks[1])
                if abs(f0) > 1e5 and len(toks) >= 3:
                    lat = float(toks[1]); lon = float(toks[2])
                else:
                    if -90.0 <= f0 <= 90.0 and -180.0 <= f1 <= 180.0:
                        lat = float(f0); lon = float(f1)
                    elif -90.0 <= f1 <= 90.0 and -180.0 <= f0 <= 180.0:
                        lat = float(f1); lon = float(f0)
                    else:
                        lon = f0; lat = f1
            except Exception:
                lat = None; lon = None
        if lat is None or lon is None:
            continue
        coords.append((float(lat), float(lon)))

    if not coords:
        raise ValueError('No station coordinates parsed from StationLocs file')

    # Optionally deduplicate records within dedupe_tol_m meters
    if dedupe_tol_m and dedupe_tol_m > 0:
        kept = []
        for lat, lon in coords:
            found = False
            for k_lat, k_lon in kept:
                try:
                    d = geodesic((lat, lon), (k_lat, k_lon)).meters
                except Exception:
                    # fallback to haversine simple calc
                    dlat = math.radians(lat - k_lat)
                    dlon = math.radians(lon - k_lon)
                    a = math.sin(dlat/2.0)**2 + math.cos(math.radians(lat))*math.cos(math.radians(k_lat))*math.sin(dlon/2.0)**2
                    c = 2*math.atan2(math.sqrt(a), math.sqrt(1-a))
                    d = 6371000.0 * c
                if d <= float(dedupe_tol_m):
                    found = True; break
            if not found:
                kept.append((lat, lon))
        coords = kept

    # Deduplicate while preserving order (exact rounding-based dedupe after optional metric dedupe)
    seen = set(); uniq = []
    for lat, lon in coords:
        key = (round(lat, 6), round(lon, 6))
        if key in seen:
            continue
        seen.add(key)
        uniq.append((lat, lon))

    lat_arr = np.array([p[0] for p in uniq])
    lon_arr = np.array([p[1] for p in uniq])

    # Convert to arrays used by maketriads (maketriads expects lon array first in some calls)
    # We'll follow driver convention: maketriads(savelons, savelats, icl, minang, maxang, rmax, icase)
    stalats = lat_arr.copy()
    stalons = lon_arr.copy()

    # Apply station culling to enforce minimum pairwise distance rmin (km). Use distmatrix.
    if distmatrix is None:
        raise RuntimeError('distmatrix required for station culling but not available')
    nstat = len(stalats)
    if nstat <= 3:
        raise ValueError('Not enough stations (<=3) after parsing StationLocs')

    # Compute distance matrix (geodesic km) and do iterative culling like driver
    dm, dmin, dmin2, dmin3 = distmatrix(stalats, stalons)
    mindist = np.min((dmin + dmin2) / 2.0) if len(dmin) > 0 else 1e9
    stas_idx = list(range(nstat))
    while mindist < rmin and len(stas_idx) > 3:
        ii = int(np.argmin((dmin + dmin2) / 2.0))
        # remove station index ii
        stas_idx.pop(ii)
        stalats = stalats[stas_idx]
        stalons = stalons[stas_idx]
        if len(stalats) <= 3:
            break
        dm, dmin, dmin2, dmin3 = distmatrix(stalats, stalons)
        mindist = np.min((dmin + dmin2) / 2.0)

    # Call maketriads with provided parameters
    ntri, indtri = maketriads(stalons, stalats, icl, minang, maxang, rmax, icase)

    return stalats, stalons, indtri

    # derive plot bounds from stations
    all_stations_arr = np.array(all_stations)
    geod = Geod(ellps='WGS84')
    min_lon, max_lon = np.min(all_stations_arr[:, 0]), np.max(all_stations_arr[:, 0])
    min_lat, max_lat = np.min(all_stations_arr[:, 1]), np.max(all_stations_arr[:, 1])

    lon_pad = max((max_lon - min_lon) * 0.05, 0.05)
    lat_pad = max((max_lat - min_lat) * 0.05, 0.05)

    # If focusing on a station, override extents to be centered on focus with buffer_km
    if focus_coord is not None:
        c_lat, c_lon = focus_coord
        # roughly convert km to degrees (latitude); for longitude adjust by cos(lat)
        deg_lat = float(focus_buffer_km) / 111.0
        deg_lon = deg_lat / max(0.1, abs(math.cos(math.radians(c_lat))))
        min_lon = c_lon - deg_lon
        max_lon = c_lon + deg_lon
        min_lat = c_lat - deg_lat
        max_lat = c_lat + deg_lat
    avg_lat = np.mean(all_stations_arr[:, 1])

    if avg_lat < -60:
        proj = ccrs.SouthPolarStereo()
        fig = plt.figure(figsize=(12, 12))
        ax = fig.add_subplot(1, 1, 1, projection=proj)
        ax.set_extent([min_lon - lon_pad, max_lon + lon_pad, max(min_lat - lat_pad, -90), min(max_lat + lat_pad, -60)], crs=ccrs.PlateCarree())
    else:
        proj = ccrs.PlateCarree()
        fig = plt.figure(figsize=(12, 8))
        ax = fig.add_subplot(1, 1, 1, projection=proj)
        ax.set_extent([min_lon - lon_pad, max_lon + lon_pad, min_lat - lat_pad, max_lat + lat_pad], crs=ccrs.PlateCarree())

    # background
    ax.add_feature(cfeature.COASTLINE, linewidth=0.6)
    ax.add_feature(cfeature.BORDERS, alpha=0.5)
    ax.add_feature(cfeature.LAND, facecolor='lightgray', alpha=0.6)
    ax.add_feature(cfeature.OCEAN, facecolor='lightblue', alpha=0.5)

    # Build per-day tri index mapping for numbering styles that need it
    day_indices = {}
    for idx, tinfo in enumerate(tri_info):
        day_key = tinfo[0]
        day_indices.setdefault(day_key, []).append(idx)

    # If we have a focus station, try to find its coordinates (best effort). The focus_station string can be lat,lon or a station-code
    focus_coord = None  # (lat, lon)
    if focus_station and isinstance(focus_station, str):
        # Try parsing as 'lat,lon' numeric pair
        toks = focus_station.split(',')
        if len(toks) == 2:
            try:
                f_lat = float(toks[0].strip()); f_lon = float(toks[1].strip())
                focus_coord = (f_lat, f_lon)
            except Exception:
                focus_coord = None
        else:
            # Try to locate station code in day StationLocs file if day is provided
            if day:
                sta_file = os.path.join(project_folder, day, f'StationLocs_{day}_flag{seismicflag}.txt')
                if os.path.exists(sta_file):
                    try:
                        with open(sta_file, 'r') as sf:
                            hdr = sf.readline()
                            for line in sf:
                                parts = line.strip().split()
                                # Station code may be present as a token after lat/lon or in a column; try to find exact string token
                                if any(p.strip() == focus_station for p in parts):
                                    # find latitude and longitude if present
                                    try:
                                        # columns: epoch? lat lon [maybe code]
                                        f_lat = float(parts[1]); f_lon = float(parts[2])
                                        focus_coord = (f_lat, f_lon)
                                        break
                                    except Exception:
                                        continue
                    except Exception:
                        focus_coord = None
    # Optionally prefilter triads to those near focus station (if provided)
    prefilt_indices = None
    if focus_coord is not None and not focus_only_triads:
        prefilt_indices = []
        for ii, poly in enumerate(tri_polygons):
            # centroid of polygon
            cx = float(np.mean(poly[:-1, 0])); cy = float(np.mean(poly[:-1, 1]))
            # geopy uses lat, lon order
            try:
                dkm = geodesic((focus_coord[0], focus_coord[1]), (cy, cx)).km
            except Exception:
                dkm = 1e9
            if dkm <= float(focus_buffer_km):
                prefilt_indices.append(ii)
    # plot triads as semi-transparent polygons
    label_count = 0
    for i, poly in enumerate(tri_polygons):
        if prefilt_indices is not None and i not in prefilt_indices:
            continue
        # poly columns are lon, lat
        patch = mpatches.Polygon(poly, facecolor='none', edgecolor='C0', linewidth=0.8, alpha=0.6, transform=ccrs.PlateCarree())
        ax.add_patch(patch)
        # Optionally skip triads that do not include focus station (if requested)
        if focus_coord is not None and focus_only_triads:
            # check if focus_coord matches any vertex in this tri within 0.1 km
            is_member = False
            for vx in poly[:-1]:
                # poly vertices are lon, lat
                _, _, d_m = geod.inv(vx[0], vx[1], focus_coord[1], focus_coord[0])
                if d_m <= 100.0:  # 100 meters tolerance
                    is_member = True
                    break
            if not is_member:
                continue
        if show_indices:
            # Determine if this triad should be labeled based on label_every and max_labels
            if label_every and label_every > 1 and (i % int(label_every) != 0):
                pass
            else:
                if max_labels and isinstance(max_labels, int) and max_labels > 0 and label_count >= int(max_labels):
                    pass
                else:
                    # label triangle according to numbering style
                    cx = np.mean(poly[:, 0])
                    cy = np.mean(poly[:, 1])
                    label_text = None
                    if numbering == 'global':
                        label_text = str(i)
                    elif numbering == 'per_file':
                        # tri_info entry is (day, filename, tidx)
                        day_str, fn_str, tidx = tri_info[i]
                        label_text = f"{os.path.basename(fn_str)}:{tidx}"
                    elif numbering == 'per_day':
                        day_str, fn_str, tidx = tri_info[i]
                        # find index within day
                        idx_in_day = day_indices.get(day_str, []).index(i)
                        label_text = f"{day_str}:{idx_in_day}"
                    else:
                        label_text = str(i)
                    try:
                        ax.text(cx, cy, label_text, fontsize=6, color='C0', transform=ccrs.PlateCarree(), zorder=6, bbox=dict(boxstyle='round,pad=0.1', fc='white', ec='none', alpha=0.7))
                        label_count += 1
                    except Exception:
                        pass

    # plot stations
    station_lons = all_stations_arr[:, 0]
    station_lats = all_stations_arr[:, 1]
    ax.scatter(station_lons, station_lats, c='red', s=20, zorder=10, transform=ccrs.PlateCarree(), label='Stations')

    ax.set_title(f'Triad geometry (flag {seismicflag}) — {len(tri_polygons)} triads, {len(all_stations)} unique stations')
    ax.legend(loc='upper right')

    # Save
    outname = output_prefix + f'_triads_flag{seismicflag}.png' if output_prefix else os.path.join(project_folder, f'triad_geometry_flag{seismicflag}.png')
    plt.savefig(outname, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print('Saved triad geometry map to', outname)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--project_folder', required=True)
    p.add_argument('--seismicflag', type=int, default=6)
    p.add_argument('--max_days', type=int, default=None, help='Limit to first N day folders to speed up plotting')
    p.add_argument('--day', type=str, default=None, help='Plot triads only for a single YYYYMMDD day folder')
    p.add_argument('--generate_from_stationlocs', action='store_true', help='Generate triads from StationLocs_{DAY}_flagN.txt using maketriads and plot them (requires --day)')
    p.add_argument('--rmin', type=float, default=5, help='Minimum pairwise station distance km used for station culling prior to maketriads (default 5 km)')
    p.add_argument('--rmax', type=float, default=1000, help='rmax parameter passed to maketriads (max triad side length km)')
    p.add_argument('--max_edge_km', type=float, default=None, help='Exclude triads whose longest edge exceeds this distance (km)')
    p.add_argument('--min_edge_km', type=float, default=None, help='Exclude triads whose shortest edge is less than this distance (km)')
    p.add_argument('--output_prefix', type=str, default=None, help='Prefix or directory to store output PNG')
    p.add_argument('--show_indices', action='store_true', help='Label triad polygons with their index')
    p.add_argument('--focus_station', type=str, default=None, help="Focus on a station - 'lat,lon' or station code; requires --day or station present in StationLocs file")
    p.add_argument('--focus_buffer_km', type=float, default=200.0, help='Distance in km for initial map extent around focus station')
    p.add_argument('--focus_only_triads', action='store_true', help='If set, only plot triads which include the focus station')
    p.add_argument('--numbering', choices=['none','global','per_file','per_day'], default='per_file', help='Numbering mode used when labeling triads (default per_file)')
    p.add_argument('--label_every', type=int, default=1, help='Label every Nth triad (default 1 => label all)')
    p.add_argument('--max_labels', type=int, default=None, help='Maximum number of labels to place (default: no limit)')
    p.add_argument('--dedupe_tol_m', type=float, default=0.0, help='If >0, merge stations within this tolerance in meters before generating triads')
    args = p.parse_args()

    plot_triad_geometry(args.project_folder, seismicflag=args.seismicflag, max_days=args.max_days, output_prefix=args.output_prefix, show_indices=args.show_indices, numbering=args.numbering, label_every=args.label_every, max_labels=args.max_labels, day=args.day, max_edge_km=args.max_edge_km, min_edge_km=args.min_edge_km, generate_from_stationlocs=args.generate_from_stationlocs, focus_station=args.focus_station, focus_buffer_km=args.focus_buffer_km, focus_only_triads=args.focus_only_triads, rmin=args.rmin, rmax=args.rmax, dedupe_tol_m=args.dedupe_tol_m)
