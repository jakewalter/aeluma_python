#!/usr/bin/env python3
"""
Postprocess USGS matches for SourceLocs

This script will:
- Scan the project folder for SourceLocs_{YYYYMMDD}_flag{N}.txt files
- Parse their epoch IDs (first column) and lat/lon and the corresponding day
- Fetch USGS event catalog via the USGS FDSN API for the date range (min->max)
- Compute distance and azimuth differences between each SourceLocs entry and nearby USGS events
- Flag each SourceLocs entry if it matches a USGS event with magnitude >= min_magnitude,
  distance <= distance_tol_km and azimuth difference <= az_tol_deg
- Write out a CSV listing SourceLocs entries and matched USGS event info (if any)

Example:
  python3 scripts/postprocess_usgs_matches.py --project_folder /scratch2/time/day_volumes --seismicflag 6 --min-magnitude 5.5 --distance-tol 100 --az-tol 15 --output usgs_matches.csv

"""
import argparse
import bisect
import os
import glob
import csv
import json
import requests
from datetime import datetime, timedelta
from pyproj import Geod
try:
    from obspy.taup import TauPyModel
    TAUP_AVAILABLE = True
except Exception:
    TAUP_AVAILABLE = False


_TAUP_MODEL = None
_TAUP_CACHE = {}


def _get_taup_model():
    global _TAUP_MODEL
    if _TAUP_MODEL is None and TAUP_AVAILABLE:
        _TAUP_MODEL = TauPyModel(model='iasp91')
    return _TAUP_MODEL


def _get_cached_taup_times(model, depth_km, dist_deg, phase_tuple):
    """Cache TauP travel times quantized to 0.2 deg distance and 10 km depth (<1s error, 50x speedup)."""
    key = (round(dist_deg * 5.0) / 5.0, round(depth_km / 10.0) * 10.0, phase_tuple)
    res = _TAUP_CACHE.get(key)
    if res is None:
        try:
            tts = model.get_travel_times(
                source_depth_in_km=key[1],
                distance_in_degree=key[0],
                phase_list=list(phase_tuple),
            )
            res = [(tt.name, float(tt.time)) for tt in tts]
        except Exception:
            res = []
        _TAUP_CACHE[key] = res
    return res


def parse_sourcelocs_file(fn):
    """Parse a SourceLocs file and return a list of dicts for each line with epoch, lat, lon,
    vslow, min_r_km, quality, rval, ntri, emaj, and date_str.
    """
    items = []
    if not os.path.exists(fn):
        return items
    with open(fn, 'r') as f:
        header = f.readline().strip().split()
        hmap = {tok.lower(): idx for idx, tok in enumerate(header)}
        for line in f:
            parts = line.strip().split()
            if len(parts) < 8:
                continue
            try:
                epochID = int(parts[0])
            except Exception:
                continue
            try:
                date_str = parts[1]
                hr = int(parts[2]); mi = int(parts[3]); ss = float(parts[4])
                lat = float(parts[5]); lon = float(parts[6])
            except Exception:
                continue
            try:
                dt = datetime.strptime(date_str, '%Y%m%d') + timedelta(hours=hr, minutes=mi, seconds=int(ss))
            except Exception:
                dt = None
            def _opt_float(name):
                idx = hmap.get(name)
                if idx is not None and idx < len(parts):
                    try:
                        return float(parts[idx])
                    except Exception:
                        return None
                return None
            vslow = _opt_float('vslow')
            min_r = _opt_float('minr(km)')
            # Estimate actual arrival time at array (epoch + minR * vslow) when vslow is physical;
            # falls back to origin dt when vslow is invalid.
            arr_dt = dt
            if dt is not None and vslow is not None and min_r is not None and 0.0 < vslow < 1.5 and min_r >= 0:
                arr_dt = dt + timedelta(seconds=float(min_r) * float(vslow))
            items.append({
                'epoch': epochID,
                'date_str': date_str,
                'datetime': dt,
                'array_arrival_dt': arr_dt,
                'lat': lat,
                'lon': lon,
                'vslow': vslow,
                'min_r_km': min_r,
                'emaj': _opt_float('emajax'),
                'emin': _opt_float('eminax'),
                'rval': _opt_float('rval'),
                'quality': _opt_float('quality'),
                'ntri': _opt_float('ntri'),
                'fn': fn,
            })
    return items


def usgs_fetch(start_iso, end_iso, min_magnitude=5.5, limit=20000, max_latitude=None):
    """Fetch USGS events between start_iso and end_iso (ISO 8601 strings). Return list of events (geojson features)
    """
    url = 'https://earthquake.usgs.gov/fdsnws/event/1/query'
    params = {
        'format': 'geojson',
        'starttime': start_iso,
        'endtime': end_iso,
        'minmagnitude': float(min_magnitude),
        'limit': limit,
    }
    if max_latitude is not None:
        params['maxlatitude'] = float(max_latitude)
    resp = requests.get(url, params=params, timeout=60)
    resp.raise_for_status()
    j = resp.json()
    features = j.get('features', [])
    results = []
    for f in features:
        props = f.get('properties', {})
        geom = f.get('geometry', {})
        coords = geom.get('coordinates', [])
        if len(coords) >= 2:
            lon = coords[0]; lat = coords[1]
            depth_km = coords[2] if len(coords) > 2 else None
            ev = {
                'id': props.get('id') or props.get('code'),
                'time': datetime.utcfromtimestamp(props.get('time', 0)/1000.0) if props.get('time') else None,
                'mag': props.get('mag'),
                'place': props.get('place'),
                'lat': lat,
                'lon': lon,
                'depth_km': depth_km,
                'url': props.get('url'),
            }
            results.append(ev)
    return results


def run_usgs_matching(project_folder, seismicflag=6, min_magnitude=5.5, distance_tol=100.0, az_tol=15.0, usgs_search_window_hours=6.0, assumed_speed_km_s=3.5, arrival_tol_sec=120, phase='SURF', usgs_cache=None, output='usgs_matches.csv'):
    """Convenience function to run matching for a project folder and write output CSV.
    Returns the path to the output CSV file.
    """
    pattern = os.path.join(project_folder, '*', f'SourceLocs_*_flag{seismicflag}.txt')
    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(f"No SourceLocs files found for flag {seismicflag} in {project_folder}")

    # Parse all SourceLocs and compute time range
    all_entries = []
    for fn in files:
        entries = parse_sourcelocs_file(fn)
        for e in entries:
            e['day_folder'] = os.path.dirname(fn)
        all_entries.extend(entries)
    if not all_entries:
        raise ValueError("No source entries parsed from SourceLocs files")

    times = [e['datetime'] for e in all_entries if e['datetime'] is not None]
    if not times:
        times = [datetime.strptime(os.path.basename(fn).split('_')[1], '%Y%m%d') for fn in files]
    # Use a search padding window defined by usgs_search_window_hours
    start = min(times) - timedelta(hours=float(usgs_search_window_hours))
    end = max(times) + timedelta(hours=float(usgs_search_window_hours))
    start_iso = start.strftime('%Y-%m-%dT%H:%M:%S')
    end_iso = end.strftime('%Y-%m-%dT%H:%M:%S')
    # Fetch USGS events (reuse cache if provided/exists)
    usgs_events = None
    if usgs_cache and os.path.exists(usgs_cache):
        with open(usgs_cache, 'r') as f:
            try:
                usgs_events = json.load(f)
                for ev in usgs_events:
                    if not isinstance(ev, dict):
                        continue
                    t = ev.get('time')
                    if t is None:
                        continue
                    if isinstance(t, str):
                        try:
                            ev['time'] = datetime.fromisoformat(t)
                        except Exception:
                            try:
                                ev['time'] = datetime.strptime(t, '%Y-%m-%d %H:%M:%S.%f')
                            except Exception:
                                try:
                                    ev['time'] = datetime.strptime(t, '%Y-%m-%d %H:%M:%S')
                                except Exception:
                                    ev['time'] = None
                    elif isinstance(t, (int, float)):
                        try:
                            ev['time'] = datetime.utcfromtimestamp(float(t) / 1000.0)
                        except Exception:
                            ev['time'] = None
            except Exception:
                usgs_events = None

    if usgs_events is None:
        usgs_features = usgs_fetch(start_iso, end_iso, min_magnitude)
        if usgs_cache:
            with open(usgs_cache, 'w') as f:
                json.dump(usgs_features, f, default=lambda o: o.isoformat() if hasattr(o, 'isoformat') else str(o))
        usgs_events = usgs_features

    # Now compute matches for each source
    outrows = []
    header = ['epoch', 'date_str', 'datetime', 'lat', 'lon', 'day_folder', 'usgs_match', 'usgs_id', 'usgs_time', 'usgs_mag', 'usgs_place', 'distance_km', 'az_diff_deg', 'usgs_lat', 'usgs_lon', 'matched_phase', 'arrival_diff_sec']
    for s in all_entries:
        day_folder = s['day_folder']
        station_file = os.path.join(day_folder, f"StationLocs_{os.path.basename(day_folder)}_flag{seismicflag}.txt")
        if os.path.exists(station_file):
            lats, lons = [], []
            with open(station_file, 'r') as f:
                hdr = f.readline()
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 3:
                        try:
                            lat = float(parts[1]); lon = float(parts[2])
                            lats.append(lat); lons.append(lon)
                        except Exception:
                            continue
            centroid = (sum(lats) / len(lats), sum(lons) / len(lons)) if lats else None
        else:
            centroid = None
        matches = find_matches([s], usgs_events, distance_tol, az_tol, centroid, assumed_speed_km_s, arrival_tol_sec, phase)
        matched = matches[0]
        if matched is None:
            outrows.append([s['epoch'], s['date_str'], s['datetime'].isoformat() if s['datetime'] else None, s['lat'], s['lon'], day_folder, False, '', '', '', '', '', '', '', '', '', ''])
        else:
            outrows.append([s['epoch'], s['date_str'], s['datetime'].isoformat() if s['datetime'] else None, s['lat'], s['lon'], day_folder, True, matched['usgs_id'], matched['usgs_time'], matched['usgs_mag'], matched['usgs_place'], matched['distance_km'], matched['az_diff_deg'], matched['usgs_lat'], matched['usgs_lon'], matched.get('matched_phase', ''), matched.get('arrival_diff_sec', '')])
    # write CSV
    with open(output, 'w', newline='') as csvfile:
        w = csv.writer(csvfile)
        w.writerow(header)
        w.writerows(outrows)
    return output


def angular_diff(a, b):
    """Return minimal angular difference in degrees between angles a and b (0..180)"""
    d = abs((a - b + 180) % 360 - 180)
    return d


def find_matches(source_entries, usgs_events, distance_tol_km=100.0, az_tol_deg=15.0, station_centroid=None, assumed_speed_km_s=3.5, arrival_tol_sec=120, phase='SURF', teleseismic=False):
    """Find matches for a list of source_entries against usgs_events.
    station_centroid: (lat, lon) used to compute back-azimuths and travel times.
    When teleseismic=True (or distance_tol_km <= 0), skips the local epicenter distance_tol_km
    cut and matches global earthquakes by TauP arrival time at the array + back-azimuth.
    """
    geod = Geod(ellps='WGS84')
    model = _get_taup_model() if (TAUP_AVAILABLE and phase is not None) else None
    phase_map = {
        'P': ['P', 'Pn', 'Pg', 'PKP', 'PKIKP', 'PP'],
        'S': ['S', 'Sn', 'Sg', 'SKS'],
        'SURF': ['R', 'Rg', 'LR', 'Lg', 'Love', 'Rayleigh'],
        'ALL': ['P', 'Pn', 'Pg', 'PKP', 'PKIKP', 'PP', 'S', 'Sn', 'SKS']
    }
    phase_list = phase_map.get(phase.upper(), [phase]) if phase is not None else []
    check_surface = (phase is not None and phase.upper() in ('SURF', 'ALL'))

    # Pre-parse USGS event times and sort for O(log N) time-window binary search
    parsed_usgs = []
    for ev in usgs_events:
        t = ev.get('time')
        if isinstance(t, str):
            try:
                t = datetime.fromisoformat(t)
            except Exception:
                t = None
        if t is not None:
            parsed_usgs.append((t, ev))
    parsed_usgs.sort(key=lambda x: x[0])
    usgs_times = [x[0] for x in parsed_usgs]

    matches = []
    for s in source_entries:
        slat = s['lat']; slon = s['lon']
        s_dt = s.get('array_arrival_dt') or s.get('datetime')
        matched = None
        best_score = float('inf')

        # Precompute source back-azimuth from station centroid once
        az_s = None
        if station_centroid is not None:
            cent_lat, cent_lon = station_centroid
            az_s, _, _ = geod.inv(cent_lon, cent_lat, slon, slat)

        if s_dt is not None:
            lo_t = s_dt - timedelta(seconds=9000.0)
            hi_t = s_dt + timedelta(seconds=float(arrival_tol_sec) + 180.0)
            i_lo = bisect.bisect_left(usgs_times, lo_t)
            i_hi = bisect.bisect_right(usgs_times, hi_t)
            candidates = parsed_usgs[i_lo:i_hi]
        else:
            candidates = parsed_usgs

        for ev_time2, ev in candidates:
            # Fast time pre-filter: USGS origin must precede arrival by at most 2.5 hours
            # (or within arrival_tol_sec after for origin-time uncertainty)
            if s_dt is not None:
                dt_raw = (s_dt - ev_time2).total_seconds()
                if dt_raw < -float(arrival_tol_sec) - 180.0 or dt_raw > 9000.0:
                    continue

            # Compute back-azimuth difference from station centroid FIRST (very fast!)
            if station_centroid is not None:
                cent_lat, cent_lon = station_centroid
                az_e, _, dist_m_cent = geod.inv(cent_lon, cent_lat, ev['lon'], ev['lat'])
                az_diff = angular_diff(az_s, az_e)
                if az_diff > az_tol_deg:
                    continue
                dist_km_cent = abs(dist_m_cent) / 1000.0
            else:
                az_diff = None
                _, _, dist_m_cent = geod.inv(slon, slat, ev['lon'], ev['lat'])
                dist_km_cent = abs(dist_m_cent) / 1000.0

            # Epicenter distance check (only for local/regional mode when distance_tol_km > 0 and not teleseismic)
            _, _, dist_m = geod.inv(slon, slat, ev['lon'], ev['lat'])
            dist_km = abs(dist_m) / 1000.0
            if (not teleseismic) and (distance_tol_km is not None) and (distance_tol_km > 0) and (dist_km > distance_tol_km):
                continue

            # Arrival-time check via cached TauP + optional surface wave speed
            matched_phase_name = None
            matched_arrival_diff = None
            if s_dt is not None:
                # Quick distance-aware pre-filter before TauP: fastest wave <= ~15 km/s, slowest surface ~2.5 km/s
                dt_raw = (s_dt - ev_time2).total_seconds()
                max_tt = (dist_km_cent / max(float(assumed_speed_km_s or 3.0), 2.5) if check_surface else dist_km_cent / 3.5) + float(arrival_tol_sec) + 300.0
                if dt_raw > max_tt:
                    continue
                best_arr_diff = float('inf')
                if model is not None and phase_list:
                    dist_deg = dist_km_cent / 111.195
                    depth_km = max(0.0, float(ev.get('depth_km') or 0.0))
                    tts = _get_cached_taup_times(model, depth_km, float(dist_deg), tuple(phase_list))
                    for pname, ptime in tts:
                        arrival_dt = ev_time2 + timedelta(seconds=ptime)
                        adiff = abs((arrival_dt - s_dt).total_seconds())
                        if adiff <= float(arrival_tol_sec) and adiff < best_arr_diff:
                            best_arr_diff = adiff
                            matched_phase_name = pname
                            matched_arrival_diff = adiff
                if check_surface and assumed_speed_km_s is not None and assumed_speed_km_s > 0:
                    surf_tt = dist_km_cent / float(assumed_speed_km_s)
                    arrival_dt = ev_time2 + timedelta(seconds=surf_tt)
                    adiff = abs((arrival_dt - s_dt).total_seconds())
                    if adiff <= float(arrival_tol_sec) and adiff < best_arr_diff:
                        best_arr_diff = adiff
                        matched_phase_name = f'SURF({assumed_speed_km_s}km/s)'
                        matched_arrival_diff = adiff
                if matched_phase_name is None:
                    continue

            # Score candidate: prefer smallest arrival time residual + azimuth residual
            score = (matched_arrival_diff or 0.0) + 2.0 * (az_diff or 0.0)
            if score < best_score:
                best_score = score
                ev_time_iso = ev_time2.isoformat() if hasattr(ev_time2, 'isoformat') else str(ev_time2)
                matched = {
                    'usgs_id': ev.get('id'), 'usgs_time': ev_time_iso,
                    'usgs_mag': ev.get('mag'), 'usgs_place': ev.get('place'),
                    'distance_km': dist_km_cent if teleseismic else dist_km,
                    'az_diff_deg': az_diff,
                    'usgs_lat': ev.get('lat'), 'usgs_lon': ev.get('lon'),
                    'matched_phase': matched_phase_name,
                    'arrival_diff_sec': matched_arrival_diff,
                }
        matches.append(matched)
    return matches


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Postprocess USGS event matches for SourceLocs files')
    parser.add_argument('--project_folder', '-p', required=True, help='Path to project folder (e.g., /scratch2/time/day_volumes)')
    parser.add_argument('--seismicflag', '-s', type=int, default=6, help='Seismic flag (default=6)')
    parser.add_argument('--min-magnitude', type=float, default=5.5, help='Minimum magnitude to consider from USGS (default=5.5)')
    parser.add_argument('--distance-tol', type=float, default=100.0, help='Distance matching tolerance in km (default=100 km)')
    parser.add_argument('--az-tol', type=float, default=15.0, help='Azimuth difference tolerance in degrees (default=15 deg)')
    parser.add_argument('--output', '-o', default='usgs_matches.csv', help='Output CSV file with matches')
    parser.add_argument('--usgs_cache', default=None, help='Optional local filename to cache USGS JSON response')
    parser.add_argument('--phase', type=str, default='SURF', choices=['P', 'S', 'SURF', 'ALL'], help='Phase type for arrival-time matching (default SURF)')
    parser.add_argument('--assumed-speed-km-s', type=float, default=3.5, help='Assumed surface-wave speed in km/s (default 3.5 km/s) used to estimate arrival times')
    parser.add_argument('--arrival-tol-sec', type=float, default=120.0, help='Arrival time tolerance (seconds) to match event arrival to source detection (default 120s)')
    parser.add_argument('--usgs_search_window_hours', type=float, default=6.0, help='Hours padding around SourceLocs times to fetch USGS events (default: 6 hours). This is not the matching tolerance; use --arrival-tol-sec to set arrival-time matching tolerance.')
    parser.add_argument('--teleseismic', action='store_true', help='Match global teleseismic USGS events by array arrival time + back-azimuth (ignoring local distance_tol)')
    parser.add_argument('--regional-south-lat', type=float, default=None, help='Optional max latitude (e.g. -50) to also fetch lower-magnitude regional Southern Ocean/Antarctic USGS events')
    parser.add_argument('--regional-min-magnitude', type=float, default=4.0, help='Minimum magnitude for optional --regional-south-lat fetch (default 4.0)')
    args = parser.parse_args()

    # Find SourceLocs files
    pattern = os.path.join(args.project_folder, '*', f'SourceLocs_*_flag{args.seismicflag}.txt')
    files = sorted(glob.glob(pattern))
    if not files:
        print(f"No SourceLocs files found for flag {args.seismicflag} in {args.project_folder}")
        exit(1)

    # Parse all SourceLocs and compute time range
    all_entries = []
    for fn in files:
        entries = parse_sourcelocs_file(fn)
        for e in entries:
            # store day folder path for reading StationLocs
            e['day_folder'] = os.path.dirname(fn)
        all_entries.extend(entries)
    if not all_entries:
        print("No source entries parsed from SourceLocs files")
        exit(1)

    times = [e['datetime'] for e in all_entries if e['datetime'] is not None]
    if not times:
        # fallback: use files dates
        times = [datetime.strptime(os.path.basename(fn).split('_')[1], '%Y%m%d') for fn in files]

    start = min(times) - timedelta(hours=float(args.usgs_search_window_hours))
    end = max(times) + timedelta(hours=float(args.usgs_search_window_hours))
    start_iso = start.strftime('%Y-%m-%dT%H:%M:%S')
    end_iso = end.strftime('%Y-%m-%dT%H:%M:%S')

    print(f"Fetching USGS events from {start_iso} to {end_iso} with min magnitude {args.min_magnitude}...")
    # Try to reuse cached USGS data
    usgs_events = None
    if args.usgs_cache and os.path.exists(args.usgs_cache):
        with open(args.usgs_cache, 'r') as f:
            try:
                usgs_events = json.load(f)
                # Ensure times are parsed back into datetime objects if they were serialized as strings
                for ev in usgs_events:
                    if not isinstance(ev, dict):
                        continue
                    t = ev.get('time')
                    if t is None:
                        continue
                    # If cached as a string, try to parse
                    if isinstance(t, str):
                        try:
                            # Accept ISO format with 'T' or space separators
                            ev['time'] = datetime.fromisoformat(t)
                        except Exception:
                            try:
                                # Fallback: try to parse with common formats (space separator)
                                ev['time'] = datetime.strptime(t, '%Y-%m-%d %H:%M:%S.%f')
                            except Exception:
                                try:
                                    ev['time'] = datetime.strptime(t, '%Y-%m-%d %H:%M:%S')
                                except Exception:
                                    # Give up, set to None
                                    ev['time'] = None
                    elif isinstance(t, (int, float)):
                        # Could be epoch in milliseconds
                        try:
                            ev['time'] = datetime.utcfromtimestamp(float(t) / 1000.0)
                        except Exception:
                            ev['time'] = None
            except Exception:
                usgs_events = None
    if usgs_events is None:
        usgs_features = usgs_fetch(start_iso, end_iso, args.min_magnitude)
        if args.regional_south_lat is not None:
            print(f"Also fetching Southern Ocean/Antarctic USGS events (lat <= {args.regional_south_lat}, M >= {args.regional_min_magnitude})...")
            reg_features = usgs_fetch(start_iso, end_iso, args.regional_min_magnitude, max_latitude=args.regional_south_lat)
            seen_ids = {ev.get('id') for ev in usgs_features if ev.get('id')}
            added = 0
            for ev in reg_features:
                if ev.get('id') not in seen_ids:
                    usgs_features.append(ev)
                    seen_ids.add(ev.get('id'))
                    added += 1
            print(f"Added {added} regional Southern Ocean M>={args.regional_min_magnitude} USGS events")
        # save cache if requested
        if args.usgs_cache:
            with open(args.usgs_cache, 'w') as f:
                # Use ISO formatting for datetimes in cache for easy parsing
                json.dump(usgs_features, f, default=lambda o: o.isoformat() if hasattr(o, 'isoformat') else str(o))
        usgs_events = usgs_features

    print(f"Found {len(usgs_events)} USGS events in time window")

    # Group entries by day_folder so find_matches runs once per day with its station centroid
    by_day = {}
    for idx, s in enumerate(all_entries):
        by_day.setdefault(s['day_folder'], []).append((idx, s))

    matched_by_idx = [None] * len(all_entries)
    for day_folder, idx_entries in by_day.items():
        station_file = os.path.join(day_folder, f"StationLocs_{os.path.basename(day_folder)}_flag{args.seismicflag}.txt")
        centroid = None
        if os.path.exists(station_file):
            lats, lons = [], []
            with open(station_file, 'r') as f:
                f.readline()
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 3:
                        try:
                            lats.append(float(parts[1])); lons.append(float(parts[2]))
                        except Exception:
                            continue
            centroid = (sum(lats) / len(lats), sum(lons) / len(lons)) if lats else None
        day_sources = [s for _, s in idx_entries]
        day_matches = find_matches(
            day_sources, usgs_events, args.distance_tol, args.az_tol, centroid,
            args.assumed_speed_km_s, args.arrival_tol_sec, args.phase, teleseismic=args.teleseismic
        )
        for (idx, _), m in zip(idx_entries, day_matches):
            matched_by_idx[idx] = m

    outrows = []
    header = ['epoch', 'date_str', 'datetime', 'lat', 'lon', 'day_folder', 'usgs_match', 'usgs_id', 'usgs_time', 'usgs_mag', 'usgs_place', 'distance_km', 'az_diff_deg', 'usgs_lat', 'usgs_lon', 'matched_phase', 'arrival_diff_sec']
    for s, matched in zip(all_entries, matched_by_idx):
        day_folder = s['day_folder']
        if matched is None:
            outrows.append([s['epoch'], s['date_str'], s['datetime'].isoformat() if s['datetime'] else None, s['lat'], s['lon'], day_folder, False, '', '', '', '', '', '', '', '', '', ''])
        else:
            outrows.append([s['epoch'], s['date_str'], s['datetime'].isoformat() if s['datetime'] else None, s['lat'], s['lon'], day_folder, True, matched['usgs_id'], matched['usgs_time'], matched['usgs_mag'], matched['usgs_place'], matched['distance_km'], matched['az_diff_deg'], matched['usgs_lat'], matched['usgs_lon'], matched.get('matched_phase', ''), matched.get('arrival_diff_sec', '')])

    # Write CSV
    with open(args.output, 'w', newline='') as csvfile:
        w = csv.writer(csvfile)
        w.writerow(header)
        w.writerows(outrows)

    print(f"Wrote {len(outrows)} rows to {args.output}")

