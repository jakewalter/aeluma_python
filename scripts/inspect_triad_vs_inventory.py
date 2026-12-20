#!/usr/bin/env python3
"""Inspect triadsraw_YYYYMMDD_flagN.out vs StationLocs inventory for a day.

This script reads the binary triads file, parses its station coordinates and
triad indices, and compares the station coordinates to the StationLocs file for
that day (which contains station codes). It reports how many stations are in
triads, how many are in the inventory, and which inventory codes are missing
from the triads file.

Usage:
  python3 scripts/inspect_triad_vs_inventory.py --project_folder /scratch2/time/day_volumes --day 20200601 --seismicflag 6

"""
import os
import sys
from pathlib import Path
import argparse

REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import numpy as np

try:
    from scripts.plot_triad_geometry import read_triads_header
except Exception:
    # fallback: import from repo path using module-like import
    from plot_triad_geometry import read_triads_header


def parse_stationlocs(fn):
    """Return a list of tuples (code, lat, lon) from StationLocs file. """
    res = []
    if not os.path.exists(fn):
        return res
    with open(fn, 'r') as fh:
        lines = [l.strip() for l in fh if l.strip()]
    for l in lines[1:]:
        parts = l.split()
        code = None
        lat = None
        lon = None
        # try to detect tokens: numeric tokens are coords; non-numeric token is code
        numeric_tokens = []
        for tok in parts:
            try:
                _ = float(tok)
                numeric_tokens.append(tok)
            except Exception:
                pass
        # interpret numeric tokens
        if len(numeric_tokens) >= 2:
            # heuristic: look for lat in [-90,90]
            a = float(numeric_tokens[0]); b = float(numeric_tokens[1])
            if -90 <= a <= 90 and -180 <= b <= 180:
                lat = a; lon = b
            elif -90 <= b <= 90 and -180 <= a <= 180:
                lat = b; lon = a
            elif len(numeric_tokens) >= 3:
                # maybe epoch + lat lon
                lat = float(numeric_tokens[1]); lon = float(numeric_tokens[2])
        # find a code token
        for tok in parts:
            if not tok.replace('.', '').replace('-', '').replace('e', '').replace('E', '').isdigit():
                code = tok
                break
        if lat is None or lon is None:
            # skip if we couldn't parse coords
            continue
        res.append((code, lat, lon))
    return res


def round_key(lat, lon, ndigits=6):
    return (round(float(lat), ndigits), round(float(lon), ndigits))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--project_folder', '-p', required=True)
    p.add_argument('--day', '-d', required=True)
    p.add_argument('--seismicflag', '-s', type=int, default=6)
    args = p.parse_args()

    day_folder = os.path.join(args.project_folder, args.day)
    if not os.path.isdir(day_folder):
        print('Day folder not found:', day_folder); sys.exit(1)

    tri_file = os.path.join(day_folder, f'triadsraw_{args.day}_flag{args.seismicflag}.out')
    if not os.path.exists(tri_file):
        print('triadsraw file not found:', tri_file); sys.exit(1)

    stalats, stalons, indtri = read_triads_header(tri_file)
    nsta_tri = len(stalats)
    ntri = indtri.shape[0] if indtri is not None and indtri.size>0 else 0

    print('Triads file:', tri_file)
    print('Number of stations in triads header:', nsta_tri)
    print('Number of triads:', ntri)

    # build list of tri station coords and keys
    tri_coords = []
    tri_map = {}  # key -> index
    for idx, (lat, lon) in enumerate(zip(stalats.tolist(), stalons.tolist())):
        key = round_key(lat, lon)
        tri_coords.append((lat, lon))
        tri_map[key] = idx

    sta_file = os.path.join(day_folder, f'StationLocs_{args.day}_flag{args.seismicflag}.txt')
    inv_list = parse_stationlocs(sta_file)
    print('Number of StationLocs (inventory lines):', len(inv_list))

    inv_keys = {round_key(lat, lon): code for code, lat, lon in inv_list}

    # find mapping of tri coords to codes
    # Use geodesic distance-based nearest neighbor matching to map tri coords to station codes
    tri_codes = {}
    try:
        from pyproj import Geod
        geod = Geod(ellps='WGS84')
    except Exception:
        geod = None
    used_codes = set()
    for idx, (lat, lon) in enumerate(zip(stalats.tolist(), stalons.tolist())):
        matched_code = None
        matched_key = None
        min_d = None
        for key, code in inv_keys.items():
            # key is (lat, lon)
            if geod is not None:
                az, baz, d = geod.inv(lon, lat, key[1], key[0])
            else:
                # fall back to deg difference
                dlat = (lat - key[0])
                dlon = (lon - key[1])
                d = (dlat**2 + dlon**2)**0.5
            if min_d is None or d < min_d:
                min_d = d; matched_code = code; matched_key = key
        # treat matches within ~0.5 km as the correct match
        is_match = False
        if geod is not None and min_d is not None:
            if min_d <= 500.0:  # meters
                is_match = True
        elif min_d is not None:
            if min_d <= 0.01:  # deg approx ~1 km
                is_match = True
        if is_match:
            tri_codes[idx] = (matched_code, matched_key)
            used_codes.add(matched_code)
        else:
            tri_codes[idx] = (None, (round(float(lat),6), round(float(lon),6)))

    # report tri station codes
    print('\nTriad station indices and mapped codes (index: code lat lon):')
    for idx, (code, key) in tri_codes.items():
        print(f'{idx}: {code} {key[0]:.6f} {key[1]:.6f}')

    # find missing codes in triads
    missing = []
    for key, code in inv_keys.items():
        if code not in used_codes:
            missing.append((code, key))

    if missing:
        print('\nMissing inventory stations (not present in triads file):')
        for code, key in missing:
            print(f'  {code}\t{key[0]:.6f}\t{key[1]:.6f}')
    else:
        print('\nNo missing inventory stations; triads include all inv stations for this day')

    # For missing stations, optionally compute distances to nearest tri station
    if missing:
        try:
            from pyproj import Geod
            geod = Geod(ellps='WGS84')
            print('\nNearest triad dist (km) for missing stations:')
            for code, (lat, lon) in missing:
                mind = None
                nearest = None
                for tlat, tlon in tri_coords:
                    az, baz, d = geod.inv(lon, lat, tlon, tlat)
                    if mind is None or d < mind:
                        mind = d; nearest = (tlat, tlon)
                if mind is None:
                    print(f'  {code}: no tri stations present')
                else:
                    print(f'  {code}: nearest tri station at {nearest[0]:.6f},{nearest[1]:.6f} -> {mind/1000.0:.2f} km')
        except Exception:
            pass

if __name__ == '__main__':
    main()
