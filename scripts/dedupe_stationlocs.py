#!/usr/bin/env python3
"""Deduplicate StationLocs files by coordinate proximity.

Usage:
  python3 scripts/dedupe_stationlocs.py --file /path/to/StationLocs_YYYYMMDD_flagN.txt --tol_m 100 --out /path/to/out.txt

By default writes a deduped file with suffix `_dedup.txt` next to the input.
"""
import argparse
import math
import os
import sys


def haversine_m(lat1, lon1, lat2, lon2):
    # returns distance in meters between points
    R = 6371000.0
    phi1 = math.radians(lat1); phi2 = math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi/2.0)**2 + math.cos(phi1)*math.cos(phi2)*math.sin(dlambda/2.0)**2
    c = 2*math.atan2(math.sqrt(a), math.sqrt(1-a))
    return R * c


def parse_stationlocs(filepath):
    # returns (header, records) where records are (code, lat, lon, raw_line)
    with open(filepath, 'r') as fh:
        lines = [l.rstrip('\n') for l in fh if l.strip()]
    if not lines:
        raise ValueError('Empty StationLocs file')
    header = lines[0]
    recs = []
    for l in lines[1:]:
        parts = l.split()
        lat=None; lon=None; code=None
        # first check code lat lon (code must be non-numeric)
        if len(parts) >= 3 and not parts[0].replace('.','').replace('-','').isdigit():
            code = parts[0]
            try:
                lat = float(parts[1]); lon = float(parts[2])
            except Exception:
                lat=None; lon=None
        # try numeric first (lon lat)
        if lat is None or lon is None:
            try:
                f0 = float(parts[0]); f1 = float(parts[1])
                # treat as lon lat
                lon = f0; lat = f1
                # code: find first non-numeric token
                code = None
                for tok in parts[2:]:
                    if not tok.replace('.', '').replace('-', '').isdigit():
                        code = tok; break
            except Exception:
                lat=None; lon=None
        # fallback: try find first two floats anywhere
        if lat is None or lon is None:
            floats = []
            for tok in parts:
                try:
                    floats.append(float(tok))
                except Exception:
                    pass
            if len(floats) >= 2:
                lon = floats[0]; lat = floats[1]
            # code fallback: first non-numeric
            if code is None:
                for tok in parts:
                    if not tok.replace('.', '').replace('-', '').isdigit():
                        code = tok; break
        if lat is None or lon is None:
            continue
        recs.append((code, float(lat), float(lon), l))
    return header, recs


def dedupe_records(recs, tol_m=100.0):
    # returns (kept_recs, groups) where groups is list of lists of rec indices merged
    kept = []
    groups = []
    for idx, (code, lat, lon, raw) in enumerate(recs):
        found_group = None
        for gi, grp in enumerate(groups):
            # compare to representative of group (first member)
            r_idx = grp[0]
            _, r_lat, r_lon, _ = recs[r_idx]
            d = haversine_m(lat, lon, r_lat, r_lon)
            if d <= tol_m:
                groups[gi].append(idx)
                found_group = gi
                break
        if found_group is None:
            groups.append([idx])
    # now build kept records using first member from each group
    kept_recs = [recs[g[0]] for g in groups]
    return kept_recs, groups


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--file', required=True, help='StationLocs file')
    parser.add_argument('--tol_m', type=float, default=100.0, help='Merge threshold meters')
    parser.add_argument('--out', help='Output file path (default add _dedup suffix)')
    parser.add_argument('--inplace', action='store_true', help='Overwrite original file')
    parser.add_argument('--dryrun', action='store_true', help='Only print summary of duplicates, do not write file')
    args = parser.parse_args()
    if not os.path.exists(args.file):
        print('File not found', args.file); sys.exit(2)
    header, recs = parse_stationlocs(args.file)
    print('Parsed', len(recs), 'station records from', args.file)
    kept, groups = dedupe_records(recs, tol_m=args.tol_m)
    print('Found', len(groups), 'unique stations after merging within', args.tol_m, 'm')
    if len(groups) < len(recs):
        print('Duplicates detected. Groups (index in original list):')
        for g in groups:
            if len(g) > 1:
                print('  Group:', g, ' -> codes:', ','.join([recs[i][0] for i in g]))
    else:
        print('No duplicates detected')
    if args.dryrun:
        return
    outpath = args.out if args.out else args.file.replace('.txt', '_dedup.txt')
    if args.inplace:
        outpath = args.file
    with open(outpath, 'w') as fh:
        fh.write(header + '\n')
        for code, lat, lon, raw in kept:
            # Use original raw line if it contains both code and lat lon; otherwise format ourselves
            parts = raw.split()
            if len(parts) >= 3 and (not parts[0].replace('.','').replace('-','').isdigit()):
                # code lat lon present format
                fh.write(raw + '\n')
            else:
                # format as code lat lon
                fh.write(f"{code} {lat:.6f} {lon:.6f}\n")
    print('Wrote deduped file to', outpath)


if __name__ == '__main__':
    main()
