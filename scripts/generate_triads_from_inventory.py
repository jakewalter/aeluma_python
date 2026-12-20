#!/usr/bin/env python3
"""Generate triads from StationLocs and write minimal triadsraw binary files.

This script will read `StationLocs_{DAY}_flag{N}.txt` for each day in a project
folder, run `lib.maketriads` to produce triad index triples, and write a small
triadsraw-like binary file named `triads_generated_{DAY}_flag{N}.out`.

The generated file is minimal: it contains nsta, stalats, stalons, ntri, and
tri indices (int32, 1-based, Fortran order). We also write a placeholder
fband (two zeros) for format compatibility.

This is intended for plotting/inspection and won't affect the detection triads
binary written by AELUMA_driver1/2.

Example:
  python3 scripts/generate_triads_from_inventory.py --project_folder /scratch2/time/day_volumes --seismicflag 6 --days 20200601 --rmin 5

"""
import os
import sys
import argparse
from pathlib import Path
import numpy as np

# Ensure repository root is on sys.path so we can import lib.maketriads and lib.distmatrix
REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

try:
    from lib.maketriads import maketriads
    from lib.distmatrix import distmatrix
    from lib.triad_io import write_indtri_to_fileobj
except Exception:
    maketriads = None
    distmatrix = None
    write_indtri_to_fileobj = None


def get_day_folders(project_folder, days=None):
    days_list = []
    for item in os.listdir(project_folder):
        path = os.path.join(project_folder, item)
        if os.path.isdir(path) and item.isdigit() and len(item) == 8:
            if days is None or item in days:
                days_list.append(path)
    return sorted(days_list)


def parse_stationlocs(fn):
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
                pass
        # Try numeric-first format (lon lat ...)
        if lat is None or lon is None:
            try:
                f0 = float(toks[0]); f1 = float(toks[1])
                if abs(f0) > 1e5 and len(toks) >= 3:
                    lat = float(toks[1]); lon = float(toks[2])
                else:
                    lon = f0; lat = f1
            except Exception:
                # skip if we can't parse numbers
                continue
        coords.append((float(lat), float(lon)))
    return coords


def cull_stations_by_rmin(lat_arr, lon_arr, rmin):
    # iterative culling similar to plot_triad_geometry.generate_triads_from_stationlocs
    if distmatrix is None:
        raise RuntimeError('lib.distmatrix is required for station culling but not available')
    nstat = len(lat_arr)
    if nstat <= 3:
        return lat_arr, lon_arr
    dm, dmin, dmin2, dmin3 = distmatrix(lat_arr, lon_arr)
    mindist = np.min((dmin + dmin2) / 2.0) if len(dmin) > 0 else 1e9
    stas_idx = list(range(nstat))
    while mindist < rmin and len(stas_idx) > 3:
        ii = int(np.argmin((dmin + dmin2) / 2.0))
        stas_idx.pop(ii)
        lat_arr = lat_arr[stas_idx]
        lon_arr = lon_arr[stas_idx]
        if len(lat_arr) <= 3:
            break
        dm, dmin, dmin2, dmin3 = distmatrix(lat_arr, lon_arr)
        mindist = np.min((dmin + dmin2) / 2.0)
    return lat_arr, lon_arr


def generate_triads_from_stationlocs_for_day(day_folder, seismicflag=6, rmin=5, icl=1, minang=15, maxang=150, rmax=1000, icase=2):
    if maketriads is None or distmatrix is None:
        raise RuntimeError('lib.maketriads and lib.distmatrix are required but could not be imported')
    day = os.path.basename(day_folder)
    fn = os.path.join(day_folder, f'StationLocs_{day}_flag{seismicflag}.txt')
    if not os.path.exists(fn):
        raise FileNotFoundError(f'StationLocs file not found: {fn}')
    coords = parse_stationlocs(fn)
    if not coords:
        raise ValueError('No station coordinates parsed from StationLocs file')
    # dedup
    seen = set(); uniq = []
    for lat, lon in coords:
        key = (round(lat, 6), round(lon, 6))
        if key in seen:
            continue
        seen.add(key)
        uniq.append((lat, lon))
    lat_arr = np.array([p[0] for p in uniq])
    lon_arr = np.array([p[1] for p in uniq])
    # cull by rmin to match driver behavior
    lat_arr, lon_arr = cull_stations_by_rmin(lat_arr, lon_arr, rmin)
    # call maketriads
    ntri, indtri = maketriads(lon_arr, lat_arr, icl, minang, maxang, rmax, icase)
    return lat_arr, lon_arr, indtri


def write_minimal_triadsraw(output_path, stalats, stalons, indtri, seismicflag=6):
    # Write a minimal triadsraw-like file containing nsta, stalats, stalons, ntri, indtri, and a placeholder fband
    # int tri indices must be written as 1-based int32 Fortran-order to be compatible with MATLAB style
    import struct
    with open(output_path, 'wb') as fh:
        nsta = len(stalats)
        # write nsta as float32
        fh.write(struct.pack('f', float(nsta)))
        fh.write(np.array(stalats, dtype=np.float32).tobytes())
        fh.write(np.array(stalons, dtype=np.float32).tobytes())
        ntri_write = int(indtri.shape[0]) if indtri is not None else 0
        fh.write(struct.pack('f', float(ntri_write)))
        if ntri_write > 0:
            # use helper if available
            if write_indtri_to_fileobj is not None:
                write_indtri_to_fileobj(fh, indtri, one_based=True, dtype=np.int32, order='F')
            else:
                # fallback: write as float32 1-based crash or cast
                fh.write(np.array(indtri + 1, dtype=np.float32).tobytes(order='F'))
        # write placeholder fband (two floats)
        fh.write(np.array([0.0, 0.0], dtype=np.float32).tobytes())


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--project_folder', '-p', required=True)
    p.add_argument('--seismicflag', '-s', type=int, default=6)
    p.add_argument('--days', nargs='*', default=None, help='List of YYYYMMDD days to process (default: all)')
    p.add_argument('--rmin', type=float, default=5.0, help='Minimum pairwise station distance (km) used for station culling')
    p.add_argument('--rmax', type=float, default=1000.0, help='rmax passed to maketriads')
    p.add_argument('--icl', type=int, default=1)
    p.add_argument('--minang', type=float, default=15)
    p.add_argument('--maxang', type=float, default=150)
    p.add_argument('--icase', type=int, default=2)
    p.add_argument('--output_prefix', default='triads_generated', help='Output file name prefix (default triads_generated)')
    p.add_argument('--overwrite', action='store_true')

    args = p.parse_args()
    day_folders = get_day_folders(args.project_folder, days=args.days)
    if not day_folders:
        print('No day folders found under', args.project_folder); sys.exit(1)
    for df in day_folders:
        day = os.path.basename(df)
        try:
            stalats, stalons, indtri = generate_triads_from_stationlocs_for_day(df, seismicflag=args.seismicflag, rmin=args.rmin, icl=args.icl, minang=args.minang, maxang=args.maxang, rmax=args.rmax, icase=args.icase)
        except Exception as e:
            print('WARN: could not generate triads for', day, ':', e)
            continue
        outfile = os.path.join(df, f'{args.output_prefix}_{day}_flag{args.seismicflag}.out')
        if os.path.exists(outfile) and not args.overwrite:
            print('Skipping (exists):', outfile)
            continue
        try:
            write_minimal_triadsraw(outfile, stalats, stalons, indtri, seismicflag=args.seismicflag)
            print('Wrote:', outfile, 'nsta=', len(stalats), 'ntri=', indtri.shape[0])
        except Exception as e:
            print('ERROR writing triads file for', day, ':', e)

if __name__ == '__main__':
    main()
