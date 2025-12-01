#!/usr/bin/env python3
"""Generate triadsraw binary files from XML station inventories (no waveform data).

This creates minimal `triadsraw_<date>_flag<flag>.out` files by:
 - reading station locations from XML files in the date folder
 - running `lib.maketriads` to form triad indices
 - optionally sanitizing triads
 - writing a binary triadsraw with placeholder time vector and zeroed matrices

Use when real triads couldn't be written due to missing waveforms but you want
the synthetic triad-based tools to run.

Example:
  python3 scripts/generate_triads_from_xml.py --project_folder /scratch2/time/day_volumes --dates 20191229,20211225,20211226 --flag 5
"""
import os
import sys
import argparse
import numpy as np
import struct

proj_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if proj_root not in sys.path:
    sys.path.insert(0, proj_root)

def read_stations_from_xml(daypath):
    try:
        from obspy import read_inventory
    except Exception:
        raise RuntimeError('obspy is required to parse XML inventories')
    xmls = [os.path.join(daypath, f) for f in os.listdir(daypath) if f.endswith('.xml')]
    if not xmls:
        return np.array([]), np.array([])
    lats = []
    lons = []
    for xf in xmls:
        try:
            inv = read_inventory(xf)
            for net in inv:
                for sta in net:
                    lats.append(sta.latitude)
                    lons.append(sta.longitude)
        except Exception as e:
            print('WARN: failed to parse', xf, e)
    return np.array(lats), np.array(lons)

def write_triadsraw(path, date_str, flag, stalats, stalons, indtri, fband=(0.08,0.5)):
    nsta = len(stalats)
    ntri = indtri.shape[0]
    mwin = 1
    tt = np.array([0.0], dtype=np.float32)
    # Create zero-matrices for the 8 detection matrices
    mats = [np.zeros((ntri, mwin), dtype=np.float32) for _ in range(8)]

    out_file = os.path.join(path, f'triadsraw_{date_str}_flag{flag}.out')
    with open(out_file, 'wb') as fh:
        fh.write(struct.pack('f', float(nsta)))
        fh.write(np.array(stalats, dtype=np.float32).tobytes())
        fh.write(np.array(stalons, dtype=np.float32).tobytes())
        fh.write(struct.pack('f', float(ntri)))
        # Write indices as int32 in Fortran order (MATLAB-like layout)
        tri_bytes = np.asarray(indtri, dtype=np.int32).tobytes(order='F')
        fh.write(tri_bytes)
        fh.write(np.array(fband, dtype=np.float32).tobytes())
        fh.write(struct.pack('f', float(mwin)))
        fh.write(np.array(tt, dtype=np.float32).tobytes())
        for mat in mats:
            fh.write(np.array(mat, dtype=np.float32).tobytes())
    print('Wrote triads file:', out_file)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--project_folder', required=True)
    parser.add_argument('--dates', required=True, help='Comma-separated YYYYMMDD dates')
    parser.add_argument('--flag', type=int, default=5)
    parser.add_argument('--min_triads', type=int, default=1, help='Minimum triads required to write file')
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args()

    dates = [d.strip() for d in args.dates.split(',')]
    for date in dates:
        daypath = os.path.join(args.project_folder, date)
        if not os.path.isdir(daypath):
            print('SKIP: no folder for', date)
            continue
        out_file = os.path.join(daypath, f'triadsraw_{date}_flag{args.flag}.out')
        if os.path.exists(out_file) and not args.overwrite:
            print('SKIP: triads file already exists for', date)
            continue

        stalats, stalons = read_stations_from_xml(daypath)
        if stalats.size < 3:
            print('SKIP: insufficient stations in XML for', date)
            continue
        try:
            from lib.maketriads import maketriads
        except Exception as e:
            print('ERROR: could not import maketriads:', e); return

        ntri, indtri = maketriads(stalons, stalats, 1, 15, 150, 1000, 2)
        if ntri <= 0:
            print('SKIP: maketriads produced', ntri, 'triads for', date)
            continue

        # optional sanitize
        try:
            from lib.sanitize_triads import sanitize_triads
            indtri_s, report = sanitize_triads(indtri, len(stalats), stalats, stalons, min_area_m2=0.0)
            if indtri_s.shape[0] >= args.min_triads:
                indtri = indtri_s
                ntri = indtri.shape[0]
        except Exception:
            pass

        write_triadsraw(daypath, date, args.flag, stalats, stalons, indtri)


if __name__ == '__main__':
    main()
