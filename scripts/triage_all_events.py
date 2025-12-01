#!/usr/bin/env python3
"""Triage SourceLocs files under a project folder and flag under-constrained events.

Output: triage_flag{N}_summary.csv written to project_folder with one row per flagged event.

Heuristics used to flag an event as under-constrained:
 - EMajAx is NaN or <= 0
 - EMajAx / EMinAx > 6 (highly elongated uncertainty -> poor range)
 - EMajAx > 200 km (very large uncertainty)
 - vslow <= 0 or NaN (bad slowness)
 - nTri (if present in SourceLocs row) < 3

Adjust these heuristics as needed.
"""
import argparse
import os
import glob
import numpy as np
import csv


def find_day_folders(project_folder):
    res = []
    for it in os.listdir(project_folder):
        p = os.path.join(project_folder, it)
        if os.path.isdir(p) and it.isdigit() and len(it) == 8:
            res.append(p)
    return sorted(res)


def parse_sourcelocs_file(path):
    # return list of dicts
    out = []
    with open(path) as fh:
        lines = [l.rstrip('\n') for l in fh if l.strip()]
    if not lines:
        return out
    header = lines[0].split()
    # We'll rely on column positions used across the project; if a file differs we try to be permissive.
    for line in lines[1:]:
        toks = line.split()
        if len(toks) < 7:
            continue
        # columns are historically: epochID, date, HH, MM, SS, Lat, Lon, EMinAx, EMajAx, ElAngl, Azfit, Vslow, VslowErr, ... nTri etc
        try:
            epoch = int(toks[0])
        except Exception:
            epoch = None
        try:
            lat = float(toks[5]); lon = float(toks[6])
        except Exception:
            lat = np.nan; lon = np.nan
        try:
            emin = float(toks[7])
        except Exception:
            emin = np.nan
        try:
            emax = float(toks[8])
        except Exception:
            emax = np.nan
        try:
            elang = float(toks[9])
        except Exception:
            elang = np.nan
        try:
            azfit = float(toks[10])
        except Exception:
            azfit = np.nan
        try:
            vslow = float(toks[11])
        except Exception:
            vslow = np.nan
        # attempt to capture nTri and nSta if they exist later in the line
        nTri = None; nSta = None; quality = None
        try:
            # try a few likely offsets
            if len(toks) > 15:
                quality = float(toks[15])
            if len(toks) > 17:
                nTri = int(toks[16])
                nSta = int(toks[17])
        except Exception:
            # ignore parsing problems
            pass

        out.append({'epoch': epoch, 'lat': lat, 'lon': lon, 'emin': emin, 'emax': emax, 'elang': elang, 'azfit': azfit, 'vslow': vslow, 'nTri': nTri, 'nSta': nSta, 'quality': quality})
    return out


def triage(project_folder, seismicflag, out_csv):
    days = find_day_folders(project_folder)
    flagged = []
    total_events = 0
    for df in days:
        pattern = os.path.join(df, f'SourceLocs_*_flag{seismicflag}.txt')
        for fn in glob.glob(pattern):
            events = parse_sourcelocs_file(fn)
            for ev in events:
                total_events += 1
                emax = ev['emax']
                emin = ev['emin']
                vslow = ev['vslow']
                nTri = ev['nTri']
                bad = False
                reasons = []
                if not np.isfinite(emax) or emax <= 0:
                    bad = True; reasons.append('EMaj invalid')
                if np.isfinite(emin) and np.isfinite(emax) and emin > 0:
                    if emax / emin > 6.0:
                        bad = True; reasons.append('EMaj/EMin > 6')
                if np.isfinite(emax) and emax > 200.0:
                    bad = True; reasons.append('EMaj > 200 km')
                if not np.isfinite(vslow) or vslow <= 0:
                    bad = True; reasons.append('vslow invalid')
                if nTri is not None and nTri < 3:
                    bad = True; reasons.append('nTri < 3')

                if bad:
                    flagged.append({'source_file': os.path.basename(fn), 'epoch': ev['epoch'], 'lat': ev['lat'], 'lon': ev['lon'], 'EMin': ev['emin'], 'EMaj': ev['emax'], 'vslow': ev['vslow'], 'nTri': ev['nTri'], 'nSta': ev['nSta'], 'quality': ev['quality'], 'reasons': ';'.join(reasons)})

    # write CSV
    with open(out_csv, 'w', newline='') as csvf:
        fieldnames = ['source_file', 'epoch', 'lat', 'lon', 'EMin', 'EMaj', 'vslow', 'nTri', 'nSta', 'quality', 'reasons']
        writer = csv.DictWriter(csvf, fieldnames=fieldnames)
        writer.writeheader()
        for r in flagged:
            writer.writerow(r)

    print(f'Triage complete. Scanned {total_events} events, flagged {len(flagged)} events. Results written to {out_csv}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--project_folder', required=True)
    parser.add_argument('--seismicflag', type=int, default=5)
    parser.add_argument('--out', default=None)
    args = parser.parse_args()
    out = args.out if args.out else os.path.join(args.project_folder, f'triage_flag{args.seismicflag}_summary.csv')
    triage(args.project_folder, args.seismicflag, out)


if __name__ == '__main__':
    import argparse
    main()
