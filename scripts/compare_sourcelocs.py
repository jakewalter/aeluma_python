#!/usr/bin/env python3
"""Compare two SourceLocs text files and show differences by row and column.

This script is intended as a quick reproducibility checker for SourceLocs files
(e.g. 'SourceLocs_20210309_flag5.txt' vs a backup generated earlier).

Usage:
    python scripts/compare_sourcelocs.py <fileA> <fileB>

It will parse the files (skipping header lines) and compare numeric fields and
report any rows with mismatches. It attempts to match events by event ID
(epoch time) and to also match in case events are re-ordered.
"""
import sys
import numpy as np


def read_sourcelocs(path):
    rows = []
    with open(path, 'r') as f:
        for line in f:
            line_strip = line.strip()
            if not line_strip:
                continue
            if line_strip.startswith('ID') or line_strip.startswith('Year') or line_strip.startswith('Date'):
                continue
            parts = line_strip.split()
            # The standard output has at least 15 columns per event: see AELUMA_driver2
            if len(parts) < 14:
                continue
            try:
                epoch = int(parts[0])
            except Exception:
                # If first column is not numeric, skip
                continue
            # Keep key numeric columns: lat, lon, EMinAx (8), EMajAx (9), ElAng (10), Azfit (11), Vslow (12), nTri, nSta
            d = {
                'epoch': epoch,
                'year': int(parts[1]),
                'jday_or_date': parts[2],
                'hour': int(parts[3]),
                'minute': int(parts[4]),
                'second': float(parts[5]),
                'lat': float(parts[6]),
                'lon': float(parts[7]),
                'emin': float(parts[8]),
                'emaj': float(parts[9]),
                'elang': float(parts[10]),
                'azfit': float(parts[11]),
                'vslow': float(parts[12]),
                'nTri': int(parts[13]) if len(parts) > 13 else None,
                'nSta': int(parts[14]) if len(parts) > 14 else None,
            }
            rows.append(d)
    return rows


def compare_sourcelocs(a_rows, b_rows, tol=1e-4):
    # Build dict by epoch for quick match
    amin = {r['epoch']: r for r in a_rows}
    bmin = {r['epoch']: r for r in b_rows}

    all_epochs = sorted(set(amin.keys()) | set(bmin.keys()))
    diffs = []
    for epoch in all_epochs:
        a = amin.get(epoch)
        b = bmin.get(epoch)
        if a is None or b is None:
            diffs.append((epoch, 'MISSING', a is None, b is None))
            continue
        # Compare numeric fields
        for key in ['lat', 'lon', 'emin', 'emaj', 'elang', 'azfit', 'vslow', 'nTri', 'nSta']:
            av = a.get(key)
            bv = b.get(key)
            if av is None or bv is None:
                if av != bv:
                    diffs.append((epoch, f'FIELD_MISSING_{key}', av, bv))
            else:
                if isinstance(av, float) or isinstance(bv, float):
                    if abs(av - bv) > tol * max(1, abs(av), abs(bv)):
                        diffs.append((epoch, key, av, bv))
                else:
                    if av != bv:
                        diffs.append((epoch, key, av, bv))
    return diffs


if __name__ == '__main__':
    if len(sys.argv) != 3:
        print('Usage: compare_sourcelocs.py <fileA> <fileB>')
        sys.exit(2)

    a = sys.argv[1]
    b = sys.argv[2]
    a_rows = read_sourcelocs(a)
    b_rows = read_sourcelocs(b)
    diffs = compare_sourcelocs(a_rows, b_rows)
    print(f'File A: {a}, events: {len(a_rows)}')
    print(f'File B: {b}, events: {len(b_rows)}')
    if not diffs:
        print('\nNo differences found: SourceLocs are identical within tolerances')
        sys.exit(0)
    print('\nDifferences found:')
    for d in diffs[:50]:
        print(d)
    print('\nTotal differences:', len(diffs))
    sys.exit(1)
