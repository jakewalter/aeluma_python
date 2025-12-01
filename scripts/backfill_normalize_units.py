#!/usr/bin/env python3
"""Backfill normalization of vslow units across a project tree.

This script finds files matching SourceLocs_*_flag*.txt, CoarseLocs_*_flag*.txt
and aggregated_sources_flag*.csv under a root directory and writes normalized
copies with slowness values converted to seconds-per-kilometer (s/km) when
the file appears to contain s/m values (heuristic: median(|vslow|) < 0.01).

It writes new files with suffix '_normalized' before the extension (keeps originals).

Usage: python3 scripts/backfill_normalize_units.py /scratch2/time/day_volumes
"""
import sys, os, re, csv
from pathlib import Path
import numpy as np


def normalize_aggregated_csv(fn):
    outfn = str(fn).replace('.csv', '_normalized.csv')
    with open(fn, 'r', newline='') as fh:
        reader = csv.DictReader(fh)
        rows = list(reader)
        if 'vslow' not in reader.fieldnames:
            return False, 'no_vslow'
        v = np.array([float(r['vslow']) if r.get('vslow') not in (None, '') else np.nan for r in rows], dtype=float)
        median = np.nanmedian(np.abs(v[~np.isnan(v)])) if v.size else np.nan
        converted = False
        if np.isfinite(median) and median < 0.01:
            vkm = v * 1000.0
            units = 'converted_s/m->s/km'
            converted = True
        else:
            vkm = v
            units = 's/km'
        newnames = reader.fieldnames + ['vslow_s_per_km', 'vslow_units']
        with open(outfn, 'w', newline='') as fh2:
            writer = csv.writer(fh2)
            writer.writerow(newnames)
            for r, vs in zip(rows, vkm):
                row = [r.get(n, '') for n in reader.fieldnames]
                row.append(f"{vs:.6f}" if not np.isnan(vs) else '')
                row.append(units)
                writer.writerow(row)
    return True, 'converted' if converted else 'already_s/km'


def normalize_sourcelocs_txt(fn):
    # Identify columns by header line
    outfn = str(fn).replace('.txt', '_normalized.txt')
    with open(fn, 'r') as fh:
        lines = fh.readlines()
    if not lines:
        return False, 'empty'
    header = lines[0].strip()
    # Try to find Vslow token index in header by name
    toks = re.split(r'\s+', header)
    # common names: 'Vslow' or 'Vslow(s/km)' etc. find case-insensitive
    v_idx = None
    for i, t in enumerate(toks):
        if t.lower().startswith('vslow') or t.lower().startswith('vslow('):
            v_idx = i
            break
    # If not found, try to guess common fixed column by position (some formats showed Vslow around col 11)
    if v_idx is None:
        # Token counts vary; we'll attempt a number of candidate indices
        candidate_idxs = [11, 10, 12]
        for idx in candidate_idxs:
            if len(toks) > idx:
                v_idx = idx
                break
    # If still not found, fail
    if v_idx is None:
        return False, 'no_vslow_header'

    # Parse data rows while preserving formatting. We'll try to read numeric vslow in column v_idx.
    rows = []
    vvals = []
    for r in lines[1:]:
        if not r.strip():
            rows.append(r)
            continue
        vals = re.split(r'\s+', r.strip())
        # pad if short
        if len(vals) <= v_idx:
            rows.append(r)
            continue
        try:
            v = float(vals[v_idx])
        except Exception:
            # fallback: try last column
            try:
                v = float(vals[-1])
            except Exception:
                v = float('nan')
        vvals.append(v)
        rows.append(vals)

    v = np.array(vvals, dtype=float) if vvals else np.array([])
    if v.size == 0:
        return False, 'no_numeric_vslow'

    median = np.nanmedian(np.abs(v[~np.isnan(v)]))
    converted = False
    if np.isfinite(median) and median < 0.01:
        # convert all numeric values in column by *1000
        for i, vals in enumerate(rows):
            if not isinstance(vals, list):
                continue
            try:
                v_raw = float(vals[v_idx])
                vals[v_idx] = f"{(v_raw * 1000.0):.6f}"
            except Exception:
                continue
        converted = True
    else:
        # No conversion needed, but still write normalized copy with same content
        pass

    # Write out normalized file preserving header and spacing as best we can
    with open(outfn, 'w') as fh2:
        fh2.write(header + '\n')
        for row in rows:
            if isinstance(row, str):
                fh2.write(row)
            elif isinstance(row, list):
                fh2.write(' '.join(map(str, row)) + '\n')
            else:
                fh2.write(str(row) + '\n')

    return True, 'converted' if converted else 'already_s/km'


def walk_and_normalize(root):
    rootp = Path(root)
    stats = {'csv':0, 'csv_conv':0, 'txt':0, 'txt_conv':0}
    # process CSVs first
    for csvf in rootp.rglob('aggregated_sources_flag*.csv'):
        ok, reason = normalize_aggregated_csv(str(csvf))
        stats['csv'] += 1
        if ok and reason=='converted':
            stats['csv_conv'] += 1
        print(f'CSV {csvf.name} -> {reason}')

    # process SourceLocs / CoarseLocs
    for txtf in rootp.rglob('SourceLocs_*_flag*.txt'):
        ok, reason = normalize_sourcelocs_txt(str(txtf))
        stats['txt'] += 1
        if ok and reason=='converted':
            stats['txt_conv'] += 1
        print(f'SourceLocs {txtf.name} -> {reason}')
    for txtf in rootp.rglob('CoarseLocs_*_flag*.txt'):
        ok, reason = normalize_sourcelocs_txt(str(txtf))
        stats['txt'] += 1
        if ok and reason=='converted':
            stats['txt_conv'] += 1
        print(f'CoarseLocs {txtf.name} -> {reason}')

    return stats


def main():
    if len(sys.argv) < 2:
        print('Usage: backfill_normalize_units.py <root_project_folder>')
        return
    root = sys.argv[1]
    stats = walk_and_normalize(root)
    print('\nSummary:', stats)


if __name__ == '__main__':
    main()
