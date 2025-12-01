#!/usr/bin/env python3
"""Scan SourceLocs files and optionally sanitize obviously-bad latitude/longitude values.

Usage:
  python3 scripts/repair_sourcelocs.py --data-dir /scratch2/time/day_volumes [--fix]

If --fix is provided, files containing invalid latitudes will be backed up
to <file>.orig and a sanitized copy written in their place.
"""
import argparse
import glob
import os
import shutil


def parse_and_fix_row(tokens):
    # expects standard format where Lat is token index 5 and Lon is index 6
    if len(tokens) <= 6:
        return None, None, False, False
    try:
        lat = float(tokens[5])
        lon = float(tokens[6])
    except Exception:
        return None, None, False, False

    swapped = False
    clamped = False
    if not (-90.0 <= lat <= 90.0) or not (-180.0 <= lon <= 180.0):
        # try swapping
        if (-90.0 <= lon <= 90.0) and (-180.0 <= lat <= 180.0):
            lat, lon = lon, lat
            swapped = True
            tokens[5] = f"{lat:.6f}"
            tokens[6] = f"{lon:.6f}"
        else:
            # clamp values
            lat = max(-90.0, min(90.0, lat))
            lon = max(-180.0, min(180.0, lon))
            clamped = True
            tokens[5] = f"{lat:.6f}"
            tokens[6] = f"{lon:.6f}"
    return lat, lon, swapped, clamped


def process_file(path, do_fix=False):
    changed = False
    lines = []
    with open(path, 'r') as fh:
        raw = fh.readlines()
    if not raw:
        return False, []
    header = raw[0]
    for i, line in enumerate(raw[1:], start=2):
        row = line.rstrip('\n')
        if not row.strip():
            lines.append(line); continue
        toks = row.split()
        lat = None
        try:
            lat_token = float(toks[5])
        except Exception:
            # If file uses different column layout, try to detect lat from tokens
            found = False
            for idx in [5,6,4,7,8]:
                try:
                    val = float(toks[idx])
                    if -180.0 <= val <= 180.0:
                        # Heuristic only: skip
                        pass
                except Exception:
                    continue
            lines.append(line)
            continue

        if (lat_token < -90.0) or (lat_token > 90.0):
            lat, lon, swapped, clamped = parse_and_fix_row(toks)
            if swapped or clamped:
                changed = True
                lines.append(' '.join(toks) + '\n')
            else:
                lines.append(line)
        else:
            lines.append(line)

    if do_fix and changed:
        backup = path + '.orig'
        shutil.copy2(path, backup)
        print(f"Backed up {path} -> {backup}")
        with open(path, 'w') as fh:
            fh.write(header)
            fh.writelines(lines)
    return changed, lines


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-dir', required=True)
    parser.add_argument('--fix', action='store_true', help='Fix problems in-place with a .orig backup')
    args = parser.parse_args()

    found = []
    for root, dirs, files in os.walk(args.data_dir):
        for fn in files:
            if fn.startswith('SourceLocs_') and fn.endswith('.txt'):
                fpath = os.path.join(root, fn)
                changed, _ = process_file(fpath, do_fix=args.fix)
                if changed:
                    print(f"Sanitized {fpath}")
                    found.append(fpath)

    print(f"Processed SourceLocs - sanitized count: {len(found)}")


if __name__ == '__main__':
    main()
