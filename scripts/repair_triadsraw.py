#!/usr/bin/env python3
"""Repair triadsraw binary by sanitizing triad indices and corresponding matrix rows.

Usage:
    python scripts/repair_triadsraw.py <triadsraw_file> [--min-area-m2 1.0] [--overwrite]

This script reads the binary file, removes degenerate/duplicate triads and small-area triads (optional),
and writes a sanitized copy. The original triad indices are also backed up as a numpy file.
"""
import argparse
import os
import sys
import struct
import numpy as np

# Ensure repo root is on path to import lib
repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)

def read_triadsraw(fname):
    with open(fname, 'rb') as fid:
        nsta = int(struct.unpack('f', fid.read(4))[0])
        stalats = np.frombuffer(fid.read(int(nsta) * 4), dtype=np.float32)
        stalons = np.frombuffer(fid.read(int(nsta) * 4), dtype=np.float32)
        ntri = int(struct.unpack('f', fid.read(4))[0])
        # Read triad block robustly (try float32 and int32 parsing with endianness fallbacks)
        tri_block_pos = fid.tell()
        def _read_floats(count):
            fid.seek(tri_block_pos)
            data = fid.read(count * 4)
            if len(data) != count * 4:
                raise IOError('Unexpected EOF for float32 triad block')
            return np.frombuffer(data, dtype=np.float32)
        def _read_ints(count):
            fid.seek(tri_block_pos)
            data = fid.read(count * 4)
            if len(data) != count * 4:
                raise IOError('Unexpected EOF for int32 triad block')
            return np.frombuffer(data, dtype=np.int32)
        tri_indices_int = None
        try:
            tri_try = _read_floats(ntri * 3)
            tri_try_int = tri_try.astype(int)
            # Validate float candidate: values are integral and within range
            diffs = np.abs(tri_try - tri_try_int)
            if tri_try_int.size == ntri * 3 and np.all(diffs < 1e-6) and (np.min(tri_try_int) >= 0 and np.max(tri_try_int) < nsta or (np.min(tri_try_int) >= 1 and np.max(tri_try_int) <= nsta)):
                tri_indices_int = tri_try_int.reshape(-1, 3)
            else:
                tri_indices_int = None
        except Exception:
            tri_indices_int = None
        if tri_indices_int is None:
            try:
                tri_try_int2 = _read_ints(ntri * 3)
                tri_indices_int = tri_try_int2.reshape(-1, 3)
            except Exception:
                tri_indices_int = None
        if tri_indices_int is None:
            raise IOError('Failed to read triad index block as float32 or int32')
        if np.min(tri_indices_int) >= 1 and np.max(tri_indices_int) <= nsta:
            tri_indices_int = tri_indices_int - 1
        fband = np.frombuffer(fid.read(8), dtype=np.float32)
        mwin = int(struct.unpack('f', fid.read(4))[0])
        tt = np.frombuffer(fid.read(int(mwin) * 4), dtype=np.float32)
        mats = []
        for i in range(8):
            mat = np.frombuffer(fid.read(int(ntri) * int(mwin) * 4), dtype=np.float32).reshape(int(ntri), int(mwin))
            mats.append(mat)
        return nsta, stalats, stalons, ntri, tri_indices_int, fband, mwin, tt, mats

def write_triadsraw(fname, nsta, stalats, stalons, indtri, fband, mwin, tt, mats):
    with open(fname, 'wb') as fid:
        fid.write(struct.pack('f', float(nsta)))
        fid.write(np.array(stalats, dtype=np.float32).tobytes())
        fid.write(np.array(stalons, dtype=np.float32).tobytes())
        fid.write(struct.pack('f', float(indtri.shape[0])))
        # Write indices in Fortran order to preserve original MATLAB-style layout
        tri_bytes = np.asarray(indtri, dtype=np.int32).tobytes(order='F')
        fid.write(tri_bytes)
        fid.write(np.array(fband, dtype=np.float32).tobytes())
        fid.write(struct.pack('f', float(mwin)))
        fid.write(np.array(tt, dtype=np.float32).tobytes())
        for mat in mats:
            fid.write(np.array(mat, dtype=np.float32).tobytes())

def main():
    parser = argparse.ArgumentParser(description='Sanitize triadsraw binary file')
    parser.add_argument('file', help='triadsraw binary file to repair')
    parser.add_argument('--min-area-m2', type=float, default=0.0, help='Minimum triangle area (m^2) to keep')
    parser.add_argument('--overwrite', action='store_true', help='Overwrite original file with sanitized version')
    args = parser.parse_args()

    if not os.path.exists(args.file):
        print(f"ERROR: File not found: {args.file}")
        sys.exit(1)
    nsta, stalats, stalons, ntri, tri_indices_int, fband, mwin, tt, mats = read_triadsraw(args.file)
    # Import sanitize function
    try:
        from lib.sanitize_triads import sanitize_triads
    except Exception as e:
        print(f"ERROR: sanitize_triads not available: {e}")
        sys.exit(1)

    sanitized, report = sanitize_triads(tri_indices_int, nsta, stalats, stalons, min_area_m2=args.min_area_m2)
    print(f"Sanitization report: {report}")
    if sanitized.shape[0] == ntri:
        print("No change needed; file already sanitized")
        sys.exit(0)

    # Save original triads backup
    backup_indices = args.file + '.orig_indtri.npy'
    np.save(backup_indices, tri_indices_int)
    print(f"Saved original triad indices to {backup_indices}")

    # Keep matrices rows corresponding to kept original indices (report['kept_rows'])
    kept_rows = report.get('kept_rows', [])
    if len(kept_rows) == 0 and sanitized.shape[0] > 0:
        # Fall back: recompute kept rows via membership test
        sanitized_sorted = np.sort(sanitized, axis=1)
        orig_sorted = np.sort(tri_indices_int, axis=1)
        kept_rows = [i for i, row in enumerate(orig_sorted) if np.any(np.all(sanitized_sorted == row, axis=1))]

    mats_sanitized = [np.array(mat)[kept_rows, :] for mat in mats]

    # Write new file
    if args.overwrite:
        out_file = args.file
    else:
        out_file = args.file.replace('.out', '.sanitized.out')
    write_triadsraw(out_file, nsta, stalats, stalons, sanitized, fband, mwin, tt, mats_sanitized)
    print(f"Wrote sanitized file: {out_file}")

if __name__ == '__main__':
    main()
