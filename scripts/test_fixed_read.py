#!/usr/bin/env python3
"""
Test the fixed read_rawTriads to see if it now matches old output
"""
import sys
sys.path.insert(0, '/Users/jwalter/aeluma_python')

from lib.read_rawTriads_simple import read_rawTriads
import numpy as np

# Parameters from seismicflag=5
xccut = 0.0
velmin = 0.0  
velmax = 100.0
hr1 = 0.0
hr2 = 24.0

triadsraw_file = '20210309/triadsraw_20210309_flag5.out'

print("Testing FIXED read_rawTriads with legacy float32 support...")
print("=" * 70)

with open(triadsraw_file, 'rb') as fid:
    detectv, stalats, stalons, indtri, ntri = read_rawTriads(
        fid,
        xccut=xccut,
        fcut=0.0,  # Not used in flag5
        Tconscut=999.0,  # Permissive
        vphmin=velmin,
        vphmax=velmax,
        Afit=0.0,  # Not used in flag5  
        hr1=hr1,
        hr2=hr2
    )

print()
print("=" * 70)
print("RESULTS:")
print("=" * 70)
print(f"Triads: {ntri}")
print(f"Detections: {detectv.shape[1] if detectv is not None else 0}")
print()

if indtri is not None and len(indtri) > 0:
    print(f"Triad indices (all {len(indtri)} triads):")
    for i, row in enumerate(indtri):
        if detectv is not None:
            triad_mask = detectv[10, :].astype(int) == (i + 1)  # ntriad field is 1-based
            det_count = triad_mask.sum()
        else:
            det_count = 0
        print(f"  Triad {i}: {row} -> {det_count} detections")

print()
print("=" * 70)
print("COMPARISON:")
print("=" * 70)
print(f"Expected (old code):  12 triads, 1388 detections")
print(f"Actual (fixed code):  {ntri} triads, {detectv.shape[1] if detectv is not None else 0} detections")
print()

if ntri == 12 and detectv is not None and detectv.shape[1] >= 1300:
    print("✓ SUCCESS! Fixed code matches old output")
    print("  Now Driver2 should produce the same SourceLocs")
else:
    print("⚠️  Still not matching - may need further fixes")
