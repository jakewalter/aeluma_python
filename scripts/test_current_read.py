#!/usr/bin/env python3
"""
Quick test: What does read_rawTriads return NOW with the sanitized code?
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

print("Testing current read_rawTriads with sanitized triad code...")
print("=" * 70)
print(f"File: {triadsraw_file}")
print(f"Parameters: xccut={xccut}, velmin={velmin}, velmax={velmax}")
print()

# Read with current code
detectv, ntri, nsta, indtri, stalats, stalons = read_rawTriads(
    triadsraw_file,
    xccut=xccut,
    vphmin=velmin,
    vphmax=velmax,
    hr1=hr1,
    hr2=hr2
)

print(f"Results from current (sanitized) read_rawTriads:")
print(f"  Triads: {ntri}")
print(f"  Stations: {nsta}")
print(f"  Detections: {detectv.shape[1] if detectv is not None else 0}")
print()

if indtri is not None and len(indtri) > 0:
    print(f"Triad indices (first {min(10, len(indtri))} triads):")
    for i, row in enumerate(indtri[:10]):
        triad_mask = detectv[0, :].astype(int) == i
        det_count = triad_mask.sum()
        print(f"  Triad {i}: {row} -> {det_count} detections")
    print()

print(f"Expected from SourceLocs: 1369 detections (1291 + 78) forming 2 events")
print(f"Actual from read_rawTriads: {detectv.shape[1]} detections")
print()

if detectv.shape[1] < 1000:
    print("⚠️  WARNING: Current sanitized code returns far fewer detections!")
    print("    This suggests triad sanitization may be removing real events.")
    print("    Need to investigate whether removed triads contain valid detection data.")
else:
    print("✓ Detection count matches expected range - sanitization preserved events.")
