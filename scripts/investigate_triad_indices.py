#!/usr/bin/env python3
"""
Investigate whether the "corrupted" triad indices are actually wrong,
or if they're just being misinterpreted.
"""
import numpy as np

# Load the old detectv data
old = np.load('20210309/detectv_compare_20210309_flag5_old.npz')
detectv = old['detectv']
indtri = old['indtri']
stalats = old['stalats']
stalons = old['stalons']

print("INVESTIGATING TRIAD INDICES")
print("=" * 80)
print(f"Number of stations: {len(stalats)}")
print(f"Station indices range: 0 to {len(stalats)-1}")
print()

print("Station coordinates:")
for i in range(len(stalats)):
    print(f"  Station {i}: ({stalats[i]:.4f}, {stalons[i]:.4f})")
print()

print("=" * 80)
print("TRIAD INDEX ANALYSIS")
print("=" * 80)

# Check each triad
for tid in range(len(indtri)):
    row = indtri[tid]
    mask = detectv[0, :].astype(int) == tid
    det_count = mask.sum()
    
    print(f"\nTriad {tid}: indices = {row}, detections = {det_count}")
    
    # Check for issues
    has_duplicate = len(set(row)) < 3
    has_negative = np.any(row < 0)
    has_out_of_range = np.any(row >= len(stalats))
    
    if has_duplicate:
        print(f"  ⚠️  DUPLICATE indices: {list(row)}")
        print(f"      Unique indices: {list(set(row))}")
    
    if has_negative:
        print(f"  ⚠️  NEGATIVE index: {row}")
        neg_indices = row[row < 0]
        print(f"      Negative values: {neg_indices}")
    
    if has_out_of_range:
        print(f"  ⚠️  OUT OF RANGE: max index {np.max(row)} >= {len(stalats)} stations")
    
    # If indices are valid, show the stations
    if not (has_duplicate or has_negative or has_out_of_range):
        print(f"  ✓ Valid triangle:")
        for idx in row:
            print(f"      Station {idx}: ({stalats[idx]:.4f}, {stalons[idx]:.4f})")
    else:
        # Try to show what we CAN access
        print(f"  Attempting to access coordinates:")
        for i, idx in enumerate(row):
            if idx < 0:
                print(f"      Station {idx}: NEGATIVE INDEX - cannot access")
            elif idx >= len(stalats):
                print(f"      Station {idx}: OUT OF RANGE (max={len(stalats)-1})")
            else:
                print(f"      Station {idx}: ({stalats[idx]:.4f}, {stalons[idx]:.4f})")

print()
print("=" * 80)
print("KEY QUESTIONS:")
print("=" * 80)
print()
print("1. Are the indices wrong, or is the STORAGE FORMAT wrong?")
print("   - If Driver1 wrote 1-based indices but we're reading as 0-based")
print("   - If byte order is swapped (endianness)")
print("   - If int/float type is mismatched")
print()
print("2. Do detections from 'bad' triads still have valid detection data?")
print("   Let's check the XC and velocity values...")
print()

# Check detection quality from "bad" triads
bad_triad_ids = [8, 9, 10, 11, 12]
for tid in bad_triad_ids:
    if tid < len(indtri):
        mask = detectv[0, :].astype(int) == tid
        if mask.sum() > 0:
            xc = detectv[1, mask]
            vel = detectv[2, mask]
            print(f"Triad {tid} detections (n={mask.sum()}):")
            print(f"  XC: mean={np.mean(xc):.3f}, median={np.median(xc):.3f}, range=[{np.min(xc):.3f}, {np.max(xc):.3f}]")
            print(f"  Vel: mean={np.mean(vel):.1f}, median={np.median(vel):.1f}, range=[{np.min(vel):.1f}, {np.max(vel):.1f}]")
            
            # Check if these are reasonable values
            if np.mean(xc) > 0.3 and np.mean(vel) > 0 and np.mean(vel) < 10000:
                print(f"  ✓ Detection values look VALID despite bad indices!")
            else:
                print(f"  ⚠️  Detection values look questionable")

print()
print("=" * 80)
print("HYPOTHESIS:")
print("If 'bad' triads have reasonable XC and velocity values, then the DETECTION")
print("DATA is valid but the TRIAD INDICES are corrupted in the binary file.")
print("This would support your insight that we're losing real events.")
print("=" * 80)
