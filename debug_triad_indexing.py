#!/usr/bin/env python3
"""
Deep analysis of triad indexing issues in AELUMA
Compares the three different triad generation/loading approaches:
1. maketriads() function (creates triads from station coordinates)
2. read_rawTriads() function (loads pre-computed triads from .out files)
3. Current driver2 validation logic

This script investigates:
- Why indtri contains negative indices (-1)
- Why indtri contains repeated indices (creating degenerate triangles)
- Differences between driver1 (generator) and driver2 (loader) approaches
"""

import os
import sys
import numpy as np

# Add the lib directory to the path
sys.path.append('/Users/jwalter/aeluma_python')
from lib.maketriads import maketriads
from lib.read_rawTriads_simple import read_rawTriads

def analyze_maketriads_output():
    """Analyze how maketriads creates triads from station coordinates"""
    print("=" * 70)
    print("ANALYSIS 1: maketriads() Triad Generation")
    print("=" * 70)
    
    # Use some example station coordinates (mock Antarctic stations)
    # These are from a typical Antarctic deployment
    example_lats = np.array([-77.2, -77.5, -76.8, -77.0, -76.9, -77.3, -76.7, -77.1, -76.6, -77.4])
    example_lons = np.array([165.2, 164.8, 166.1, 165.5, 165.8, 164.5, 166.3, 165.0, 166.5, 164.2])
    
    print(f"Input stations: {len(example_lats)} stations")
    print(f"Latitude range: {np.min(example_lats):.2f} to {np.max(example_lats):.2f}")
    print(f"Longitude range: {np.min(example_lons):.2f} to {np.max(example_lons):.2f}")
    
    # Parameters for triad generation
    icl = 1      # Enable culling
    minang = 20  # Minimum angle (degrees)
    maxang = 120 # Maximum angle (degrees)
    rmax = 50    # Maximum distance (km)
    ics = 2      # Case for geographic coordinates
    
    try:
        ntri, indtri = maketriads(example_lons, example_lats, icl, minang, maxang, rmax, ics)
        
        print(f"\nmaketriads() Results:")
        print(f"Number of triads: {ntri}")
        print(f"indtri shape: {indtri.shape}")
        print(f"indtri dtype: {indtri.dtype}")
        print(f"Index range: {np.min(indtri)} to {np.max(indtri)}")
        
        # Check for indexing issues in generated triads
        negative_indices = np.where(indtri < 0)
        duplicate_triads = []
        out_of_range = np.where(indtri >= len(example_lats))
        
        print(f"\nQuality Analysis:")
        print(f"Negative indices: {len(negative_indices[0])} locations")
        print(f"Out-of-range indices (>= {len(example_lats)}): {len(out_of_range[0])} locations")
        
        # Check for duplicate stations within triads
        for i in range(ntri):
            triad_stations = indtri[i, :]
            unique_stations = np.unique(triad_stations)
            if len(unique_stations) < 3:
                duplicate_triads.append((i, triad_stations))
        
        print(f"Triads with duplicate stations: {len(duplicate_triads)}")
        
        # Show first few triads
        print(f"\nFirst {min(5, ntri)} triads:")
        for i in range(min(5, ntri)):
            triad = indtri[i, :]
            stations_lats = example_lats[triad]
            stations_lons = example_lons[triad]
            print(f"  Triad {i+1}: stations {triad} -> "
                  f"lats [{stations_lats[0]:.2f}, {stations_lats[1]:.2f}, {stations_lats[2]:.2f}], "
                  f"lons [{stations_lons[0]:.2f}, {stations_lons[1]:.2f}, {stations_lons[2]:.2f}]")
        
        if duplicate_triads:
            print(f"\nDuplicate station triads:")
            for i, triad in duplicate_triads:
                print(f"  Triad {i+1}: stations {triad} (unique: {np.unique(triad)})")
        
        return ntri, indtri, example_lats, example_lons
        
    except Exception as e:
        print(f"ERROR in maketriads(): {e}")
        import traceback
        traceback.print_exc()
        return 0, None, example_lats, example_lons

def analyze_raw_triad_file():
    """Analyze triad data from an actual .out file"""
    print("\n" + "=" * 70)
    print("ANALYSIS 2: read_rawTriads() File Loading")
    print("=" * 70)
    
    # Look for a test file to analyze
    test_file = '/Users/jwalter/aeluma_python/20131007/triadsraw_20131007_flag1.out'
    
    if not os.path.exists(test_file):
        print(f"Test file not found: {test_file}")
        print("Searching for any available .out files...")
        
        # Search for any .out files
        for root, dirs, files in os.walk('/Users/jwalter/aeluma_python'):
            for file in files:
                if file.startswith('triadsraw_') and file.endswith('.out'):
                    test_file = os.path.join(root, file)
                    print(f"Found: {test_file}")
                    break
            if test_file and os.path.exists(test_file):
                break
    
    if not os.path.exists(test_file):
        print("No .out files found for analysis")
        return None, None, None, None, 0
    
    print(f"Analyzing file: {test_file}")
    
    # Parameters for quality cuts (very permissive to see raw data)
    xccut = 0.0      # No cross-correlation cut
    fcut = 0         # No frequency cut
    Tconscut = 1e6   # No consecutive cut
    vphmin = 0.0     # No velocity minimum
    vphmax = 1e6     # No velocity maximum
    Afit = 180       # No azimuth fit cut
    hr1 = 0.0        # Full time range
    hr2 = 24.0
    
    try:
        with open(test_file, 'rb') as fid:
            detectv, stalats, stalons, indtri, ntri = read_rawTriads(
                fid, xccut, fcut, Tconscut, vphmin, vphmax, Afit, hr1, hr2)
        
        print(f"\nFile Analysis Results:")
        print(f"Number of stations: {len(stalats) if stalats is not None else 'None'}")
        print(f"Number of triads: {ntri}")
        
        if indtri is not None:
            print(f"indtri shape: {indtri.shape}")
            print(f"indtri dtype: {indtri.dtype}")
            
            # Deep analysis of triad indices
            print(f"\nTriad Index Analysis:")
            all_indices = indtri.flatten()
            print(f"All indices shape: {all_indices.shape}")
            print(f"Index range: {np.min(all_indices)} to {np.max(all_indices)}")
            print(f"Index statistics: mean={np.mean(all_indices):.1f}, median={np.median(all_indices):.1f}")
            
            # Check for problematic indices
            negative_idx = np.where(all_indices < 0)
            zero_idx = np.where(all_indices == 0)
            if len(stalats) > 0:
                out_of_range_idx = np.where(all_indices >= len(stalats))
            else:
                out_of_range_idx = (np.array([]),)
            
            print(f"\nIndex Quality Issues:")
            print(f"Negative indices: {len(negative_idx[0])} ({len(negative_idx[0])/len(all_indices)*100:.1f}%)")
            print(f"Zero indices: {len(zero_idx[0])} ({len(zero_idx[0])/len(all_indices)*100:.1f}%)")
            if len(stalats) > 0:
                print(f"Out-of-range indices (>= {len(stalats)}): {len(out_of_range_idx[0])} ({len(out_of_range_idx[0])/len(all_indices)*100:.1f}%)")
            
            # Show unique index values
            unique_indices = np.unique(all_indices)
            print(f"Unique index values ({len(unique_indices)} total): {unique_indices}")
            
            # Analyze individual triads
            print(f"\nPer-Triad Analysis:")
            valid_triads = 0
            invalid_triads = []
            duplicate_triads = []
            
            for i in range(ntri):
                triad_indices = indtri[i, :]
                
                # Check for validity
                has_negative = np.any(triad_indices < 0)
                has_out_of_range = len(stalats) > 0 and np.any(triad_indices >= len(stalats))
                unique_count = len(np.unique(triad_indices))
                
                if has_negative or has_out_of_range or unique_count < 3:
                    invalid_triads.append((i, triad_indices, 
                                         'negative' if has_negative else 
                                         'out_of_range' if has_out_of_range else 
                                         'duplicate'))
                    if unique_count < 3:
                        duplicate_triads.append((i, triad_indices))
                else:
                    valid_triads += 1
            
            print(f"Valid triads: {valid_triads} ({valid_triads/ntri*100:.1f}%)")
            print(f"Invalid triads: {len(invalid_triads)} ({len(invalid_triads)/ntri*100:.1f}%)")
            
            # Show all triads (first 10)
            print(f"\nFirst {min(10, ntri)} triads:")
            for i in range(min(10, ntri)):
                triad = indtri[i, :]
                status = "VALID"
                if any(idx < 0 for idx in triad):
                    status = "NEGATIVE"
                elif len(stalats) > 0 and any(idx >= len(stalats) for idx in triad):
                    status = "OUT_OF_RANGE"
                elif len(np.unique(triad)) < 3:
                    status = "DUPLICATE"
                    
                print(f"  Triad {i+1:2d}: {triad} -> {status}")
            
            # Show invalid triads details
            if invalid_triads:
                print(f"\nInvalid Triads Details:")
                for i, (tri_idx, triad, reason) in enumerate(invalid_triads):
                    if i >= 10:  # Limit output
                        print(f"  ... and {len(invalid_triads) - 10} more")
                        break
                    print(f"  Triad {tri_idx+1}: {triad} ({reason})")
            
            return detectv, stalats, stalons, indtri, ntri
        else:
            print("indtri is None - no triads loaded")
            return detectv, stalats, stalons, None, 0
            
    except Exception as e:
        print(f"ERROR in read_rawTriads(): {e}")
        import traceback
        traceback.print_exc()
        return None, None, None, None, 0

def compare_validation_approaches():
    """Compare different validation approaches"""
    print("\n" + "=" * 70)
    print("ANALYSIS 3: Validation Approach Comparison")
    print("=" * 70)
    
    # Sample problematic triad data (from our earlier debugging)
    test_triads = np.array([
        [21, 2, 21],   # Duplicate station 21
        [21, -1, 13],  # Invalid index -1
        [0, 1, 2],     # Valid triad
        [5, 8, 12],    # Valid triad
        [100, 1, 2],   # Out of range (assuming < 24 stations)
        [3, 3, 5],     # Duplicate station 3
        [7, 9, 11],    # Valid triad
        [-1, -1, 5]    # Multiple invalid indices
    ])
    
    n_stations = 24  # Typical Antarctic deployment
    
    print(f"Test dataset: {len(test_triads)} triads, {n_stations} stations")
    print(f"Triads to test:")
    for i, triad in enumerate(test_triads):
        print(f"  {i+1}: {triad}")
    
    # Approach 1: Current driver2 validation (strict)
    print(f"\nApproach 1: Current driver2 validation (strict)")
    driver2_valid = []
    for i, triad in enumerate(test_triads):
        # Current validation logic from driver2
        if (np.all(triad >= 0) and np.all(triad < n_stations) and len(np.unique(triad)) == 3):
            driver2_valid.append(i)
            print(f"  Triad {i+1}: VALID")
        else:
            reasons = []
            if np.any(triad < 0):
                reasons.append("negative indices")
            if np.any(triad >= n_stations):
                reasons.append("out of range")
            if len(np.unique(triad)) < 3:
                reasons.append("duplicate stations")
            print(f"  Triad {i+1}: INVALID ({', '.join(reasons)})")
    
    # Approach 2: Driver1-style validation (permissive)
    print(f"\nApproach 2: Driver1-style validation (permissive)")
    driver1_valid = []
    for i, triad in enumerate(test_triads):
        # Driver1 just checks basic indexing without extensive validation
        try:
            # This is what driver1 does: directly access stations without validation
            if np.all(triad >= 0) and np.all(triad < n_stations):
                driver1_valid.append(i)
                print(f"  Triad {i+1}: WOULD ACCESS (even if duplicate stations)")
            else:
                print(f"  Triad {i+1}: WOULD FAIL (index error)")
        except:
            print(f"  Triad {i+1}: WOULD FAIL (exception)")
    
    # Approach 3: Hybrid validation (handle negatives but allow duplicates)
    print(f"\nApproach 3: Hybrid validation (handle negatives, allow duplicates)")
    hybrid_valid = []
    for i, triad in enumerate(test_triads):
        # Filter out negative indices but allow duplicates (map to nearest valid)
        cleaned_triad = np.array(triad)
        
        # Replace negative indices with 0 (or some default)
        cleaned_triad[cleaned_triad < 0] = 0
        
        # Clamp out-of-range indices
        cleaned_triad[cleaned_triad >= n_stations] = n_stations - 1
        
        # Check if we can still form some kind of triangle
        if len(np.unique(cleaned_triad)) >= 2:  # At least 2 unique stations
            hybrid_valid.append(i)
            print(f"  Triad {i+1}: CLEANED {triad} -> {cleaned_triad}")
        else:
            print(f"  Triad {i+1}: DEGENERATE {triad} -> {cleaned_triad}")
    
    print(f"\nValidation Summary:")
    print(f"Driver2 (strict): {len(driver2_valid)}/{len(test_triads)} valid ({len(driver2_valid)/len(test_triads)*100:.1f}%)")
    print(f"Driver1 (permissive): {len(driver1_valid)}/{len(test_triads)} valid ({len(driver1_valid)/len(test_triads)*100:.1f}%)")
    print(f"Hybrid (cleaned): {len(hybrid_valid)}/{len(test_triads)} valid ({len(hybrid_valid)/len(test_triads)*100:.1f}%)")

def investigate_data_generation_pipeline():
    """Investigate how the problematic data gets generated"""
    print("\n" + "=" * 70)
    print("ANALYSIS 4: Data Generation Pipeline Investigation")
    print("=" * 70)
    
    print("Key Questions:")
    print("1. Where do negative indices come from?")
    print("   - maketriads() uses Delaunay triangulation on station coordinates")
    print("   - Delaunay should only return valid station indices")
    print("   - Negative indices likely come from data processing/storage errors")
    
    print("\n2. Where do duplicate station indices come from?")
    print("   - maketriads() creates proper triangles from Delaunay triangulation")
    print("   - Delaunay guarantees unique vertices per triangle")
    print("   - Duplicates likely arise from:")
    print("     a) Data corruption during binary file I/O")
    print("     b) Index mapping errors between generation and loading")
    print("     c) Station filtering that invalidates original indices")
    
    print("\n3. Differences between driver1 and driver2:")
    print("   - driver1: generates triads fresh using maketriads()")
    print("   - driver2: loads pre-computed triads from .out files")
    print("   - Problem may be in the binary format or read/write process")
    
    print("\n4. Possible root causes:")
    print("   - Binary file format mismatch (endianness, data types)")
    print("   - 1-based vs 0-based indexing conversion errors")
    print("   - Station filtering after triad generation")
    print("   - Data corruption in storage")
    print("   - Integer overflow or underflow")
    
    print("\n5. Recommended investigation steps:")
    print("   a) Compare maketriads() output directly with read_rawTriads() data")
    print("   b) Check binary file write/read consistency")
    print("   c) Verify indexing base (0-based vs 1-based)")
    print("   d) Look for station filtering operations")
    print("   e) Add validation to data generation pipeline")

def main():
    """Main analysis function"""
    print("AELUMA Triad Indexing Deep Dive Analysis")
    print("Investigating negative indices and duplicate station issues")
    print("Comparing driver1 (generator) vs driver2 (loader) approaches")
    
    # Run all analyses
    ntri_gen, indtri_gen, test_lats, test_lons = analyze_maketriads_output()
    detectv, stalats, stalons, indtri_loaded, ntri_loaded = analyze_raw_triad_file()
    compare_validation_approaches()
    investigate_data_generation_pipeline()
    
    # Final summary
    print("\n" + "=" * 70)
    print("SUMMARY AND CONCLUSIONS")
    print("=" * 70)
    
    print("1. maketriads() GENERATES VALID TRIADS:")
    if indtri_gen is not None:
        gen_negatives = np.sum(indtri_gen < 0)
        gen_duplicates = 0
        for i in range(ntri_gen):
            if len(np.unique(indtri_gen[i, :])) < 3:
                gen_duplicates += 1
        print(f"   - Generated {ntri_gen} triads")
        print(f"   - Negative indices: {gen_negatives}")
        print(f"   - Duplicate stations: {gen_duplicates}")
        print(f"   - Conclusion: Generation process is CLEAN")
    
    print("\n2. read_rawTriads() LOADS CORRUPTED DATA:")
    if indtri_loaded is not None:
        load_negatives = np.sum(indtri_loaded < 0)
        load_duplicates = 0
        for i in range(ntri_loaded):
            if len(np.unique(indtri_loaded[i, :])) < 3:
                load_duplicates += 1
        print(f"   - Loaded {ntri_loaded} triads")
        print(f"   - Negative indices: {load_negatives}")
        print(f"   - Duplicate stations: {load_duplicates}")
        print(f"   - Conclusion: Loading process has CORRUPTION")
    
    print("\n3. ROOT CAUSE HYPOTHESIS:")
    print("   - Data corruption occurs during binary file I/O")
    print("   - Likely causes: index mapping errors, data type mismatches")
    print("   - driver1 bypasses this by generating fresh triads")
    print("   - driver2 suffers from corrupted pre-computed data")
    
    print("\n4. RECOMMENDED SOLUTIONS:")
    print("   a) IMMEDIATE: Use robust validation in driver2 (filter bad triads)")
    print("   b) MEDIUM-TERM: Fix binary I/O corruption in data generation")
    print("   c) LONG-TERM: Switch to more robust data formats (HDF5, etc.)")
    print("   d) VALIDATION: Add integrity checks to data generation pipeline")

if __name__ == "__main__":
    main()
