#!/usr/bin/env python3
"""
AELUMA Python vs MATLAB Parity Analysis
Identifies potential differences and issues between Python implementation and MATLAB reference

Run this to get a comprehensive comparison of key algorithms and data structures.
"""

import numpy as np
from pathlib import Path

def analyze_parity_issues():
    """Analyze and report potential parity issues between Python and MATLAB versions"""
    
    issues = []
    
    # ISSUE 1: Triad centroid calculation - arithmetic mean vs geodesic
    issues.append({
        'severity': 'HIGH',
        'category': 'GEOMETRY',
        'location': 'AELUMA_multiprocessing_driver1.py lines 369-375, 639-640',
        'issue': 'Triad centroid uses simple arithmetic mean of lon/lat',
        'matlab_behavior': 'Unknown - needs verification from MATLAB source',
        'python_code': '''
    clon[jj] = np.mean(trilons)
    clat[jj] = np.mean(trilats)
        ''',
        'problem': '''
    - At high latitudes (Antarctic/Arctic), arithmetic mean of lon/lat is geometrically incorrect
    - Longitude values near dateline (±180°) cause wraparound issues
    - For Antarctic data (< -60°), longitude is nearly meaningless near pole
    - Triangle centroids should use spherical/geodesic geometry
        ''',
        'test_case': '''
    Example: Triad at South Pole with stations at:
      - (89°S, 0°E), (89°S, 120°E), (89°S, 240°E)
    Arithmetic mean: lat=-89°, lon=120° (wrong - not at pole)
    Geometric center: lat=-90° (pole) - lon undefined
        ''',
        'recommended_fix': '''
    Use ECEF (Earth-Centered Earth-Fixed) coordinates:
    from pyproj import Transformer
    transformer_to_ecef = Transformer.from_crs("EPSG:4326", "EPSG:4978", always_xy=True)
    transformer_from_ecef = Transformer.from_crs("EPSG:4978", "EPSG:4326", always_xy=True)
    
    x, y, z = transformer_to_ecef.transform(trilons, trilats, [0,0,0])
    xm, ym, zm = np.mean(x), np.mean(y), np.mean(z)
    clon[jj], clat[jj], _ = transformer_from_ecef.transform(xm, ym, zm)
        ''',
        'urgency': 'Must verify if MATLAB uses same simple mean or proper geodesic calculation'
    })
    
    # ISSUE 2: Sample rate divisibility check using float modulo
    issues.append({
        'severity': 'MEDIUM',
        'category': 'NUMERICAL',
        'location': 'AELUMA_multiprocessing_driver1.py line 402',
        'issue': 'Float modulo for sample rate divisibility check',
        'matlab_behavior': 'MATLAB mod() is exact for integers',
        'python_code': '''
    if not (srate / fsenv % 1 == 0):
        print(f"[WARN] Skipping {station_code}: sample rate not compatible")
        ''',
        'problem': '''
    - Float division and modulo can have precision errors
    - srate=100.0, fsenv=25.0 → 100.0/25.0 = 4.0, but may be 3.999999 or 4.000001
    - Leads to false rejections of valid stations
        ''',
        'test_case': '''
    srate = 100.0
    fsenv = 25.0
    print(srate / fsenv % 1)  # May not be exactly 0.0
        ''',
        'recommended_fix': '''
    # Use integer check or tolerance
    if abs((srate / fsenv) - round(srate / fsenv)) > 1e-6:
        print(f"[WARN] Skipping...")
        continue
        ''',
        'urgency': 'Review MATLAB code to see if it uses integer division or has same issue'
    })
    
    # ISSUE 3: Triad index storage format (already fixed)
    issues.append({
        'severity': 'HIGH', 
        'category': 'DATA_IO',
        'location': 'AELUMA_multiprocessing_driver1.py line 694',
        'issue': 'Triad indices written as int32 in Fortran order',
        'matlab_behavior': 'MATLAB stores arrays in column-major (Fortran) order',
        'python_code': '''
    tri_bytes = np.asarray(indtri, dtype=np.int32).tobytes(order='F')
        ''',
        'problem': '''
    - FIXED: Now uses int32 instead of float32 (was causing rounding corruption)
    - FIXED: Now uses Fortran order to match MATLAB column-major layout
    - Old code used float32 which caused -1, negative indices, duplicates
        ''',
        'status': 'RESOLVED',
        'verification_needed': 'Verify MATLAB writes indices as int32 or float32'
    })
    
    # ISSUE 4: 1-based vs 0-based indexing
    issues.append({
        'severity': 'HIGH',
        'category': 'INDEXING',
        'location': 'lib/read_rawTriads_simple.py lines 67-71',
        'issue': '1-based (MATLAB) vs 0-based (Python) index conversion',
        'matlab_behavior': 'MATLAB uses 1-based indexing (arrays start at 1)',
        'python_code': '''
    if indtri.size > 0:
        raw_min = np.min(indtri)
        raw_max = np.max(indtri)
        if raw_min >= 1 and raw_max <= nsta:
            indtri = indtri - 1
        ''',
        'problem': '''
    - Detection heuristic may fail if:
      a) File has mix of 0-based and 1-based indices
      b) Valid 0-based indices happen to be in range [1, nsta]
      c) MATLAB file uses 0-based indices (non-standard)
    - No explicit file format version marker
        ''',
        'recommended_fix': '''
    Add file format version byte to binary format:
    - Version 1: float32 indices, 1-based (legacy MATLAB)
    - Version 2: int32 indices, 0-based (new Python)
    - Version 3: int32 indices, 1-based (new MATLAB-compatible)
        ''',
        'urgency': 'CRITICAL - Verify MATLAB indexing convention and add explicit format marker'
    })
    
    # ISSUE 5: Velocity units (km/s vs m/s)
    issues.append({
        'severity': 'HIGH',
        'category': 'UNITS',
        'location': 'Multiple locations in beamforming and quality cuts',
        'issue': 'Inconsistent velocity units throughout codebase',
        'matlab_behavior': 'Unknown - needs verification',
        'evidence': '''
    - velsave appears to contain values in km/s (mean ~3-5)
    - Quality cut thresholds sometimes in m/s, sometimes km/s
    - Parameter descriptions conflict with actual data
        ''',
        'problem': '''
    From previous debugging:
    "Data appears to be in m/s (mean=3000 m/s = 3.0 km/s)"
    But thresholds defined as:
      velmin = 0.05 (km/s) = 50 m/s
      velmax = 15.0 (km/s) = 15000 m/s
        ''',
        'locations': '''
    - vphmin, vphmax in driver parameters
    - velsave storage in beamformer output
    - Quality filtering in read_rawTriads
        ''',
        'recommended_fix': '''
    1. Audit MATLAB code to determine canonical units
    2. Add explicit unit conversion at I/O boundaries
    3. Document units in variable names: velsave_mps or velsave_kmps
    4. Add unit tests comparing velocity distributions
        ''',
        'urgency': 'HIGH - Incorrect units invalidate all velocity-based filtering'
    })
    
    # ISSUE 6: Array reshape order (C vs Fortran)
    issues.append({
        'severity': 'MEDIUM',
        'category': 'DATA_IO',
        'location': 'lib/read_rawTriads_simple.py',
        'issue': 'Array reshape order must match MATLAB column-major storage',
        'matlab_behavior': 'MATLAB stores arrays column-major (Fortran order)',
        'python_code': '''
    indtri = indtri_int.reshape((ntri, 3), order='F')
    velsave = _read_matrix(fid, ntri, mwin)
    # _read_matrix uses: data.reshape((nrows, ncols), order='F')
        ''',
        'problem': '''
    - Python defaults to C-order (row-major)
    - MATLAB uses Fortran-order (column-major)
    - Incorrect order transposes the matrix silently
        ''',
        'status': 'CORRECT - Currently using order="F"',
        'verification_needed': 'Verify all reshapes use order="F" consistently'
    })
    
    # ISSUE 7: Empty array handling in statistics
    issues.append({
        'severity': 'LOW',
        'category': 'ROBUSTNESS',
        'location': 'lib/read_rawTriads_simple.py lines 126-147',
        'issue': 'np.min/max/mean crash on empty arrays',
        'status': 'PARTIALLY FIXED',
        'python_code': '''
    if xcsave.size > 0:
        print(f"  xcsave: min={np.min(xcsave):.3f}...")
    else:
        print(f"  xcsave: EMPTY ARRAY")
        ''',
        'problem': 'Still uses np.min instead of np.nanmin - will fail on all-NaN arrays',
        'recommended_fix': '''
    Use safe wrapper:
    def safe_stats(arr):
        if arr.size == 0:
            return "EMPTY"
        try:
            return f"min={np.nanmin(arr):.3f}, max={np.nanmax(arr):.3f}"
        except ValueError:
            return "ALL NaN"
        ''',
        'urgency': 'LOW - Annoying but not critical'
    })
    
    # ISSUE 8: Geodesic distance calculations
    issues.append({
        'severity': 'MEDIUM',
        'category': 'GEOMETRY',
        'location': 'Detection and clustering algorithms',
        'issue': 'Distance calculations at high latitudes',
        'problem': '''
    - Simple lat/lon differences don't work near poles
    - 1 degree longitude at -89°S is ~2 km, at equator ~111 km
    - Affects clustering, grid search, straggler removal
        ''',
        'recommended_verification': '''
    Check if MATLAB code uses:
    - Great circle distance (haversine)
    - Geodesic distance (WGS84 ellipsoid)
    - Simple Euclidean distance (wrong)
        ''',
        'urgency': 'Verify MATLAB implementation for Antarctic data'
    })
    
    # ISSUE 9: Time zone and epoch calculations
    issues.append({
        'severity': 'MEDIUM',
        'category': 'TIME',
        'location': 'lib/epoch.py and time conversions',
        'issue': 'Epoch calculation differences',
        'problem': '''
    - Python may use different epoch (1970-01-01) than MATLAB
    - Leap seconds handling
    - UTC vs local time
        ''',
        'verification_needed': '''
    Compare epoch outputs:
    Python: epoch(2013, 280, 12, 30, 45)
    MATLAB: epoch(2013, 280, 12, 30, 45)
    Should produce identical values
        ''',
        'urgency': 'MEDIUM - Affects event timing and ID generation'
    })
    
    # ISSUE 10: Projection and plotting at South Pole
    issues.append({
        'severity': 'LOW',
        'category': 'VISUALIZATION',
        'location': 'AELUMA_multiprocessing_driver1.py plotting section',
        'issue': 'South Polar Stereographic projection artifacts',
        'python_code': '''
    if mean_lat < -60:
        proj = ccrs.SouthPolarStereo()
        extent = [-180, 180, -90, -60]
        ''',
        'problem': '''
    - Centroids plotted using PlateCarree transform on StereoProject axes
    - May cause visual distortion or misplacement
    - Geodesic paths may wrap incorrectly around pole
        ''',
        'status': 'Cosmetic issue - does not affect calculations',
        'urgency': 'LOW'
    })
    
    return issues


def print_analysis_report(issues):
    """Print formatted analysis report"""
    
    print("=" * 80)
    print("AELUMA PYTHON vs MATLAB PARITY ANALYSIS")
    print("=" * 80)
    print()
    
    # Group by severity
    by_severity = {}
    for issue in issues:
        sev = issue['severity']
        if sev not in by_severity:
            by_severity[sev] = []
        by_severity[sev].append(issue)
    
    # Print summary
    print("SUMMARY")
    print("-" * 80)
    for severity in ['HIGH', 'MEDIUM', 'LOW']:
        if severity in by_severity:
            count = len(by_severity[severity])
            print(f"{severity} priority issues: {count}")
    print()
    
    # Print details
    for severity in ['HIGH', 'MEDIUM', 'LOW']:
        if severity not in by_severity:
            continue
            
        print()
        print(f"{severity} PRIORITY ISSUES")
        print("=" * 80)
        
        for i, issue in enumerate(by_severity[severity], 1):
            print(f"\n{i}. {issue['issue']}")
            print(f"   Category: {issue['category']}")
            print(f"   Location: {issue['location']}")
            
            if 'status' in issue:
                print(f"   Status: {issue['status']}")
            
            if 'problem' in issue:
                print(f"\n   Problem:")
                for line in issue['problem'].strip().split('\n'):
                    print(f"      {line}")
            
            if 'matlab_behavior' in issue:
                print(f"\n   MATLAB behavior: {issue['matlab_behavior']}")
            
            if 'recommended_fix' in issue:
                print(f"\n   Recommended fix:")
                for line in issue['recommended_fix'].strip().split('\n'):
                    print(f"      {line}")
            
            if 'urgency' in issue:
                print(f"\n   Urgency: {issue['urgency']}")
            
            print("-" * 80)
    
    # Action items
    print("\n")
    print("IMMEDIATE ACTION ITEMS")
    print("=" * 80)
    print("""
1. OBTAIN MATLAB SOURCE CODE
   - Get MATLAB files from /Users/jwalter/seis/AELUMA_public_2.0/
   - Focus on: main driver, maketriads, beamforming, grid search functions
   
2. RUN MATLAB BASELINE
   - Process same date (20131007) with same parameters (seismicflag=1)
   - Export key arrays to .mat file:
     save('matlab_baseline_20131007.mat', 'indtri', 'clon', 'clat', 'velsave', ...
          'xcsave', 'stalats', 'stalons', 'ntri', 'nsta')
   
3. RUN PYTHON VERSION
   - Process 20131007 with --seismicflag 1 --overwrite
   - Generates triadsraw_20131007_flag1.out
   
4. COMPARE OUTPUTS
   - python scripts/compare_matlab_python.py matlab_baseline_20131007.mat \\
           20131007/triadsraw_20131007_flag1.out
   
5. VERIFY SPECIFIC ALGORITHMS
   - Triad centroid calculation (arithmetic vs geodesic)
   - Velocity units (km/s vs m/s throughout pipeline)
   - Index base (0 vs 1)
   - Array storage order (C vs Fortran)
   - Sample rate divisibility check
   - Distance calculations for clustering
   
6. FIX CONFIRMED ISSUES
   - Apply fixes based on MATLAB reference
   - Add unit tests for critical calculations
   - Document any intentional differences
    """)


if __name__ == "__main__":
    issues = analyze_parity_issues()
    print_analysis_report(issues)
    
    # Save to file
    output_file = Path("PYTHON_MATLAB_PARITY_ISSUES.txt")
    import sys
    original_stdout = sys.stdout
    with output_file.open('w') as f:
        sys.stdout = f
        print_analysis_report(issues)
    sys.stdout = original_stdout
    
    print(f"\nAnalysis saved to: {output_file}")
