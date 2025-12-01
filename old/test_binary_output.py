#!/usr/bin/env python3
"""
Test script to diagnose binary output file size issues
"""

import os
import sys
import struct
import numpy as np

def analyze_binary_file(fname):
    """
    Analyze a binary output file and compare with expected format
    """
    print(f"Analyzing file: {fname}")
    
    if not os.path.exists(fname):
        print(f"ERROR: File does not exist: {fname}")
        return None
    
    file_size = os.path.getsize(fname)
    print(f"File size: {file_size} bytes")
    
    try:
        with open(fname, 'rb') as fid:
            # Read header
            nsta_bytes = fid.read(4)
            if len(nsta_bytes) != 4:
                print("ERROR: Could not read nsta")
                return None
            
            nsta = struct.unpack('f', nsta_bytes)[0]
            print(f"Number of stations: {nsta}")
            
            # Read station coordinates
            lat_bytes = fid.read(int(nsta) * 4)
            if len(lat_bytes) != int(nsta) * 4:
                print(f"ERROR: Could not read {int(nsta)} latitudes")
                return None
                
            lats = np.frombuffer(lat_bytes, dtype=np.float32)
            print(f"Station latitudes: {len(lats)} values, range=[{np.min(lats):.3f}, {np.max(lats):.3f}]")
            
            lon_bytes = fid.read(int(nsta) * 4)
            if len(lon_bytes) != int(nsta) * 4:
                print(f"ERROR: Could not read {int(nsta)} longitudes")
                return None
                
            lons = np.frombuffer(lon_bytes, dtype=np.float32)
            print(f"Station longitudes: {len(lons)} values, range=[{np.min(lons):.3f}, {np.max(lons):.3f}]")
            
            # Read triad information
            ntri_bytes = fid.read(4)
            if len(ntri_bytes) != 4:
                print("ERROR: Could not read ntri")
                return None
                
            ntri = struct.unpack('f', ntri_bytes)[0]
            print(f"Number of triads: {ntri}")
            
            # Read triad indices
            tri_size = int(ntri) * 3 * 4
            tri_bytes = fid.read(tri_size)
            if len(tri_bytes) != tri_size:
                print(f"ERROR: Could not read {int(ntri)} triad indices")
                return None
                
            tri_indices = np.frombuffer(tri_bytes, dtype=np.float32).reshape(-1, 3)
            print(f"Triad indices: {tri_indices.shape}, values range=[{np.min(tri_indices):.0f}, {np.max(tri_indices):.0f}]")
            
            # Read frequency band
            freq_bytes = fid.read(8)
            if len(freq_bytes) != 8:
                print("ERROR: Could not read frequency band")
                return None
                
            freqs = np.frombuffer(freq_bytes, dtype=np.float32)
            print(f"Frequency band: [{freqs[0]:.3f}, {freqs[1]:.3f}]")
            
            # Check for extra data
            remaining = fid.read()
            if remaining:
                print(f"WARNING: {len(remaining)} extra bytes at end of file")
            
            # Calculate expected size
            expected_size = (
                4 +              # nsta
                int(nsta) * 4 +  # latitudes
                int(nsta) * 4 +  # longitudes
                4 +              # ntri
                int(ntri) * 3 * 4 + # triad indices
                2 * 4            # frequency band
            )
            
            print(f"Expected file size: {expected_size} bytes")
            print(f"Actual file size: {file_size} bytes")
            
            if file_size == expected_size:
                print("✓ File size matches expected format")
            else:
                print(f"✗ File size mismatch: difference = {file_size - expected_size} bytes")
            
            return {
                'file_size': file_size,
                'expected_size': expected_size,
                'nsta': int(nsta),
                'ntri': int(ntri),
                'lat_range': [float(np.min(lats)), float(np.max(lats))],
                'lon_range': [float(np.min(lons)), float(np.max(lons))],
                'freq_band': [float(freqs[0]), float(freqs[1])]
            }
            
    except Exception as e:
        print(f"ERROR reading file: {e}")
        return None

def compare_files(file1, file2):
    """
    Compare two binary files
    """
    print(f"\nComparing files:")
    print(f"File 1: {file1}")
    print(f"File 2: {file2}")
    print("=" * 50)
    
    result1 = analyze_binary_file(file1)
    print("\n" + "-" * 25)
    result2 = analyze_binary_file(file2)
    
    if result1 and result2:
        print(f"\nComparison Summary:")
        print(f"File sizes: {result1['file_size']} vs {result2['file_size']} bytes")
        print(f"Stations: {result1['nsta']} vs {result2['nsta']}")
        print(f"Triads: {result1['ntri']} vs {result2['ntri']}")
        print(f"Lat ranges: {result1['lat_range']} vs {result2['lat_range']}")
        print(f"Lon ranges: {result1['lon_range']} vs {result2['lon_range']}")
        print(f"Freq bands: {result1['freq_band']} vs {result2['freq_band']}")

def create_test_file(fname, nsta=50, ntri=100, flo=1.0, fhi=8.0):
    """
    Create a test binary file with known content
    """
    print(f"Creating test file: {fname}")
    
    # Generate test data
    lats = np.random.uniform(-90, 90, nsta).astype(np.float32)
    lons = np.random.uniform(-180, 180, nsta).astype(np.float32)
    tri_indices = np.random.randint(0, nsta, (ntri, 3)).astype(np.float32)
    
    with open(fname, 'wb') as fid:
        # Write data
        fid.write(struct.pack('f', float(nsta)))
        fid.write(lats.tobytes())
        fid.write(lons.tobytes())
        fid.write(struct.pack('f', float(ntri)))
        fid.write(tri_indices.tobytes())
        fid.write(np.array([flo, fhi], dtype=np.float32).tobytes())
    
    print(f"Created test file with {nsta} stations and {ntri} triads")
    return analyze_binary_file(fname)

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage:")
        print("  python test_binary_output.py <file1> [file2]")
        print("  python test_binary_output.py --create-test <filename>")
        sys.exit(1)
    
    if sys.argv[1] == "--create-test":
        if len(sys.argv) < 3:
            print("Please specify filename for test file")
            sys.exit(1)
        create_test_file(sys.argv[2])
    elif len(sys.argv) == 2:
        analyze_binary_file(sys.argv[1])
    else:
        compare_files(sys.argv[1], sys.argv[2])
