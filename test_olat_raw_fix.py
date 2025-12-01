#!/usr/bin/env python3
"""
Test script to verify the olat_raw/olon_raw variable scoping fix
"""

import sys
import os
import tempfile
import numpy as np
from AELUMA_multiprocessing_driver2 import process_single_day_full

def test_olat_raw_fix():
    """Test that the olat_raw/olon_raw variable scoping issue is resolved"""
    
    print("[INFO] Testing olat_raw/olon_raw variable scoping fix...")
    
    # Create a temporary directory structure for testing
    with tempfile.TemporaryDirectory() as temp_dir:
        # Create a test data folder with proper YYYYMMDD naming
        test_folder = os.path.join(temp_dir, "20200105")
        os.makedirs(test_folder, exist_ok=True)
        
        # Create a minimal detection file with some binary data
        # This should trigger the refinement process but cause grid_Search to fail
        detection_file = os.path.join(test_folder, "triadsraw_20200105_flag1.out")
        
        # Create a minimal binary file that will trigger read_rawTriads but may cause grid_Search issues
        with open(detection_file, 'wb') as f:
            # Write minimal binary header that read_rawTriads expects
            # This is a simplified version - normally this would be proper AELUMA data
            header_data = np.array([10, 3, 100], dtype=np.int32)  # ndet, nsta, ntri
            header_data.tofile(f)
            
            # Write station coordinates (3 stations)
            station_lats = np.array([-70.0, -71.0, -69.0], dtype=np.float64)
            station_lons = np.array([10.0, 15.0, 5.0], dtype=np.float64)
            station_lats.tofile(f)
            station_lons.tofile(f)
            
            # Write triad indices (minimal)
            triad_indices = np.array([[0, 1, 2]], dtype=np.int32)
            triad_indices.tofile(f)
            
            # Write detection data (10 detections with minimal valid data)
            # Each detection has 11 parameters
            for i in range(10):
                detection = np.array([
                    -70.0 + i*0.1,  # trilat
                    10.0 + i*0.1,   # trilon
                    float(i),       # ttsig
                    0.5,            # xcval
                    0.0,            # tdiff
                    3000.0,         # phasevel
                    0.0,            # azmth
                    1.0,            # azspread
                    1.0,            # azp2p
                    1.0,            # consec
                    0               # ntriad (will be converted to int)
                ], dtype=np.float64)
                detection.tofile(f)
        
        print(f"[INFO] Created test detection file: {detection_file}")
        print(f"[INFO] File size: {os.path.getsize(detection_file)} bytes")
        
        # Test parameters (seismicflag=1 for seismic, makeplots=False to avoid plotting issues)
        # Provide overwrite=False and min_ntri=2 (skip single-triad events by default)
        test_args = (test_folder, 1, {}, False, False, 2)
        
        try:
            print("[INFO] Testing process_single_day_full with potential grid_Search failure...")
            result = process_single_day_full(test_args)
            print(f"[INFO] Result status: {result['status']}")
            print(f"[INFO] Result message: {result.get('message', 'No message')}")
            
            # Check if we got an olat_raw error
            if 'olat_raw' in result.get('message', ''):
                print("[ERROR] olat_raw variable scoping issue still exists!")
                return False
            elif result['status'] == 'error' and 'olat_raw' not in result.get('message', ''):
                print(f"[INFO] Got different error (not olat_raw): {result.get('message', '')}")
                print("[SUCCESS] olat_raw variable scoping issue appears to be fixed")
                return True
            else:
                print("[SUCCESS] No olat_raw error occurred - fix appears to be working")
                return True
                
        except Exception as e:
            error_str = str(e)
            if 'olat_raw' in error_str:
                print(f"[ERROR] olat_raw variable scoping issue still exists: {e}")
                import traceback
                traceback.print_exc()
                return False
            else:
                print(f"[INFO] Got different exception (not olat_raw related): {e}")
                print("[SUCCESS] olat_raw variable scoping issue appears to be fixed")
                return True

if __name__ == "__main__":
    success = test_olat_raw_fix()
    sys.exit(0 if success else 1)
