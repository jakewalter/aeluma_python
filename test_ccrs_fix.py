#!/usr/bin/env python3
"""
Test script to verify the ccrs fix in AELUMA_multiprocessing_driver2.py
"""

import sys
import numpy as np
from AELUMA_multiprocessing_driver2 import create_detection_map

def test_ccrs_fix():
    """Test create_detection_map function to ensure ccrs issue is resolved"""
    
    print("[INFO] Testing ccrs fix in create_detection_map...")
    
    # Create minimal test data
    stalats1 = np.array([-70.0, -71.0, -69.0])  # Antarctic stations
    stalons1 = np.array([10.0, 15.0, 5.0])
    detectv = np.array([[-70.5], [12.0], [0], [0], [0], [3000], [0]])  # Single detection
    
    try:
        # Test with basic parameters
        result = create_detection_map(
            stalats1=stalats1,
            stalons1=stalons1, 
            detectv=detectv,
            olat=None,
            olon=None,
            title_suffix="Test Map",
            save_dir=".",
            date_str="20240101",
            ntri=None,
            indtri=None,
            source_details=None
        )
        
        if result is not None:
            print(f"[SUCCESS] create_detection_map returned: {result}")
            print("[SUCCESS] ccrs fix appears to be working correctly")
            return True
        else:
            print("[ERROR] create_detection_map returned None")
            return False
            
    except Exception as e:
        print(f"[ERROR] Exception in create_detection_map: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = test_ccrs_fix()
    sys.exit(0 if success else 1)
