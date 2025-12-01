#!/usr/bin/env python3
"""
Test script to verify multiprocessing functionality in AELUMA_multiprocessing_driver2.py
"""

import os
import sys
import tempfile
from multiprocessing import Pool
from AELUMA_multiprocessing_driver2 import process_single_day_full

def test_multiprocessing_driver2():
    """Test that process_single_day_full can be used in multiprocessing without ccrs errors"""
    
    print("[INFO] Testing multiprocessing functionality...")
    
    # Create a temporary directory structure for testing
    with tempfile.TemporaryDirectory() as temp_dir:
        # Create a test data folder with proper YYYYMMDD naming
        test_folder = os.path.join(temp_dir, "20240101")
        os.makedirs(test_folder, exist_ok=True)
        
        # Create minimal test files (these would normally be binary data files)
        # For this test, we just need the folder structure to exist
        test_file = os.path.join(test_folder, "test.dat")
        with open(test_file, 'wb') as f:
            f.write(b"dummy data")
        
        print(f"[INFO] Created test folder: {test_folder}")
        
        # Test parameters (seismicflag=4 for surface waves), include min_ntri (2)
        test_args = (test_folder, 4, {}, False, False, 2)  # makeplots=False to avoid actual plotting, overwrite=False, min_ntri=2
        
        try:
            # Test single-threaded first
            print("[INFO] Testing single-threaded execution...")
            result = process_single_day_full(test_args)
            print(f"[INFO] Single-threaded result: {result}")
            
            # Test multiprocessing
            print("[INFO] Testing multiprocessing execution...")
            with Pool(processes=2) as pool:
                results = pool.map(process_single_day_full, [test_args])
                print(f"[INFO] Multiprocessing results: {results}")
            
            print("[SUCCESS] Multiprocessing test completed without ccrs errors")
            return True
            
        except Exception as e:
            print(f"[ERROR] Exception during multiprocessing test: {e}")
            import traceback
            traceback.print_exc()
            return False

if __name__ == "__main__":
    success = test_multiprocessing_driver2()
    sys.exit(0 if success else 1)
