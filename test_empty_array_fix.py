#!/usr/bin/env python3
"""
Test script to verify the empty array fixes in read_rawTriads_simple.py
"""

import numpy as np
import sys
import os

# Add the lib directory to the path
sys.path.append('/Users/jwalter/aeluma_python')
from lib.read_rawTriads_simple import read_rawTriads

def test_empty_array_handling():
    """Test that the function handles empty arrays properly"""
    print("Testing empty array handling in read_rawTriads...")
    
    # Test with a file that might have empty arrays
    test_file = '/Users/jwalter/aeluma_python/20131007/triadsraw_20131007_flag1.out'
    
    if not os.path.exists(test_file):
        print(f"Test file not found: {test_file}")
        return
    
    # Parameters that should handle empty data gracefully
    xccut = 0.0
    fcut = 0
    Tconscut = 1e6
    vphmin = 0.0
    vphmax = 1e6
    Afit = 180
    hr1 = 0.0
    hr2 = 24.0
    
    try:
        with open(test_file, 'rb') as fid:
            result = read_rawTriads(fid, xccut, fcut, Tconscut, vphmin, vphmax, Afit, hr1, hr2)
            
        if result[0] is not None:
            print("✅ read_rawTriads completed without ValueError")
            print(f"✅ Returned detection shape: {result[0].shape}")
        else:
            print("❌ read_rawTriads returned None")
            
    except ValueError as e:
        if "zero-size array" in str(e):
            print(f"❌ Still getting zero-size array error: {e}")
        else:
            print(f"❌ Different ValueError: {e}")
    except Exception as e:
        print(f"❌ Unexpected error: {e}")

if __name__ == "__main__":
    test_empty_array_handling()
