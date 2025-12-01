#!/usr/bin/env python3
"""
Debug script to examine the binary file structure and identify the read_rawTriads issue.
"""

import numpy as np
import os

def debug_binary_file(filename):
    """Debug a binary file to understand its structure"""
    
    print(f"Debugging binary file: {filename}")
    print(f"File size: {os.path.getsize(filename)} bytes")
    
    try:
        with open(filename, 'rb') as fid:
            # Read all data as float32
            alldata = np.fromfile(fid, dtype=np.float32)
            
        print(f"Total data elements (float32): {alldata.size}")
        print(f"First 20 values: {alldata[:20]}")
        
        if alldata.size == 0:
            print("ERROR: File is empty")
            return
        
        nfin = 0  # Data pointer
        
        # Try to read header step by step
        print(f"\n--- Reading Header ---")
        
        # Number of stations
        if nfin >= alldata.size:
            print(f"ERROR: Trying to read nsta at position {nfin}, but only {alldata.size} elements available")
            return
        nsta = int(alldata[nfin]); nfin += 1
        print(f"nsta = {nsta} (position {nfin-1})")
        
        # Station coordinates
        if nfin + 2*nsta > alldata.size:
            print(f"ERROR: Trying to read {2*nsta} station coordinates starting at position {nfin}, but only {alldata.size} elements available")
            return
        stalats = alldata[nfin:nfin + nsta]; nfin += nsta
        stalons = alldata[nfin:nfin + nsta]; nfin += nsta
        print(f"Station coordinates read, now at position {nfin}")
        print(f"Sample station: lat={stalats[0]:.4f}, lon={stalons[0]:.4f}")
        
        # Number of triads
        if nfin >= alldata.size:
            print(f"ERROR: Trying to read ntri at position {nfin}, but only {alldata.size} elements available")
            return
        ntri = int(alldata[nfin]); nfin += 1
        print(f"ntri = {ntri} (position {nfin-1})")
        
        # Triad indices
        if nfin + ntri * 3 > alldata.size:
            print(f"ERROR: Trying to read {ntri * 3} triad indices starting at position {nfin}, but only {alldata.size} elements available")
            return
        indtri_flat = alldata[nfin:nfin + ntri * 3]; nfin += ntri * 3
        print(f"Triad indices read, now at position {nfin}")
        
        # Frequency band
        if nfin + 2 > alldata.size:
            print(f"ERROR: Trying to read 2 frequency band values starting at position {nfin}, but only {alldata.size} elements available")
            return
        fband = alldata[nfin:nfin + 2]; nfin += 2
        print(f"Frequency band: {fband}, now at position {nfin}")
        
        # Number of time windows - THIS IS WHERE THE ERROR OCCURS
        if nfin >= alldata.size:
            print(f"ERROR: Trying to read mwin at position {nfin}, but only {alldata.size} elements available")
            print(f"This is likely where the error occurs in read_rawTriads_simple.py")
            return
        mwin_value = alldata[nfin]
        print(f"mwin value at position {nfin}: {mwin_value}")
        try:
            mwin = int(mwin_value)
            nfin += 1
            print(f"mwin = {mwin} (position {nfin-1})")
        except:
            print(f"ERROR: Cannot convert mwin value {mwin_value} to integer")
            return
        
        # Check if we have enough data for the rest
        expected_remaining = mwin + 8 * ntri * mwin
        actual_remaining = alldata.size - nfin
        print(f"Expected remaining data elements: {expected_remaining}")
        print(f"Actual remaining data elements: {actual_remaining}")
        
        if actual_remaining < expected_remaining:
            print(f"ERROR: Not enough data remaining. Expected {expected_remaining}, got {actual_remaining}")
        else:
            print("SUCCESS: File structure appears valid")
        
    except Exception as e:
        print(f"ERROR: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    # Test with the new seismicflag = 4 file
    test_file = "/Users/jwalter/python/20200101/triadsraw_20200101_flag4.out"
    debug_binary_file(test_file)
