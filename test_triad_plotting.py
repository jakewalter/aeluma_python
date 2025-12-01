#!/usr/bin/env python3
"""Quick test to check triad plotting functionality."""

import os
import sys
import numpy as np

# Import required modules the same way as the main driver
sys.path.append('lib')
from lib.read_rawTriads_simple import read_rawTriads

def test_triad_loading():
    """Test loading triads from the 20131007 data."""
    
    # Path to the triad file
    data_folder = "20131007"
    triad_file = os.path.join(data_folder, "triadsraw_20131007_flag1.out")
    
    if not os.path.exists(triad_file):
        print(f"[ERROR] Triad file not found: {triad_file}")
        return None, None, None, None, None
    
    # Parameters for seismicflag=1
    xccut = 0.2
    fcut = 1
    conscut = 3
    velmin = 0.05
    velmax = 15.0
    Afit = 60
    hr1 = 0.0
    hr2 = 24.0
    
    print(f"[INFO] Opening triad file: {triad_file}")
    
    try:
        with open(triad_file, 'rb') as fid:
            detectv, stalats1, stalons1, indtri1, ntri1 = read_rawTriads(
                fid, xccut, fcut, conscut, velmin, velmax, Afit, hr1, hr2
            )
        
        print(f"[INFO] Loaded data from {triad_file}:")
        print(f"  ntri1: {ntri1}")
        print(f"  stalats1 shape: {stalats1.shape if stalats1 is not None else None}")
        print(f"  stalons1 shape: {stalons1.shape if stalons1 is not None else None}")
        print(f"  detectv shape: {detectv.shape if detectv is not None else None}")
        print(f"  indtri1 type: {type(indtri1)}")
        
        if indtri1 is not None:
            import numpy as np
            indtri_arr = np.array(indtri1)
            print(f"  indtri1 shape: {indtri_arr.shape}")
            print(f"  indtri1 dtype: {indtri_arr.dtype}")
            if indtri_arr.size > 0:
                print(f"  indtri1 range: {np.min(indtri_arr)} to {np.max(indtri_arr)}")
                print(f"  First few triads: {indtri_arr[:min(3, len(indtri_arr))]}")
                
                # Check for invalid indices
                invalid_mask = (indtri_arr < 0) | (indtri_arr >= len(stalats1))
                if np.any(invalid_mask):
                    print(f"  WARNING: Found {np.sum(invalid_mask)} invalid station indices!")
                    invalid_triads = np.any(invalid_mask, axis=1)
                    print(f"  Invalid triads: {np.where(invalid_triads)[0].tolist()}")
                    print(f"  Valid triads: {np.sum(~invalid_triads)} out of {len(indtri_arr)}")
                else:
                    print(f"  All station indices are valid (0 to {len(stalats1)-1})")
        
        # Test the plotting function directly
        print(f"\n[INFO] Testing create_detection_map function...")
        try:
            # Import the function from the main driver
            sys.path.append('.')
            from AELUMA_multiprocessing_driver2 import create_detection_map
            
            # Test the plotting function
            result = create_detection_map(
                stalats1, stalons1, detectv,
                title_suffix="Test Triad Plotting",
                save_dir=".",
                date_str="test_20131007",
                ntri=ntri1,
                indtri=indtri1
            )
            print(f"[INFO] create_detection_map returned: {result}")
            
        except Exception as plot_error:
            print(f"[ERROR] create_detection_map failed: {plot_error}")
        
        return detectv, stalats1, stalons1, indtri1, ntri1
        
    except Exception as e:
        print(f"[ERROR] Failed to load triads: {e}")
        return None, None, None, None, None

if __name__ == "__main__":
    test_triad_loading()
