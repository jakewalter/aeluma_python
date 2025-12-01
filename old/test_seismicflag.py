#!/usr/bin/env python3
"""
Test version to verify seismicflag=1 parameters
"""

import os
import numpy as np
from AELUMA_multiprocessing_driver2_full import process_single_day_full

if __name__ == "__main__":
    # Test seismicflag=1 (seismic detection)
    project_folder = "/Users/jwalter/python"
    folder_name = "20200101"
    
    # Test with seismicflag=1 and empty analysis_params (should use defaults)
    analysis_params = {}
    
    print(f"Testing {folder_name} with seismicflag=1 (seismic detection)...")
    result = process_single_day_full((f"{project_folder}/{folder_name}", 1, analysis_params))
    print(f"Result: {result}")
    
    print("\n" + "="*50)
    
    # Test with seismicflag=3 (surface wave detection)
    print(f"Testing {folder_name} with seismicflag=3 (surface wave detection)...")
    result = process_single_day_full((f"{project_folder}/{folder_name}", 3, analysis_params))
    print(f"Result: {result}")
