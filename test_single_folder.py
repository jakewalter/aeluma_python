#!/usr/bin/env python3
"""
Test version of AELUMA_multiprocessing_driver2_full.py
Run just one folder to debug the issue.
"""

import os
import numpy as np
from AELUMA_multiprocessing_driver2_full import process_single_day_full

if __name__ == "__main__":
    # Test just one date folder
    project_folder = "/Users/jwalter/python"
    folder_name = "20200101"
    
    # Analysis parameters (same as in the multiprocessing version)
    analysis_params = {
        'xccut': 0.3,
        'conscut': 30,
        'velmin': 0.5,
        'velmax': 20,
        'abeamcut': 1,
        'celermin': 1.5,
        'celermax': 5.0,
        'tdiffcut': 50,
        'mincluster': 3,
        'XA': 500,
        'XB': 20000,
        'Afit': 45,
        'tincoarse': 7200,
        'coarsegrid': 1,
        'hr1': 0.0,
        'hr2': 24.0,
        'fcut': 1
    }
    
    print(f"Testing {folder_name} with single process...")
    result = process_single_day_full((f"{project_folder}/{folder_name}", 3, analysis_params))
    print(f"Result: {result}")
