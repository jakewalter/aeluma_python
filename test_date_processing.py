#!/usr/bin/env python3
"""
Test script to debug date processing issues in AELUMA_multiprocessing_driver1.py
"""

import os
import sys
import re
from datetime import date

def test_date_processing():
    """Test the date processing logic to identify issues"""
    
    print("AELUMA Date Processing Test")
    print("=" * 50)
    
    # Test cases
    test_folders = ['20100101', '20200101', '20191231', '20211225']
    
    for folder_name in test_folders:
        print(f"\nTesting folder: {folder_name}")
        print("-" * 30)
        
        # Step 1: Validate YYYYMMDD format
        if not re.match(r'^\d{8}$', folder_name):
            print(f"❌ Invalid format: {folder_name}")
            continue
        else:
            print(f"✅ Valid YYYYMMDD format")
        
        # Step 2: Parse the date components
        year = int(folder_name[:4])
        month = int(folder_name[4:6])
        day = int(folder_name[6:8])
        
        print(f"Parsed components:")
        print(f"  Year: {year}")
        print(f"  Month: {month}")
        print(f"  Day: {day}")
        
        # Step 3: Validate date
        try:
            process_date = date(year, month, day)
            print(f"✅ Valid date: {process_date}")
        except ValueError as e:
            print(f"❌ Invalid date: {e}")
            continue
        
        # Step 4: Generate output filename
        date_str = f'{year:04d}{month:02d}{day:02d}'
        print(f"Generated date_str: {date_str}")
        
        # Test with different seismic flags
        for seismicflag in [0, 1, 3]:
            fname = f'triadsraw_{date_str}_flag{seismicflag}.out'
            print(f"  Flag {seismicflag}: {fname}")
        
        # Verify date_str matches original folder_name
        if date_str == folder_name:
            print(f"✅ Date string matches input folder")
        else:
            print(f"❌ Date string mismatch! Input: {folder_name}, Generated: {date_str}")

def test_folder_path_processing():
    """Test how folder paths are processed"""
    
    print("\n\nFolder Path Processing Test")
    print("=" * 50)
    
    # Test different path scenarios
    test_paths = [
        '/Users/jwalter/python/20100101',
        '/Users/jwalter/python/20200101',
        '20100101',  # Just folder name
        '/some/other/path/20100101'
    ]
    
    for path in test_paths:
        print(f"\nTesting path: {path}")
        folder_name = os.path.basename(path)
        print(f"Extracted folder name: {folder_name}")
        
        if re.match(r'^\d{8}$', folder_name):
            year = int(folder_name[:4])
            month = int(folder_name[4:6])
            day = int(folder_name[6:8])
            date_str = f'{year:04d}{month:02d}{day:02d}'
            fname = f'triadsraw_{date_str}_flag1.out'
            print(f"Expected output: {fname}")
        else:
            print("❌ Invalid folder name format")

if __name__ == "__main__":
    test_date_processing()
    test_folder_path_processing()
    
    print("\n\nDiagnostic Complete!")
    print("If you're seeing unexpected filenames, please check:")
    print("1. The actual folder name being processed")
    print("2. Whether multiple folders are being processed")
    print("3. If there are any path parsing issues")
