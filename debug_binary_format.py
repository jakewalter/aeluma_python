#!/usr/bin/env python3

import numpy as np
import struct
import os

def analyze_binary_file(filename):
    """Analyze the structure of a binary file created by AELUMA_driver1.py"""
    
    if not os.path.exists(filename):
        print(f"File not found: {filename}")
        return
    
    print(f"Analyzing binary file: {filename}")
    print(f"File size: {os.path.getsize(filename)} bytes")
    
    with open(filename, 'rb') as f:
        # Read all data as float32
        all_data = np.fromfile(f, dtype=np.float32)
        print(f"Total float32 values: {len(all_data)}")
        
        # Reset file pointer and read header information
        f.seek(0)
        
        # According to AELUMA_driver1.py, the format should be:
        # 1. nsta (number of stations)
        nsta = struct.unpack('f', f.read(4))[0]
        print(f"Number of stations: {nsta}")
        
        # 2. Station latitudes (nsta values)
        stalats = np.frombuffer(f.read(int(nsta) * 4), dtype=np.float32)
        print(f"Station latitudes: {len(stalats)} values")
        
        # 3. Station longitudes (nsta values)  
        stalons = np.frombuffer(f.read(int(nsta) * 4), dtype=np.float32)
        print(f"Station longitudes: {len(stalons)} values")
        
        # 4. Number of triads
        ntri = struct.unpack('f', f.read(4))[0]
        print(f"Number of triads: {ntri}")
        
        # 5. Triad indices (ntri * 3 values)
        indtri_size = int(ntri) * 3
        indtri = np.frombuffer(f.read(indtri_size * 4), dtype=np.float32)
        print(f"Triad indices: {len(indtri)} values ({indtri_size} expected)")
        
        # 6. Frequency band (2 values)
        fband = np.frombuffer(f.read(2 * 4), dtype=np.float32)
        print(f"Frequency band: {fband}")
        
        # 7. Number of windows
        mwin = struct.unpack('f', f.read(4))[0]
        print(f"Number of windows: {mwin}")
        
        # 8. Time vector (mwin values)
        tt = np.frombuffer(f.read(int(mwin) * 4), dtype=np.float32)
        print(f"Time vector: {len(tt)} values")
        
        # 9. Detection data matrices (each ntri x mwin)
        matrices = ['velsave', 'azsave', 'xcsave', 'rmssave', 'asave', 'tritsum', 'ttbeam', 'ampbeam']
        expected_matrix_size = int(ntri) * int(mwin)
        
        remaining_data = len(all_data) - (f.tell() // 4)
        print(f"Remaining data after header: {remaining_data} values")
        print(f"Expected per matrix: {expected_matrix_size} values")
        print(f"Expected total for {len(matrices)} matrices: {expected_matrix_size * len(matrices)} values")
        
        for i, matrix_name in enumerate(matrices):
            if remaining_data >= expected_matrix_size:
                matrix_data = np.frombuffer(f.read(expected_matrix_size * 4), dtype=np.float32)
                print(f"{matrix_name}: {len(matrix_data)} values")
                remaining_data -= expected_matrix_size
            else:
                print(f"{matrix_name}: Not enough data remaining ({remaining_data} < {expected_matrix_size})")
                break
        
        print(f"Data remaining after all matrices: {remaining_data} values")

if __name__ == "__main__":
    filename = "/Users/jwalter/python/20200101/triadsraw_20200101_flag3.out"
    analyze_binary_file(filename)
