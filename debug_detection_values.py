#!/usr/bin/env python3

import numpy as np
import struct
import os
import sys
sys.path.append('/Users/jwalter/aeluma_python')
from lib.read_rawTriads_simple import read_rawTriads
import matplotlib.pyplot as plt

def debug_detection_values():
    """Debug the detection values to understand why no detections pass quality cuts"""
    
    filename = "/Users/jwalter/python/20200101/triadsraw_20200101_flag3.out"
    
    if not os.path.exists(filename):
        print(f"File not found: {filename}")
        return
    
    # Open file and read with very permissive cuts to get all data
    with open(filename, 'rb') as fid:
        # Use very permissive quality cuts
        xccut = 0.0   # No minimum cross-correlation
        fcut = 0.0    # No minimum f-value
        Tconscut = 999.0  # Very high consistency limit
        vphmin = 0.0   # No minimum velocity
        vphmax = 99999.0  # Very high maximum velocity
        Afit = 360.0   # No azimuth fit limit
        hr1 = 0.0      # Start from beginning
        hr2 = 24.0     # Go to end
        
        detectv, stalats, stalons, indtri, ntri = read_rawTriads(
            fid, xccut, fcut, Tconscut, vphmin, vphmax, Afit, hr1, hr2)
    
    if detectv is None or detectv.size == 0:
        print("No detections found even with very permissive cuts")
        return
        
    print(f"Found {detectv.shape[1]} detections with permissive cuts")
    
    # Analyze the detection values
    if detectv.shape[1] > 0:
        print("\nDetection statistics:")
        print(f"Cross-correlation range: {np.min(detectv[4, :]):.3f} to {np.max(detectv[4, :]):.3f}")
        print(f"Velocity range: {np.min(detectv[5, :]):.1f} to {np.max(detectv[5, :]):.1f} m/s")
        print(f"Azimuth range: {np.min(detectv[6, :]):.1f} to {np.max(detectv[6, :]):.1f} degrees")
        print(f"Consistency (taufit) range: {np.min(detectv[7, :]):.3f} to {np.max(detectv[7, :]):.3f}")
        print(f"Time range: {np.min(detectv[2, :]):.1f} to {np.max(detectv[2, :]):.1f} seconds")
        
        # Check how many would pass various quality cuts
        quality_cuts = [
            (0.1, "xccut >= 0.1"),
            (0.2, "xccut >= 0.2"), 
            (0.3, "xccut >= 0.3"),
            (0.4, "xccut >= 0.4"),
            (0.5, "xccut >= 0.5"),
            (0.6, "xccut >= 0.6")
        ]
        
        print("\nDetections passing different cross-correlation cuts:")
        for cut, desc in quality_cuts:
            count = np.sum(detectv[4, :] >= cut)
            print(f"  {desc}: {count} detections")
        
        # Check velocity cuts
        vel_cuts = [
            (2500, 5000, "velmin=2500, velmax=5000 m/s"),
            (2000, 6000, "velmin=2000, velmax=6000 m/s"),
            (1000, 8000, "velmin=1000, velmax=8000 m/s")
        ]
        
        print("\nDetections passing different velocity cuts:")
        for vmin, vmax, desc in vel_cuts:
            count = np.sum((detectv[5, :] >= vmin) & (detectv[5, :] <= vmax))
            print(f"  {desc}: {count} detections")
        
        # Check consistency cuts  
        cons_cuts = [
            (5, "conscut <= 5"),
            (10, "conscut <= 10"),
            (15, "conscut <= 15"),
            (30, "conscut <= 30"),
            (50, "conscut <= 50")
        ]
        
        print("\nDetections passing different consistency cuts:")
        for cut, desc in cons_cuts:
            count = np.sum(detectv[7, :] <= cut)
            print(f"  {desc}: {count} detections")
        
        # Plot histograms
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        
        axes[0,0].hist(detectv[4, :], bins=50, alpha=0.7)
        axes[0,0].set_xlabel('Cross-correlation')
        axes[0,0].set_ylabel('Count')
        axes[0,0].set_title('Cross-correlation Distribution')
        axes[0,0].axvline(0.3, color='red', linestyle='--', label='xccut=0.3')
        axes[0,0].legend()
        
        axes[0,1].hist(detectv[5, :], bins=50, alpha=0.7)
        axes[0,1].set_xlabel('Velocity (m/s)')
        axes[0,1].set_ylabel('Count')
        axes[0,1].set_title('Velocity Distribution')
        axes[0,1].axvline(2500, color='red', linestyle='--', label='velmin=2500')
        axes[0,1].axvline(5000, color='red', linestyle='--', label='velmax=5000')
        axes[0,1].legend()
        
        axes[1,0].hist(detectv[6, :], bins=50, alpha=0.7)
        axes[1,0].set_xlabel('Azimuth (degrees)')
        axes[1,0].set_ylabel('Count')
        axes[1,0].set_title('Azimuth Distribution')
        
        axes[1,1].hist(detectv[7, :], bins=50, alpha=0.7)
        axes[1,1].set_xlabel('Consistency (taufit)')
        axes[1,1].set_ylabel('Count')
        axes[1,1].set_title('Consistency Distribution')
        axes[1,1].axvline(30, color='red', linestyle='--', label='conscut=30')
        axes[1,1].legend()
        
        plt.tight_layout()
        plt.savefig('detection_value_analysis.png', dpi=300, bbox_inches='tight')
        print(f"\nSaved detection analysis plot to detection_value_analysis.png")
        plt.show()
        
        # Test with very relaxed cuts
        print("\nTesting with very relaxed cuts:")
        xccut_test = 0.1
        conscut_test = 50.0
        velmin_test = 1000
        velmax_test = 8000
        
        mask = (
            (detectv[4, :] >= xccut_test) &
            (detectv[5, :] >= velmin_test) & (detectv[5, :] <= velmax_test) &
            (detectv[7, :] <= conscut_test)
        )
        
        relaxed_count = np.sum(mask)
        print(f"Detections with xccut={xccut_test}, conscut={conscut_test}, vel=[{velmin_test},{velmax_test}]: {relaxed_count}")
        
        if relaxed_count > 0:
            print("Sample detection values that pass relaxed cuts:")
            valid_indices = np.where(mask)[0][:5]  # Show first 5
            for i in valid_indices:
                print(f"  Det {i}: xcorr={detectv[4,i]:.3f}, vel={detectv[5,i]:.1f}, az={detectv[6,i]:.1f}, cons={detectv[7,i]:.3f}")

if __name__ == "__main__":
    debug_detection_values()
