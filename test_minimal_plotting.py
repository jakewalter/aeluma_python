#!/usr/bin/env python3
"""
Minimal headless plotting test without cartopy features
"""

import os
import sys

# Set environment variables for completely non-interactive operation
os.environ['MPLBACKEND'] = 'Agg'
os.environ['DISPLAY'] = ''
if 'DISPLAY' in os.environ:
    del os.environ['DISPLAY']
os.environ['QT_QPA_PLATFORM'] = 'offscreen'

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.ioff()

import cartopy.crs as ccrs
import numpy as np

def test_minimal_plot():
    """Test minimal plotting without features that trigger downloads"""
    print("Testing minimal Antarctic plot...")
    
    # Sample Antarctic data
    stalats = np.array([-75.1, -74.8, -76.2, -75.5])
    stalons = np.array([123.4, 125.1, 122.8, 124.6])
    
    # Create South Polar Stereographic projection
    proj = ccrs.SouthPolarStereo()
    
    # Create figure
    fig = plt.figure(figsize=(8, 6))
    ax = plt.axes(projection=proj)
    ax.set_extent([-180, 180, -90, -60], crs=ccrs.PlateCarree())
    
    # Only add gridlines (no geographic features that require downloads)
    try:
        ax.gridlines(draw_labels=False, alpha=0.3, linestyle='--', color='gray')
        print("✓ Added gridlines")
    except Exception as e:
        print(f"⚠ Could not add gridlines: {e}")
    
    # Plot stations
    ax.scatter(stalons, stalats, c='red', s=50, transform=ccrs.PlateCarree(), zorder=3)
    print("✓ Added station markers")
    
    plt.title('Minimal Antarctic Plot (No Downloads)')
    
    # Save plot
    output_path = '/tmp/test_minimal_plot.png'
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"✓ Successfully saved plot to {output_path}")
    return True

if __name__ == "__main__":
    try:
        test_minimal_plot()
        print("✅ Minimal test completed successfully - no downloads or blocking")
    except Exception as e:
        print(f"❌ Test failed: {e}")
        import traceback
        traceback.print_exc()
