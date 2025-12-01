#!/usr/bin/env python3
"""
Test script for headless plotting with cartopy
"""

import os
import sys

# Set environment variables for completely non-interactive operation
os.environ['MPLBACKEND'] = 'Agg'
os.environ['DISPLAY'] = ''  # Disable X11 display
if 'DISPLAY' in os.environ:
    del os.environ['DISPLAY']
# Disable cartopy data downloads
os.environ['CARTOPY_USER_BACKGROUNDS'] = 'false'
os.environ['CARTOPY_CONFIG_DIR'] = '/tmp'
# Additional matplotlib safeguards
os.environ['QT_QPA_PLATFORM'] = 'offscreen'

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.ioff()

# Configure cartopy for offline operation before importing
import cartopy
cartopy.config['pre_existing_data_dir'] = '/tmp'
cartopy.config['data_dir'] = '/tmp'
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import numpy as np

def test_antarctic_plot():
    """Test Antarctic plotting that was causing issues"""
    print("Testing Antarctic plot creation...")
    
    # Sample Antarctic data
    stalats = np.array([-75.1, -74.8, -76.2, -75.5])
    stalons = np.array([123.4, 125.1, 122.8, 124.6])
    
    # Create South Polar Stereographic projection
    proj = ccrs.SouthPolarStereo()
    
    # Create figure
    fig = plt.figure(figsize=(8, 6))
    ax = plt.axes(projection=proj)
    ax.set_extent([-180, 180, -90, -60], crs=ccrs.PlateCarree())
    
    # Add geographic features with error handling
    try:
        ax.add_feature(cfeature.LAND, alpha=0.3, facecolor='lightgray')
        print("✓ Added land features")
    except Exception as e:
        print(f"⚠ Could not add land features: {e}")
    
    try:
        ax.add_feature(cfeature.OCEAN, alpha=0.1, facecolor='lightblue')
        print("✓ Added ocean features")
    except Exception as e:
        print(f"⚠ Could not add ocean features: {e}")
    
    try:
        ax.add_feature(cfeature.COASTLINE, linewidth=0.5, edgecolor='black')
        print("✓ Added coastline features")
    except Exception as e:
        print(f"⚠ Could not add coastline features: {e}")
    
    try:
        ax.gridlines(draw_labels=False, alpha=0.5, linestyle='--')
        print("✓ Added gridlines")
    except Exception as e:
        print(f"⚠ Could not add gridlines: {e}")
    
    # Plot stations
    ax.scatter(stalons, stalats, c='red', s=50, transform=ccrs.PlateCarree(), zorder=3)
    print("✓ Added station markers")
    
    plt.title('Test Antarctic Plot')
    
    # Save plot
    output_path = '/tmp/test_antarctic_plot.png'
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"✓ Successfully saved plot to {output_path}")
    return True

if __name__ == "__main__":
    try:
        test_antarctic_plot()
        print("✅ Test completed successfully - no blocking detected")
    except Exception as e:
        print(f"❌ Test failed: {e}")
        import traceback
        traceback.print_exc()
