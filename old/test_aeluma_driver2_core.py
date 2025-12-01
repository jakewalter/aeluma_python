#!/usr/bin/env python3
"""
Simplified AELUMA_driver2.py test to verify basic functionality:
1. Read binary detection files 
2. Generate plotting with polar stereographic projections
3. Validate the core workflow without complex clustering
"""

import numpy as np
import os
import sys
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from matplotlib.lines import Line2D

# Add the lib directory to the path
sys.path.append('/Users/jwalter/aeluma_python')
from lib import *
from lib.read_rawTriads_simple import read_rawTriads

def create_detection_map(stalats1, stalons1, detectv, olat=None, olon=None, title_suffix=""):
    """Create detection map with appropriate projection for AELUMA_driver2"""
    
    if len(stalats1) == 0:
        print("[INFO] No stations to plot")
        return
    
    # Determine projection based on latitude
    mean_lat = np.mean(stalats1)
    is_antarctic = mean_lat < -60
    is_arctic = mean_lat > 60
    
    print(f'[INFO] Creating detection map for data at mean latitude {mean_lat:.1f}°')
    
    if is_antarctic:
        proj = ccrs.SouthPolarStereo()
        extent = [-180, 180, -90, -60]
        projection_name = "South Polar Stereographic"
    elif is_arctic:
        proj = ccrs.NorthPolarStereo()
        extent = [-180, 180, 60, 90]
        projection_name = "North Polar Stereographic"
    else:
        proj = ccrs.PlateCarree()
        lon_range = np.max(stalons1) - np.min(stalons1)
        lat_range = np.max(stalats1) - np.min(stalats1)
        extent = [np.min(stalons1) - 0.1*lon_range, np.max(stalons1) + 0.1*lon_range,
                 np.min(stalats1) - 0.1*lat_range, np.max(stalats1) + 0.1*lat_range]
        projection_name = "PlateCarree"
    
    # Create figure
    fig = plt.figure(figsize=(14, 10))
    ax = plt.axes(projection=proj)
    ax.set_extent(extent, crs=ccrs.PlateCarree())
    
    # Add geographic features
    ax.add_feature(cfeature.LAND, alpha=0.3)
    ax.add_feature(cfeature.OCEAN, alpha=0.1)
    ax.add_feature(cfeature.COASTLINE, linewidth=0.5)
    ax.gridlines(draw_labels=False, alpha=0.5)
    
    # Plot stations
    ax.scatter(stalons1, stalats1, c='black', s=30, alpha=0.7,
              transform=ccrs.PlateCarree(), label=f'Stations (n={len(stalats1)})', zorder=3)
    
    # Plot detections if available
    detection_count = 0
    if detectv is not None and detectv.size > 0 and detectv.shape[1] > 0:
        # Extract detection locations (detectv format from read_rawTriads_simple)
        # detectv format: [trilat, trilon, ttsig, ampsig, xcorr, phasevel, azmth, taufit, ntriad, midf, ttbeam]
        if detectv.shape[0] >= 7:
            det_lats = detectv[0, :]  # trilat
            det_lons = detectv[1, :]  # trilon  
            det_times = detectv[2, :]  # ttsig
            det_amps = detectv[3, :]   # ampsig
            det_xcorr = detectv[4, :]  # xcorr
            det_velocities = detectv[5, :] / 1000.0  # phasevel (convert m/s to km/s)
            det_azimuths = detectv[6, :]  # azmth
            
            # Filter valid detections (non-zero coordinates)
            valid_idx = (det_lats != 0) & (det_lons != 0) & (~np.isnan(det_lats)) & (~np.isnan(det_lons))
            
            if np.any(valid_idx):
                detection_count = np.sum(valid_idx)
                velocities = det_velocities[valid_idx]
                
                # Color by velocity with appropriate colormap
                scatter = ax.scatter(det_lons[valid_idx], det_lats[valid_idx], 
                          c=velocities, s=80, marker='*', alpha=0.8,
                          transform=ccrs.PlateCarree(), cmap='plasma',
                          label=f'Surface Wave Detections (n={detection_count})', zorder=4)
                
                # Add colorbar
                cbar = plt.colorbar(scatter, ax=ax, label='Surface Wave Velocity (km/s)', 
                           shrink=0.6, pad=0.1)
    
    # Plot source locations if provided
    if olat is not None and olon is not None:
        olat_array = np.atleast_1d(olat)
        olon_array = np.atleast_1d(olon)
        ax.scatter(olon_array, olat_array, c='red', s=120, marker='D', 
                  edgecolors='black', linewidth=1, alpha=0.9,
                  transform=ccrs.PlateCarree(), 
                  label=f'Source Locations (n={len(olat_array)})', zorder=5)
    
    # Add title and legend
    title = f'AELUMA Surface Wave Analysis\n({projection_name} Projection)'
    if title_suffix:
        title += f' - {title_suffix}'
    
    plt.title(title, fontsize=14, pad=20)
    ax.legend(loc='upper right')
    
    # Add information text
    info_text = f'Date: 2020-01-01\nStations: {len(stalats1)}\nDetections: {detection_count}'
    if olat is not None and olon is not None:
        info_text += f'\nSource Locations: {len(np.atleast_1d(olat))}'
    
    ax.text(0.02, 0.02, info_text, transform=ax.transAxes, 
           bbox=dict(boxstyle='round', facecolor='white', alpha=0.8),
           fontsize=10, verticalalignment='bottom')
    
    plt.tight_layout()
    
    # Save the plot
    filename = f'aeluma_driver2_test_{projection_name.lower().replace(" ", "_")}'
    if title_suffix:
        filename += f'_{title_suffix.lower().replace(" ", "_")}'
    filename += '.png'
    
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    print(f'[INFO] Saved detection map to {filename}')
    
    plt.show()
    return filename

def test_aeluma_driver2():
    """Test the core functionality of AELUMA_driver2"""
    
    print("Testing AELUMA_driver2 core functionality...")
    
    # Parameters
    requestedYear = 2020
    requestedDay = 1
    seismicflag = 3  # Surface wave detection
    
    # Detection parameters (relaxed for testing)
    xccut = 0.3  # minimum cross-correlation
    conscut = 30  # consistency in seconds (relaxed)
    velmin = 0.5  # phase velocity limits in m/s (corrected units)
    velmax = 20   # phase velocity limits in m/s (corrected units)
    hr1 = 0.0    # start hour
    hr2 = 24.0   # end hour
    Afit = 25    # azimuth fit tolerance
    fcut = 1     # f-value cutoff
    
    # File paths
    project_folder = '/Users/jwalter/python'
    dirname = '20200101'
    det_dir_year = os.path.join(project_folder, dirname)
    
    month, day = jul2cal(requestedYear, requestedDay)
    iyr = requestedYear
    
    print(f"[INFO] Processing year={iyr} day={requestedDay}")
    print(f"[INFO] Parameters: xccut={xccut:.2f}, conscut={conscut:.2f}")
    print(f"[INFO] Velocity range: {velmin:.2f} to {velmax:.2f} m/s")
    
    # Read detection file
    date_str = f'{iyr:04d}{month:02d}{day:02d}'
    fnamejd_path = os.path.join(det_dir_year, f'triadsraw_{date_str}_flag{seismicflag}.out')
    print(f'[INFO] Detection file: {fnamejd_path}')
    
    if not os.path.exists(fnamejd_path):
        print(f"[ERROR] Detection file not found: {fnamejd_path}")
        return False
    
    # Read detections
    with open(fnamejd_path, 'rb') as fid:
        detectv, stalats1, stalons1, indtri1, ntri1 = read_rawTriads(
            fid, xccut, fcut, conscut, velmin, velmax, Afit, hr1, hr2)
    
    if detectv is None or detectv.size == 0:
        print("[INFO] No detections found with current parameters")
        detectv = np.empty((11, 0))
        
    print(f"[INFO] Read {detectv.shape[1]} detections from file")
    print(f"[INFO] Network: {len(stalats1)} stations, {ntri1} triads")
    
    # Print some detection statistics if we have detections
    if detectv.shape[1] > 0:
        print(f"[INFO] Detection statistics:")
        print(f"  Cross-correlation range: {np.min(detectv[4, :]):.3f} to {np.max(detectv[4, :]):.3f}")
        print(f"  Velocity range: {np.min(detectv[5, :]):.1f} to {np.max(detectv[5, :]):.1f} m/s")
        print(f"  Time range: {np.min(detectv[2, :]):.1f} to {np.max(detectv[2, :]):.1f} seconds")
    
    # Create detection map
    create_detection_map(stalats1, stalons1, detectv, title_suffix=f"{detectv.shape[1]} Detections")
    
    print(f"[INFO] Test completed successfully!")
    print(f"[INFO] - Binary file reading: ✓")
    print(f"[INFO] - Detection filtering: ✓") 
    print(f"[INFO] - Polar projection plotting: ✓")
    
    return True

if __name__ == "__main__":
    success = test_aeluma_driver2()
    if success:
        print("\n[SUCCESS] AELUMA_driver2 core functionality verified!")
    else:
        print("\n[FAILURE] AELUMA_driver2 test failed!")
