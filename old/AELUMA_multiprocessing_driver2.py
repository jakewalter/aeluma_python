#!/usr/bin/env python3
"""
AELUMA_multiprocessing_driver2_full.py

Complete multiprocessing version of AELUMA_driver2.py for parallelizing seismic/infrasound/surface wave 
detection analysis over multiple days/data folders.

This script processes multiple days in parallel using Python multiprocessing, performing:
- Detection reading and filtering
- Straggler removal 
- Clustering analysis
- Grid search refinement
- Source location estimation
- Output file generation

Supports all detection types:
- seismicflag = 0: Infrasound detection
- seismicflag = 1: Seismic detection  
- seismicflag = 3: Surface wave detection
- seismicflag = 4: Surface wave detection (AELUMA_driver1 params)
- seismicflag = 5: Short-distance high-frequency detection

Parameters are automatically set based on seismicflag to match AELUMA_driver2.py behavior.

Based on AELUMA_driver2.py
"""

import numpy as np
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

import time
import glob
import multiprocessing as mp
import argparse
from datetime import datetime, timedelta, date
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend for multiprocessing
import matplotlib.pyplot as plt
# Ensure completely non-interactive mode
plt.ioff()  # Turn off interactive mode

# Configure cartopy for offline operation before importing
import cartopy
cartopy.config['pre_existing_data_dir'] = '/tmp'
cartopy.config['data_dir'] = '/tmp'
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from matplotlib.lines import Line2D
from pyproj import Geod

# Add the lib directory to the path
sys.path.append('/Users/jwalter/aeluma_python')
from lib import *
from lib.read_rawTriads_simple import read_rawTriads

def create_detection_map(stalats1, stalons1, detectv, olat=None, olon=None, title_suffix="", save_dir=".", date_str="", ntri=None, indtri=None, source_details=None):
    """Create enhanced detection map with appropriate projection matching AELUMA_driver1.py style"""
    
    if len(stalats1) == 0:
        print(f"[INFO] No stations to plot for {date_str}")
        return None
    
    # Ensure matplotlib is in non-interactive mode for this process
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.ioff()  # Ensure interactive mode is off
    
    # Configure cartopy for completely offline operation and ensure ccrs is available
    try:
        import cartopy
        cartopy.config['pre_existing_data_dir'] = '/tmp'
        cartopy.config['data_dir'] = '/tmp'
        import cartopy.crs as ccrs
        import cartopy.feature as cfeature
    except ImportError as e:
        print(f"[ERROR] Failed to import cartopy: {e}")
        return None
    
    # Determine projection based on latitude (matching AELUMA_driver1.py logic)
    mean_lat = np.mean(stalats1)
    is_antarctic = mean_lat < -60
    is_arctic = mean_lat > 60
    
    print(f'[INFO] Creating enhanced map visualization for data at mean latitude {mean_lat:.1f}°')
    
    if is_antarctic:
        # Use South Polar Stereographic projection for Antarctic data
        proj = ccrs.SouthPolarStereo()
        extent = [-180, 180, -90, -60]  # Full Antarctic view
        projection_name = "South Polar Stereographic"
        print('[INFO] Using South Polar Stereographic projection for Antarctic data')
    elif is_arctic:
        # Use North Polar Stereographic projection for Arctic data
        proj = ccrs.NorthPolarStereo()
        extent = [-180, 180, 60, 90]  # Full Arctic view
        projection_name = "North Polar Stereographic"
        print('[INFO] Using North Polar Stereographic projection for Arctic data')
    else:
        # Use PlateCarree for mid-latitude data
        proj = ccrs.PlateCarree()
        lon_range = np.max(stalons1) - np.min(stalons1)
        lat_range = np.max(stalats1) - np.min(stalats1)
        extent = [np.min(stalons1) - 0.1*lon_range, np.max(stalons1) + 0.1*lon_range,
                 np.min(stalats1) - 0.1*lat_range, np.max(stalats1) + 0.1*lat_range]
        projection_name = "PlateCarree"
        print('[INFO] Using PlateCarree projection for mid-latitude data')
    
    fig = plt.figure(figsize=(14, 10))
    ax = plt.axes(projection=proj)
    
    # Set extent
    if is_antarctic:
        ax.set_extent([-180, 180, -90, -60], crs=ccrs.PlateCarree())
    elif is_arctic:
        ax.set_extent([-180, 180, 60, 90], crs=ccrs.PlateCarree())
    else:
        ax.set_extent(extent, crs=ccrs.PlateCarree())
    
    # Add basic geographic features (avoid downloads by using minimal features)
    # Skip complex features that might trigger downloads in headless environments
    try:
        # Only add basic gridlines which don't require data downloads
        ax.gridlines(draw_labels=False, alpha=0.3, linestyle='--', color='gray')
        print("[DEBUG] Added basic gridlines")
    except Exception as ge:
        print(f"[WARN] Could not add gridlines: {ge}")
        # Continue without gridlines if they fail
    
    # Plot stations as small black circles (matching AELUMA_driver1.py)
    ax.scatter(stalons1, stalats1, c='black', s=20, alpha=0.7,
              transform=ccrs.PlateCarree(), label=f'Stations (n={len(stalats1)})', zorder=3)
    
    # Draw triad connections if provided (matching AELUMA_driver1.py)
    triad_count = 0
    if ntri is not None and indtri is not None and ntri > 0:
        triad_count = ntri
        # Calculate triad centroids
        clon = np.zeros(ntri)
        clat = np.zeros(ntri)
        
        for jtri in range(ntri):
            if jtri < len(indtri):
                try:
                    triad_stations = indtri[jtri, :].astype(int)
                    # Ensure indices are valid
                    if np.all(triad_stations < len(stalats1)) and np.all(triad_stations >= 0):
                        tri_lats = stalats1[triad_stations]
                        tri_lons = stalons1[triad_stations]
                        
                        # Calculate centroid
                        clon[jtri] = np.mean(tri_lons)
                        clat[jtri] = np.mean(tri_lats)
                        
                        # Draw each edge of the triangle as a great-circle path
                        for j in range(3):
                            start_lon, start_lat = tri_lons[j], tri_lats[j]
                            end_lon, end_lat = tri_lons[(j+1) % 3], tri_lats[(j+1) % 3]
                            
                            # Use cartopy's geodesic plotting for great-circle paths
                            ax.plot([start_lon, end_lon], [start_lat, end_lat], 
                                   'blue', alpha=0.4, linewidth=1,
                                   transform=ccrs.Geodetic(), zorder=2)
                except (IndexError, ValueError) as e:
                    continue
        
        # Plot triad centroids as larger red X markers (matching AELUMA_driver1.py)
        valid_centroids = (clon != 0) | (clat != 0)
        if np.any(valid_centroids):
            ax.scatter(clon[valid_centroids], clat[valid_centroids], c='red', s=100, marker='x', linewidth=3,
                      transform=ccrs.PlateCarree(), label=f'Triad Centroids (n={np.sum(valid_centroids)})', zorder=4)
    
    # Plot detections if available
    detection_count = 0
    if detectv is not None and detectv.size > 0 and detectv.shape[1] > 0:
        if detectv.shape[0] >= 7:
            det_lats = detectv[0, :]  # trilat
            det_lons = detectv[1, :]  # trilon  
            det_velocities = detectv[5, :] / 1000.0  # phasevel (convert m/s to km/s)
            
            # Filter valid detections (non-zero coordinates)
            valid_idx = (det_lats != 0) & (det_lons != 0) & (~np.isnan(det_lats)) & (~np.isnan(det_lons))
            
            if np.any(valid_idx):
                detection_count = np.sum(valid_idx)
                velocities = det_velocities[valid_idx]
                
                # Color by velocity with appropriate colormap
                scatter = ax.scatter(det_lons[valid_idx], det_lats[valid_idx], 
                          c=velocities, s=80, marker='*', alpha=0.8,
                          transform=ccrs.PlateCarree(), cmap='plasma',
                          label=f'Detections (n={detection_count})', zorder=5,
                          edgecolors='black', linewidth=0.5)
                
                # Add colorbar
                cbar = plt.colorbar(scatter, ax=ax, label='Phase Velocity (km/s)', 
                           shrink=0.6, pad=0.1)
                cbar.ax.tick_params(labelsize=10)
    
    # Plot source locations if provided
    source_count = 0
    ellipse_count = 0
    if olat is not None and olon is not None:
        olat_array = np.atleast_1d(olat)
        olon_array = np.atleast_1d(olon)
        # Filter out None values
        valid_sources = [(lat, lon) for lat, lon in zip(olat_array, olon_array) if lat is not None and lon is not None]
        if valid_sources:
            source_lats = [loc[0] for loc in valid_sources]
            source_lons = [loc[1] for loc in valid_sources]
            source_count = len(valid_sources)
            
            ax.scatter(source_lons, source_lats, c='red', s=120, marker='D', 
                      edgecolors='black', linewidth=1, alpha=0.9,
                      transform=ccrs.PlateCarree(), 
                      label=f'Source Locations (n={source_count})', zorder=6)
    
    # Plot error ellipses for source locations if provided
    if source_details and len(source_details) > 0:
        from matplotlib.patches import Ellipse
        import matplotlib.transforms as transforms
        
        print(f"[DEBUG] Attempting to plot {len(source_details)} ellipses")
        
        for i, detail in enumerate(source_details):
            try:
                lat = detail['lat']
                lon = detail['lon']
                min_axis = detail['min_axis']  # EMinAx (km)
                maj_axis = detail['maj_axis']  # EMajAx (km)
                angle = detail['angle']        # ElAngl (degrees)
                
                print(f"[DEBUG] Ellipse {i+1}: lat={lat:.2f}, lon={lon:.2f}, min={min_axis:.3f}, maj={maj_axis:.3f}, angle={angle:.1f}")
                
                # Handle case where minor axis is 0 or very small
                if min_axis <= 0.001:  # If minor axis is essentially 0
                    min_axis = max(0.1, maj_axis * 0.1)  # Set to 10% of major axis or 0.1 km minimum
                    print(f"[DEBUG] Adjusted minor axis from ~0 to {min_axis:.3f} km")
                
                # Skip if ellipse parameters are still invalid
                if min_axis <= 0 or maj_axis <= 0:
                    print(f"[DEBUG] Skipping ellipse {i+1} - invalid axes")
                    continue
                
                # Convert ellipse dimensions from km to degrees (rough approximation)
                # At the equator: 1 degree ≈ 111 km
                lat_scale = 111.0  # km per degree latitude
                lon_scale = 111.0 * np.cos(np.radians(lat))  # km per degree longitude at this latitude
                
                # Convert ellipse axes from km to degrees
                maj_axis_deg = maj_axis / lat_scale
                min_axis_deg = min_axis / lat_scale
                
                print(f"[DEBUG] Ellipse {i+1} in degrees: width={2*min_axis_deg:.4f}°, height={2*maj_axis_deg:.4f}°")
                
                # Create ellipse - use width and height (diameters, not radii)
                ellipse = Ellipse((lon, lat), width=2*min_axis_deg, height=2*maj_axis_deg,
                                angle=angle, transform=ccrs.PlateCarree(),
                                facecolor='none', edgecolor='orange', linewidth=2, alpha=0.8,
                                zorder=7)
                
                ax.add_patch(ellipse)
                ellipse_count += 1
                print(f"[DEBUG] Successfully added ellipse {i+1}")
                
            except Exception as e:
                print(f"[WARNING] Failed to plot ellipse {i+1} for source at {detail.get('lat', 'unknown')}, {detail.get('lon', 'unknown')}: {e}")
                continue
        
        if ellipse_count > 0:
            print(f"[INFO] Successfully plotted {ellipse_count} error ellipses")
        else:
            print(f"[WARNING] No ellipses were plotted despite {len(source_details)} source details available")
    
    # Add enhanced title and legend
    title = f'AELUMA Detection Analysis - {date_str}'
    if is_antarctic:
        title += ' (Antarctic Data)'
    elif is_arctic:
        title += ' (Arctic Data)'
    
    if title_suffix:
        title += f'\n{title_suffix}'
    
    plt.title(title, fontsize=14, pad=20, fontweight='bold')
    
    # Create custom legend entries matching AELUMA_driver1.py style
    legend_elements = [
        Line2D([0], [0], marker='o', color='w', markerfacecolor='black', 
               markersize=6, label=f'Stations (n={len(stalats1)})'),
    ]
    
    if triad_count > 0:
        legend_elements.extend([
            Line2D([0], [0], color='blue', alpha=0.4, linewidth=2, 
                   label=f'Triad Connections'),
            Line2D([0], [0], marker='x', color='red', linewidth=2, markersize=10,
                   linestyle='None', label=f'Triad Centroids (n={triad_count})')
        ])
    
    if detection_count > 0:
        legend_elements.append(
            Line2D([0], [0], marker='*', color='purple', linewidth=0, markersize=10,
                   label=f'Detections (n={detection_count})')
        )
    
    if source_count > 0:
        legend_elements.append(
            Line2D([0], [0], marker='D', color='red', linewidth=0, markersize=8,
                   label=f'Source Locations (n={source_count})')
        )
    
    if ellipse_count > 0:
        legend_elements.append(
            Line2D([0], [0], color='orange', linewidth=2,
                   label=f'Error Ellipses (n={ellipse_count})')
        )
    
    ax.legend(handles=legend_elements, loc='upper right', framealpha=0.9)
    
    # Add information text with enhanced styling
    info_text = f'Date: {date_str}\\nStations: {len(stalats1)}'
    if triad_count > 0:
        info_text += f'\\nTriads: {triad_count}'
    if detection_count > 0:
        info_text += f'\\nDetections: {detection_count}'
    if source_count > 0:
        info_text += f'\\nSources: {source_count}'
    if ellipse_count > 0:
        info_text += f'\\nEllipses: {ellipse_count}'
    
    ax.text(0.02, 0.02, info_text, transform=ax.transAxes, 
           bbox=dict(boxstyle='round', facecolor='white', alpha=0.8),
           fontsize=10, verticalalignment='bottom')
    
    plt.tight_layout()
    
    # Save the plot with enhanced filename
    filename = f'aeluma_detection_map_{date_str}'
    if is_antarctic:
        filename += '_south_polar_stereographic'
    elif is_arctic:
        filename += '_north_polar_stereographic'
    
    if detection_count > 0:
        filename += f'_{detection_count}_detections'
    
    filename += '.png'
    
    full_path = os.path.join(save_dir, filename)
    plt.savefig(full_path, dpi=300, bbox_inches='tight')
    print(f'[INFO] Saved detection map to {filename}')
    
    plt.close()  # Close figure to save memory
    
    return full_path

def process_single_day_full(args):
    """Process a single day's data with complete AELUMA_driver2 analysis - designed for multiprocessing"""
    
    data_folder, seismicflag, analysis_params, makeplots, overwrite = args
    
    # Extract day info from folder name
    folder_name = os.path.basename(data_folder)
    if len(folder_name) != 8:  # YYYYMMDD format
        return {"status": "error", "date": folder_name, "message": f"Invalid folder name format: {folder_name}"}
    
    try:
        year = int(folder_name[:4])
        month = int(folder_name[4:6])
        day = int(folder_name[6:8])
        date_obj = date(year, month, day)
        
        # Convert to Julian day for compatibility
        jan_1 = date(year, 1, 1)
        julian_day = (date_obj - jan_1).days + 1;
        
    except ValueError:
        return {"status": "error", "date": folder_name, "message": f"Could not parse date from folder: {folder_name}"}
    
    print(f"[INFO] Processing {folder_name} (Julian day {julian_day}) - Full Analysis")
    
    # Analysis parameters - set based on seismicflag to match MATLAB reference
    if seismicflag == 1:  # Seismic source detection
        xccut = 0.4
        conscut = 5
        velmin = 2000
        velmax = 10000
        abeamcut = 2
        celermin = 2.5
        celermax = 7.5
        tdiffcut = 30
        mincluster = 6
        XA = 800
        XB = 2500
        Afit = 50
        tincoarse = 60
        coarsegrid = 4
        hr1 = 0.0
        hr2 = 24.0
        fcut = 1
    elif seismicflag == 3:  # Surface wave source detection
        xccut = 0.3
        conscut = 30
        velmin = 0.5
        velmax = 20
        abeamcut = 1
        celermin = 1.5
        celermax = 5.0
        tdiffcut = 50  # 5 / flo where flo=0.1
        mincluster = 3
        XA = 500
        XB = 20000
        Afit = 45
        tincoarse = 7200
        coarsegrid = 1
        hr1 = 0.0
        hr2 = 24.0
        fcut = 1
    elif seismicflag == 4:  # Surface wave source detection (AELUMA_driver1.py parameters)
        xccut = 0.3
        conscut = 30
        velmin = 0.5
        velmax = 20
        abeamcut = 1
        celermin = 1.5
        celermax = 5.0
        tdiffcut = 50  # 5 / flo where flo=0.1
        mincluster = 3
        XA = 500
        XB = 20000
        Afit = 45
        tincoarse = 7200
        coarsegrid = 1
        hr1 = 0.0
        hr2 = 24.0
        fcut = 1
    elif seismicflag == 5:  # Short-distance high-frequency detection (less permissive)
        xccut = 0.0           # Allow all cross-correlation values
        conscut = 0           # Allow all consecutive detections
        velmin = 0.0          # Allow zero velocity
        velmax = 100          # Allow extremely high velocity
        abeamcut = 0          # No abeam cut
        celermin = 0.0       # Minimum celerity (km/s), more realistic
        celermax = 5.0       # Maximum celerity (km/s), more realistic
        tdiffcut = 1e6        # Allow very large time differences
        mincluster = 1        # Allow clusters of size 1
        XA = 0             # Minimum cluster radius (km)
        XB = 1000            # Maximum cluster radius (km)
        Afit = 30             # Azimuth fit window (deg)
        tincoarse = 60      # Coarse time window (s)
        coarsegrid = 1        # Coarsest grid
        hr1 = 0.0
        hr2 = 24.0
        fcut = 0              # No frequency cut
    else:  # Infrasound source detection (seismicflag == 0)
        xccut = 0.5
        conscut = 50
        velmin = 250
        velmax = 8000
        abeamcut = 3
        celermin = 0.25
        celermax = 0.36
        tdiffcut = 60
        mincluster = 3
        XA = 500
        XB = 20000
        Afit = 45
        tincoarse = 7200
        coarsegrid = 1
        hr1 = 0.0
        hr2 = 24.0
        fcut = 1
    
    # Allow override from analysis_params if provided
    xccut = analysis_params.get('xccut', xccut)
    conscut = analysis_params.get('conscut', conscut) 
    velmin = analysis_params.get('velmin', velmin)
    velmax = analysis_params.get('velmax', velmax)
    abeamcut = analysis_params.get('abeamcut', abeamcut)
    celermin = analysis_params.get('celermin', celermin)
    celermax = analysis_params.get('celermax', celermax)
    tdiffcut = analysis_params.get('tdiffcut', tdiffcut)
    mincluster = analysis_params.get('mincluster', mincluster)
    XA = analysis_params.get('XA', XA)
    XB = analysis_params.get('XB', XB)
    Afit = analysis_params.get('Afit', Afit)
    tincoarse = analysis_params.get('tincoarse', tincoarse)
    coarsegrid = analysis_params.get('coarsegrid', coarsegrid)
    hr1 = analysis_params.get('hr1', hr1)
    hr2 = analysis_params.get('hr2', hr2)
    fcut = analysis_params.get('fcut', fcut)
    
    # Look for detection file
    detection_file = os.path.join(data_folder, f'triadsraw_{folder_name}_flag{seismicflag}.out')
    
    if not os.path.exists(detection_file):
        return {
            "status": "no_data", 
            "date": folder_name,
            "message": f"Detection file not found: {detection_file}"
        }
    
    try:
        # STEP 1: Read detections
        print(f"[INFO] {folder_name}: Reading detections...")
        with open(detection_file, 'rb') as fid:
            detectv, stalats1, stalons1, indtri1, ntri1 = read_rawTriads(
                fid, xccut, fcut, conscut, velmin, velmax, Afit, hr1, hr2)
        
        if detectv is None or detectv.size == 0:
            detectv = np.empty((11, 0))
            stalats1 = np.empty(0)
            stalons1 = np.empty(0)
            indtri1 = np.empty((0, 3), dtype=int)
            ntri1 = 0
            initial_detection_count = 0
        else:
            detectv = np.asarray(detectv)
            stalats1 = np.asarray(stalats1)
            stalons1 = np.asarray(stalons1)
            indtri1 = np.asarray(indtri1)
            
            if detectv.ndim == 1:
                detectv = detectv.reshape(-1, 1)
            elif detectv.ndim == 0:
                detectv = np.empty((11, 0))
                
            initial_detection_count = detectv.shape[1]
        
        if initial_detection_count == 0:
            print(f"[INFO] {folder_name}: No detections available for analysis")
            return {
                "status": "no_detections",
                "date": folder_name,
                "julian_day": julian_day,
                "detection_count": 0,
                "station_count": len(stalats1),
                "triad_count": ntri1,
                "clusters_found": 0,
                "message": "No detections found"
            }
        
        # Continue processing...
        stalats = stalats1.copy()
        stalons = stalons1.copy()
        indtri = indtri1.copy()
        ntri = ntri1

        # Extract data vectors
        trilat = detectv[0, :]
        trilon = detectv[1, :]
        ttsig = detectv[2, :]
        ntriad = detectv[10, :].astype(int)
        ndetect = len(trilat)

        # Debug: Check for detections with zero velocity (phasevel in m/s, index 5)
        if detectv.shape[0] > 5:
            phasevel = detectv[5, :]
            zero_vel_idx = np.where(phasevel == 0)[0]
            n_zero_vel = len(zero_vel_idx)
            if n_zero_vel > 0:
                print(f"[DEBUG] {folder_name}: {n_zero_vel} detections with zero velocity found out of {ndetect} detections.")
                for idx in zero_vel_idx:
                    print(f"[DEBUG]   Detection {idx}: lat={trilat[idx]:.4f}, lon={trilon[idx]:.4f}, phasevel={phasevel[idx]}, ttsig={ttsig[idx]:.4f}, ntriad={ntriad[idx]}")
            else:
                print(f"[DEBUG] {folder_name}: No detections with zero velocity.")
        else:
            print(f"[DEBUG] {folder_name}: detectv does not have phase velocity column (index 5). Shape: {detectv.shape}")

        print(f"[INFO] {folder_name}: Initial detections: {ndetect}")
        
        # STEP 2: Remove stragglers (skip for surface waves and seismicflag=5)
        if seismicflag == 3 or seismicflag == 4 or seismicflag == 5:
            print(f"[INFO] {folder_name}: Skipping straggler removal for surface wave or maximally permissive detection...")
            active_indices = np.arange(ndetect)
            # No removal for seismicflag=5
        else:
            print(f"[INFO] {folder_name}: Removing stragglers...")
            active_indices = np.arange(ndetect)
            while True:
                iloner = flagStragglers(trilat[active_indices], trilon[active_indices], ttsig[active_indices],
                                        np.arange(len(active_indices)), mincluster, celermin)
                if len(iloner) > 0:
                    indices_to_remove = active_indices[iloner]
                    active_indices = np.setdiff1d(active_indices, indices_to_remove, assume_unique=True)
                    print(f'[INFO] {folder_name}: {len(iloner)} isolated detections removed')
                else:
                    break
            
            # Keep only the non-straggler detections
            detectv = detectv[:, active_indices]
            trilat = detectv[0, :]
            trilon = detectv[1, :]
            ttsig = detectv[2, :]
            ntriad = detectv[10, :].astype(int)
            ndetect = len(trilat)
        
        if ndetect < mincluster:
            print(f"[INFO] {folder_name}: Too few detections after straggler removal: {ndetect}")
            return {
                "status": "insufficient_data",
                "date": folder_name,
                "julian_day": julian_day,
                "detection_count": ndetect,
                "station_count": len(stalats1),
                "triad_count": ntri1,
                "clusters_found": 0,
                "message": f"Only {ndetect} detections after filtering"
            }
        
        print(f"[INFO] {folder_name}: Detections after filtering: {ndetect}")
        
        # STEP 3: Clustering
        print(f"[INFO] {folder_name}: Starting clustering analysis...")
        
        # Set up grid search region
        grid_step = 1.0 / coarsegrid
        sthlat_grid = np.floor(np.min(trilat) * coarsegrid) / coarsegrid - 3.0
        nthlat_grid = np.ceil(np.max(trilat) * coarsegrid) / coarsegrid + 3.0
        wstlon_grid = np.floor(np.min(trilon) * coarsegrid) / coarsegrid - 5.0
        estlon_grid = np.ceil(np.max(trilon) * coarsegrid) / coarsegrid + 5.0
        testlat_vec = np.arange(sthlat_grid, nthlat_grid + grid_step/2, grid_step)
        testlon_vec = np.arange(wstlon_grid, estlon_grid + grid_step/2, grid_step)
        # DEEP-DEBUG: Print grid and detection stats
        print("\n================ DEEP-DEBUG (GRID & INPUT) ================")
        print(f"sthlat_grid: {sthlat_grid}, nthlat_grid: {nthlat_grid}")
        print(f"testlat_vec: {testlat_vec}")
        print(f"testlon_vec: {testlon_vec}")
        print(f"trilat (detection lats): {trilat}")
        print(f"trilon (detection lons): {trilon}")
        print(f"trilat min: {np.min(trilat)}, max: {np.max(trilat)}, mean: {np.mean(trilat)}")
        print(f"trilon min: {np.min(trilon)}, max: {np.max(trilon)}, mean: {np.mean(trilon)}")
        print("==========================================================\n")
        # Grid indicating active cells for search
        onoffgrid = np.ones((len(testlon_vec), len(testlat_vec)), dtype=int)
        # Precompute distance/azimuth from triads to grid points
        distgrid, azgrid = grid_AzRange(trilat, trilon, testlat_vec, testlon_vec)
        
        # Clustering loop
        active_indices = np.arange(ndetect)
        ncluster = 0
        max_clusters_per_day = 250

        cluster_indices = []
        Mcluster = []
        Mbestlat = []
        Mbestlon = []
        Merrlat = []
        Merrlon = []
        Mbesttime = []

        while len(active_indices) >= mincluster and ncluster < max_clusters_per_day:
            current_ntriad = ntriad[active_indices]

            # DEEP-DEBUG: Print what is being passed to Count_group2
            print("\n================ DEEP-DEBUG (CLUSTERING INPUT) ================")
            print(f"active_indices: {active_indices}")
            print(f"trilat[active_indices]: {trilat[active_indices]}")
            print(f"trilon[active_indices]: {trilon[active_indices]}")
            print(f"azmth[active_indices]: {detectv[6, :][active_indices]}")
            print(f"ttsig[active_indices]: {ttsig[active_indices]}")
            print(f"testlat_vec: {testlat_vec}")
            print(f"testlon_vec: {testlon_vec}")
            print(f"current_ntriad: {current_ntriad}")
            print(f"Afit: {Afit}, mincluster: {mincluster}, XA: {XA}, XB: {XB}, celermin: {celermin}, celermax: {celermax}, tincoarse: {tincoarse}")
            print("==============================================================\n")

            fitgrid, midlat, midlon, errlat, errlon, besttime_coarse, iboth_relative, onoffgrid, bestlat_coarse, bestlon_coarse = Count_group2(
                trilat[active_indices], trilon[active_indices], detectv[6, :][active_indices], ttsig[active_indices],
                testlat_vec, testlon_vec, current_ntriad, Afit, mincluster,
                np.arange(len(active_indices)),
                distgrid[:, active_indices],
                azgrid[:, active_indices],
                XA, XB, celermin, celermax, tincoarse, onoffgrid,
                seismicflag=seismicflag
            )

            mclust = len(iboth_relative)

            if mclust >= mincluster:
                ncluster += 1
                iboth_original = active_indices[iboth_relative]

                cluster_indices.append(iboth_original)
                Mcluster.append(mclust)
                Mbestlat.append(bestlat_coarse)
                Mbestlon.append(bestlon_coarse)
                Merrlat.append(errlat)
                Merrlon.append(errlon)
                Mbesttime.append(besttime_coarse)

                # print(f"[INFO] {folder_name}: Found cluster {ncluster} with {mclust} detections")

                # Remove used detections
                active_indices = np.setdiff1d(active_indices, iboth_original, assume_unique=True)

                # Remove new stragglers if not surface waves or seismicflag=5
                if seismicflag != 3 and seismicflag != 4 and seismicflag != 5:
                    while True:
                        if len(active_indices) < mincluster:
                            iloner = []
                        else:
                            iloner = flagStragglers(trilat[active_indices], trilon[active_indices], ttsig[active_indices],
                                                    np.arange(len(active_indices)), mincluster, celermin)
                        if len(iloner) > 0:
                            indices_to_remove = active_indices[iloner]
                            active_indices = np.setdiff1d(active_indices, indices_to_remove, assume_unique=True)
                        else:
                            break
            else:
                # print(f"[INFO] {folder_name}: Found only {mclust} detections for potential cluster, terminating")
                break
        
        print(f"[INFO] {folder_name}: Found {ncluster} clusters")
        
        if ncluster == 0:
            return {
                "status": "no_clusters",
                "date": folder_name,
                "julian_day": julian_day,
                "detection_count": ndetect,
                "station_count": len(stalats1),
                "triad_count": ntri1,
                "clusters_found": 0,
                "message": "No clusters found"
            }
        
        # STEP 4: Sort clusters by time
        Mcluster = np.array(Mcluster)
        Mbestlat = np.array(Mbestlat)
        Mbestlon = np.array(Mbestlon)
        Merrlat = np.array(Merrlat)
        Merrlon = np.array(Merrlon)
        Mbesttime = np.array(Mbesttime)
        # DEEP-DEBUG: Always print after clustering
        print("\n================ DEEP-DEBUG (CLUSTERING OUTPUT) ================")
        print(f"Mbestlat (cluster lats): {Mbestlat}")
        print(f"Mbestlon (cluster lons): {Mbestlon}")
        if len(Mbestlat) > 0:
            print(f"Mbestlat min: {np.min(Mbestlat)}, max: {np.max(Mbestlat)}, mean: {np.mean(Mbestlat)}")
        print("===============================================================\n")
        
        if len(Mbesttime) > 0:
            sort_indices = np.argsort(Mbesttime)
            Mcluster = Mcluster[sort_indices]
            Mbestlat = Mbestlat[sort_indices]
            Mbestlon = Mbestlon[sort_indices]
            Merrlat = Merrlat[sort_indices]
            Merrlon = Merrlon[sort_indices]
            Mbesttime = Mbesttime[sort_indices]
            cluster_indices = [cluster_indices[i] for i in sort_indices]
        
        # STEP 5: Grid search refinement for each cluster
        print(f"[INFO] {folder_name}: Refining {ncluster} clusters...")
        
        # Output files
        fname_sourcelocs = os.path.join(data_folder, f'SourceLocs_{year}_{julian_day:03d}_flag{seismicflag}.txt')
        fname_stationlocs = os.path.join(data_folder, f'StationLocs_{year}_{julian_day:03d}_flag{seismicflag}.txt')
        fname_coarse = os.path.join(data_folder, f'CoarseLocations_{year}_{julian_day:03d}_flag{seismicflag}.txt')

        # Overwrite protection
        for out_file in [fname_sourcelocs, fname_stationlocs, fname_coarse]:
            if os.path.exists(out_file) and not overwrite:
                raise RuntimeError(f"Output file {os.path.basename(out_file)} already exists. Use --overwrite to allow replacing previous analysis.")
        
        refined_events = 0
        source_locations = []
        
        try:
            with open(fname_sourcelocs, 'w') as fidall, \
                 open(fname_stationlocs, 'w') as fidsta, \
                 open(fname_coarse, 'w') as fidcoarse:
                # Write headers
                header_line = (f"{'ID':>10s} {'Year':>5s} {'Jday':>4s} {'HH':>4s} {'MM':>4s} {'SS':>4s} "
                               f"{'Lat':>7s} {'Lon':>8s} {'EMinAx':>8s} {'EMajAx':>7s} {'ElAngl':>7s} "
                               f"{'Azfit':>7s} {'Vslow':>7s} {'nTri':>5s} {'nSta':>5s} {'minR(km)':>9s} "
                               f"{'Azmths':>7s} {'gridFit':>7s}\n")
                fidall.write(header_line)
                fidsta.write(f"{'ID':>10s} {'Lat':>9s} {'Lon':>9s}\n")
                fidcoarse.write("Year Jday   HH   MM   SS     Lat      Lon nTri   Errlat   Errlon\n");
                # Write coarse solutions with debugging
                for mm in range(ncluster):
                    # print(f"[DEBUG] Coarse solution for cluster {mm+1}/{ncluster}:")
                    # print(f"        Mbesttime[{mm}] = {Mbesttime[mm]}")
                    hr_c = int(np.floor(Mbesttime[mm] / 3600))
                    min_c = int(np.floor((Mbesttime[mm] - hr_c * 3600) / 60))
                    sec_c = Mbesttime[mm] - hr_c * 3600 - min_c * 60
                    # print(f"        hr_c = {hr_c}, min_c = {min_c}, sec_c = {sec_c}")
                    fidcoarse.write(f"{year:4d} {julian_day:5d} {hr_c:4d} {min_c:4d} {sec_c:4.0f} {Mbestlat[mm]:8.2f} {Mbestlon[mm]:8.2f} {Mcluster[mm]:5d} {Merrlat[mm]:8.2f} {Merrlon[mm]:8.2f}\n")
                
                # Refine each cluster
                for mm in range(ncluster):
                    print(f"[DEBUG] Starting refinement for cluster {mm+1}/{ncluster}")
                    cluster_idx_original = cluster_indices[mm]
                    kclust = len(cluster_idx_original)
                    print(f"[DEBUG] Cluster indices: {cluster_idx_original}")
                    print(f"[DEBUG] Number of detections in cluster: {kclust}")
                    bestlat_guess = Mbestlat[mm]
                    bestlon_guess = Mbestlon[mm]
                    errlat_search = max((nthlat_grid - sthlat_grid) / 30.0, Merrlat[mm], 0.1)
                    errlon_search = max((estlon_grid - wstlon_grid) / 30.0, Merrlon[mm], 0.1)
                    print(f"[DEBUG] Initial guess lat/lon: {bestlat_guess}, {bestlon_guess}")
                    print(f"[DEBUG] Initial error lat/lon: {errlat_search}, {errlon_search}")
                    bestlat_refined = bestlat_guess
                    bestlon_refined = bestlon_guess
                    gridfit_flag = 0
                    vslow = None  # Track vslow for debug summary
                    # Grid search refinement
                    for kgrid in range(1, 3):
                        southlat_fine = max(sthlat_grid, bestlat_refined - errlat_search)
                        northlat_fine = min(nthlat_grid, bestlat_refined + errlat_search)
                        wlon_fine = max(wstlon_grid, bestlon_refined - errlon_search)
                        elon_fine = min(estlon_grid, bestlon_refined + errlon_search)
                        npts_grid = 39
                        testlat_fine = np.linspace(southlat_fine, northlat_fine, npts_grid)
                        testlon_fine = np.linspace(wlon_fine, elon_fine, npts_grid)
                        errlon_old = errlon_search
                        errlat_old = errlat_search
                        cluster_trilat = trilat[cluster_idx_original]
                        cluster_trilon = trilon[cluster_idx_original]
                        cluster_azmth = detectv[6, :][cluster_idx_original]
                        cluster_ttsig = ttsig[cluster_idx_original]
                        print(f"[DEBUG] Grid search kgrid={kgrid}")
                        print(f"[DEBUG] Grid lat range: {southlat_fine} to {northlat_fine}")
                        print(f"[DEBUG] Grid lon range: {wlon_fine} to {elon_fine}")
                        print(f"[DEBUG] testlat_fine: {testlat_fine}")
                        print(f"[DEBUG] testlon_fine: {testlon_fine}")
                        print(f"[DEBUG] cluster_trilat: {cluster_trilat}")
                        print(f"[DEBUG] cluster_trilon: {cluster_trilon}")
                        print(f"[DEBUG] cluster_azmth: {cluster_azmth}")
                        print(f"[DEBUG] cluster_ttsig: {cluster_ttsig}")
                        try:
                            bestlat_refined, bestlon_refined, errlat_search, errlon_search, besttime_refined, \
                            vslow, azfit, ellipsang, maxis, olat_raw, olon_raw = grid_Search(
                                cluster_trilat, cluster_trilon,
                                cluster_azmth, cluster_ttsig,
                                testlat_fine, testlon_fine, Afit,
                                np.arange(len(cluster_trilat))
                            )
                            print(f"[DEBUG] grid_Search output: bestlat={bestlat_refined}, bestlon={bestlon_refined}, errlat={errlat_search}, errlon={errlon_search}, besttime={besttime_refined}, vslow={vslow}, azfit={azfit}, ellipsang={ellipsang}, maxis={maxis}, olat_raw={olat_raw}, olon_raw={olon_raw}")
                            if vslow == 0.0:
                                print(f"[DEBUG] vslow=0 for cluster {mm+1}")
                                print(f"[DEBUG] grid_Search input: cluster_trilat={cluster_trilat}, cluster_trilon={cluster_trilon}, cluster_azmth={cluster_azmth}, cluster_ttsig={cluster_ttsig}, testlat_fine={testlat_fine}, testlon_fine={testlon_fine}, Afit={Afit}")
                            if vslow is not None and vslow < 0:
                                print(f"[DIAG] Negative vslow detected for cluster {mm+1}: vslow={vslow}")
                                # Recompute kmdist and sigtimes for diagnostic
                                from pyproj import Geod
                                g = Geod(ellps='WGS84')
                                bestlon_array = np.full_like(cluster_trilon, bestlon_refined)
                                bestlat_array = np.full_like(cluster_trilat, bestlat_refined)
                                az12, az21, mdist = g.inv(cluster_trilon, cluster_trilat, bestlon_array, bestlat_array)
                                print(f"[DIAG] mdist (meters): {mdist}")
                                print(f"[DIAG] sigtimes (s): {cluster_ttsig}")
                                # Optionally, print sorted pairs for clarity
                                sorted_idx = np.argsort(mdist)
                                print(f"[DIAG] Sorted (mdist, sigtimes):")
                                for i in sorted_idx:
                                    print(f"    mdist={mdist[i]:.2f} m, sigtime={cluster_ttsig[i]:.2f} s")
                        except Exception as e:
                            print(f"[WARNING] grid_Search failed for cluster {mm+1}: {e}")
                            # Use coarse grid solution as fallback
                            bestlat_refined = bestlat_guess
                            bestlon_refined = bestlon_guess
                            besttime_refined = Mbesttime[mm]
                            vslow = azfit = ellipsang = 0.0
                            maxis = np.array([0.0, 0.0])
                            olat_raw = bestlat_guess  # Initialize missing variables
                            olon_raw = bestlon_guess
                            gridfit_flag = 0
                            epsilon = 1e-6
                            if (olat_raw <= southlat_fine + epsilon or olat_raw >= northlat_fine - epsilon or
                                olon_raw <= wlon_fine + epsilon or olon_raw >= elon_fine - epsilon):
                                gridfit_flag = 1
                            if (errlat_search >= errlat_old and errlon_search >= errlon_old and kgrid > 0) or gridfit_flag == 1:
                                print(f"[DEBUG] Breaking grid search loop for cluster {mm+1}")
                                break
                    # Check if refined parameters are valid
                    if np.isnan(besttime_refined) or besttime_refined >= 24 * 3600 or besttime_refined < 0:
                        print(f"[WARNING] Skipping cluster {mm+1} - invalid besttime_refined: {besttime_refined}")
                        print(f"[DEBUG] Refined lat/lon: {bestlat_refined}, {bestlon_refined}")
                        print(f"[DEBUG] Refined error lat/lon: {errlat_search}, {errlon_search}")
                        print(f"[DEBUG] vslow: {vslow}, azfit: {azfit}, ellipsang: {ellipsang}, maxis: {maxis}")
                        print(f"[DEBUG] olat_raw: {olat_raw}, olon_raw: {olon_raw}")
                        continue
                    if vslow == 0.0:
                        print(f"[WARNING] Skipping cluster {mm+1} - vslow=0.0 (invalid event)")
                        print(f"[DEBUG] Refined lat/lon: {bestlat_refined}, {bestlon_refined}")
                        print(f"[DEBUG] Refined error lat/lon: {errlat_search}, {errlon_search}")
                        print(f"[DEBUG] azfit: {azfit}, ellipsang: {ellipsang}, maxis: {maxis}")
                        print(f"[DEBUG] olat_raw: {olat_raw}, olon_raw: {olon_raw}")
                        continue
                    
                    hr_r = int(np.floor(besttime_refined / 3600))
                    min_r = int(np.floor((besttime_refined - hr_r * 3600) / 60))
                    sec_r = besttime_refined - hr_r * 3600 - min_r * 60
                    
                    # For station calculation - use all available stations as workaround
                    unique_station_indices = np.arange(len(stalats), dtype=int)
                    detstalat = stalats[unique_station_indices]
                    detstalon = stalons[unique_station_indices]
                    ndetsta = len(detstalat)
                    
                    # Calculate clumpiness
                    ermin_km, eazpie_deg = 0.0, 0.0
                    if ndetsta > 0:
                        try:
                            ermin_km, eazpie_deg = clumpiness(detstalat, detstalon, bestlat_refined, bestlon_refined, 0)
                        except Exception as e:
                            print(f"[WARNING] Clumpiness calculation failed: {e}")
                            ermin_km, eazpie_deg = 0.0, 0.0
                    
                    # Generate event ID
                    try:
                        epoch_result = epoch(year, julian_day, hr_r, min_r, sec_r)
                        epochID = int(epoch_result)
                    except Exception as e:
                        print(f"[ERROR] Failed to calculate epochID: {e}")
                        continue
                    
                    # Write to output files
                    try:
                        out_format_file = (f"{epochID:10d} {year:5d} {julian_day:4d} {hr_r:4d} {min_r:4d} {sec_r:4.0f} "
                                          f"{bestlat_refined:8.2f} {bestlon_refined:8.2f} {maxis[0]:7.3f} {maxis[1]:7.3f} {ellipsang:7.2f} "
                                          f"{azfit:7.2f} {vslow:7.4f} {kclust:5d} {ndetsta:5d} {ermin_km:9.2f} "
                                          f"{eazpie_deg:7.1f} {gridfit_flag:4d}\n")
                        fidall.write(out_format_file)
                    except Exception as e:
                        print(f"[ERROR] Failed to format/write output: {e}")
                        continue
                    
                    # Write station locations
                    for kk in range(ndetsta):
                        fidsta.write(f"{epochID:10d} {detstalat[kk]:9.4f} {detstalon[kk]:9.4f}\n")
                    
                    refined_events += 1
                    source_locations.append((bestlat_refined, bestlon_refined))
                    
                    print(f"[INFO] {folder_name}: Refined event {refined_events} at {bestlat_refined:.2f}°, {bestlon_refined:.2f}°")
        
        except Exception as e:
            print(f"[ERROR] {folder_name}: Error during refinement: {e}")
            return {
                "status": "error",
                "date": folder_name,
                "message": f"Error during refinement: {str(e)}"
            }
        
        # STEP 6: Create enhanced visualization with triad connections
        plot_path = None
        if makeplots and len(stalats1) > 0:
            # Extract source locations for plotting
            source_lats = [loc[0] for loc in source_locations] if source_locations else None
            source_lons = [loc[1] for loc in source_locations] if source_locations else None
            
            # Read source location details for ellipse plotting
            source_details = []
            if os.path.exists(fname_sourcelocs):
                try:
                    with open(fname_sourcelocs, 'r') as f:
                        lines = f.readlines()[1:]  # Skip header
                        for line in lines:
                            if line.strip():
                                parts = line.strip().split()
                                if len(parts) >= 11:
                                    lat = float(parts[6])
                                    lon = float(parts[7])
                                    min_axis = float(parts[8])  # EMinAx
                                    maj_axis = float(parts[9])  # EMajAx
                                    ellipse_angle = float(parts[10])  # ElAngl
                                    source_details.append({
                                        'lat': lat, 'lon': lon,
                                        'min_axis': min_axis, 'maj_axis': maj_axis,
                                        'angle': ellipse_angle
                                    })
                                    print(f"[DEBUG] {folder_name}: Source at {lat:.2f}, {lon:.2f} - MinAx: {min_axis:.3f}, MajAx: {maj_axis:.3f}, Angle: {ellipse_angle:.1f}")
                except Exception as e:
                    print(f"[WARNING] {folder_name}: Could not read source details for ellipse plotting: {e}")
                    source_details = []
            else:
                print(f"[WARNING] {folder_name}: SourceLocs file not found: {fname_sourcelocs}")
            
            plot_path = create_detection_map(
                stalats1, stalons1, detectv,
                olat=source_lats, olon=source_lons,
                title_suffix=f"{refined_events} Events from {ndetect} Detections",
                save_dir=data_folder,
                date_str=folder_name,
                ntri=ntri1,
                indtri=indtri1,
                source_details=source_details
            )
        
        print(f"[INFO] {folder_name}: Analysis complete - {refined_events} events found")
        
        return {
            "status": "success",
            "date": folder_name,
            "julian_day": julian_day,
            "detection_count": ndetect,
            "station_count": len(stalats1),
            "triad_count": ntri1,
            "clusters_found": ncluster,
            "events_refined": refined_events,
            "plot_path": plot_path,
            "detection_file": detection_file,
            "output_files": {
                "source_locations": fname_sourcelocs,
                "station_locations": fname_stationlocs,
                "coarse_locations": fname_coarse
            }
        }
        
    except Exception as e:
        print(f"[ERROR] {folder_name}: {str(e)}")
        import traceback
        traceback.print_exc()
        return {
            "status": "error",
            "date": folder_name,
            "message": f"Error processing {folder_name}: {str(e)}"
        }

def find_detection_files(project_folder, seismicflag):
    """
    Search for detection files and provide diagnostic information
    
    Args:
        project_folder (str): Base project folder path
        seismicflag (int): Detection type flag
        
    Returns:
        dict: Analysis of available files
    """
    
    print(f"[SEARCH] Searching for detection files in: {project_folder}")
    print(f"[SEARCH] Looking for pattern: triadsraw_YYYYMMDD_flag{seismicflag}.out")
    
    results = {
        'folders_scanned': 0,
        'detection_files_found': [],
        'other_triadsraw_files': [],
        'folder_info': {}
    }
    
    if not os.path.exists(project_folder):
        print(f"[SEARCH] ERROR: Project folder does not exist: {project_folder}")
        return results
    
    # Scan all items in project folder
    for item in os.listdir(project_folder):
        item_path = os.path.join(project_folder, item)
        
        if os.path.isdir(item_path):
            results['folders_scanned'] += 1
            folder_info = {
                'is_date_folder': False,
                'files': [],
                'triadsraw_files': [],
                'target_detection_file': None
            }
            
            # Check if it's a date folder
            if len(item) == 8 and item.isdigit():
                folder_info['is_date_folder'] = True
                
                # List all files in the folder
                try:
                    files = os.listdir(item_path)
                    folder_info['files'] = files
                    
                    # Find triadsraw files
                    triadsraw_files = [f for f in files if f.startswith('triadsraw_')]
                    folder_info['triadsraw_files'] = triadsraw_files
                    
                    # Check for our target file
                    target_file = f'triadsraw_{item}_flag{seismicflag}.out'
                    target_path = os.path.join(item_path, target_file)
                    
                    if os.path.exists(target_path):
                        file_size = os.path.getsize(target_path)
                        folder_info['target_detection_file'] = {
                            'filename': target_file,
                            'size': file_size,
                            'path': target_path
                        }
                        results['detection_files_found'].append({
                            'folder': item,
                            'file': target_file,
                            'size': file_size,
                            'path': target_path
                        })
                        print(f"[SEARCH] ✓ Found: {item}/{target_file} ({file_size} bytes)")
                    else:
                        print(f"[SEARCH] ✗ Missing: {item}/{target_file}")
                        
                        # Report other triadsraw files if they exist
                        if triadsraw_files:
                            print(f"[SEARCH]   But found other triadsraw files: {triadsraw_files}")
                            results['other_triadsraw_files'].extend([
                                {'folder': item, 'file': f} for f in triadsraw_files
                            ])
                
                except Exception as e:
                    print(f"[SEARCH] Error reading folder {item}: {e}")
                    folder_info['error'] = str(e)
            
            results['folder_info'][item] = folder_info
    
    # Summary
    print(f"[SEARCH] Summary:")
    print(f"[SEARCH]   Folders scanned: {results['folders_scanned']}")
    print(f"[SEARCH]   Detection files found: {len(results['detection_files_found'])}")
    print(f"[SEARCH]   Other triadsraw files found: {len(results['other_triadsraw_files'])}")
    
    if results['other_triadsraw_files'] and not results['detection_files_found']:
        print(f"[SEARCH] SUGGESTION: Found triadsraw files with different flags:")
        flag_counts = {}
        for item in results['other_triadsraw_files']:
            # Extract flag from filename
            filename = item['file']
            if '_flag' in filename and filename.endswith('.out'):
                try:
                    flag_part = filename.split('_flag')[1].replace('.out', '')
                    flag_counts[flag_part] = flag_counts.get(flag_part, 0) + 1
                except:
                    pass
        
        if flag_counts:
            print(f"[SEARCH] Available flags: {dict(flag_counts)}")
            most_common_flag = max(flag_counts.keys(), key=lambda k: flag_counts[k])
            print(f"[SEARCH] Most common flag: {most_common_flag} ({flag_counts[most_common_flag]} files)")
            print(f"[SEARCH] Consider changing seismicflag from {seismicflag} to {most_common_flag}")
    
    return results

def main():
    """Main multiprocessing driver for complete AELUMA_driver2 analysis"""
    
    # Add command line argument parsing
    parser = argparse.ArgumentParser(description='AELUMA Multiprocessing Driver 2 - Complete Analysis')
    parser.add_argument('--seismicflag', type=int, default=1, choices=[0, 1, 3, 4, 5],
                       help='Detection type flag: 0=infrasound, 1=seismic, 3=surface wave, 4=surface wave (AELUMA_driver1 params), 5=short-distance high-frequency')
    parser.add_argument('--project_folder', type=str, default='/Users/jwalter/python',
                       help='Project folder containing date directories')
    parser.add_argument('--makeplots', action='store_true',
                       help='Generate and save detection plots')
    parser.add_argument('--overwrite', action='store_true',
                       help='Allow overwriting existing output files (default: False)')
    parser.add_argument('--max_workers', type=int, default=4,
                       help='Maximum number of worker processes (default: 4)')
    args = parser.parse_args()
    
    print("AELUMA Multiprocessing Driver 2 - Complete Analysis")
    print("=" * 70)
    
    # Configuration
    project_folder = args.project_folder
    seismicflag = args.seismicflag
    makeplots = args.makeplots
    max_workers = args.max_workers
    overwrite = args.overwrite
    
    # Analysis parameters - these are defaults that can be overridden
    # The actual parameters are set based on seismicflag in process_single_day_full()
    analysis_params = {}
    
    print(f"Project folder: {project_folder}")
    print(f"Seismicflag: {seismicflag} ({'seismic' if seismicflag == 1 else 'surface wave' if seismicflag in [3, 4] else 'infrasound'} detection)")
    print(f"Make plots: {makeplots}")
    print(f"Max workers: {max_workers}")
    if analysis_params:
        print(f"Parameter overrides: {analysis_params}")
    else:
        print("Using default parameters based on seismicflag")
    
    # Find all data folders (YYYYMMDD format) with detection files
    data_folders = []
    print(f"[INFO] Scanning for data folders with detection files...")
    
    if not os.path.exists(project_folder):
        print(f"[ERROR] Project folder does not exist: {project_folder}")
        return
    
    all_folders = []
    folders_with_detection_files = []
    
    for item in os.listdir(project_folder):
        item_path = os.path.join(project_folder, item)
        if os.path.isdir(item_path) and len(item) == 8 and item.isdigit():
            all_folders.append(item)
            
            # Check if detection file exists
            detection_file = os.path.join(item_path, f'triadsraw_{item}_flag{seismicflag}.out')
            if os.path.exists(detection_file):
                file_size = os.path.getsize(detection_file)
                print(f"[INFO] Found detection file: {item} ({file_size} bytes)")
                data_folders.append(item_path)
                folders_with_detection_files.append(item)
            else:
                print(f"[INFO] No detection file found for {item} (looking for: triadsraw_{item}_flag{seismicflag}.out)")
    
    print(f"[INFO] Scan results:")
    print(f"[INFO]   Total YYYYMMDD folders found: {len(all_folders)}")
    print(f"[INFO]   Folders with detection files: {len(folders_with_detection_files)}")
    
    if len(all_folders) > 0:
        print(f"[INFO] All YYYYMMDD folders: {sorted(all_folders)[:10]}{'...' if len(all_folders) > 10 else ''}")
    
    if len(folders_with_detection_files) > 0:
        print(f"[INFO] Folders with detection files: {sorted(folders_with_detection_files)}")
    else:
        # Provide helpful debugging information
        print(f"[DEBUG] No detection files found. Checking for common issues:")
        if len(all_folders) > 0:
            sample_folder = all_folders[0]
            sample_path = os.path.join(project_folder, sample_folder)
            print(f"[DEBUG] Checking sample folder: {sample_folder}")
            
            # List all files in sample folder
            try:
                files_in_folder = os.listdir(sample_path)
                print(f"[DEBUG] Files in {sample_folder}: {files_in_folder[:10]}{'...' if len(files_in_folder) > 10 else ''}")
                
                # Look for any triadsraw files with different flags
                triadsraw_files = [f for f in files_in_folder if f.startswith('triadsraw_')]
                if triadsraw_files:
                    print(f"[DEBUG] Found triadsraw files with different flags: {triadsraw_files}")
                    print(f"[DEBUG] Current script is looking for flag{seismicflag}, consider changing seismicflag if needed")
                else:
                    print(f"[DEBUG] No triadsraw files found at all in {sample_folder}")
                    print(f"[DEBUG] This suggests AELUMA_multiprocessing_driver1.py hasn't been run yet")
                    
            except Exception as e:
                print(f"[DEBUG] Error listing files in {sample_folder}: {e}")
        else:
            print(f"[DEBUG] No YYYYMMDD folders found in {project_folder}")
            print(f"[DEBUG] Expected folder format: YYYYMMDD (e.g., 20100101)")
    
    data_folders.sort()  # Process in chronological order
    
    if not data_folders:
        print(f"[ERROR] No data folders found in {project_folder}")
        print("Looking for folders with format YYYYMMDD")
        return
    
    print(f"[INFO] Found {len(data_folders)} data folders:")
    for folder in data_folders[:5]:  # Show first 5
        print(f"  - {os.path.basename(folder)}")
    if len(data_folders) > 5:
        print(f"  ... and {len(data_folders) - 5} more")
    
    # Prepare arguments for multiprocessing
    process_args = [(folder, seismicflag, analysis_params, makeplots, overwrite) for folder in data_folders]
    
    # Determine number of processes
    n_processes = min(max_workers, len(data_folders))  # Use user-specified max_workers
    print(f"[INFO] Using {n_processes} processes")
    
    # Process data in parallel
    start_time = time.time()
    
    with mp.Pool(processes=n_processes) as pool:
        results = pool.map(process_single_day_full, process_args)
    
    end_time = time.time()
    
    # Analyze results
    successful = [r for r in results if r['status'] == 'success']
    no_data = [r for r in results if r['status'] == 'no_data']
    no_detections = [r for r in results if r['status'] == 'no_detections']
    no_clusters = [r for r in results if r['status'] == 'no_clusters']
    insufficient_data = [r for r in results if r['status'] == 'insufficient_data']
    errors = [r for r in results if r['status'] == 'error']
    
    print("\n" + "=" * 70)
    print("PROCESSING SUMMARY")
    print("=" * 70)
    print(f"Total folders processed: {len(results)}")
    print(f"Successful (with events): {len(successful)}")
    print(f"No data files: {len(no_data)}")
    print(f"No detections: {len(no_detections)}")
    print(f"No clusters found: {len(no_clusters)}")
    print(f"Insufficient data: {len(insufficient_data)}")
    print(f"Errors: {len(errors)}")
    print(f"Processing time: {end_time - start_time:.1f} seconds")
    
    if successful:
        total_detections = sum(r['detection_count'] for r in successful)
        total_events = sum(r['events_refined'] for r in successful)
        total_clusters = sum(r['clusters_found'] for r in successful)
        
        print(f"\nTOTAL RESULTS:")
        print(f"Total detections found: {total_detections}")
        print(f"Total clusters found: {total_clusters}")
        print(f"Total events refined: {total_events}")
        print(f"Average detections per successful day: {total_detections / len(successful):.1f}")
        print(f"Average events per successful day: {total_events / len(successful):.1f}")
        
        # Show successful results
        print(f"\nSUCCESSFUL RESULTS:")
        for result in successful:
            print(f"  {result['date']}: {result['detection_count']} det → {result['clusters_found']} clusters → {result['events_refined']} events")
    
    # Show errors if any
    if errors:
        print(f"\nERRORS:")
        for result in errors:
            print(f"  {result['date']}: {result['message']}")
    
    # Show no-data cases
    if no_data:
        print(f"\nNO DATA FILES:")
        for result in no_data[:5]:
            print(f"  {result['date']}")
        if len(no_data) > 5:
            print(f"  ... and {len(no_data) - 5} more")
    
    print(f"\n[INFO] Complete multiprocessing analysis finished!")
    if successful:
        print(f"[INFO] Generated {len([r for r in successful if r.get('plot_path')])} plots")
        print(f"[INFO] Check individual data folders for output files:")
        print(f"       - SourceLocs_YYYY_DDD_flag{seismicflag}.txt")
        print(f"       - StationLocs_YYYY_DDD_flag{seismicflag}.txt") 
        print(f"       - CoarseLocations_YYYY_DDD_flag{seismicflag}.txt")

if __name__ == "__main__":
    main()
