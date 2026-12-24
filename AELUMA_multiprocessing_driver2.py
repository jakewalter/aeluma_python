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
import traceback
import multiprocessing as mp
import argparse
from datetime import datetime, timedelta, date
try:
    import matplotlib
    matplotlib.use('Agg')  # Use non-interactive backend for multiprocessing
    import matplotlib.pyplot as plt
    # Ensure completely non-interactive mode
    plt.ioff()  # Turn off interactive mode
    HAVE_MATPLOTLIB = True
except Exception:
    HAVE_MATPLOTLIB = False
    plt = None

# Configure cartopy for offline operation before importing
try:
    import cartopy
    cartopy.config['pre_existing_data_dir'] = '/tmp'
    cartopy.config['data_dir'] = '/tmp'
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    HAVE_CARTOPY = True
except Exception:
    HAVE_CARTOPY = False
    ccrs = None
    cfeature = None
try:
    from matplotlib.lines import Line2D
except Exception:
    Line2D = None
from pyproj import Geod

# Add the lib directory to the path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib.read_rawTriads_simple import read_rawTriads
from lib.flagStragglers import flagStragglers
from lib.grid_Search import grid_Search
from lib.quality import compute_quality
from lib.epoch import epoch
from lib.flagLoners import flagLoners
from lib.grid_AzRange import grid_AzRange
from lib.Count_group2 import Count_group2
from lib.clumpiness import clumpiness
from lib.triad_utils import count_unique_tri_footprints

import logging
logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format='[%(levelname)s] %(message)s')

def create_detection_map(stalats1, stalons1, detectv, olat=None, olon=None, title_suffix="", save_dir=".", date_str="", ntri=None, indtri=None, source_details=None):
    """Create enhanced detection map with appropriate projection matching AELUMA_driver1.py style"""
    
    if len(stalats1) == 0:
        logger.info(f"No stations to plot for {date_str}")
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
        logger.error(f"Failed to import cartopy: {e}")
        return None
    
    # Determine projection based on latitude (matching AELUMA_driver1.py logic)
    mean_lat = np.mean(stalats1)
    is_antarctic = mean_lat < -60
    is_arctic = mean_lat > 60
    
    logger.info(f'Creating enhanced map visualization for data at mean latitude {mean_lat:.1f}°')
    
    if is_antarctic:
        # Use South Polar Stereographic projection for Antarctic data
        proj = ccrs.SouthPolarStereo()
        extent = [-180, 180, -90, -60]  # Full Antarctic view
        projection_name = "South Polar Stereographic"
        logger.info('Using South Polar Stereographic projection for Antarctic data')
    elif is_arctic:
        # Use North Polar Stereographic projection for Arctic data
        proj = ccrs.NorthPolarStereo()
        extent = [-180, 180, 60, 90]  # Full Arctic view
        projection_name = "North Polar Stereographic"
        logger.info('Using North Polar Stereographic projection for Arctic data')
    else:
        # Use PlateCarree for mid-latitude data
        proj = ccrs.PlateCarree()
        lon_range = np.max(stalons1) - np.min(stalons1)
        lat_range = np.max(stalats1) - np.min(stalats1)
        extent = [np.min(stalons1) - 0.1*lon_range, np.max(stalons1) + 0.1*lon_range,
                 np.min(stalats1) - 0.1*lat_range, np.max(stalats1) + 0.1*lat_range]
        projection_name = "PlateCarree"
        logger.info('Using PlateCarree projection for mid-latitude data')
    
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
        logger.debug("Added basic gridlines")
    except Exception as ge:
        logger.warning(f"Could not add gridlines: {ge}")
        # Continue without gridlines if they fail
    
    # Plot stations as small black circles (matching AELUMA_driver1.py)
    ax.scatter(stalons1, stalats1, c='black', s=20, alpha=0.7,
              transform=ccrs.PlateCarree(), label=f'Stations (n={len(stalats1)})', zorder=3)
    
    # Draw triad connections if provided (matching AELUMA_driver1.py)
    triad_count = 0
    if ntri is not None and indtri is not None and ntri > 0:
        try:
            # Ensure indtri is a numpy array with proper shape
            indtri_arr = np.array(indtri, dtype=int)
            
            # Handle different possible shapes of indtri
            if indtri_arr.ndim == 1:
                # If 1D, reshape to (ntri, 3) if possible
                if len(indtri_arr) == ntri * 3:
                    indtri_arr = indtri_arr.reshape(ntri, 3)
                else:
                    logger.warning(f"Cannot reshape 1D indtri of length {len(indtri_arr)} to ({ntri}, 3)")
                    indtri_arr = None
            elif indtri_arr.ndim == 2:
                # If 2D, check if we need to transpose
                if indtri_arr.shape[0] == 3 and indtri_arr.shape[1] == ntri:
                    indtri_arr = indtri_arr.T  # Transpose to (ntri, 3)
                    logger.debug(f"Transposed indtri from (3, {ntri}) to ({ntri}, 3)")
                elif indtri_arr.shape[0] != ntri or indtri_arr.shape[1] != 3:
                    logger.warning(f"Unexpected indtri shape {indtri_arr.shape}, expected ({ntri}, 3)")
                    indtri_arr = None
            else:
                logger.warning(f"Unexpected indtri dimensions: {indtri_arr.ndim}D")
                indtri_arr = None
                
            # Check for 1-based indexing and convert to 0-based if needed
            if indtri_arr is not None and indtri_arr.size > 0:
                min_idx = np.min(indtri_arr)
                max_idx = np.max(indtri_arr)
                
                # Check if this looks like 1-based indexing (minimum is 1, maximum reasonable)
                if min_idx == 1 and max_idx <= len(stalats1):
                    logger.debug(f"Converting 1-based triad indices to 0-based (range: {min_idx}-{max_idx})")
                    indtri_arr = indtri_arr - 1
                elif min_idx >= 0 and max_idx < len(stalats1):
                    # Already 0-based and valid
                    pass
                else:
                    # Mixed or partially invalid indices - we'll handle per-triad below
                    pass
                    
            if indtri_arr is not None:
                # Calculate triad centroids and connections
                clon = np.zeros(ntri)
                clat = np.zeros(ntri)
                
                for jtri in range(min(ntri, len(indtri_arr))):
                    try:
                        triad_stations = indtri_arr[jtri, :].copy()
                        
                        # ROBUST TRIAD INDEX VALIDATION AND REPAIR
                        # Handle the float32->int conversion corruption from binary I/O
                        
                        # Step 1: Fix negative indices (corruption from -1 conversion)
                        # Replace negative indices with 0 (first station)
                        negative_mask = triad_stations < 0
                        if np.any(negative_mask):
                            triad_stations[negative_mask] = 0
                            logger.debug(f"Triad {jtri+1}: Fixing negative indices -> {triad_stations}")
                        
                        # Step 2: Fix out-of-range indices (clamp to valid range)
                        out_of_range_mask = triad_stations >= len(stalats1)
                        if np.any(out_of_range_mask):
                            triad_stations[out_of_range_mask] = len(stalats1) - 1
                            logger.debug(f"Triad {jtri+1}: Fixing out-of-range indices -> {triad_stations}")
                        
                        # Step 3: Check for triangle validity (at least 2 unique stations for degenerate case)
                        unique_stations = np.unique(triad_stations)
                        
                        if len(unique_stations) >= 2:  # Can form at least a line
                            # For degenerate triangles (duplicates), try to create a valid triangle
                            if len(unique_stations) == 2:
                                # Find a third station that's different
                                available_stations = np.setdiff1d(np.arange(len(stalats1)), unique_stations)
                                if len(available_stations) > 0:
                                    # Find duplicate and replace with nearest available station
                                    station_counts = np.bincount(triad_stations, minlength=len(stalats1))
                                    duplicate_station = np.argmax(station_counts)
                                    duplicate_idx = np.where(triad_stations == duplicate_station)[0][-1]  # Last occurrence
                                    triad_stations[duplicate_idx] = available_stations[0]
                                    logger.debug(f"Triad {jtri+1}: Fixed duplicate by replacing station {duplicate_station} -> {available_stations[0]}")
                            
                            # Final validation - ensure all indices are valid
                            if (np.all(triad_stations >= 0) and 
                                np.all(triad_stations < len(stalats1))):
                                
                                tri_lats = stalats1[triad_stations]
                                tri_lons = stalons1[triad_stations]
                                
                                # Calculate centroid (arithmetic mean)
                                clon[jtri] = np.mean(tri_lons)
                                clat[jtri] = np.mean(tri_lats)
                                
                                # Draw connections based on number of unique stations
                                unique_count = len(np.unique(triad_stations))
                                if unique_count >= 3:
                                    # Draw full triangle
                                    for j in range(3):
                                        start_lon, start_lat = tri_lons[j], tri_lats[j]
                                        end_lon, end_lat = tri_lons[(j+1) % 3], tri_lats[(j+1) % 3]
                                        
                                        # Use cartopy's geodesic plotting for great-circle paths
                                        ax.plot([start_lon, end_lon], [start_lat, end_lat], 
                                               'blue', alpha=0.4, linewidth=1,
                                               transform=ccrs.Geodetic(), zorder=2)
                                elif unique_count == 2:
                                    # Draw line between the two unique stations
                                    unique_indices = np.unique(triad_stations)
                                    start_lon, start_lat = stalons1[unique_indices[0]], stalats1[unique_indices[0]]
                                    end_lon, end_lat = stalons1[unique_indices[1]], stalats1[unique_indices[1]]
                                    
                                    ax.plot([start_lon, end_lon], [start_lat, end_lat], 
                                           'blue', alpha=0.6, linewidth=2, linestyle='--',
                                           transform=ccrs.Geodetic(), zorder=2)
                                    logger.debug(f"Triad {jtri+1}: Drew line for degenerate triangle")
                                else:
                                    # Still invalid after repair
                                    clon[jtri] = 0
                                    clat[jtri] = 0
                                    logger.debug(f"Triad {jtri+1}: Still invalid after repair: {triad_stations}")
                        else:
                            # All stations are the same - completely degenerate
                            clon[jtri] = 0
                            clat[jtri] = 0
                            logger.debug(f"Triad {jtri+1}: Completely degenerate (all same station): {triad_stations}")
                            
                    except (IndexError, ValueError) as e:
                        # Skip invalid triad
                        clon[jtri] = 0
                        clat[jtri] = 0
                        logger.debug(f"Triad {jtri+1}: Exception during processing: {e}")
                        continue
                
                # Plot triad centroids as larger red X markers
                valid_centroids = (clon != 0) | (clat != 0)
                triad_count = np.sum(valid_centroids)
                
                if triad_count > 0:
                    ax.scatter(clon[valid_centroids], clat[valid_centroids], c='red', s=100, marker='x', linewidth=3,
                              transform=ccrs.PlateCarree(), label=f'Triad Centroids (n={triad_count})', zorder=4)
            else:
                # Skip triad plotting due to invalid array
                pass
                
        except Exception as e:
            # Skip triad plotting on error
            triad_count = 0
    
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
        
        logger.debug(f"Attempting to plot {len(source_details)} ellipses")
        
        for i, detail in enumerate(source_details):
            try:
                lat = detail['lat']
                lon = detail['lon']
                min_axis = detail['min_axis']  # EMinAx (km)
                maj_axis = detail['maj_axis']  # EMajAx (km)
                angle = detail['angle']        # ElAngl (degrees)
                
                logger.debug(f"Ellipse {i+1}: lat={lat:.2f}, lon={lon:.2f}, min={min_axis:.3f}, maj={maj_axis:.3f}, angle={angle:.1f}")
                
                # Handle case where minor axis is 0 or very small
                if min_axis <= 0.001:  # If minor axis is essentially 0
                    min_axis = max(0.1, maj_axis * 0.1)  # Set to 10% of major axis or 0.1 km minimum
                    logger.debug(f"Adjusted minor axis from ~0 to {min_axis:.3f} km")
                
                # Skip if ellipse parameters are still invalid
                if min_axis <= 0 or maj_axis <= 0:
                    logger.debug(f"Skipping ellipse {i+1} - invalid axes")
                    continue
                
                # Convert ellipse dimensions from km to degrees (rough approximation)
                # At the equator: 1 degree ≈ 111 km
                lat_scale = 111.0  # km per degree latitude
                lon_scale = 111.0 * np.cos(np.radians(lat))  # km per degree longitude at this latitude
                
                # Convert ellipse axes from km to degrees
                maj_axis_deg = maj_axis / lat_scale
                min_axis_deg = min_axis / lat_scale
                
                logger.debug(f"Ellipse {i+1} in degrees: width={2*min_axis_deg:.4f}°, height={2*maj_axis_deg:.4f}°")
                
                # Create ellipse - use width and height (diameters, not radii)
                ellipse = Ellipse((lon, lat), width=2*min_axis_deg, height=2*maj_axis_deg,
                                angle=angle, transform=ccrs.PlateCarree(),
                                facecolor='none', edgecolor='orange', linewidth=2, alpha=0.8,
                                zorder=7)
                
                ax.add_patch(ellipse)
                ellipse_count += 1
                logger.debug(f"Successfully added ellipse {i+1}")
                
            except Exception as e:
                logger.warning(f"Failed to plot ellipse {i+1} for source at {detail.get('lat', 'unknown')}, {detail.get('lon', 'unknown')}: {e}")
                continue
        
        if ellipse_count > 0:
            logger.info(f"Successfully plotted {ellipse_count} error ellipses")
        else:
            logger.warning(f"No ellipses were plotted despite {len(source_details)} source details available")
    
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
    logger.info(f'Saved detection map to {filename}')
    
    plt.close()  # Close figure to save memory
    
    return full_path


def _load_station_codes_by_coord(folder):
    """Load station codes from StationXML files under folder and return a dict mapping
    (rounded_lat, rounded_lon) -> station code.

    This mirrors the helper in the single-process driver and is used to try to map
    station coordinates produced by clustering/refinement back to known station
    codes from inventory files (StationXML) when available.
    """
    try:
        # Import here to avoid a global dependency if obspy isn't available in the
        # very early multiprocessing startup paths.
        from obspy import read_inventory
    except Exception:
        return {}

    import glob
    code_map = {}
    xml_files = glob.glob(os.path.join(folder, '*.xml'))
    for xml in sorted(xml_files):
        try:
            inv = read_inventory(xml)
            for net in inv:
                for sta in net:
                    lat = float(sta.latitude)
                    lon = float(sta.longitude)
                    code = sta.code
                    # Use rounded coords to match the way coordinates are written elsewhere
                    code_map[(round(lat, 5), round(lon, 5))] = code
        except Exception:
            # Skip any inventory files that fail to parse
            continue
    return code_map


def _find_station_name_from_map(code_map, lat, lon, tol_deg=0.002):
    """Find a station code for (lat, lon) using code_map keys.

    Strategy:
      1) Try exact match with rounding to 5 decimals
      2) Try rounding to 4 decimals
      3) Find nearest inventory coordinate within tol_deg (degrees)
    Returns station code string or None if not found.
    """
    if not code_map:
        return None

    key5 = (round(lat, 5), round(lon, 5))
    if key5 in code_map:
        return code_map[key5]

    key4 = (round(lat, 4), round(lon, 4))
    if key4 in code_map:
        return code_map[key4]

    # Fallback to nearest neighbour search (euclidean in degrees)
    best_key = None
    best_dist = None
    for (plat, plon), code in code_map.items():
        dlat = plat - lat
        dlon = plon - lon
        dist = (dlat * dlat + dlon * dlon) ** 0.5
        if best_dist is None or dist < best_dist:
            best_dist = dist
            best_key = (plat, plon)

    if best_dist is not None and best_dist <= tol_deg:
        return code_map.get(best_key)

    return None

def process_single_day_full(args):
    """Process a single day's data with complete AELUMA_driver2 analysis - designed for multiprocessing"""

    data_folder, seismicflag, analysis_params, makeplots, overwrite, min_ntri = args
    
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
    
    logger.info(f"Processing {folder_name} (Julian day {julian_day}) - Full Analysis")
    
    # Analysis parameters - set based on seismicflag to match MATLAB reference
    if seismicflag == 1:  # Seismic source detection
        xccut = 0.2    # Further reduced from 0.3 to 0.2 to allow more cross-correlation matches
        conscut = 3    # Reduced from 5 to allow shorter consecutive detection sequences
        # Velocity parameters in km/s (data is in km/s, not m/s)
        velmin = 0.05  # Further reduced from 0.1 to 0.05 km/s for very slow waves
        velmax = 15.0  # Increased from 10.0 to 15.0 km/s for faster waves
        abeamcut = 2
        celermin = 1.5 # Reduced from 2.5 to 1.5 km/s for slower surface waves
        celermax = 10.0 # Increased from 7.5 to 10.0 km/s for faster waves
        tdiffcut = 30
        mincluster = 2  # Further reduced from 3 to 2 to allow very small clusters
        XA = 400       # Reduced from 800 to allow tighter clusters
        XB = 3500      # Increased from 2500 to allow larger search radius
        Afit = 60      # Increased from 50 to allow more azimuth tolerance
        tincoarse = 60
        coarsegrid = 4
        hr1 = 0.0
        hr2 = 24.0
        fcut = 1
        logger.debug(f"Seismic detection parameters (seismicflag=1) - VERY RELAXED:")
        logger.debug(f"  xccut={xccut}, conscut={conscut}, velmin={velmin} km/s, velmax={velmax} km/s")
        logger.debug(f"  celermin={celermin}, celermax={celermax}, hr1={hr1}, hr2={hr2}")
        logger.debug(f"  mincluster={mincluster}, Afit={Afit}, fcut={fcut}")
        logger.debug(f"  XA={XA}, XB={XB} km")
        logger.info(f"Using very relaxed parameters: lower thresholds, wider ranges, smaller clusters")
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
    elif seismicflag == 6:  # Distant source detection (400-500 km range, 1-4 Hz)
        xccut = 0.4           # Zero-mean envelope correlation cutoff (rejects noise while keeping distant arrivals)
        conscut = 0.15        # Triad closure residual limit (triad_taup enforces <= 0.1)
        velmin = 1.0          # Minimum apparent phase velocity (km/s)
        velmax = 15.0         # Maximum apparent phase velocity (km/s, crustal to teleseismic P)
        abeamcut = 0          # No abeam cut
        celermin = 1.5        # Minimum group velocity (km/s)
        celermax = 12.0       # Maximum group velocity (km/s, crustal to teleseismic P)
        tdiffcut = 1e6        # Allow large time differences
        mincluster = 3        # Require at least 3 consistent triad detections per cluster
        XA = 0                # Minimum cluster radius (km)
        XB = 1000             # Maximum cluster radius (km)
        Afit = 35             # Azimuth fit window (deg)
        tincoarse = 120       # Coarse time window (s)
        coarsegrid = 1        # Fine grid (1 degree)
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
        logger.info(f"{folder_name}: Reading detections...")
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
            logger.info(f"{folder_name}: No detections available for analysis")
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
                logger.debug(f"{folder_name}: {n_zero_vel} detections with zero velocity found out of {ndetect} detections.")
                for idx in zero_vel_idx:
                    logger.debug(f"  Detection {idx}: lat={trilat[idx]:.4f}, lon={trilon[idx]:.4f}, phasevel={phasevel[idx]}, ttsig={ttsig[idx]:.4f}, ntriad={ntriad[idx]}")
            else:
                logger.debug(f"{folder_name}: No detections with zero velocity.")
        else:
            logger.debug(f"{folder_name}: detectv does not have phase velocity column (index 5). Shape: {detectv.shape}")

        logger.info(f"{folder_name}: Initial detections: {ndetect}")
        
        # STEP 2: Remove stragglers (skip for surface waves and permissive modes - flags 5 & 6)
        if seismicflag == 3 or seismicflag == 4 or seismicflag == 5 or seismicflag == 6:
            logger.info(f"{folder_name}: Skipping straggler removal for surface wave or maximally permissive detection...")
            active_indices = np.arange(ndetect)
            # No removal for seismicflag=5
        else:
            logger.info(f"{folder_name}: Removing stragglers (mincluster={mincluster}, celermin={celermin})...")
            active_indices = np.arange(ndetect)
            straggler_removal_iterations = 0
            total_stragglers_removed = 0
            while True:
                straggler_removal_iterations += 1
                iloner = flagStragglers(trilat[active_indices], trilon[active_indices], ttsig[active_indices],
                                        np.arange(len(active_indices)), mincluster, celermin)
                if len(iloner) > 0:
                    indices_to_remove = active_indices[iloner]
                    active_indices = np.setdiff1d(active_indices, indices_to_remove, assume_unique=True)
                    total_stragglers_removed += len(iloner)
                    logger.debug(f'{folder_name}: Iteration {straggler_removal_iterations}: {len(iloner)} isolated detections removed')
                else:
                    break
            
            if total_stragglers_removed > 0:
                logger.info(f'{folder_name}: Total stragglers removed: {total_stragglers_removed} in {straggler_removal_iterations} iterations')
            
            # Keep only the non-straggler detections
            detectv = detectv[:, active_indices]
            trilat = detectv[0, :]
            trilon = detectv[1, :]
            ttsig = detectv[2, :]
            ntriad = detectv[10, :].astype(int)
            ndetect = len(trilat)
        
        if ndetect < mincluster:
            logger.debug(f"{folder_name}: Too few detections after straggler removal: {ndetect} < mincluster={mincluster}")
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
        
        logger.info(f"{folder_name}: Detections after filtering: {ndetect}")
        
        # STEP 3: Clustering
        logger.info(f"{folder_name}: Starting clustering analysis...")
        
        # Set up grid search region with seismicflag-specific padding
        # For distant source detection (flag 6), use much larger search area
        grid_step = 1.0 / coarsegrid
        if seismicflag == 6:
            # Flag 6: Distant source detection (400-500+ km range)
            # At Antarctic latitudes (~77°S), 1° lat ≈ 111 km, 1° lon ≈ 25 km
            # For 600 km range: need ~6° lat padding, ~25° lon padding
            lat_pad = 8.0   # degrees latitude padding
            lon_pad = 30.0  # degrees longitude padding (larger due to polar convergence)
        else:
            # Standard padding for other flags
            lat_pad = 6.0
            lon_pad = 8.0
        
        sthlat_grid = max(-89.5, np.floor(np.min(trilat) * coarsegrid) / coarsegrid - lat_pad)
        nthlat_grid = min(89.5, np.ceil(np.max(trilat) * coarsegrid) / coarsegrid + lat_pad)
        wstlon_grid = max(-180.0, np.floor(np.min(trilon) * coarsegrid) / coarsegrid - lon_pad)
        estlon_grid = min(180.0, np.ceil(np.max(trilon) * coarsegrid) / coarsegrid + lon_pad)
        testlat_vec = np.arange(sthlat_grid, nthlat_grid + grid_step/2, grid_step)
        testlon_vec = np.arange(wstlon_grid, estlon_grid + grid_step/2, grid_step)
        logger.info(f"{folder_name}: Grid search region: lat {sthlat_grid:.1f} to {nthlat_grid:.1f}, lon {wstlon_grid:.1f} to {estlon_grid:.1f}")
        logger.info(f"{folder_name}: Detection range: lat {np.min(trilat):.1f} to {np.max(trilat):.1f}, lon {np.min(trilon):.1f} to {np.max(trilon):.1f}")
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

        logger.debug(f"{folder_name}: Starting clustering with {len(active_indices)} active detections")
        clustering_iteration = 0

        while len(active_indices) >= mincluster and ncluster < max_clusters_per_day:
            clustering_iteration += 1
            current_ntriad = ntriad[active_indices]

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

                logger.debug(f"{folder_name}: Cluster {ncluster} found with {mclust} detections at lat={bestlat_coarse:.2f}, lon={bestlon_coarse:.2f}")

                # Remove used detections
                active_indices = np.setdiff1d(active_indices, iboth_original, assume_unique=True)
                logger.debug(f"{folder_name}: {len(active_indices)} detections remaining after cluster {ncluster}")

                # Remove new stragglers if not surface waves or seismicflag=5
                if seismicflag != 3 and seismicflag != 4 and seismicflag != 5:
                    stragglers_removed_in_clustering = 0
                    while True:
                        if len(active_indices) < mincluster:
                            iloner = []
                        else:
                            iloner = flagStragglers(trilat[active_indices], trilon[active_indices], ttsig[active_indices],
                                                    np.arange(len(active_indices)), mincluster, celermin)
                        if len(iloner) > 0:
                            indices_to_remove = active_indices[iloner]
                            active_indices = np.setdiff1d(active_indices, indices_to_remove, assume_unique=True)
                            stragglers_removed_in_clustering += len(iloner)
                        else:
                            break
                    if stragglers_removed_in_clustering > 0:
                        logger.debug(f"{folder_name}: {stragglers_removed_in_clustering} stragglers removed after cluster {ncluster}, {len(active_indices)} remaining")
            else:
                logger.debug(f"{folder_name}: Clustering iteration {clustering_iteration}: Found only {mclust} detections (< mincluster={mincluster}), terminating")
                break
        
        logger.info(f"{folder_name}: Found {ncluster} clusters")
        
        if ncluster == 0:
            logger.debug(f"{folder_name}: No clusters found. Final active detections: {len(active_indices)}")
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
        
        logger.info(f"{folder_name}: Clustering complete - found {ncluster} clusters")
        if len(Mbestlat) > 0:
            logger.info(f"{folder_name}: Cluster locations: lat {np.min(Mbestlat):.1f} to {np.max(Mbestlat):.1f}, lon {np.min(Mbestlon):.1f} to {np.max(Mbestlon):.1f}")
        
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
        logger.info(f"{folder_name}: Refining {ncluster} clusters...")
        
        # Output files — use YYYYMMDD format
        date_str = f'{year:04d}{month:02d}{day:02d}'
        fname_sourcelocs = os.path.join(data_folder, f'SourceLocs_{date_str}_flag{seismicflag}.txt')
        fname_stationlocs = os.path.join(data_folder, f'StationLocs_{date_str}_flag{seismicflag}.txt')
        fname_coarse = os.path.join(data_folder, f'CoarseLocations_{date_str}_flag{seismicflag}.txt')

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
                header_line = (f"{'ID':>10s} {'Date':>8s} {'HH':>4s} {'MM':>4s} {'SS':>4s} "
                               f"{'Lat':>7s} {'Lon':>8s} {'EMinAx':>8s} {'EMajAx':>7s} {'ElAngl':>7s} "
                               f"{'Azfit':>7s} {'Vslow':>7s} {'VslowErr':>9s} {'rVal':>6s} {'nFit':>4s} {'Quality':>7s} {'nTri':>5s} {'nSta':>5s} {'minR(km)':>9s} "
                               f"{'Azmths':>7s} {'gridFit':>7s}\n")
                fidall.write(header_line)
                # Note: vslow values are normalized to seconds-per-kilometer (s/km) across the pipeline
                logger.info('vslow unit normalization: Vslow values will be written in s/km')
                fidsta.write(f"{'Station':>8s} {'Lat':>9s} {'Lon':>9s}\n")
                # Build a mapping from rounded (lat, lon) -> station code from
                # any StationXML inventories in the day's folder. This allows us
                # to write human-friendly station codes when available instead
                # of numeric epoch IDs.
                station_code_map = _load_station_codes_by_coord(data_folder)
                # Helper for dedupe key: integers scaled by 1e5 to avoid float equality pitfalls
                def _coord_key(lat, lon):
                    return (int(round(float(lat) * 1e5)), int(round(float(lon) * 1e5)))
                # If we have a station inventory for the day, write all stations
                # into StationLocs so the file contains the complete station set
                # (not only stations that participated in refined events).
                written_station_keys = set()
                if station_code_map:
                    for (lat_k, lon_k), code in sorted(station_code_map.items()):
                        key = _coord_key(lat_k, lon_k)
                        if key in written_station_keys:
                            continue
                        try:
                            fidsta.write(f"{code:8s} {float(lat_k):9.4f} {float(lon_k):9.4f}\n")
                        except Exception:
                            fidsta.write(f"{code:8s} {float(lat_k):9.4f} {float(lon_k):9.4f}\n")
                        written_station_keys.add(key)
                fidcoarse.write("Date     HH   MM   SS     Lat      Lon nTri   Errlat   Errlon\n");
                # Write coarse solutions with debugging
                for mm in range(ncluster):
                    # print(f"[DEBUG] Coarse solution for cluster {mm+1}/{ncluster}:")
                    # print(f"        Mbesttime[{mm}] = {Mbesttime[mm]}")
                    hr_c = int(np.floor(Mbesttime[mm] / 3600))
                    min_c = int(np.floor((Mbesttime[mm] - hr_c * 3600) / 60))
                    sec_c = Mbesttime[mm] - hr_c * 3600 - min_c * 60
                    # print(f"        hr_c = {hr_c}, min_c = {min_c}, sec_c = {sec_c}")
                    fidcoarse.write(f"{date_str:8s} {hr_c:4d} {min_c:4d} {sec_c:4.0f} {Mbestlat[mm]:8.2f} {Mbestlon[mm]:8.2f} {Mcluster[mm]:5d} {Merrlat[mm]:8.2f} {Merrlon[mm]:8.2f}\n")
                
                # Refine each cluster
                # Track which stations we've already written to StationLocs so
                # we only write one unique row per station per day (avoid
                # repeated identical rows across multiple refined events). The
                # written_station_keys set was initialized above when we wrote
                # inventory-based station lines (if available) so it can be
                # reused here to prevent duplicates.

                for mm in range(ncluster):
                    logger.info(f"{folder_name}: Refining cluster {mm+1}/{ncluster}")
                    cluster_idx_original = cluster_indices[mm]
                    kclust = len(cluster_idx_original)

                    # Compute unique triad footprints for this cluster (dedupe identical station-index tuples)
                    cluster_ntriad = ntriad[cluster_idx_original]
                    uniq_set, num_unique_tri = count_unique_tri_footprints(cluster_ntriad, indtri, len(stalats))
                    logger.debug(f"{folder_name}: Cluster {mm+1} -> {kclust} rows, {num_unique_tri} unique triad footprints after dedupe")
                    # Enforce a conservative effective minimum number of triads
                    # for a reliable source estimate (2-triad solutions are
                    # under-constrained). Respect user request but ensure a
                    # minimum of 3 by default unless the user asked for more.
                    effective_min_ntri = max(min_ntri, 3)
                    # Prefer counting unique triad footprints (not raw row count)
                    if num_unique_tri < effective_min_ntri:
                        logger.debug(f"{folder_name}: Skipping cluster {mm+1} — only {num_unique_tri} unique triads (< effective min_ntri={effective_min_ntri}) — likely under-constrained")
                        continue
                    bestlat_guess = Mbestlat[mm]
                    bestlon_guess = Mbestlon[mm]
                    errlat_search = max((nthlat_grid - sthlat_grid) / 30.0, Merrlat[mm], 0.1)
                    errlon_search = max((estlon_grid - wstlon_grid) / 30.0, Merrlon[mm], 0.1)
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
                        try:
                            bestlat_refined, bestlon_refined, errlat_search, errlon_search, besttime_refined, \
                            vslow, azfit, ellipsang, maxis, olat_raw, olon_raw, vslowerr, r_value, nfit = grid_Search(
                                cluster_trilat, cluster_trilon,
                                cluster_azmth, cluster_ttsig,
                                testlat_fine, testlon_fine, Afit,
                                np.arange(len(cluster_trilat)),
                                origin_vref=analysis_params.get('origin_vref')
                            )
                            if vslow == 0.0:
                                logger.warning(f"vslow=0 for cluster {mm+1} - invalid regression fit")
                            if vslow is not None and vslow < 0:
                                logger.warning(f"Negative vslow detected for cluster {mm+1}: vslow={vslow} s/m")
                        except Exception as e:
                            logger.warning(f"grid_Search failed for cluster {mm+1}: {e}")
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
                                break
                    # Check if refined parameters are valid
                    if np.isnan(besttime_refined) or besttime_refined >= 24 * 3600 or besttime_refined < 0:
                        logger.debug(f"{folder_name}: Skipping cluster {mm+1} - invalid besttime_refined: {besttime_refined}")
                        continue
                    # For seismicflag==5 we allow single-detection / degenerate
                    # clusters where grid_Search returns vslow==0.0. Historically
                    # vslow==0.0 meant the regression failed or was degenerate and
                    # the pipeline skipped the event; for short-distance
                    # high-frequency detections (flag 5) a 0 slowness can be
                    # expected and we still want to keep the coarse location
                    # as an event.
                    if vslow == 0.0:
                        if seismicflag == 5 or seismicflag == 6:
                            logger.info(f"{folder_name}: Keeping cluster {mm+1} despite vslow=0.0 (seismicflag=5)")
                            # continue processing and write the event; vslow will
                            # remain 0.0 which is a valid marker for degenerate fit
                        else:
                            logger.debug(f"{folder_name}: Skipping cluster {mm+1} - vslow=0.0 (invalid event)")
                            continue
                    
                    # Additional validation checks
                    if np.isnan(vslow) or np.isinf(vslow):
                        logger.debug(f"{folder_name}: Skipping cluster {mm+1} - invalid vslow: {vslow}")
                        continue
                    
                    hr_r = int(np.floor(besttime_refined / 3600))
                    min_r = int(np.floor((besttime_refined - hr_r * 3600) / 60))
                    sec_r = besttime_refined - hr_r * 3600 - min_r * 60
                    
                    # Extract unique stations involved in this cluster
                    # Note: ntriad field appears to contain window/detection indices, not triad indices
                    # The values (16717, 14497, etc.) are much larger than our 8 available triads
                    # For now, use all available stations for refinement
                    logger.debug(f"Using all {len(stalats)} stations for refinement (ntriad mapping issue)")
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
                            logger.warning(f"Clumpiness calculation failed: {e}")
                            ermin_km, eazpie_deg = 0.0, 0.0
                    
                    # Generate event ID
                    try:
                        epoch_result = epoch(year, julian_day, hr_r, min_r, sec_r)
                        epochID = int(epoch_result)
                    except Exception as e:
                        logger.error(f"Failed to calculate epochID: {e}")
                        continue
                    
                    # Write to output files
                    try:
                        # Compute compact quality score for this event
                        quality = compute_quality(vslowerr, r_value, nfit)

                        out_format_file = (f"{epochID:10d} {date_str:>8s} {hr_r:4d} {min_r:4d} {sec_r:4.0f} "
                                              f"{bestlat_refined:8.2f} {bestlon_refined:8.2f} {maxis[0]:7.3f} {maxis[1]:7.3f} {ellipsang:7.2f} "
                                              f"{azfit:7.2f} {vslow:7.4f} {vslowerr:7.4f} {r_value:6.3f} {nfit:3d} {quality:7.3f} {kclust:5d} {ndetsta:5d} {ermin_km:9.2f} "
                                              f"{eazpie_deg:7.1f} {gridfit_flag:4d}\n")
                        fidall.write(out_format_file)
                    except Exception as e:
                        logger.error(f"Failed to format/write output: {e}")
                        continue
                    
                    # Write station locations
                    for kk in range(ndetsta):
                        # Map coordinates to a station code using tolerant lookup
                        station_name = _find_station_name_from_map(station_code_map, detstalat[kk], detstalon[kk])
                        if station_name is None:
                            station_name = f"STA{kk+1}"

                        # Use rounded coords as the canonical key for deduplication
                        key = _coord_key(detstalat[kk], detstalon[kk])
                        if key in written_station_keys:
                            # Already wrote this station earlier in the day — skip
                            continue

                        # Write and mark as written
                        fidsta.write(f"{station_name:8s} {detstalat[kk]:9.4f} {detstalon[kk]:9.4f}\n")
                        written_station_keys.add(key)
                    
                    refined_events += 1
                    source_locations.append((bestlat_refined, bestlon_refined))
                    
                    # print(f"[INFO] {folder_name}: Refined event {refined_events} at {bestlat_refined:.2f}°, {bestlon_refined:.2f}°")
        
        except Exception as e:
            logger.error(f"{folder_name}: Error during refinement: {e}")
            return {
                "status": "error",
                "date": folder_name,
                "message": f"Error during refinement: {str(e)}"
            }
        
        logger.debug(f"{folder_name}: Refinement summary: {ncluster} clusters -> {refined_events} successful events")
        # Final deduplication pass for StationLocs: ensure only unique station rows
        try:
            # Close then re-open to read the file's lines for dedupe
            fidsta.close()
            with open(fname_stationlocs, 'r') as _f:
                lines = _f.readlines()
            header = lines[0] if len(lines) > 0 else None
            entries = lines[1:]
            seen = set(); unique_lines = []
            def _coord_key_local(lat, lon):
                return (int(round(float(lat) * 1e5)), int(round(float(lon) * 1e5)))
            for ln in entries:
                parts = ln.strip().split()
                if len(parts) < 3:
                    continue
                key = _coord_key_local(float(parts[1]), float(parts[2]))
                if key in seen:
                    continue
                seen.add(key)
                unique_lines.append(ln)
            if header is not None:
                with open(fname_stationlocs, 'w') as fidstarep:
                    fidstarep.write(header)
                    for ln in unique_lines:
                        fidstarep.write(ln)
            logger.info(f"{folder_name}: Rewrote deduplicated StationLocs: {fname_stationlocs}")
        except Exception as e:
            logger.warning(f"{folder_name}: Could not rewrite deduplicated StationLocs file: {e}")
        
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
                                    logger.debug(f"{folder_name}: Source at {lat:.2f}, {lon:.2f} - MinAx: {min_axis:.3f}, MajAx: {maj_axis:.3f}, Angle: {ellipse_angle:.1f}")
                except Exception as e:
                    logger.warning(f"{folder_name}: Could not read source details for ellipse plotting: {e}")
                    source_details = []
            else:
                logger.warning(f"{folder_name}: SourceLocs file not found: {fname_sourcelocs}")
            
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
        
        logger.info(f"{folder_name}: Analysis complete - {refined_events} events found")
        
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
        logger.error(f"{folder_name}: {str(e)}")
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
    
    logger.info(f"[SEARCH] Searching for detection files in: {project_folder}")
    logger.info(f"[SEARCH] Looking for pattern: triadsraw_YYYYMMDD_flag{seismicflag}.out")
    
    results = {
        'folders_scanned': 0,
        'detection_files_found': [],
        'other_triadsraw_files': [],
        'folder_info': {}
    }
    
    if not os.path.exists(project_folder):
        logger.error(f"[SEARCH] ERROR: Project folder does not exist: {project_folder}")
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
                        logger.info(f"[SEARCH] ✓ Found: {item}/{target_file} ({file_size} bytes)")
                    else:
                        logger.info(f"[SEARCH] ✗ Missing: {item}/{target_file}")
                        
                        # Report other triadsraw files if they exist
                        if triadsraw_files:
                            logger.info(f"[SEARCH]   But found other triadsraw files: {triadsraw_files}")
                            results['other_triadsraw_files'].extend([
                                {'folder': item, 'file': f} for f in triadsraw_files
                            ])
                
                except Exception as e:
                    logger.error(f"[SEARCH] Error reading folder {item}: {e}")
                    folder_info['error'] = str(e)
            
            results['folder_info'][item] = folder_info
    
    # Summary
    logger.info(f"[SEARCH] Summary:")
    logger.info(f"[SEARCH]   Folders scanned: {results['folders_scanned']}")
    logger.info(f"[SEARCH]   Detection files found: {len(results['detection_files_found'])}")
    logger.info(f"[SEARCH]   Other triadsraw files found: {len(results['other_triadsraw_files'])}")
    
    if results['other_triadsraw_files'] and not results['detection_files_found']:
        logger.warning(f"[SEARCH] SUGGESTION: Found triadsraw files with different flags:")
        flag_counts = {}
        for item in results['other_triadsraw_files']:
            # Extract flag from filename
            filename = item['file']
            if '_flag' in filename and filename.endswith('.out'):
                try:
                    flag_part = filename.split('_flag')[1].replace('.out', '')
                    flag_counts[flag_part] = flag_counts.get(flag_part, 0) + 1
                except Exception as e:
                    logger.debug(f"Failed to extract flag for filename {filename}: {e}")
        
        if flag_counts:
            logger.info(f"[SEARCH] Available flags: {dict(flag_counts)}")
            most_common_flag = max(flag_counts.keys(), key=lambda k: flag_counts[k])
            logger.info(f"[SEARCH] Most common flag: {most_common_flag} ({flag_counts[most_common_flag]} files)")
            logger.info(f"[SEARCH] Consider changing seismicflag from {seismicflag} to {most_common_flag}")
    
    return results

def main():
    """Main multiprocessing driver for complete AELUMA_driver2 analysis"""
    
    # Add command line argument parsing
    parser = argparse.ArgumentParser(description='AELUMA Multiprocessing Driver 2 - Complete Analysis')
    parser.add_argument('--seismicflag', type=int, default=1, choices=[0, 1, 3, 4, 5, 6],
                       help='Detection type flag: 0=infrasound, 1=seismic, 3=surface wave, 4=surface wave (AELUMA_driver1 params), 5=short-distance high-frequency, 6=distant source detection (400-500km)')
    parser.add_argument('--project_folder', type=str, default='/Users/jwalter/python',
                       help='Project folder containing date directories')
    parser.add_argument('--makeplots', action='store_true',
                       help='Generate and save detection plots')
    parser.add_argument('--overwrite', action='store_true',
                       help='Allow overwriting existing output files (default: False)')
    parser.add_argument('--origin-vref', type=float, default=None,
                        help='km/s; replace the refined origin by median(t - d/v) when the free time-distance '
                             'regression fails or disagrees by >60 s (default: off)')
    parser.add_argument('--min-ntri', type=int, default=2,
                       help='Minimum number of triads in cluster to keep a SourceLocs row (default=2)')
    parser.add_argument('--max_workers', type=int, default=4,
                       help='Maximum number of worker processes (default: 4)')
    args = parser.parse_args()
    
    logger.info("AELUMA Multiprocessing Driver 2 - Complete Analysis")
    logger.info("=" * 70)
    
    # Configuration
    project_folder = args.project_folder
    seismicflag = args.seismicflag
    makeplots = args.makeplots
    max_workers = args.max_workers
    overwrite = args.overwrite
    
    # Analysis parameters - these are defaults that can be overridden
    # The actual parameters are set based on seismicflag in process_single_day_full()
    analysis_params = {}
    if args.origin_vref:
        analysis_params['origin_vref'] = args.origin_vref
    
    logger.info(f"Project folder: {project_folder}")
    logger.info(f"Seismicflag: {seismicflag} ({'seismic' if seismicflag == 1 else 'surface wave' if seismicflag in [3, 4] else 'infrasound'} detection)")
    logger.info(f"Make plots: {makeplots}")
    logger.info(f"Max workers: {max_workers}")
    if analysis_params:
        logger.debug(f"Parameter overrides: {analysis_params}")
    else:
        logger.debug("Using default parameters based on seismicflag")
    
    # Find all data folders (YYYYMMDD format) with detection files
    data_folders = []
    logger.info(f"Scanning for data folders with detection files...")
    
    if not os.path.exists(project_folder):
        logger.error(f"Project folder does not exist: {project_folder}")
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
                logger.info(f"Found detection file: {item} ({file_size} bytes)")
                data_folders.append(item_path)
                folders_with_detection_files.append(item)
            else:
                logger.info(f"No detection file found for {item} (looking for: triadsraw_{item}_flag{seismicflag}.out)")
    
    logger.info(f"Scan results:")
    logger.info(f"  Total YYYYMMDD folders found: {len(all_folders)}")
    logger.info(f"  Folders with detection files: {len(folders_with_detection_files)}")
    
    if len(all_folders) > 0:
        logger.debug(f"All YYYYMMDD folders: {sorted(all_folders)[:10]}{'...' if len(all_folders) > 10 else ''}")
    
    if len(folders_with_detection_files) > 0:
        logger.debug(f"Folders with detection files: {sorted(folders_with_detection_files)}")
    else:
        # Provide helpful debugging information
        logger.debug(f"No detection files found. Checking for common issues:")
        if len(all_folders) > 0:
            sample_folder = all_folders[0]
            sample_path = os.path.join(project_folder, sample_folder)
            logger.debug(f"Checking sample folder: {sample_folder}")
            
            # List all files in sample folder
            try:
                files_in_folder = os.listdir(sample_path)
                logger.debug(f"Files in {sample_folder}: {files_in_folder[:10]}{'...' if len(files_in_folder) > 10 else ''}")
                
                # Look for any triadsraw files with different flags
                triadsraw_files = [f for f in files_in_folder if f.startswith('triadsraw_')]
                if triadsraw_files:
                    logger.debug(f"Found triadsraw files with different flags: {triadsraw_files}")
                    logger.debug(f"Current script is looking for flag{seismicflag}, consider changing seismicflag if needed")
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
    # Pass min_ntri to each worker so filtering happens inside worker function
    min_ntri = args.min_ntri
    process_args = [(folder, seismicflag, analysis_params, makeplots, overwrite, min_ntri) for folder in data_folders]
    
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
        
        # Calculate conversion efficiency
        if total_detections > 0:
            cluster_efficiency = (total_clusters / total_detections) * 100
            event_efficiency = (total_events / total_detections) * 100
            refinement_efficiency = (total_events / total_clusters) * 100 if total_clusters > 0 else 0
            print(f"\nCONVERSION EFFICIENCY:")
            print(f"Detections -> Clusters: {cluster_efficiency:.1f}% ({total_clusters}/{total_detections})")
            print(f"Detections -> Events: {event_efficiency:.1f}% ({total_events}/{total_detections})")
            print(f"Clusters -> Events: {refinement_efficiency:.1f}% ({total_events}/{total_clusters})")
        
        # Show successful results
        print(f"\nSUCCESSFUL RESULTS:")
        for result in successful:
            print(f"  {result['date']}: {result['detection_count']} det → {result['clusters_found']} clusters → {result['events_refined']} events")
    
    # Show detailed debugging for days with issues
    if no_clusters:
        print(f"\nDEBUG - NO CLUSTERS FOUND ({len(no_clusters)} days):")
        for result in no_clusters[:5]:  # Show first 5
            det_count = result.get('detection_count', 0)
            print(f"  {result['date']}: {det_count} detections → 0 clusters (check clustering parameters)")
        if len(no_clusters) > 5:
            print(f"  ... and {len(no_clusters) - 5} more days")
    
    if insufficient_data:
        print(f"\nDEBUG - INSUFFICIENT DATA ({len(insufficient_data)} days):")
        for result in insufficient_data[:5]:  # Show first 5  
            det_count = result.get('detection_count', 0)
            print(f"  {result['date']}: {det_count} detections (< mincluster={analysis_params.get('mincluster', 'default')})")
        if len(insufficient_data) > 5:
            print(f"  ... and {len(insufficient_data) - 5} more days")
    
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
        print(f"       - SourceLocs_YYYYMMDD_flag{seismicflag}.txt")
        print(f"       - StationLocs_YYYYMMDD_flag{seismicflag}.txt") 
        print(f"       - CoarseLocations_YYYYMMDD_flag{seismicflag}.txt")

if __name__ == "__main__":
    main()
