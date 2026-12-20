import numpy as np
import os
import time
from datetime import datetime, timedelta, date
try:
    import matplotlib.pyplot as plt
    HAVE_MATPLOTLIB = True
except Exception:
    HAVE_MATPLOTLIB = False
    plt = None
from pyproj import Geod
import pdb
import argparse
from obspy import read, UTCDateTime, read_inventory, Inventory, Stream
try:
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

from lib import *
from lib.flagStragglers import flagStragglers
from lib.jul2cal import jul2cal
from lib.jday import jday
from lib.epoch import epoch
from lib.read_rawTriads_simple import read_rawTriads
from lib.quality import compute_quality
from lib.triad_utils import count_unique_tri_footprints
from lib.grid_AzRange import grid_AzRange
from lib.Count_group2 import Count_group2
from lib.grid_Search import grid_Search
from lib.flagLoners import flagLoners
from lib.clumpiness import clumpiness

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
        # Extract detection locations (assuming format from read_rawTriads_simple)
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
    filename = f'aeluma_driver2_{projection_name.lower().replace(" ", "_")}'
    if title_suffix:
        filename += f'_{title_suffix.lower().replace(" ", "_")}'
    filename += '.png'
    
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    print(f'[INFO] Saved detection map to {filename}')
    
    plt.show()
    return filename


def _load_station_codes_by_coord(folder):
    """Load station codes from StationXML files under folder and return a list matching (lat, lon).

    This returns a dict mapping coordinate tuple (lat, lon) -> station code. The matching
    is intended to be used with 'stalats' and 'stalons' arrays read from triads files; we
    will choose the nearest station code within a small tolerance.
    """
    import glob
    code_map = {}
    xml_files = glob.glob(os.path.join(folder, '*.xml'))
    # Read station codes from inventories
    for xml in sorted(xml_files):
        try:
            inv = read_inventory(xml)
            for net in inv:
                for sta in net:
                    lat = float(sta.latitude)
                    lon = float(sta.longitude)
                    code = sta.code
                    code_map[(round(lat, 5), round(lon, 5))] = code
        except Exception:
            continue
    return code_map


def _find_station_name_from_map(code_map, lat, lon, tol_deg=0.002):
    """Find a station code by latitude/longitude with tolerance.

    Attempts:
    - exact 5-decimal match (rounded)
    - exact 4-decimal match
    - nearest neighbor within tol_deg (default 0.002 deg ~ 200m)
    - return None if not found
    """
    if code_map is None or len(code_map) == 0:
        return None
    key5 = (round(lat, 5), round(lon, 5))
    if key5 in code_map:
        return code_map[key5]
    key4 = (round(lat, 4), round(lon, 4))
    if key4 in code_map:
        return code_map[key4]
    # Nearest neighbor
    best_key = None
    best_dist = float('inf')
    for k in code_map.keys():
        dk = abs(k[0] - round(lat, 5)) + abs(k[1] - round(lon, 5))
        if dk < best_dist:
            best_dist = dk
            best_key = k
    if best_key is not None:
        # Convert to degrees distance quick check (approx)
        if best_dist <= tol_deg:
            return code_map[best_key]
    return None

# Missing variable definitions
grid_step = 5  # Grid step in km for location searches
coastlat = np.array([])  # Initialize empty coastline data
coastlon = np.array([])  # Initialize empty coastline data  
epsilon = 0.01  # Small value for numerical comparisons

# Define plotting parameters
makeplots = 1  # Enable plotting
ifregion2 = 1  # Enable region-based processing
screenWidth = 800
screenHeight = 600

# Define region boundaries for plotting
wlon = -180
elon = 180
southlat = -90
northlat = -60
lonlim = [wlon, elon]
latlim = [southlat, northlat]



#version = 'R.2018.142'
stat = 0


#import jul2cal
requestedYear=2020
requestedDay=1

project_folder = '/Users/jwalter/python'
dirname = '20200101'
single_date = date(2020, 1, 1)
iyr = requestedYear
starting = UTCDateTime(single_date.strftime("%Y")+'-'+single_date.strftime("%m")+'-'+single_date.strftime("%d")+'T00:00:00.0')
stopping = starting + 86430
dir1 = project_folder+'/'+dirname

seismicflag = 3  # Change back to 3 to test with the larger flag3 file

#--------------------------------------------------------------------------
# Command line argument parsing (preferred) with environment-variable fallback
#--------------------------------------------------------------------------
def _coerce_none(value, conv=lambda x: x):
    """Return None if value is None, else converted value."""
    return None if value is None else conv(value)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='AELUMA Driver 2: Cluster and refine detections')
    parser.add_argument('--project-folder', '--project_folder', '-p', dest='project_folder', default=None,
                        help='Path to the project folder (overrides AELUMA_PROJECT_FOLDER env var)')
    parser.add_argument('--dirname', '--dir-name', '--dir_name', '-d', dest='dirname', default=None,
                        help='Sub-directory within project folder with triads (overrides AELUMA_DIRNAME env var)')
    parser.add_argument('--dir1', dest='dir1', default=None,
                        help='Full path to dataset folder (alternative to --project-folder + --dirname)')
    parser.add_argument('--year', '-y', dest='year', type=int, default=None,
                        help='Requested year (overrides AELUMA_REQUESTED_YEAR env var)')
    parser.add_argument('--day', '-D', dest='day', type=int, default=None,
                        help='Requested Julian day (overrides AELUMA_REQUESTED_DAY env var)')
    parser.add_argument('--date', dest='date', type=str, default=None,
                        help='Requested date in YYYYMMDD format (overrides --year/--day)')
    parser.add_argument('--seismic-flag', '-s', dest='seismicflag', type=int, default=None,
                        help='Seismic flag used to select triadsraw file (overrides AELUMA_SEISMIC_FLAG env var)')
    parser.add_argument('--hr1', dest='hr1', type=float, default=None, help='Start hour override (optional)')
    parser.add_argument('--hr2', dest='hr2', type=float, default=None, help='End hour override (optional)')
    parser.add_argument('--clook', dest='clook', type=int, choices=[0, 1], default=None, help='Debug plot flag (0 or 1)')
    parser.add_argument('--makeplots', dest='makeplots', type=int, choices=[0, 1], default=None, help='Toggle visualization (1 to enable, 0 to disable)')
    parser.add_argument('--min-ntri', dest='min_ntri', type=int, default=2,
                        help='Minimum number of triads in cluster to keep a SourceLocs row (default=2)')
    args = parser.parse_args()
    print(f"[DEBUG] CLI args: date={args.date}, dir1={args.dir1}, seismicflag={args.seismicflag}, year={args.year}, day={args.day}")
    # Minimum triads to keep in output (user can request --min-ntri); default 2 keeps single-triad entries out
    min_ntri = args.min_ntri if args.min_ntri is not None else int(os.environ.get('AELUMA_MIN_NTRI', 2))

    # Use CLI flags first, if provided; otherwise fall back to environment variables; otherwise keep defaults
    project_folder = args.project_folder if args.project_folder is not None else os.environ.get('AELUMA_PROJECT_FOLDER', project_folder)
    # allow --dir1 to be used as an absolute path that overrides dirname/project_folder
    if args.dir1 is not None:
        dir1 = args.dir1
        # break dir1 into components if needed (user may have supplied full path)
        # leave dirname as basename of dir1 for consistency
        dirname = os.path.basename(dir1.rstrip('/')) if dir1 else dirname
    else:
        dirname = args.dirname if args.dirname is not None else os.environ.get('AELUMA_DIRNAME', dirname)
        dir1 = project_folder + '/' + dirname

    # Prefer explicit YYYYMMDD --date; otherwise fall back to year/julian day env
    if args.date is not None:
        date_str = args.date
        if len(date_str) != 8 or not date_str.isdigit():
            raise ValueError('--date must use YYYYMMDD format')
        requestedYear = int(date_str[0:4])
        month = int(date_str[4:6]); day = int(date_str[6:8])
        # Convert calendar month/day to Julian day for downstream processing
        requestedDay = jday(requestedYear, month, day)
    else:
        requestedYear = args.year if args.year is not None else int(os.environ.get('AELUMA_REQUESTED_YEAR', requestedYear))
        requestedDay = args.day if args.day is not None else int(os.environ.get('AELUMA_REQUESTED_DAY', requestedDay))
        month, day = jul2cal(requestedYear, requestedDay)
        date_str = f"{requestedYear:04d}{month:02d}{day:02d}"
    seismicflag = args.seismicflag if args.seismicflag is not None else int(os.environ.get('AELUMA_SEISMIC_FLAG', seismicflag))
    if args.hr1 is not None:
        hr1 = args.hr1
    if args.hr2 is not None:
        hr2 = args.hr2
    if args.clook is not None:
        clook = args.clook
    if args.makeplots is not None:
        makeplots = args.makeplots

else:
    # Running as imported module: preserve previous behavior of reading environment variables
    project_folder = os.environ.get('AELUMA_PROJECT_FOLDER', project_folder)
    dirname = os.environ.get('AELUMA_DIRNAME', dirname)
    # Recompute dir1 in case overrides have changed project_folder/dirname
    dir1 = project_folder + '/' + dirname
    date_env = os.environ.get('AELUMA_REQUESTED_DATE', None)
    if date_env is not None:
        date_str = date_env
        requestedYear = int(date_str[0:4])
        month = int(date_str[4:6]); day = int(date_str[6:8])
    else:
        requestedYear = int(os.environ.get('AELUMA_REQUESTED_YEAR', requestedYear))
        requestedDay = int(os.environ.get('AELUMA_REQUESTED_DAY', requestedDay))
        month, day = jul2cal(requestedYear, requestedDay)
        date_str = f"{requestedYear:04d}{month:02d}{day:02d}"
    seismicflag = int(os.environ.get('AELUMA_SEISMIC_FLAG', seismicflag))
# This block runs only when the script is executed directly

print("Running AELUMA_driver2_DMC example...")

# --- Define required parameters directly for testing ---
# These would normally come from converted AELUMA_shared/AELUMA_param2
# print("Defining parameters for example run...")
# xccut = 0.6         # Lowered for potential testing data
# conscut = 0.6       # Lowered for potential testing data
# velmin = 0.20
# velmax = 0.8
# abeamcut = 30
# tdiffcut = 15
# clook = 0           # Set to 1 to enable debug plots (requires GUI)
# mincluster = 4      # Lowered for testing
# XA = 3
# XB = 10
# Afit = 15
# celermin = 0.25
# celermax = 0.38
# tincoarse = 150
# coarsegrid = 2
# eventDir = './EVENTS_py'       # Output directory for Python run
# detectionDir = './DETECTIONS_py' # Input directory for Python run (needs triadsraw*.out)
# seismicflag = 0
# ifregion2 = False
# sthlat, nthlat, wstlon, estlon = 30, 50, -110, -90 # Only used if ifregion2=True
# coastlat, coastlon = np.array([]), np.array([]) # No coastlines loaded
# color = 'viridis'



# ************************************************************************************
#           set region for event search
# ************************************************************************************

# latitude and longitude limits for event search
# if ifregion2 == 0, then the code will decide on appropriate limits
# Recommend ifregion2 = 0 for seismicflag = 0/1/2,
# and ifregion2 = 1 for seismicflag = 3
ifregion2 = 0

if ifregion2:
    wstlon, estlon = -180, 0  # west/east limits
    sthlat, nthlat = -30, 80  # south/north limits
else:
    wstlon = estlon = sthlat = nthlat = None  # let code set limits

# ************************************************************************************
# PARAMETERS FOR DIFFERENT SOURCE DETECTION TYPES
# ************************************************************************************

if seismicflag == 1:  # Seismic source detection

    xccut = 0.4  # minimum cross-correlation
    conscut = 5  # consistency in seconds
    velmin = 2000  # phase velocity limits in m/s
    velmax = 10000
    abeamcut = 2
    celermin = 2.5  # group velocity limits in km/s
    celermax = 7.5
    tdiffcut = 30  # duplicate detection time window in seconds
    mincluster = 6  # minimum number of triad detections
    XA = 800  # km
    XB = 2500
    Afit = 50
    tincoarse = 60  # time increment for coarse search
    coarsegrid = 4  # search resolution

elif seismicflag == 3:  # Surface wave source detection
    flo = 0.1
    fhi = 2.0
    xccut = 0.3  # Lowered from 0.6 for testing
    conscut = 30  # Increased from 15 for testing (less strict)
    velmin = 0.5  # Converted to m/s equivalent (was 2500 m/s = 2.5 km/s)
    velmax = 20   # Converted to m/s equivalent (was 5000 m/s = 5 km/s)
    abeamcut = 1
    celermin = 1.5  # Surface wave group velocity (slower minimum)
    celermax = 5.0  # Surface wave group velocity (realistic maximum)
    tdiffcut = 5 / flo  # Assuming flo is defined elsewhere

    mincluster = 3  # Reduced from 5 for testing with limited data
    XA = 500      # Much reduced for surface waves - closer minimum distance
    XB = 20000    # Keep large maximum distance
    Afit = 45     # Increased azimuth tolerance for surface waves
    tincoarse = 7200  # Much larger time window for surface waves (2 hours)
    coarsegrid = 1
    ifregion = 1

elif seismicflag == 5:  # Short-distance high-frequency detection (permissive for testing)
    xccut = 0.0           # Allow all cross-correlation values
    conscut = 0           # Allow all consecutive detections
    velmin = 0.0          # Allow zero velocity (velocities in km/s)
    velmax = 100          # Allow extremely high velocity (km/s)
    abeamcut = 0          # No abeam cut
    celermin = 0.0        # Minimum celerity (km/s)
    celermax = 5.0        # Maximum celerity (km/s)
    tdiffcut = 1e6        # Allow very large time differences
    mincluster = 1        # Allow clusters of size 1
    XA = 0                # Minimum cluster radius (km)
    XB = 1000             # Maximum cluster radius (km)
    Afit = 30             # Azimuth fit window (deg)
    tincoarse = 60        # Coarse time window (s)
    coarsegrid = 1        # Coarsest grid
    ifregion = 0

elif seismicflag == 6:  # Distant source detection (400-500 km range, 1-4 Hz)
    xccut = 0.4           # Zero-mean envelope correlation cutoff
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
    ifregion = 0

else:  # Infrasound source detection (seismicflag == 0)

    xccut = 0.5
    conscut = 50
    velmin = 250
    velmax = 8000
    abeamcut = 3
    celermin = 0.25
    celermax = 0.36
    tdiffcut = 60

    mincluster = 10
    XA = 400
    XB = 6000
    Afit = 20

    tincoarse = 60
    coarsegrid = 4

# ************************************************************************************

# Debugging flags and visualization setup
clook = 0  # Disable debug plots for now
import matplotlib.pyplot as plt
import numpy as np

color = plt.cm.jet(np.linspace(0, 1, 256))  # Equivalent of MATLAB's jet colormap
ncol = len(color)

detectionDir = project_folder
# Create dummy input directory if it doesn't exist for the example


# --- Set example run parameters ---
# test_year = 2024
# test_day = 1 # Julian Day
# test_hr1 = 0
# test_hr2 = 24

#print(f"\nStarting example call: AELUMA_driver2_DMC({test_year}, {test_day}, {test_hr1}, {test_hr2})")

# --- Make the call ---
#status = AELUMA_driver2_DMC(test_year, test_day, test_hr1, test_hr2)

#print(f"\nExample call finished with status: {status}")


#def AELUMA_driver2_DMC(requestedYear, requestedDay, hr1=0, hr2=24):
"""
Python conversion of AELUMA_driver2_DMC.m

Organizes triad detections from AELUMA_driver1 into common events
and finds source parameters.

Args:
    requestedYear (int): Year of interest.
    requestedDay (int): Julian day of interest (1-366).
    hr1 (float, optional): Start hour of interest (0-24). Defaults to 0.
    hr2 (float, optional): End hour of interest (0-24). Defaults to 24.

Returns:
    int: Status code (0 for success, though not explicitly used in original).

Requires converted Python versions of:
    - AELUMA_shared.py (or config loader)
    - AELUMA_param2.py (or config loader)
    - jul2cal, jday
    - read_rawTriads
    - flagStragglers
    - Count_group2
    - grid_AzRange
    - clusterLookm2 (optional plotting)
    - grid_Search
    - clumpiness
    - epoch
Requires libraries: numpy, os, pyproj, matplotlib (optional)
"""
print(f'\n[INFO] processing year={requestedYear} day={requestedDay}')

# Load parameters (assuming they are loaded into the current scope somehow)
# Example: from aeluma_config import *
# Define necessary parameters here if not loaded from external file
# --- Dummy values - replace with actual loaded parameters ---
# print('\n---> sections 0 & 1 - set parameters (PLACEHOLDER VALUES)\n')
# try:
#     # These should be defined/loaded from AELUMA_shared, AELUMA_param2
#     xccut = 0.7
#     conscut = 0.7
#     velmin = 0.25
#     velmax = 0.6
#     abeamcut = 20
#     tdiffcut = 10
#     clook = 0  # set to 1 for debug plots
#     mincluster = 5
#     XA = 3
#     XB = 10
#     Afit = 10
#     celermin = 0.25 # km/s
#     celermax = 0.38 # km/s
#     tincoarse = 120 # seconds
#     coarsegrid = 2 # Grid resolution, e.g., 1/coarsegrid degrees
#     eventDir = './EVENTS'       # Example output directory
#     detectionDir = './DETECTIONS' # Example input directory
#     seismicflag = 0 # Example flag
#     ifregion2 = False # Example flag for region definition
#     sthlat, nthlat, wstlon, estlon = 30, 50, -110, -90 # Example region if ifregion2=True
#     coastlat, coastlon = np.array([]), np.array([]) # Load coastlines if needed for plotting
#     color = 'viridis' # Colormap for plotting
# except NameError as e:
#     print(f"[ERROR] Parameter '{e.name}' not defined. Load from AELUMA_shared/AELUMA_param2 or config.")
#     return 1 # Indicate failure

version = 'R.2018.142_Python'
stat = 0 # Status code

# Define the WGS84 ellipsoid using pyproj (kilometers handled in calculations)
geod = Geod(ellps='WGS84') # Used for distance/azimuth calculations

# Check if hr1, hr2 were provided (handled by default args in Python)
# if nargin==2 # Handled by default arguments

# LOOP OVER THIS TIMESPAN (Only one day in this function)
iyr = requestedYear

month, day = jul2cal(requestedYear, requestedDay)
julday = jday(iyr, month, day) # Use converted jday function
hr1=0
hr2=24

date_str = f'{iyr:04d}{month:02d}{day:02d}'
fname = os.path.join(detectionDir,str(iyr), f'triadsraw_{date_str}_flag{seismicflag}.out')


print(f'[INFO] Year: {iyr} Month {month} day {day}  Julday {julday}')
# Date formatting not directly needed unless writing specific strings
# dayStart = f'{iyr:4d}-{month:02d}-{day:02d} 00:00:00'
# dayEnd   = f'{iyr:4d}-{month:02d}-{day:02d} 23:59:59.99'

# Print parameters
print(f'[INFO] start hour: {hr1:.1f}, end hour: {hr2:.1f}')
print(f'[INFO] xccut: {xccut:.2f}, conscut: {conscut:.2f}')
print(f'[INFO] velmin: {velmin:.2f}, velmax: {velmax:.2f}, abeamcut: {abeamcut:.1f}')
print(f'[INFO] tdiffcut: {tdiffcut:.1f}')
print(f'[INFO] clook (debug plot flag): {clook}')
print(f'[INFO] mincluster: {mincluster}, XA: {XA}, XB: {XB}')
print(f'[INFO] Afit: {Afit}')
print(f'[INFO] infrasound celerities celermin: {celermin:.3f}, celermax: {celermax:.3f}')
print(f'[INFO] coarse search tincoarse: {tincoarse:.1f}, coarsegrid: {coarsegrid}')

# Set up output directories and files
#out_dir_year = os.path.join(eventDir, f'{iyr:4d}')
if os.path.isabs(dir1):
    out_dir_year = dir1
else:
    out_dir_year = os.path.join(project_folder,dir1)
#os.makedirs(out_dir_year, exist_ok=True)
print(f'[INFO] output directory: {out_dir_year}')

fname_sourcelocs = os.path.join(out_dir_year, f'SourceLocs_{date_str}_flag{seismicflag}.txt')
fname_stationlocs = os.path.join(out_dir_year, f'StationLocs_{date_str}_flag{seismicflag}.txt')
# Open files later using 'with open'

print(f'[INFO] source locations file: {fname_sourcelocs}')
print(f'[INFO] station locations file: {fname_stationlocs}')

# Detections directory
#det_dir_year = os.path.join(detectionDir, f'{iyr:4d}')
if os.path.isabs(dir1):
    det_dir_year = dir1
else:
    det_dir_year = os.path.join(project_folder,dir1)

print(f'[INFO] detections directory: {det_dir_year}')


# ***************************************************************************
#   For each Julian day (Loop structure kept, but runs once for requestedDay)
# ***************************************************************************
# The original MATLAB code uses a loop `for jdmonth = julday:julday` which only runs once.
# We'll just use the value `julday` directly.
jdmonth = julday
print(f'[INFO] Processing date: {date_str}')

# Initialize data containers for the day
detectv = np.empty((11, 0))
stalats1, stalons1, indtri1 = np.empty(0), np.empty(0), np.empty((0,3)) # Assume 3 sta/tri
ntri1 = 0

# ***************************************************************************
#   Section 2: read solutions from output file created using AELUMA_driver1
# ***************************************************************************
print('\n---> section 2 - read solutions from output file created using AELUMA_driver1 code\n')
date_str = f'{iyr:04d}{month:02d}{day:02d}'
fnamejd_path = os.path.join(det_dir_year, f'triadsraw_{date_str}_flag{seismicflag}.out')
print(f'[INFO] detection file: {fnamejd_path}')

# Check if file exists before attempting to read
if not os.path.exists(fnamejd_path):
    print(f"[WARNING] Detection file not found: {fnamejd_path}")
    detectv = np.empty((11, 0))
    stalats1, stalons1, indtri1 = np.empty(0), np.empty(0), np.empty((0,3))
    ntri1 = 0
else:
    # Open file in binary read mode as expected by read_rawTriads
    with open(fnamejd_path, 'rb') as fid:
        conscut = 5
        fcut = 1
        detectv, stalats1, stalons1, indtri1, ntri1 = read_rawTriads(fid, xccut, fcut, conscut, velmin, velmax, Afit, hr1, hr2)

# Ensure detectv is properly shaped even if no data is returned
if detectv is None or (hasattr(detectv, 'size') and detectv.size == 0):
    print(f"[INFO] No detections read from {fnamejd_path} meeting criteria.")
    detectv = np.empty((11, 0))  # Ensure proper 2D shape
    stalats1 = np.empty(0)
    stalons1 = np.empty(0) 
    indtri1 = np.empty((0, 3), dtype=int)
    ntri1 = 0
else:
    # Make sure arrays are NumPy arrays
    detectv = np.asarray(detectv)
    stalats1 = np.asarray(stalats1)
    stalons1 = np.asarray(stalons1)
    indtri1 = np.asarray(indtri1)
    
    # Ensure detectv is 2D
    if detectv.ndim == 1:
        detectv = detectv.reshape(-1, 1)
    elif detectv.ndim == 0:
        detectv = np.empty((11, 0))
        
    print(f"[INFO] Read {detectv.shape[1]} detections from file")

# Continue with existing logic...
stalats1 = np.asarray(stalats1)
stalons1 = np.asarray(stalons1)
indtri1 = np.asarray(indtri1)


# ***************************************************************************
#   Section 3: read a few hours for the next day, if available, & merge
# ***************************************************************************
stalats = stalats1.copy()
stalons = stalons1.copy()
indtri = indtri1.copy()
ntri = ntri1

if hr2 == 24:
    print('\n---> section 3 - read a few hours for the next day, if available, & merge\n')
    # Calculate next day date string
    from datetime import datetime, timedelta
    current_date = datetime(iyr, month, day)
    next_date = current_date + timedelta(days=1)
    next_date_str = f'{next_date.year:04d}{next_date.month:02d}{next_date.day:02d}'
    fnamejd_next_path = os.path.join(det_dir_year, f'triadsraw_{next_date_str}_flag{seismicflag}.out')
    print(f'[INFO] detection file for the next day: {fnamejd_next_path}')

    try:
        with open(fnamejd_next_path, 'rb') as fid_next:
            # Calculate time window for next day based on network crossing time
            if ntri1 > 0 and stalats1.size > 0 and stalons1.size > 0:
                inorth = np.argmax(stalats1)
                isouth = np.argmin(stalats1)

                # Use pyproj for distance calculation
                az1, az2, kmdist_meters = geod.inv(stalons1[inorth], stalats1[inorth],
                                                   stalons1[isouth], stalats1[isouth])
                kmdist = kmdist_meters / 1000.0 # Convert to km

                hr12 = 0.0
                hr22 = kmdist / celermin / 3600.0 if celermin > 0 else 2.0 # Time in hours for signal to cross; add fallback
                print(f"[INFO] Reading next day's first {hr22:.2f} hours")

                detectv2, stalats2, stalons2, indtri2, ntri2 = read_rawTriads(fid_next, xccut, conscut, velmin, velmax, abeamcut, tdiffcut, hr12, hr22)

                # Ensure NumPy arrays
                detectv2 = np.asarray(detectv2)
                stalats2 = np.asarray(stalats2)
                stalons2 = np.asarray(stalons2)
                indtri2 = np.asarray(indtri2)


                if ntri2 > 0 and detectv2.size > 0:
                    # Adjust times and triad indices for merging
                    detectv2[2, :] += 24 * 3600  # Add 24 hours (in seconds)
                    detectv2[10, :] += ntri1     # Renumber triads (0-based index 10)

                    # Concatenate detection data
                    detectv = np.concatenate((detectv, detectv2), axis=1)

                    # Concatenate station/triad info
                    stalats = np.concatenate((stalats1, stalats2))
                    stalons = np.concatenate((stalons1, stalons2))
                    # Adjust indices in indtri2 before concatenating
                    indtri2_adjusted = indtri2 + len(stalats1) # Shift station indices
                    indtri = np.concatenate((indtri1, indtri2_adjusted), axis=0)
                    ntri = ntri1 + ntri2 # Total number of triads
                else:
                    print("[INFO] No valid detections read from next day's file.")
            else:
                 print("[WARN] Cannot calculate next day's time window, skipping merge.")

    except FileNotFoundError:
        print(f'[WARN] next day {jdmonth + 1:03d} detections file missing: {fnamejd_next_path}')
    except Exception as e:
        print(f"[ERROR] Failed to read or process next day's detection file {fnamejd_next_path}: {e}")
        # Continue with only the current day's data


# Extract data vectors (using 0-based indexing)
# Ensure detectv has data before proceeding
if detectv.shape[1] == 0:
    print("[INFO] No detections available. Creating visualization with stations only.")
    # Create map with just stations
    if makeplots:
        create_detection_map(stalats1, stalons1, detectv, title_suffix="No Detections")
    print("[INFO] Processing completed - no detections to analyze")
    exit(0)

trilat = detectv[0, :]
trilon = detectv[1, :]
ttsig = detectv[2, :]   # Keep as 1D array for now
ntriad_orig = detectv[10, :].astype(int) # Original triad index (0-based) for each detection
ndetect = len(trilat)
# ntri is already calculated (max number of unique triads)

print(f'[INFO] Total detections before straggler removal: {ndetect}')

# Get rid of stragglers
if seismicflag == 3:  # Surface wave detection - skip straggler removal
    print("[INFO] Skipping straggler removal for surface wave detection...")
else:
    print("[INFO] Removing stragglers...")
    active_indices = np.arange(ndetect) # Indices of detections currently considered
    while True:
        iloner = flagStragglers(trilat[active_indices], trilon[active_indices], ttsig[active_indices],
                                np.arange(len(active_indices)), # Pass relative indices 0..N-1
                                mincluster, celermin)

        if len(iloner) > 0:
            # iloner contains relative indices within the *current* active_indices
            # Convert back to original indices before removing
            indices_to_remove = active_indices[iloner]
            active_indices = np.setdiff1d(active_indices, indices_to_remove, assume_unique=True)
            print(f'{len(iloner)} isolated detections removed')
        else:
            break # No more stragglers found

    # Keep only the non-straggler detections using the final active_indices
    detectv = detectv[:, active_indices]
    trilat = detectv[0, :]
trilon = detectv[1, :]
ttsig = detectv[2, :]
ampsig = detectv[3, :]
xcorr = detectv[4, :]
phasevel = detectv[5, :]
azmth = detectv[6, :]
tsumcloud = detectv[7, :]
rmscloud = detectv[8, :]
acloud = detectv[9, :]
ntriad = detectv[10, :].astype(int) # Ensure integer type
ndetect = len(trilat)
# Recalculate ntri based on remaining unique triads if necessary, though
# the MATLAB code used max(ntriad) which might not be robust if high-indexed triads were removed.
# Let's keep ntri as the max index present + 1 (assuming 0-based indices now)
# Or better: count unique triads remaining
if ndetect > 0:
    unique_triads = np.unique(ntriad)
    # ntri_remaining = len(unique_triads) # Actual count of unique triads
    ntri = np.max(unique_triads) + 1 if len(unique_triads) > 0 else 0 # Max index + 1 (like MATLAB)
    print(f'{ndetect} detections, {len(unique_triads)} unique triads remain after removing stragglers')
else:
    print('0 detections remain after removing stragglers')
    ntri = 0


# Optional Plotting section (translated from MATLAB)
if clook == 1: # Check flag for debugging plots
    try:
        print("[INFO] Generating debug plots (clook=1)")
        fig, axs = plt.subplots(4, 1, figsize=(10, 12), sharex=True)
        fig.suptitle(f'Day {jdmonth}, Year {iyr} - Detection Properties vs Time')

        axs[0].semilogy(ttsig / 3600, ampsig, 'k.', markersize=3)
        axs[0].grid(True)
        axs[0].set_ylabel('Amplitude')
        axs[0].set_title('Amplitude vs Time')

        axs[1].plot(ttsig / 3600, xcorr, 'b.', markersize=3)
        axs[1].grid(True)
        axs[1].set_ylabel('Xcorr')
        axs[1].set_title('Xcorr vs Time')

        axs[2].plot(ttsig / 3600, phasevel, 'k.', markersize=3)
        axs[2].grid(True)
        axs[2].set_ylabel('Phase Vel (km/s)') # Assuming km/s
        axs[2].set_title('Phase Velocity vs Time')

        # Example of highlighting subset (like MATLAB's 'ind = find(trilat>50)')
        # ind_highlight = np.where(trilat > 50)[0] # Example condition
        axs[3].plot(ttsig / 3600, azmth, 'k.', markersize=3, label='All')
        # if len(ind_highlight) > 0:
        #     axs[3].plot(ttsig[ind_highlight] / 3600, azmth[ind_highlight], 'r.', markersize=4, label='Highlight')
        axs[3].grid(True)
        axs[3].set_ylabel('Azimuth (deg)')
        axs[3].set_ylim([0, 360])
        axs[3].set_title('Azimuth vs Time')
        axs[3].set_xlabel('Time (hours)')
        axs[3].set_xlim([hr1, hr2])
        # axs[3].legend()

        plt.tight_layout(rect=[0, 0.03, 1, 0.95]) # Adjust layout
        plt.show() # Show plot and block execution until closed

        # Python equivalent of 'keyboard' is pdb.set_trace()
        # print("[DEBUG] Entering debug mode. Type 'c' to continue.")
        # pdb.set_trace()

    except Exception as plot_err:
        print(f"[WARN] Could not generate debug plots: {plot_err}")


# ***************************************************************************
#   Section 4: divide the cloud of detections into clusters (Coarse Search)
# ***************************************************************************
print(f'\n---> section 4 - divide the cloud of {ndetect} detections into clusters\n')

# Check if we have any detections to process
if ndetect == 0:
    print("[INFO] No detections available for clustering. Skipping cluster analysis.")
    print(f'\n[INFO] Finished processing year={requestedYear}, day={requestedDay}.')
    exit(0)

active_indices = np.arange(ndetect) # Start with all remaining detections
ncluster = 0
max_clusters_per_day = 250 # Arbitrary limit from MATLAB

# Store results for each cluster found
cluster_indices = [] # Use a list to store variable length index arrays
Mcluster = []
Mbestlat = []
Mbestlon = []
Merrlat = []
Merrlon = []
Mbesttime = []

# Define coarse grid search region
grid_step = 1.0 / coarsegrid
if ifregion2:
    # Use predefined region rounded to grid step
    sthlat_grid = np.floor(sthlat * coarsegrid) / coarsegrid
    nthlat_grid = np.ceil(nthlat * coarsegrid) / coarsegrid
    wstlon_grid = np.floor(wstlon * coarsegrid) / coarsegrid
    estlon_grid = np.ceil(estlon * coarsegrid) / coarsegrid
else:
    # Define region based on detection locations
    # Use flag-specific padding just like the multiprocessing driver:
    #  - For distant source detection (flag 6) use larger lon/lat padding
    #  - For other flags keep defaults (6° lat, 8° lon)
    if ndetect > 0:
         if seismicflag == 6:
             lat_pad = 8.0
             lon_pad = 30.0
         else:
             lat_pad = 6.0
             lon_pad = 8.0
         sthlat_grid = np.floor(np.min(trilat) * coarsegrid) / coarsegrid - lat_pad
         nthlat_grid = np.ceil(np.max(trilat) * coarsegrid) / coarsegrid + lat_pad
         wstlon_grid = np.floor(np.min(trilon) * coarsegrid) / coarsegrid - lon_pad
         estlon_grid = np.ceil(np.max(trilon) * coarsegrid) / coarsegrid + lon_pad
    else:
         # Handle case with no detections if needed, though previous checks should prevent this
         sthlat_grid, nthlat_grid, wstlon_grid, estlon_grid = 30, 50, -110, -90 # Default fallback


print(f'[INFO] Coarse grid search region : {sthlat_grid:7.2f} {nthlat_grid:7.2f} {wstlon_grid:7.2f} {estlon_grid:7.2f}')

# Create grid vectors (inclusive endpoint with linspace num=int(round((end-start)/step))+1 might be closer)
testlat_vec = np.arange(sthlat_grid, nthlat_grid + grid_step/2, grid_step) # Add half step to include endpoint if exact multiple
testlon_vec = np.arange(wstlon_grid, estlon_grid + grid_step/2, grid_step)

# Grid indicating active cells for search (1=on, 0=off)
onoffgrid = np.ones((len(testlon_vec), len(testlat_vec)), dtype=int)

# Precompute distance/azimuth from triads to grid points (if grid_AzRange implemented)
print("[INFO] Precomputing distance/azimuth grid...")
start_time = time.time()
# Ensure using only the *active* detection coordinates passed to grid_AzRange
distgrid, azgrid = grid_AzRange(trilat, trilon, testlat_vec, testlon_vec)
print(f"[INFO] Distance/Azimuth grid computed in {time.time() - start_time:.2f} seconds.")

# --- Open coarse location output file ---
fname_coarse = os.path.join(out_dir_year, f'CoarseLocations_{date_str}_flag{seismicflag}.txt')
print(f'[INFO] Coarse locations output file: {fname_coarse}')

with open(fname_coarse, 'w') as fidcoarsejd:
    # Write header? (Not in MATLAB code, but good practice)
    fidcoarsejd.write("Date     HH   MM   SS     Lat      Lon nTri   Errlat   Errlon\n")
    header_printed = False # Track if header/info printed

    # --- Loop to find clusters ---
    while len(active_indices) >= mincluster and ncluster < max_clusters_per_day:
        print(f"\n[INFO] Searching for cluster {ncluster + 1}. Detections remaining: {len(active_indices)}")
        start_time = time.time()

        # Call the Python version of Count_group2
        # Pass only the data corresponding to active_indices
        # Note: Count_group2 needs access to the *original* triad indices (ntriad)
        #       associated with the *currently active* detections.
        #       It also needs the precomputed grids (distgrid, azgrid) which were
        #       calculated based on *all* initial non-straggler detections. We need
        #       to index these grids correctly inside Count_group2 using active_indices.
        #       Alternatively, pass only the relevant slices of distgrid/azgrid.
        #       Let's assume Count_group2 takes active_indices and handles the slicing.
        
        # Ensure ntriad is passed correctly (original indices for active detections)
        current_ntriad = ntriad[active_indices]

        fitgrid, midlat, midlon, errlat, errlon, besttime_coarse, iboth_relative, onoffgrid, bestlat_coarse, bestlon_coarse = Count_group2(
            trilat[active_indices], trilon[active_indices], azmth[active_indices], ttsig[active_indices],
            testlat_vec, testlon_vec, current_ntriad, Afit, mincluster,
            np.arange(len(active_indices)), # Pass relative indices 0..N-1
            distgrid[:, active_indices],   # Pass only relevant columns of grid (grid points x active detections)
            azgrid[:, active_indices],     # Pass only relevant columns of grid (grid points x active detections)
            XA, XB, celermin, celermax, tincoarse, onoffgrid,
            seismicflag=seismicflag
        )

        print(f'[INFO] Coarse solution search took {time.time() - start_time:.2f} seconds.')

        # iboth_relative contains indices *relative* to the current active_indices subset
        mclust = len(iboth_relative)

        if mclust >= mincluster:
            ncluster += 1
            # Convert relative indices back to original indices
            iboth_original = active_indices[iboth_relative]

            # Store cluster info
            Mcluster.append(mclust)
            cluster_indices.append(iboth_original) # Store original indices
            Mbestlat.append(bestlat_coarse) # Use bestlat/lon from Count_group2 output
            Mbestlon.append(bestlon_coarse)
            Merrlat.append(errlat)
            Merrlon.append(errlon)
            Mbesttime.append(besttime_coarse)

            # Write preliminary solution
            if not header_printed:
                print('\nPreliminary Solutions:')
                print(f"{'Year':>4s} {'Jday':>5s} {'HH':>4s} {'MM':4s} {'SS':>4s} {'Lat':>8s} {'Lon':>8s} {'nTri':>5s} {'Errlat':>7s} {'Errlon':>7s}")
                header_printed = True

            hr_c = int(np.floor(besttime_coarse / 3600))
            min_c = int(np.floor((besttime_coarse - hr_c * 3600) / 60))
            sec_c = besttime_coarse - hr_c * 3600 - min_c * 60
            y_c = [iyr, jdmonth, hr_c, min_c, sec_c, bestlat_coarse, bestlon_coarse, mclust, errlat, errlon]

            print(f"{iyr:4d} {jdmonth:5d} {hr_c:4d} {min_c:4d} {sec_c:4.0f} {bestlat_coarse:8.2f} {bestlon_coarse:8.2f} {mclust:5d} {errlat:8.2f} {errlon:8.2f}")
            fidcoarsejd.write(f"{date_str:8s} {hr_c:4d} {min_c:4d} {sec_c:4.0f} {bestlat_coarse:8.2f} {bestlon_coarse:8.2f} {mclust:5d} {errlat:8.2f} {errlon:8.2f}\n")

            if hr_c >= 24: # Check based on integer hour
                print('[WARN] Coarse event time >= 24:00:00, likely belongs to the next day.')

            # Remove used detections for next iteration
            active_indices = np.setdiff1d(active_indices, iboth_original, assume_unique=True)
            print(f'{len(active_indices)} detections left after removing event grouping')

            # Removing detections might create new stragglers, remove them
            print("[INFO] Checking for new stragglers...")
            while True:
                 if len(active_indices) < mincluster: # No point checking if too few left
                     iloner = []
                 else:
                     iloner = flagStragglers(trilat[active_indices], trilon[active_indices], ttsig[active_indices],
                                             np.arange(len(active_indices)), mincluster, celermin)

                 if len(iloner) > 0:
                     indices_to_remove = active_indices[iloner]
                     active_indices = np.setdiff1d(active_indices, indices_to_remove, assume_unique=True)
                     print(f'{len(iloner)} isolated detections removed')
                 else:
                     break # No more stragglers found
            print(f'{len(active_indices)} detections remaining after straggler check.')

            # Optional Plotting/Debugging for the found cluster
            if clook == 1:
                try:
                    print(f"[INFO] Generating debug plot for cluster {ncluster}")
                    fig_clust = plt.figure(figsize=(12, 6)) # Use figure number ncluster like MATLAB?
                    fig_clust.suptitle(f"Cluster {ncluster} (Coarse Fit)")

                    # Plot fit grid
                    ax1 = fig_clust.add_axes([0.08, 0.1, 0.4, 0.8]) # [left, bottom, width, height]
                    im = ax1.imshow(fitgrid.T, extent=[testlon_vec[0], testlon_vec[-1], testlat_vec[0], testlat_vec[-1]],
                                    origin='lower', aspect='auto', cmap=color, interpolation='nearest')
                    fig_clust.colorbar(im, ax=ax1, label='# Fitting Triads')
                    # Add coastlines if loaded (initialize empty arrays if not available)
                    coastlat = np.array([])
                    coastlon = np.array([])
                    if coastlat.size > 0 and coastlon.size > 0:
                        ax1.plot(coastlon, coastlat, 'w', linewidth=0.5)
                    # Plot all remaining *active* triads
                    if len(active_indices) > 0:
                         ax1.plot(trilon[active_indices], trilat[active_indices], 'w.', markersize=2, label='Other Active')
                    # Plot triads in this cluster
                    ax1.plot(trilon[iboth_original], trilat[iboth_original], 'wo', markersize=5, markerfacecolor='w', label=f'Cluster {ncluster}')
                    # Plot coarse location estimate
                    ax1.plot(bestlon_coarse, bestlat_coarse, 'wp', markersize=12, markerfacecolor='w', label='Coarse Loc')
                    ax1.set_xlabel("Longitude")
                    ax1.set_ylabel("Latitude")
                    ax1.set_title('Coarse Fit Grid (# Triads)')
                    ax1.legend()

                    # Placeholder for clusterLookm2 plot on the right
                    ax2 = fig_clust.add_axes([0.55, 0.1, 0.4, 0.8])
                    ax2.set_title(f"Cluster {ncluster} Details (clusterLookm2)")
                    # Call the Python version of clusterLookm2, passing the axis object
                    clusterLookm2(trilat, trilon, ttsig, azmth, iboth_original, bestlat_coarse, bestlon_coarse) # Assuming it plots on current axes or takes ax=ax2

                    plt.show() # Show plot, blocks execution

                    # Optional T-X plot (Time vs Distance)
                    fig_tx = plt.figure(figsize=(8, 6))
                    fig_tx.suptitle(f"Cluster {ncluster} - Time vs Distance from Coarse Location")
                    # Calculate distances from coarse location
                    if len(iboth_original) > 0 :
                        az1_all, az2_all, dist_all_m = geod.inv(np.full_like(trilat, bestlon_coarse), np.full_like(trilat, bestlat_coarse),
                                                                 trilon, trilat)
                        kmdist_all = dist_all_m / 1000.0

                        plt.plot(kmdist_all, ttsig / 3600, 'ko', markersize=4, label='All Detections')
                        plt.plot(kmdist_all[iboth_original], ttsig[iboth_original] / 3600, 'ro', markersize=5, label=f'Cluster {ncluster}')
                        plt.xlabel('Distance from Coarse Location (km)')
                        plt.ylabel('Detection Time (hours)')
                        plt.grid(True)
                        plt.legend()
                        plt.show() # Show plot

                    print("Close plot windows to continue...")
                    # plt.show() already blocks, no direct waitfor needed

                except Exception as plot_err:
                    print(f"[WARN] Could not generate cluster debug plot: {plot_err}")

        else:
            # Not enough detections found for a new cluster
            print(f'\n[INFO] Found only {mclust} detections for the best potential cluster.')
            print(f'[INFO] Terminating cluster search. Detections remaining: {len(active_indices)}')
            active_indices = [] # Force termination of while loop

    # --- End of cluster finding loop ---
    print(f'\n[INFO] Found {ncluster} potential event clusters for day {jdmonth}.')

# --- Coarse location file is automatically closed by 'with open' ---


# ***************************************************************************
#   Section 4b: Sort coarse solutions by time before refining
# ***************************************************************************
print("\n---> Section 4b: Sorting coarse solutions by time")
# Convert lists to numpy arrays for easier sorting/indexing
Mcluster = np.array(Mcluster)
Mbestlat = np.array(Mbestlat)
Mbestlon = np.array(Mbestlon)
Merrlat = np.array(Merrlat)
Merrlon = np.array(Merrlon)
Mbesttime = np.array(Mbesttime)
# cluster_indices remains a list of arrays

if len(Mbesttime) > 0:
    sort_indices = np.argsort(Mbesttime)

    Mcluster = Mcluster[sort_indices]
    Mbestlat = Mbestlat[sort_indices]
    Mbestlon = Mbestlon[sort_indices]
    Merrlat = Merrlat[sort_indices]
    Merrlon = Merrlon[sort_indices]
    Mbesttime = Mbesttime[sort_indices]
    # Sort the list of index arrays
    cluster_indices = [cluster_indices[i] for i in sort_indices]
else:
    print("[WARN] No clusters to sort.")


# ***************************************************************************
#   Section 5: Refine source location for each cluster
# ***************************************************************************
print('\n---> section 5 - loop over groups to find a refined source location\n')

# --- Open final output files ---
try:
    with open(fname_sourcelocs, 'w') as fidall, \
         open(fname_stationlocs, 'w') as fidsta:

        # Write headers
        header_line = (f"{'ID':>10s} {'Date':>8s} {'HH':>4s} {'MM':>4s} {'SS':>4s} "
                   f"{'Lat':>7s} {'Lon':>8s} {'EMinAx':>8s} {'EMajAx':>7s} {'ElAngl':>7s} "
                   f"{'Azfit':>7s} {'Vslow':>7s} {'VslowErr':>9s} {'rVal':>6s} {'nFit':>4s} {'Quality':>7s} {'nTri':>5s} {'nSta':>5s} {'minR(km)':>9s} "
                   f"{'Azmths':>7s} {'gridFit':>7s}\n")
        fidall.write(header_line)
        # Note: vslow values are normalized to seconds-per-kilometer (s/km) across the pipeline
        print('[INFO] vslow unit normalization: Vslow values will be written in s/km')
        # Use station codes (if available) in the StationLocs output instead of event ID
        fidsta.write(f"{'Station':>8s} {'Lat':>9s} {'Lon':>9s}\n")
        print("\nRefined Solutions:")
        print(header_line.strip()) # Print to console as well

        # Prepare station mapping and dedupe set so StationLocs contains one
        # unique line per station per day (avoid duplicate rows across events).
        station_code_map = _load_station_codes_by_coord(dir1)
        # Helper for dedupe key: integers scaled by 1e5 to avoid float equality pitfalls
        def _coord_key(lat, lon):
            return (int(round(float(lat) * 1e5)), int(round(float(lon) * 1e5)))
        written_station_keys = set()
        # If we have a station inventory (StationXML or dailyinventory.xml),
        # write its stations to the StationLocs file so users see the full network
        # (not only those participating in an event). This ensures StationLocs
        # contains all station codes for the day (e.g., all 14), then event-specific
        # stations will be deduped below and not re-written.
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

        # Loop through the sorted clusters
        for mm in range(ncluster):
            print(f"\n--- Refining Cluster {mm + 1} of {ncluster} ---")
            cluster_idx_original = cluster_indices[mm] # Get original indices for this cluster
            kclust = len(cluster_idx_original)
            print(f"Cluster size (nTriads in cluster): {kclust}")
            # Compute number of unique triad footprints (unique station-index sets)
            # Duplicate triad rows in triads files can give many identical footprints
            # which do not provide independent geometric constraints. Count unique
            # triads by normalized sorted station index tuple and only treat those
            # with >=3 unique station vertices as valid footprints for localization.
            cluster_ntriad = ntriad[cluster_idx_original]
            uniq_set, num_unique_tri = count_unique_tri_footprints(cluster_ntriad, indtri, len(stalats))
            print(f"Cluster {mm+1}: {num_unique_tri} unique triad footprint(s) after dedup (from {kclust} rows)")

            # Get initial guess and search region from coarse results
            bestlat_guess = Mbestlat[mm]
            bestlon_guess = Mbestlon[mm]
            # Define search error bounds (ensure minimum size)
            errlat_search = max((nthlat_grid - sthlat_grid) / 30.0, Merrlat[mm], 0.1) # Min 0.1 deg
            errlon_search = max((estlon_grid - wstlon_grid) / 30.0, Merrlon[mm], 0.1) # Min 0.1 deg

            bestlat_refined = bestlat_guess
            bestlon_refined = bestlon_guess
            gridfit_flag = 0 # Flag indicating if solution hit edge

            # --- Two rounds of grid search ---
            start_time_refine = time.time()
            for kgrid in range(1, 3): # Iterate twice (kgrid=1, kgrid=2)
                print(f"-- Refinement Iteration {kgrid} --")
                # Define fine search grid centered on current best estimate
                southlat_fine = max(sthlat_grid, bestlat_refined - errlat_search)
                northlat_fine = min(nthlat_grid, bestlat_refined + errlat_search)
                wlon_fine = max(wstlon_grid, bestlon_refined - errlon_search)
                elon_fine = min(estlon_grid, bestlon_refined + errlon_search)

                print(f'[INFO] Grid search region {kgrid}: {southlat_fine:7.2f} {northlat_fine:7.2f} {wlon_fine:7.2f} {elon_fine:7.2f}')

                # Create grid vectors (odd number of points like MATLAB linspace(..., 39))
                npts_grid = 39
                testlat_fine = np.linspace(southlat_fine, northlat_fine, npts_grid)
                testlon_fine = np.linspace(wlon_fine, elon_fine, npts_grid)

                errlon_old = errlon_search
                errlat_old = errlat_search

                # Call the Python version of grid_Search
                # Pass data only for the detections in this cluster (using cluster_idx_original)
                cluster_trilat = trilat[cluster_idx_original]
                cluster_trilon = trilon[cluster_idx_original]
                cluster_azmth = azmth[cluster_idx_original]
                cluster_ttsig = ttsig[cluster_idx_original]
                
                bestlat_refined, bestlon_refined, errlat_search, errlon_search, besttime_refined, \
                vslow, azfit, ellipsang, maxis, olat_raw, olon_raw, vslowerr, r_value, nfit = grid_Search(
                    cluster_trilat, cluster_trilon,
                    cluster_azmth, cluster_ttsig,
                    testlat_fine, testlon_fine, Afit,
                    np.arange(len(cluster_trilat)) # Pass indices for the filtered arrays
                )

                # Check if the raw solution hit the edge of the *search* grid (not the coarse grid)
                # Use a small tolerance
                epsilon = 1e-6
                if (olat_raw <= southlat_fine + epsilon or olat_raw >= northlat_fine - epsilon or
                    olon_raw <= wlon_fine + epsilon   or olon_raw >= elon_fine - epsilon):
                    gridfit_flag = 1
                    print("[WARN] Fine grid search solution hit edge of search boundary.")


                print(f"    Result {kgrid}: Lat={bestlat_refined:.3f}, Lon={bestlon_refined:.3f}, "
                      f"ErrLat={errlat_search:.3f}, ErrLon={errlon_search:.3f}, "
                      f"Time={besttime_refined/3600:.3f} hr, Vslow={vslow:.4f}, Azfit={azfit:.2f}, Gridfit={gridfit_flag}")

                # Check break conditions (like MATLAB)
                # 1) If new error ellipse is larger than old one in both directions
                if (errlat_search >= errlat_old and errlon_search >= errlon_old and kgrid > 0):
                     print("[INFO] Error bounds increased/stabilized, stopping refinement.")
                     break
                # 2) If the solution hit the edge of the search grid
                if gridfit_flag == 1:
                     print("[INFO] Solution on grid edge, stopping refinement.")
                     break
            # End of refinement loop (kgrid)

            # Check if refined time is valid for the current day
            if besttime_refined >= 24 * 3600 or besttime_refined < 0:
                print('[WARN] Refined event time outside of current day, skipping output for this day.')
                continue # Skip to the next cluster

            # Calculate final time components
            hr_r = int(np.floor(besttime_refined / 3600))
            min_r = int(np.floor((besttime_refined - hr_r * 3600) / 60))
            sec_r = besttime_refined - hr_r * 3600 - min_r * 60

            # Find unique stations involved in this cluster
            try:
                # Get ntriad values for detections in this cluster
                cluster_ntriad = ntriad[iboth_original]
                print(f"[DEBUG] Cluster {mm+1}: cluster_ntriad = {cluster_ntriad}")
                
                # Extract unique station indices from the triads involved in this cluster
                unique_station_indices = set()
                for nt in cluster_ntriad:
                    triad_idx = int(nt) - 1  # Convert to 0-based indexing
                    if 0 <= triad_idx < len(indtri1):
                        station_trio = indtri1[triad_idx, :] - 1  # Convert to 0-based
                        # Validate station indices are within bounds
                        valid_stations = station_trio[(station_trio >= 0) & (station_trio < len(stalats))]
                        unique_station_indices.update(valid_stations.astype(int))
                    else:
                        print(f"[WARNING] Invalid triad index {triad_idx} for ntriad {nt}")
                
                unique_station_indices = sorted(list(unique_station_indices))
                print(f"[DEBUG] Cluster {mm+1}: unique_station_indices = {unique_station_indices}")
                
                if len(unique_station_indices) == 0:
                    print(f"[ERROR] No valid stations found for cluster {mm+1}")
                    continue
                
                print(f"[INFO] Cluster {mm+1}: Using {len(unique_station_indices)} unique stations from {kclust} detections")
                
            except Exception as e:
                print(f"[ERROR] Failed to extract unique stations for cluster {mm+1}: {e}")
                print(f"[DEBUG] Falling back to all stations")
                # Fall back to using all stations if extraction fails
                unique_station_indices = np.arange(len(stalats), dtype=int)

            # Get coordinates of these unique stations
            detstalat = stalats[unique_station_indices]
            detstalon = stalons[unique_station_indices]
            ndetsta = len(detstalat)

            # Calculate clumpiness statistics
            ermin_km, eazpie_deg = 0.0, 0.0
            if ndetsta > 0:
                ermin_km, eazpie_deg = clumpiness(detstalat, detstalon, bestlat_refined, bestlon_refined, 0)
            else:
                print("[WARN] No unique stations found for clumpiness calculation.")


            # ***************************************************************
            #   Section 6: print out the best estimates of source location
            # ***************************************************************
            # Enforce a conservative effective minimum number of triads for a
            # reliable source estimate. Users can request a higher cutoff via
            # --min-ntri but we do not accept clusters with fewer than 3
            # triads because two triads produce an under-constrained solution
            # that is easily unstable. Compute an effective minimum.
            effective_min_ntri = max(min_ntri, 3)
            # Use number of unique triad footprints (not raw row count) when
            # deciding whether the cluster is under-constrained.
            if num_unique_tri < effective_min_ntri:
                print(f"[INFO] Skipping cluster {mm+1}: only {num_unique_tri} unique triads (< effective min_ntri={effective_min_ntri}) — likely under-constrained")
                continue

            # Additional safeguard: require at least 3 unique station locations
            # available to the cluster; without three independent stations the
            # geometric solution will be degenerate.
            if len(unique_station_indices) < 3:
                print(f"[INFO] Skipping cluster {mm+1} (unique stations={len(unique_station_indices)}) - need >=3")
                continue

            # Generate unique event ID (using epoch function)
            epochID = int(epoch(iyr, jdmonth, hr_r, min_r, sec_r))

            # Compute a compact quality score for easier ranking/filtering
            quality = compute_quality(vslowerr, r_value, nfit)

            # Prepare output data array/list (include fit diagnostics)
            y_out = [epochID, iyr, jdmonth, hr_r, min_r, sec_r,
                     bestlat_refined, bestlon_refined,
                     maxis[0], maxis[1], # Minor, Major axis (km)
                     ellipsang, azfit, vslow, vslowerr, r_value, nfit,
                     kclust, ndetsta, ermin_km, eazpie_deg, gridfit_flag]

            # Validate latitude/longitude before writing — catch swapped values or out-of-range numbers
            def _validate_coords(lat_val, lon_val):
                swapped = False
                clamped = False
                # quick range checks
                lat_ok = (-90.0 <= lat_val <= 90.0)
                lon_ok = (-180.0 <= lon_val <= 180.0)
                if not lat_ok or not lon_ok:
                    # try swap if swapping makes sense (lon looks like a valid latitude)
                    if (-90.0 <= lon_val <= 90.0) and (-180.0 <= lat_val <= 180.0):
                        lat_val, lon_val = lon_val, lat_val
                        swapped = True
                    else:
                        # clamp to valid ranges
                        lat_val = max(-90.0, min(90.0, lat_val))
                        lon_val = max(-180.0, min(180.0, lon_val))
                        clamped = True
                return lat_val, lon_val, swapped, clamped

            bestlat_safe, bestlon_safe, swapped_flag, clamped_flag = _validate_coords(bestlat_refined, bestlon_refined)
            if swapped_flag:
                print(f"[WARN] Detected potential lat/lon swap for event {epochID}: swapped ({bestlat_refined:.6f},{bestlon_refined:.6f}) -> ({bestlat_safe:.6f},{bestlon_safe:.6f})")
            if clamped_flag:
                print(f"[WARN] Clamped out-of-range coordinates for event {epochID}: ({bestlat_refined:.6f},{bestlon_refined:.6f}) -> ({bestlat_safe:.6f},{bestlon_safe:.6f})")

            # Use safe values for writing and file output
            bestlat_refined = bestlat_safe
            bestlon_refined = bestlon_safe

            # Print to console
            out_format_str = (f"{epochID:10d} {date_str:>8s} {hr_r:4d} {min_r:4d} {sec_r:4.0f} "
                              f"{bestlat_refined:7.2f} {bestlon_refined:8.2f} {maxis[0]:8.3f} {maxis[1]:7.3f} {ellipsang:7.2f} "
                              f"{azfit:7.2f} {vslow:7.4f} {vslowerr:7.4f} {r_value:6.3f} {nfit:3d} {kclust:5d} {ndetsta:5d} {ermin_km:9.2f} "
                              f"{eazpie_deg:7.1f} {gridfit_flag:7d}")
            print(out_format_str)

            # Print to source location file
            out_format_file = (f"{epochID:10d} {date_str:>8s} {hr_r:4d} {min_r:4d} {sec_r:4.0f} " # Adjusted SS format to float like fprintf
                              f"{bestlat_refined:8.2f} {bestlon_refined:8.2f} {maxis[0]:7.3f} {maxis[1]:7.3f} {ellipsang:7.2f} "
                              f"{azfit:7.2f} {vslow:7.4f} {vslowerr:7.4f} {r_value:6.3f} {nfit:3d} {quality:7.3f} {kclust:5d} {ndetsta:5d} {ermin_km:9.2f} "
                              f"{eazpie_deg:7.1f} {gridfit_flag:4d}\n") # Adjusted gridfit format
            fidall.write(out_format_file)

            # Print station locations for this event to station file
            for kk in range(ndetsta):
                key = _coord_key(detstalat[kk], detstalon[kk])
                if key in written_station_keys:
                    continue
                # Prefer tolerant lookup of station code from inventory; else, default to STA#
                try:
                    station_code = _find_station_name_from_map(station_code_map, detstalat[kk], detstalon[kk])
                except Exception:
                    station_code = None
                station_name = station_code if station_code is not None else f"STA{kk+1}"
                fidsta.write(f"{station_name:8s} {detstalat[kk]:9.4f} {detstalon[kk]:9.4f}\n")
                written_station_keys.add(key)

            print(f'[INFO] Refined solution found in {time.time() - start_time_refine:.2f} seconds')

        # End loop over clusters (mm)
        print(f'\n[INFO] Finished processing {ncluster} clusters for date {date_str}.')

        # Final deduplication pass for the StationLocs file: rewrite unique station rows
        try:
            # Close the file then re-open for reading to avoid read-mode errors
            fidsta.close()
            with open(fname_stationlocs, 'r') as _f:
                lines = _f.readlines()
            header = lines[0] if len(lines) > 0 else None
            entries = lines[1:]
            seen = set(); unique_lines = []
            for ln in entries:
                parts = ln.strip().split()
                if len(parts) < 3:
                    continue
                key = _coord_key(float(parts[1]), float(parts[2]))
                if key in seen:
                    continue
                seen.add(key)
                unique_lines.append(ln)
            # Reopen file and write header + unique lines
            with open(fname_stationlocs, 'w') as fidsta_re:
                fidsta_re.write(header)
                for ln in unique_lines:
                    fidsta_re.write(ln)
            print(f"[INFO] Rewrote StationLocs deduplicated file: {fname_stationlocs}\n")
        except Exception as e:
            print(f"[WARN] Could not rewrite deduplicated StationLocs file: {e}")

# --- End of 'with open' blocks for output files ---
except IOError as e:
    print(f"[ERROR] Could not open or write to output file: {e}")
    stat = 1
except Exception as e:
     print(f"[ERROR] An unexpected error occurred during cluster refinement or writing: {e}")
     import traceback
     traceback.print_exc() # Print detailed traceback for debugging
     stat = 1


# End processing for the day
print(f'\n[INFO] Finished processing year={requestedYear}, day={requestedDay}.')

# ==============================================================================
# Example Usage (call this from another script or interactive session)
# ==============================================================================
#if __name__ == '__main__':




# from easyQuake import detection_continuous
# from easyQuake import association_continuous
# from datetime import date
# from easyQuake import combine_associated
# from easyQuake import magnitude_quakeml
# from easyQuake import simple_cat_df
# from easyQuake import locate_hyp2000
# import os
from easyQuake import daterange




# fullpath = '/home/jwalter/anaconda3/envs/easyquake/bin/python'
# start_date = date(2020, 1, 1)
# end_date = date(2020, 1, 2)
# #end_date = date(2024, 9, 2)
# project_code = 'ant'
# project_folder = '/Users/jwalter/python'
# for single_date in daterange(start_date, end_date):
# End of AELUMA_driver2.py