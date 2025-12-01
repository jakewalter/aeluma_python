#!/usr/bin/env python3
"""
Debug clustering issues in AELUMA_driver2
"""

import numpy as np
import os
from datetime import datetime, timedelta, date
from lib.read_rawTriads_simple import read_rawTriads
from lib import Count_group2, grid_AzRange

# Configuration
requestedYear = 2020
requestedDay = 1
project_folder = '/Users/jwalter/python'
dirname = '20200101'
dir1 = os.path.join(project_folder, dirname)
seismicflag = 3

# Parameters - using the same as AELUMA_driver2
xccut = 0.3
conscut = 30
velmin = 0.5
velmax = 20
hr1 = 0.0
hr2 = 24.0
Afit = 25
mincluster = 3
XA = 10000  # km
XB = 20000  # km
celermin = 3.0
celermax = 4.5
tincoarse = 180
coarsegrid = 1

print("Debugging clustering parameters...")
print(f"mincluster: {mincluster}, XA: {XA}, XB: {XB}")
print(f"Afit: {Afit}, celermin: {celermin}, celermax: {celermax}")

# Read detection data
date_str = f'{requestedYear:04d}{1:02d}{requestedDay:02d}'
fnamejd_path = os.path.join(dir1, f'triadsraw_{date_str}_flag{seismicflag}.out')

print(f"Reading file: {fnamejd_path}")

with open(fnamejd_path, 'rb') as fid:
    detectv, stalats1, stalons1, indtri1, ntri1 = read_rawTriads(
        fid, xccut, 1, conscut, velmin, velmax, Afit, hr1, hr2)

if detectv is None or detectv.size == 0:
    print("No detections found!")
    exit()

print(f"Found {detectv.shape[1]} detections")

# Extract detection parameters
trilat = detectv[0, :]
trilon = detectv[1, :]
ttsig = detectv[2, :]
azmth = detectv[6, :]

print(f"Detection coordinate ranges:")
print(f"  Latitude: {np.min(trilat):.2f} to {np.max(trilat):.2f}")
print(f"  Longitude: {np.min(trilon):.2f} to {np.max(trilon):.2f}")
print(f"  Time: {np.min(ttsig):.1f} to {np.max(ttsig):.1f} seconds")
print(f"  Azimuth: {np.min(azmth):.1f} to {np.max(azmth):.1f} degrees")

# Set up grid for clustering analysis
grid_step = 1.0 / coarsegrid
sthlat_grid = np.floor(np.min(trilat) * coarsegrid) / coarsegrid - 3.0
nthlat_grid = np.ceil(np.max(trilat) * coarsegrid) / coarsegrid + 3.0
wstlon_grid = np.floor(np.min(trilon) * coarsegrid) / coarsegrid - 5.0
estlon_grid = np.ceil(np.max(trilon) * coarsegrid) / coarsegrid + 5.0

print(f"Grid bounds: lat {sthlat_grid:.1f} to {nthlat_grid:.1f}, lon {wstlon_grid:.1f} to {estlon_grid:.1f}")

testlat_vec = np.arange(sthlat_grid, nthlat_grid + grid_step/2, grid_step)
testlon_vec = np.arange(wstlon_grid, estlon_grid + grid_step/2, grid_step)

print(f"Grid size: {len(testlon_vec)} x {len(testlat_vec)} = {len(testlon_vec) * len(testlat_vec)} points")

# Create distance/azimuth grids
print("Computing distance/azimuth grids...")
distgrid, azgrid = grid_AzRange(trilat, trilon, testlat_vec, testlon_vec)
print(f"Distance grid shape: {distgrid.shape}")
print(f"Distance range: {np.min(distgrid):.1f} to {np.max(distgrid):.1f} km")

# Check distance constraints
nearby_count = np.sum(distgrid < XA, axis=1)  # Count per grid point
far_enough_count = np.sum(distgrid < XB, axis=1)  # Count per grid point

print(f"Grid points with detections within XA ({XA} km): {np.sum(nearby_count > 0)}")
print(f"Grid points with detections within XB ({XB} km): {np.sum(far_enough_count >= mincluster)}")

# Try clustering with relaxed parameters
print("\nTrying clustering with current parameters...")
onoffgrid = np.ones((len(testlon_vec), len(testlat_vec)), dtype=int)
active_indices = np.arange(len(trilat))

try:
    fitgrid, midlat, midlon, errlat, errlon, besttime_coarse, iboth_relative, onoffgrid, bestlat_coarse, bestlon_coarse = Count_group2(
        trilat, trilon, azmth, ttsig,
        testlat_vec, testlon_vec, np.arange(len(trilat)), Afit, mincluster,
        active_indices,
        distgrid, azgrid,
        XA, XB, celermin, celermax, tincoarse, onoffgrid
    )
    
    print(f"Clustering succeeded!")
    print(f"Best fit grid max: {np.max(fitgrid) if hasattr(fitgrid, 'max') else 'N/A'}")
    print(f"Cluster size: {len(iboth_relative) if hasattr(iboth_relative, '__len__') else 'N/A'}")
    
except Exception as e:
    print(f"Clustering failed: {e}")
    import traceback
    traceback.print_exc()

# Try with relaxed parameters
print("\nTrying with relaxed parameters...")
print("Reducing XA and mincluster...")

XA_relaxed = 1000  # Reduce from 10000
mincluster_relaxed = 2  # Reduce from 3

onoffgrid = np.ones((len(testlon_vec), len(testlat_vec)), dtype=int)

try:
    fitgrid, midlat, midlon, errlat, errlon, besttime_coarse, iboth_relative, onoffgrid, bestlat_coarse, bestlon_coarse = Count_group2(
        trilat, trilon, azmth, ttsig,
        testlat_vec, testlon_vec, np.arange(len(trilat)), Afit, mincluster_relaxed,
        active_indices,
        distgrid, azgrid,
        XA_relaxed, XB, celermin, celermax, tincoarse, onoffgrid
    )
    
    print(f"Relaxed clustering succeeded!")
    print(f"Best fit grid max: {np.max(fitgrid) if hasattr(fitgrid, 'max') else 'N/A'}")
    print(f"Cluster size: {len(iboth_relative) if hasattr(iboth_relative, '__len__') else 'N/A'}")
    
    if len(iboth_relative) > 0:
        print(f"Found cluster at lat {bestlat_coarse:.2f}, lon {bestlon_coarse:.2f}")
        print(f"Cluster detection indices: {iboth_relative[:10]}...")  # Show first 10
        
except Exception as e:
    print(f"Relaxed clustering failed: {e}")
    import traceback
    traceback.print_exc()

print("\nDone.")
