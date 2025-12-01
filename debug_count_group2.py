#!/usr/bin/env python3
"""
Debug Count_group2 function specifically
"""

import numpy as np
import os
from datetime import datetime, timedelta, date
from lib.read_rawTriads_simple import read_rawTriads
from lib import grid_AzRange
from lib.Count_group2 import Csetminmax

def debug_Count_group2(trilat, trilon, azmth, ttsig, testlat, testlon, ntriad, Afit, mincluster, iii, distgrid, azgrid, XA, XB, celermin, celermax, tinc, onoffgrid):
    """Debug version of Count_group2 with detailed logging"""
    from pyproj import Geod
    geod = Geod(ellps='WGS84')
    nlon = len(testlon)
    nlat = len(testlat)
    fitboth = np.zeros((nlon, nlat))
    fitTime = np.zeros((nlon, nlat))

    twindo = np.arange(0, 24*3600 + tinc, tinc)
    ntwin = len(twindo)
    dlat = abs(testlat[1] - testlat[0])
    dlon = abs(testlon[1] - testlon[0])

    slats = trilat[iii]
    slons = trilon[iii]
    sazmth = azmth[iii]
    sigtimes = ttsig[iii]
    distgrid = distgrid[:, iii]
    azgrid = azgrid[:, iii]

    print(f"Debug Count_group2: {len(iii)} detections, grid {nlon}x{nlat}")
    print(f"  Detection coordinates: lat [{np.min(slats):.1f}, {np.max(slats):.1f}], lon [{np.min(slons):.1f}, {np.max(slons):.1f}]")
    print(f"  Time range: [{np.min(sigtimes):.1f}, {np.max(sigtimes):.1f}] seconds")
    print(f"  Azimuth range: [{np.min(sazmth):.1f}, {np.max(sazmth):.1f}] degrees")
    
    dazmth = 111.11 * dlat * 180 / np.pi / 2

    icount = 0
    valid_grid_points = 0
    for ilat in range(nlat):
        for ilon in range(nlon):
            if onoffgrid[ilon, ilat] == 0:
                icount += 1
                continue
            kmdist = distgrid[icount, :]
            az = azgrid[icount, :]
            misfit = np.abs(Csetminmax(sazmth - az, -180, 180))
            
            # Debug the filtering conditions
            condition1 = misfit <= (Afit + dazmth / kmdist)
            condition2 = kmdist < XB
            combined = condition1 & condition2
            jj = np.where(combined)[0]
            
            if ilat == 0 and ilon == 0:  # Debug first grid point
                print(f"  Grid point [0,0]: lat={testlat[0]:.1f}, lon={testlon[0]:.1f}")
                print(f"    Distance range: [{np.min(kmdist):.1f}, {np.max(kmdist):.1f}] km")
                print(f"    Azimuth range: [{np.min(az):.1f}, {np.max(az):.1f}] degrees")
                print(f"    Misfit range: [{np.min(misfit):.1f}, {np.max(misfit):.1f}] degrees")
                print(f"    Afit + dazmth/kmdist range: [{np.min(Afit + dazmth / kmdist):.1f}, {np.max(Afit + dazmth / kmdist):.1f}]")
                print(f"    Condition1 (azimuth): {np.sum(condition1)}/{len(condition1)} pass")
                print(f"    Condition2 (distance < XB): {np.sum(condition2)}/{len(condition2)} pass")
                print(f"    Combined: {len(jj)}/{len(kmdist)} pass")
                
            if len(jj) == 0 or np.min(kmdist[jj]) > XA:
                onoffgrid[ilon, ilat] = 0
                icount += 1
                continue
            njj = len(jj)

            if njj < mincluster:
                onoffgrid[ilon, ilat] = 0
                icount += 1
                continue

            valid_grid_points += 1
            
            kmA = kmdist[jj]
            ttA = sigtimes[jj]
            tmin = -tinc + kmA / celermax
            tmax = tinc + kmA / celermin
            ntime = np.zeros(ntwin)
            for kk in range(ntwin):
                t1 = twindo[kk]
                iclx = np.where((ttA - t1 >= tmin) & (ttA - t1 <= tmax))[0]
                if len(iclx) == 0 or np.min(kmA[iclx]) > XA:
                    ntime[kk] = 0
                else:
                    ntime[kk] = len(iclx)
            lnear = np.max(ntime)
            iwindo = np.argmax(ntime)
            if lnear < mincluster:
                onoffgrid[ilon, ilat] = 0
                icount += 1
                continue

            iwindo1 = iwindo
            while iwindo <= ntwin - 2 and ntime[iwindo + 1] == ntime[iwindo]:
                iwindo += 1
            iwindo = int((iwindo1 + iwindo) / 2)

            misfit2 = np.abs(Csetminmax(sazmth[jj] - az[jj], -180, 180))
            jboth = np.where((ttA - twindo[iwindo] >= tmin) & (ttA - twindo[iwindo] <= tmax) & (misfit2 <= (Afit + dazmth / kmA)))[0]
            if lnear != len(jboth):
                print('ERROR IN Count_group2')
                import pdb; pdb.set_trace()

            lunique = len(np.unique(jboth))
            kmdetect = kmA[jboth]
            fitboth[ilon, ilat] = lunique - np.mean(kmdetect) / 20000
            fitTime[ilon, ilat] = iwindo
            
            icount += 1

    print(f"  Valid grid points found: {valid_grid_points}")
    print(f"  Max fitboth value: {np.max(fitboth)}")
    
    maxvalue = np.max(fitboth)
    if maxvalue == 0:
        print("  No valid clusters found (maxvalue = 0)")
        return [], 0, 0, 0, 0, -1, [], onoffgrid, 0, 0

    ibest = np.where(fitboth == maxvalue)
    if len(ibest[0]) == 0:
        print("  No best location found")
        return [], 0, 0, 0, 0, -1, [], onoffgrid, 0, 0
    
    print(f"  Found best cluster with value {maxvalue}")
    return "SUCCESS", 0, 0, 0, 0, 0, [], onoffgrid, 0, 0

# Load data and test
requestedYear = 2020
requestedDay = 1
project_folder = '/Users/jwalter/python'
dirname = '20200101'
dir1 = os.path.join(project_folder, dirname)
seismicflag = 3

# Read detection data
date_str = f'{requestedYear:04d}{1:02d}{requestedDay:02d}'
fnamejd_path = os.path.join(dir1, f'triadsraw_{date_str}_flag{seismicflag}.out')

with open(fnamejd_path, 'rb') as fid:
    detectv, stalats1, stalons1, indtri1, ntri1 = read_rawTriads(
        fid, 0.3, 1, 30, 0.5, 20, 25, 0.0, 24.0)

trilat = detectv[0, :]
trilon = detectv[1, :]
ttsig = detectv[2, :]
azmth = detectv[6, :]

# Set up grid
coarsegrid = 1
grid_step = 1.0 / coarsegrid
sthlat_grid = np.floor(np.min(trilat) * coarsegrid) / coarsegrid - 3.0
nthlat_grid = np.ceil(np.max(trilat) * coarsegrid) / coarsegrid + 3.0
wstlon_grid = np.floor(np.min(trilon) * coarsegrid) / coarsegrid - 5.0
estlon_grid = np.ceil(np.max(trilon) * coarsegrid) / coarsegrid + 5.0

testlat_vec = np.arange(sthlat_grid, nthlat_grid + grid_step/2, grid_step)
testlon_vec = np.arange(wstlon_grid, estlon_grid + grid_step/2, grid_step)

# Create distance/azimuth grids
distgrid, azgrid = grid_AzRange(trilat, trilon, testlat_vec, testlon_vec)
onoffgrid = np.ones((len(testlon_vec), len(testlat_vec)), dtype=int)

# Test with current parameters
print("Testing with current parameters...")
debug_Count_group2(
    trilat, trilon, azmth, ttsig,
    testlat_vec, testlon_vec, np.arange(len(trilat)), 25, 3,
    np.arange(len(trilat)),
    distgrid, azgrid,
    10000, 20000, 3.0, 4.5, 180, onoffgrid
)

# Test with relaxed parameters
print("\nTesting with relaxed parameters...")
onoffgrid = np.ones((len(testlon_vec), len(testlat_vec)), dtype=int)
debug_Count_group2(
    trilat, trilon, azmth, ttsig,
    testlat_vec, testlon_vec, np.arange(len(trilat)), 45, 2,  # Relax Afit and mincluster
    np.arange(len(trilat)),
    distgrid, azgrid,
    5000, 20000, 3.0, 4.5, 180, onoffgrid  # Relax XA
)
