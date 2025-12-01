import numpy as np
from pyproj import Geod

def Csetminmax(val, minval, maxval):
    return np.mod(val - minval, maxval - minval) + minval

def Count_group2(trilat, trilon, azmth, ttsig, testlat, testlon, ntriad, Afit, mincluster, iii, distgrid, azgrid, XA, XB, celermin, celermax, tinc, onoffgrid, seismicflag=None):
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
    distgrid_subset = distgrid[:, iii]
    azgrid_subset = azgrid[:, iii]

    dazmth = 111.11 * dlat * 180 / np.pi / 2

    print("[DEBUG] Count_group2 called:")
    print(f"  trilat.shape: {trilat.shape}, trilon.shape: {trilon.shape}, azmth.shape: {azmth.shape}, ttsig.shape: {ttsig.shape}")
    print(f"  testlat.shape: {testlat.shape}, testlon.shape: {testlon.shape}, ntriad.shape: {ntriad.shape}")
    print(f"  mincluster: {mincluster}, XA: {XA}, XB: {XB}, celermin: {celermin}, celermax: {celermax}, tinc: {tinc}")
    print(f"  seismicflag: {seismicflag}")
    print(f"  iii: {iii}")
    print(f"  distgrid_subset.shape: {distgrid_subset.shape}, azgrid_subset.shape: {azgrid_subset.shape}")

    icount = 0
    valid_points = 0
    for ilat in range(nlat):
        for ilon in range(nlon):
            if onoffgrid[ilon, ilat] == 0:
                icount += 1
                continue
            kmdist = distgrid_subset[icount, :]
            az = azgrid_subset[icount, :]
            misfit = np.abs(Csetminmax(sazmth - az, -180, 180))
            jj = np.where((misfit <= (Afit + dazmth / kmdist)) & (kmdist < XB))[0]
            if seismicflag == 5:
                print(f"[DEBUG] Grid point ({ilon},{ilat}): seismicflag=5, skipping kmdist > XA check, jj.size={len(jj)}")
            else:
                if len(jj) == 0 or np.min(kmdist[jj]) > XA:
                    print(f"[DEBUG] Grid point ({ilon},{ilat}): disabling due to kmdist > XA or no jj, jj.size={len(jj)}")
                    onoffgrid[ilon, ilat] = 0
                    icount += 1
                    continue
            njj = len(jj)

            if njj < mincluster:
                print(f"[DEBUG] Grid point ({ilon},{ilat}): disabling due to njj < mincluster ({njj} < {mincluster})")
                onoffgrid[ilon, ilat] = 0
                icount += 1
                continue

            valid_points += 1

            kmA = kmdist[jj]
            ttA = sigtimes[jj]
            tmin = -tinc + kmA / celermax
            tmax = tinc + kmA / celermin
            ntime = np.zeros(ntwin)
            for kk in range(ntwin):
                t1 = twindo[kk]
                iclx = np.where((ttA - t1 >= tmin) & (ttA - t1 <= tmax))[0]
                if seismicflag == 5:
                    ntime[kk] = len(iclx)
                else:
                    if len(iclx) == 0 or np.min(kmA[iclx]) > XA:
                        ntime[kk] = 0
                    else:
                        ntime[kk] = len(iclx)
            lnear = np.max(ntime)
            iwindo = np.argmax(ntime)
            if lnear < mincluster:
                print(f"[DEBUG] Grid point ({ilon},{ilat}): disabling due to lnear < mincluster ({lnear} < {mincluster})")
                onoffgrid[ilon, ilat] = 0
                continue

            iwindo1 = iwindo
            while iwindo <= ntwin - 2 and ntime[iwindo + 1] == ntime[iwindo]:
                iwindo += 1
            iwindo = int((iwindo1 + iwindo) / 2)

            misfit2 = np.abs(Csetminmax(sazmth[jj] - az[jj], -180, 180))
            jboth = np.where((ttA - twindo[iwindo] >= tmin) & (ttA - twindo[iwindo] <= tmax) & (misfit2 <= (Afit + dazmth / kmA)))[0]
            if lnear != len(jboth):
                print(f'[ERROR] lnear ({lnear}) != len(jboth) ({len(jboth)}) at grid ({ilon},{ilat})')
                print(f'  jboth: {jboth}, ntime: {ntime}, iwindo: {iwindo}')
            lunique = len(np.unique(jboth))
            kmdetect = kmA[jboth]
            fitboth[ilon, ilat] = lunique - np.mean(kmdetect) / 20000
            fitTime[ilon, ilat] = iwindo

            print(f"[DEBUG] Grid point ({ilon},{ilat}): lunique={lunique}, fitboth={fitboth[ilon, ilat]:.3f}, fitTime={fitTime[ilon, ilat]}, valid_points={valid_points}")

            icount += 1

    # print(f"[DEBUG] Count_group2 loop completed: {valid_points} valid grid points found")
    # print(f"[DEBUG] fitboth max value: {np.max(fitboth)}")
    
    maxvalue = np.max(fitboth)
    print(f"[DEBUG] fitboth max value: {maxvalue}")
    if maxvalue == 0:
        print("[DEBUG] No valid clusters found (fitboth maxvalue == 0)")
        return [], 0, 0, 0, 0, -1, [], onoffgrid, 0, 0

    ibest = np.where(fitboth == maxvalue)
    if len(ibest[0]) == 0:
        print("[DEBUG] No best grid point found (ibest is empty)")
        return [], 0, 0, 0, 0, -1, [], onoffgrid, 0, 0

    ibest_lon_idx, ibest_lat_idx = ibest[0][0], ibest[1][0]
    ibest_1d = ibest_lat_idx * nlon + ibest_lon_idx

    bestlat = testlat[ibest_lat_idx]
    bestlon = testlon[ibest_lon_idx]
    iwindobest = int(fitTime[ibest_lon_idx, ibest_lat_idx])

    ind = np.where((fitboth >= 0.95 * maxvalue) & (np.abs(fitTime - iwindobest) < 10))
    if len(ind[0]) == 0:
        print("[DEBUG] No error bounds found for cluster (ind is empty)")
        errlat = dlat
        errlon = dlon
        midlat = bestlat
        midlon = bestlon
    else:
        ilon_indices = ind[0]
        ilat_indices = ind[1]
        ilon_indices = ilon_indices[ilon_indices < len(testlon)]
        ilat_indices = ilat_indices[ilat_indices < len(testlat)]
        if len(ilon_indices) > 0 and len(ilat_indices) > 0:
            errlat = (np.max(testlat[ilat_indices]) - np.min(testlat[ilat_indices])) / 2 + dlat
            errlon = (np.max(testlon[ilon_indices]) - np.min(testlon[ilon_indices])) / 2 + dlon
            errlat = max(errlat, 4 * dlat)
            errlon = max(errlon, 4 * dlon)
            midlat = (np.max(testlat[ilat_indices]) + np.min(testlat[ilat_indices])) / 2
            midlon = (np.max(testlon[ilon_indices]) + np.min(testlon[ilon_indices])) / 2
        else:
            print("[DEBUG] Error bounds fallback (no valid indices)")
            errlat = dlat
            errlon = dlon
            midlat = bestlat
            midlon = bestlon

    # Use subset grids for calculation, but work with subset indices  
    kmdist = distgrid_subset[ibest_1d, :]
    az = azgrid_subset[ibest_1d, :]

    tmin = -tinc + kmdist / celermax
    tmax = tinc + kmdist / celermin

    misfit2 = np.abs(Csetminmax(sazmth - az, -180, 180))
    besttime = twindo[iwindobest]
    jboth = np.where((sigtimes - besttime >= tmin) & (sigtimes - besttime <= tmax) & (misfit2 <= (Afit + dazmth / kmdist)))[0]
    iboth = iii[jboth]  # Map back to original indices
    njjj = len(iboth)

    print(f'\ncluster size {njjj} at {bestlat:.2f} N, {bestlon:.2f} W')
    print(f'source time {twindo[iwindobest]} s')

    return fitboth, midlat, midlon, errlat, errlon, besttime, iboth, onoffgrid, bestlat, bestlon

    return fitboth, midlat, midlon, errlat, errlon, besttime, iboth, onoffgrid, bestlat, bestlon
