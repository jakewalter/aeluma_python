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

    # Defensive guards ---------------------------------------------------
    # Ensure celerity range values are sensible to avoid divide-by-zero
    # If a calling code passed 0 or a negative celermin, choose a small
    # positive fallback (0.25 km/s is a reasonable minimum for these
    # calculations) and log a debug message so this is visible in worker logs.
    if celermin is None:
        celermin = 0.25
        print('[WARN] Count_group2: celermin was None, setting fallback celermin=0.25 km/s')
    elif celermin <= 0:
        # preserve provided celermax if present; set a sensible small positive floor
        new_celermin = max(0.25, abs(celermin))
        print(f'[WARN] Count_group2: received non-positive celermin={celermin}; forcing celermin={new_celermin} to avoid divide-by-zero')
        celermin = new_celermin

    valid_points = 0
    twindo_col = twindo[:, None]
    for ilat in range(nlat):
        for ilon in range(nlon):
            # Compute flattened grid index directly from (ilat, ilon) so early `continue`
            # statements can never desynchronize icount from distgrid/azgrid rows.
            icount = ilat * nlon + ilon
            if onoffgrid[ilon, ilat] == 0:
                continue
            kmdist = distgrid_subset[icount, :]
            az = azgrid_subset[icount, :]
            misfit = np.abs(Csetminmax(sazmth - az, -180, 180))
            safe_kmdist = np.where(kmdist == 0, 1e-6, kmdist)
            jj = np.where((misfit <= (Afit + dazmth / safe_kmdist)) & (kmdist < XB))[0]
            if seismicflag in (5, 6):
                pass  # Skip the kmdist > XA check
            else:
                if len(jj) == 0 or np.min(kmdist[jj]) > XA:
                    onoffgrid[ilon, ilat] = 0
                    continue
            njj = len(jj)

            if njj < mincluster:
                onoffgrid[ilon, ilat] = 0
                continue

            valid_points += 1

            kmA = kmdist[jj]
            ttA = sigtimes[jj]
            tmin = -tinc + kmA / celermax
            tmax = tinc + kmA / celermin
            # Vectorized exact equivalent of the per-twindo loop
            dt_mat = ttA[None, :] - twindo_col
            in_win = (dt_mat >= tmin[None, :]) & (dt_mat <= tmax[None, :])
            counts = in_win.sum(axis=1)
            if seismicflag in (5, 6):
                ntime = counts
            else:
                has_near = np.any(in_win & (kmA[None, :] <= XA), axis=1)
                ntime = np.where(has_near, counts, 0)
            lnear = int(np.max(ntime))
            iwindo = int(np.argmax(ntime))
            if lnear < mincluster:
                # Disable debug: Grid point disabling due to lnear < mincluster
                onoffgrid[ilon, ilat] = 0
                continue

            iwindo1 = iwindo
            while iwindo <= ntwin - 2 and ntime[iwindo + 1] == ntime[iwindo]:
                iwindo += 1
            iwindo = int((iwindo1 + iwindo) / 2)

            misfit2 = np.abs(Csetminmax(sazmth[jj] - az[jj], -180, 180))
            safe_kmA = np.where(kmA == 0, 1e-6, kmA)
            jboth = np.where((ttA - twindo[iwindo] >= tmin) & (ttA - twindo[iwindo] <= tmax) & (misfit2 <= (Afit + dazmth / safe_kmA)))[0]
            if lnear != len(jboth):
                print(f'[ERROR] lnear ({lnear}) != len(jboth) ({len(jboth)}) at grid ({ilon},{ilat})')
                print(f'  jboth: {jboth}, ntime: {ntime}, iwindo: {iwindo}')
            lunique = len(np.unique(jboth))
            kmdetect = kmA[jboth]
            fitboth[ilon, ilat] = lunique - np.mean(kmdetect) / 20000
            fitTime[ilon, ilat] = iwindo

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

    # Use safe_kmdist again when computing time windows and ensure celermin
    # is positive (guarding against accidental zeros) so we won't divide
    # by zero. Note: celermin has been validated above; but also make sure
    # celermax is positive to avoid negative/zero slowness.
    if celermax is None or celermax <= 0:
        # choose a reasonable fallback if caller passed 0/None
        celermax = max(1.0, abs(celermax) if celermax is not None else 1.0)
        print(f'[WARN] Count_group2: celermax invalid, forcing celermax={celermax}')

    safe_kmdist2 = np.where(kmdist == 0, 1e-6, kmdist)
    tmin = -tinc + safe_kmdist2 / celermax
    tmax = tinc + safe_kmdist2 / celermin

    misfit2 = np.abs(Csetminmax(sazmth - az, -180, 180))
    besttime = twindo[iwindobest]
    safe_kmdist3 = np.where(kmdist == 0, 1e-6, kmdist)
    jboth = np.where((sigtimes - besttime >= tmin) & (sigtimes - besttime <= tmax) & (misfit2 <= (Afit + dazmth / safe_kmdist3)))[0]
    iboth = iii[jboth]  # Map back to original indices
    njjj = len(iboth)

    print(f'\ncluster size {njjj} at {bestlat:.2f} N, {bestlon:.2f} W')
    print(f'source time {twindo[iwindobest]} s')

    return fitboth, midlat, midlon, errlat, errlon, besttime, iboth, onoffgrid, bestlat, bestlon

    return fitboth, midlat, midlon, errlat, errlon, besttime, iboth, onoffgrid, bestlat, bestlon
