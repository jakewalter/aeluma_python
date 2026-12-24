import numpy as np
from pyproj import Geod
from scipy.stats import linregress

#  AELUMA public bundle
#
# gridSearch:
#       find the best source location and time
#
#       Both arrival time and azimuth to source data are used as inputs
#       the best source location in a grid search == minimum L1 misfit in azimuth
#
#       given this source location, find the arrival time and slowness
#       by getting the origin time & slope of the t vs. range points
#
# input:
# 	trilat,trilon : vectors of triad latitudes & longitudes
# 	azmth,ttsig : azimuths and arrival times to source at each triad location
# 	testlat,testlon : vectors defining search grid
# 	Afit - minimum target azimuth misfit
# 	iii - indices of detections under consideration
# output:
#   bestlat, bestlon -  best point in latitude and longitude (actually, center of ellipse)
#   errlat,errlon - error in latitude & longitude
#   besttime -  best time fit
#   vslow - best slope of time vs distance (best celerity)
#   AzMisfit :  sum(azmisfit)/N
#   ellipsang : angle of major axis of error ellipse
#   maxis : [1 = minor axis length; 2 = major axis length] in degrees
#   olat,olon : point with best fit (not necessarily the center of the ellipse)
#
# History:
#       April 2, 2017  C. de Groot-Hedlin
#
def grid_Search(trilat, trilon, azmth, ttsig, testlat, testlon, Afit, iii, origin_vref=None, origin_tol=60.0):
    """origin_vref (km/s, optional): also estimate the origin as median(t - d/origin_vref) over the fitted
    triads and use it when the free time-distance regression fails or disagrees by more than origin_tol
    seconds. The free intercept extrapolates a noisy slope across triads up to ~1000 km apart and can move
    the origin by 100-300 s (all_ant 2016 review against the Pena Castro catalog). Default: off."""

    g = Geod(ellps='WGS84')  # Define the WGS84 ellipsoid
    nlon = len(testlon)
    nlat = len(testlat)
    dlat = abs(testlat[1] - testlat[0])
    dlon = abs(testlon[1] - testlon[0])

    # angle error due to grid discretization
    # divide dazmth by kmdist (distance from triad to gridpoint)
    # dazmth = s/r*180/pi      (converts to degrees)
    dazmth = 111.11 * dlat * 180 / np.pi

    L1misfit = Afit + np.zeros((nlon, nlat))

    # subset of detections within this particular cluster
    slats = trilat[iii]
    slons = trilon[iii]
    sazmth = azmth[iii]
    sigtimes = ttsig[iii]
    ntriad = len(slats)

    # compute the L1 misfit in azimuth for each gridpoint
    for ilat in range(nlat):
        for ilon in range(nlon):
            # distance and azimuth from each triad to the grid point
            grid_lons = np.full_like(slons, testlon[ilon])
            grid_lats = np.full_like(slats, testlat[ilat])
            az12, az21, kmdist = g.inv(slons, slats, grid_lons, grid_lats)
            # Use modular wrap for azimuth difference
            misfit = np.abs(Csetminmax(sazmth - az12, -180, 180))  # azimuth misfit
            L1misfit[ilon, ilat] = np.sum(misfit) / ntriad

    # finish up ---------------------------------------------------------------------

    # choose the location based on the best L1 misfit in azimuth
    minvalue = np.min(L1misfit)
    min_idx = np.unravel_index(np.argmin(L1misfit), L1misfit.shape)
    jlon, jlat = min_idx
    AzMisfit = minvalue  # mean azimuth misfit
    olat = testlat[jlat]
    olon = testlon[jlon]

    # get estimate of the location error (any fit within 2 degrees of best, at least 50 points)
    # get estimate of the location error (any fit within Na degrees of best, at least 50 points)
    Na = 2
    dsort = np.sort(L1misfit.flatten())
    d50 = min(dsort[50], Afit / 2) if dsort.size > 50 else Afit / 2
    ind = np.where(L1misfit <= max(d50, Na + minvalue))
    ilons = ind[0]
    ilats = ind[1]

    # errors in latitude and longitude are = half(range of values) + grid discretization
    if ilats.size > 0 and ilons.size > 0:
        errlat = (np.max(testlat[ilats]) - np.min(testlat[ilats])) / 2 + dlat
        errlon = (np.max(testlon[ilons]) - np.min(testlon[ilons])) / 2 + dlon
        errlat = max(errlat, 4 * dlat)  # minimum value
        errlon = max(errlon, 4 * dlon)
        # get error ellipse using eigenvectors/eigenvalues
        bestlat = np.mean(testlat[ilats])  # save the center of the ellipse as the best point
        bestlon = np.mean(testlon[ilons])
        x1 = testlon[ilons] - bestlon
        x2 = testlat[ilats] - bestlat
        # convert from degrees to km
        y = 111.111 * np.column_stack([x1 * np.cos(np.radians(bestlat)), x2])
        if y.shape[0] >= 2:
            A = y.T @ y / y.shape[0]
            eigenvalues, eigenvectors = np.linalg.eig(A)
            ieig = np.argmax(eigenvalues)
            # Calculate ellipse angle with protection against division by zero
            if eigenvectors[1, ieig] != 0:
                ellipsang = np.arctan(eigenvectors[0, ieig] / eigenvectors[1, ieig]) * 180 / np.pi
            else:
                ellipsang = 90.0  # Default to vertical orientation
            # Calculate ellipse axes with protection against degenerate cases
            sorted_eigenvals = np.sort(eigenvalues)
            min_axis_threshold = 0.1  # Minimum 100m uncertainty
            if sorted_eigenvals[0] < 1e-6:
                if sorted_eigenvals[1] > 0:
                    major_axis = 2 * np.sqrt(sorted_eigenvals[1])
                    minor_axis = max(min_axis_threshold, major_axis * 0.1)
                    maxis = np.array([minor_axis, major_axis])
                else:
                    maxis = np.array([min_axis_threshold, min_axis_threshold])
            else:
                maxis = 2 * np.sqrt(sorted_eigenvals)
        else:
            # Not enough points for ellipse, set minimum uncertainty
            ellipsang = 0.0
            maxis = np.array([0.1, 0.1])
    else:
        # Fallback for no valid points
        errlat = 4 * dlat
        errlon = 4 * dlon
        bestlat = olat
        bestlon = olon
        ellipsang = 0.0
        maxis = np.array([0.1, 0.1])

    # compute the slope and origin time for best point  (= mid point)
    # slope ( = slowness)
    bestlon_array = np.full_like(slons, bestlon)
    bestlat_array = np.full_like(slats, bestlat)
    az12, az21, kmdist = g.inv(slons, slats, bestlon_array, bestlat_array)
    az = az12
    kmdist = kmdist
    misfit = np.abs(Csetminmax(sazmth - az, -180, 180))  # azimuth misfit
    # avoid divide-by-zero in the grid angular discretization term
    # by replacing zero distances with a very small epsilon so
    # dazmth/kmdist becomes very large (as intended for almost-zero
    # distances) while preventing runtime warnings and inf values.
    safe_kmdist = np.where(kmdist == 0, 1e-6, kmdist)
    jfit = np.where(misfit <= Afit + dazmth / safe_kmdist)

    # get slope
    # nfit = number of points used in the linear fit
    # Guard: if jfit tuple is empty (no matching points), set nfit=0 and skip fit
    nfit = len(jfit[0]) if (isinstance(jfit, tuple) and len(jfit) > 0 and len(jfit[0]) > 0) else 0
    r_value = 0.0
    vslowerr = 0.0
    if nfit >= 2:
        x = kmdist[jfit]
        y = sigtimes[jfit]

        # Check for degenerate x (all identical) which linregress cannot handle.
        if np.unique(x).size >= 2 and np.ptp(x) > 1e-8:
            try:
                slope, intercept, r_value, p_value, std_err = linregress(x, y)
                besttime = round(intercept)
                # NOTE: scipy linregress returns slope in units of seconds per meter
                # because kmdist was computed as distance in kilometers? Actually kmdist
                # is in meters (returned by Geod.inv), so slope is s/m. We normalize
                # all slowness outputs to seconds-per-kilometer (s/km) for clarity
                # across the pipeline (multiply by 1000).
                vslow = slope * 1000.0
                # standard error is scaled the same way
                vslowerr = std_err * 1000.0
            except Exception as e:
                # If linear regression fails unexpectedly, fall back to a
                # robust estimate: use the median arrival time as a simple
                # origin estimate and set slope/slowness to 0.
                print(f'[WARN] grid_Search: linregress failed: {e}; falling back to median-based estimate')
                intercept = float(np.median(y))
                slope = 0.0
                std_err = 0.0
                besttime = round(intercept)
                vslow = slope
                vslowerr = std_err
        else:
            # Degenerate x values: choose fallback — use median time and
            # zero slope (no reliable slowness estimate)
            intercept = float(np.median(y))
            slope = 0.0
            std_err = 0.0
            besttime = round(intercept)
            # For degenerate or fallback cases the slope is zero, we keep units s/km
            vslow = slope * 1000.0
            vslowerr = std_err * 1000.0
    else:
        # Not enough points for a fit, keep defaults
        slope, intercept, r_value, p_value, std_err = 0, 0, 0, 0, 0
        besttime = 0
        vslow = 0
        vslowerr = 0

    if origin_vref:
        sel = jfit if nfit >= 1 else (np.arange(len(kmdist)),)
        if len(sel[0]):
            t_fix = float(np.median(sigtimes[sel] - kmdist[sel] / 1000.0 / origin_vref))
            if nfit < 2 or abs(besttime - t_fix) > origin_tol:
                besttime = round(t_fix)

    # time could be in error for infrasound or seismic because it is assumed that
    # v is constant for the straight line fit
    # do a sweep through times using group velocities to
    # get another time estimate

    # Return extra diagnostics so callers can assess fit quality:
    #  - vslowerr : std error of slope (slowness)
    #  - r_value  : correlation coefficient from linregress (useful to test fit quality)
    #  - nfit     : number of points used in the slope fit
    return bestlat, bestlon, errlat, errlon, besttime, vslow, AzMisfit, ellipsang, maxis, olat, olon, vslowerr, r_value, nfit

    # Plotting section - add after return for debugging (unreachable but available for testing)
    import matplotlib.pyplot as plt
    
    plt.figure(figsize=(15, 5))
    
    # Plot 1: Misfit function  
    plt.subplot(1, 3, 1)
    extent = [testlon.min(), testlon.max(), testlat.min(), testlat.max()]
    plt.imshow(L1misfit.T, extent=extent, origin='lower', aspect='auto', cmap='viridis')
    plt.colorbar(label='L1 Misfit')
    plt.plot(bestlon, bestlat, 'rs', markersize=10, markerfacecolor='r')
    plt.plot(trilon[iii], trilat[iii], 'go', markersize=6)
    plt.xlabel('Longitude')
    plt.ylabel('Latitude') 
    plt.title('Azimuth misfit function')
    
    plt.tight_layout()
    plt.savefig('/Users/jwalter/aeluma_python/grid_search_debug.png', dpi=150)
    plt.show()


def Csetminmax(data, minval, maxval):
    """
    Modular wrap for azimuth differences (use for azimuths only).
    """
    return np.mod(data - minval, maxval - minval) + minval

                                                         
# % comment out the return to debug -------------------------------------------------
                                                         
# color=jet;color(end,:) = 0.9*[1 1 1];

# minlat = min([bestlat min(trilat(iii))])-2;
# maxlat = max([bestlat max(trilat(iii))])+2;
# minlon = min([bestlon min(trilon(iii))])-2;
# maxlon = max([bestlon max(trilon(iii))])+2;
                                                         
# % do some plots
# figure(1),clf
# imagesc(testlon,testlat,L1misfit'),axis xy,colorbar('vert')
# colormap(color),hold on,plot(bestlon,bestlat,'rs','MarkerFaceColor','r')
# plot(testlon(ilons),testlat(ilats),'r.')
# plot(trilon(iii),trilat(iii),'go'),,    % plot(trilon,trilat,'k.'),
# title('azimuth misfit function and array locations')
# load coast, plot(long,lat,'k')
# % ylim([minlat maxlat]),xlim([minlon maxlon])

# ellipsang
# maxis
        
# figure(3),clf,plot(kmdist,sigtimes/3600,'ko'),hold on
# xline = [min(kmdist) max(kmdist)];
# tline = besttime + vslow*xline;
# plot(xline,tline/3600,'r')
                      
# %figure(2),clf,plot(sigtimes,sazmth,'ko')

# % plot arrows
# srcaz = Csetminmax(sazmth+180,0,360);
# px = 0.5*cos(srcaz*pi/180);
# py = 0.5*sin(srcaz*pi/180);
# x = trilat(iii); y = trilon(iii);
# x=x(:);y=y(:);
# figure(4),clf,quiver(y,x,py,px,'k');
# hold on, scatter(y,x,40,sigtimes/3600,'filled')
# plot(long,lat,'k')
# colorbar('vert'),colormap(jet)
# hold on,plot(bestlon,bestlat,'rs','MarkerFaceColor','r')
# ylim([minlat maxlat]),xlim([minlon maxlon])
# title('azimuths'),grid
 
# disp('in grid_Search')
# load chirp
# sound(y,Fs)
# keyboard
