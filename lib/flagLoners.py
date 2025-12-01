import numpy as np

def flagLoners(trilat, trilon, ttsig, iii, nearkm, timecutspace, mincluster, celermin):
    """
    Flags spatially and temporally isolated detections ("loners") and points with less than
    the minimum cluster size.

    Args:
        trilat (list or np.ndarray): Latitudes of remaining detections.
        trilon (list or np.ndarray): Longitudes of remaining detections.
        ttsig (list or np.ndarray): Associated arrival times.
        iii (list or np.ndarray): Indices of detections under consideration.
        nearkm (float): Maximum distance (in km) to consider detections as neighbors.
        timecutspace (float): Maximum time difference (in seconds) to consider detections as neighbors.
        mincluster (int): Minimum cluster size.
        celermin (float): Minimum celerity (in km/s).

    Returns:
        np.ndarray: Indices of detections flagged as isolated.
    """
    minpts = 2  # Minimum number of nearby points that must agree
    slats = trilat[iii]
    slons = trilon[iii]
    sigtimes = ttsig[iii]

    flag = np.ones(len(slats), dtype=int)  # Flag for isolated points
    flag2 = np.ones(len(slats), dtype=int)  # Flag for groups < mincluster
    ndet = len(slats)

    for jf in range(ndet):
        # For each detection, find rough distance to all other detections
        latdist = (slats[jf] - slats) * 111.11
        londist = (slons[jf] - slons) * np.cos(np.radians(slats[jf])) * 111.11
        rdist = np.sqrt(latdist**2 + londist**2)  # Distance in km

        # Find nearby triad locations (do not count the same triad)
        inear = np.where((rdist > 0) & (rdist <= nearkm))[0]
        if len(inear) < minpts:
            continue

        # Find tmax = max allowable time
        tmax = max(rdist) / celermin

        # Find arrival time differences within this group
        timediff = np.abs(sigtimes[jf] - sigtimes)
        ind = np.where(timediff[inear] < timecutspace)[0]
        if len(ind) >= minpts:
            flag[jf] = 0  # This point is not a loner

        # Check if there are enough detections within max allowable time
        ind = np.where((timediff < tmax) & (rdist > 0))[0]
        if len(ind) > mincluster:
            flag2[jf] = 0  # This point belongs to a large enough group

    # Subset of iii that are loners
    ind = np.where((flag == 1) | (flag2 == 1))[0]
    iloner = iii[ind]

    return iloner

# Example usage:
# trilat = np.array([34.0, 35.0, 36.0])
# trilon = np.array([-118.0, -117.0, -116.0])
# ttsig = np.array([100.0, 200.0, 300.0])
# iii = np.array([0, 1, 2])
# nearkm = 50
# timecutspace = 10
# mincluster = 2
# celermin = 0.3
# iloner = flagLoners(trilat, trilon, ttsig, iii, nearkm, timecutspace, mincluster, celermin)
# print("Loners:", iloner)