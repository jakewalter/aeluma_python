import numpy as np
from scipy.spatial import cKDTree

def flagLoners(trilat, trilon, ttsig, iii, nearkm, timecutspace, mincluster, celermin):
    """
    Flags spatially and temporally isolated detections ("loners") and points with less than
    the minimum cluster size.
    
    Uses scipy cKDTree for efficient O(n log n) neighbor queries instead of O(n^2) loops.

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
    iii = np.asarray(iii)
    slats = np.asarray(trilat)[iii]
    slons = np.asarray(trilon)[iii]
    sigtimes = np.asarray(ttsig)[iii]

    ndet = len(slats)
    if ndet == 0:
        return np.array([], dtype=int)
    
    flag = np.ones(ndet, dtype=int)   # Flag for isolated points
    flag2 = np.ones(ndet, dtype=int)  # Flag for groups < mincluster

    # Convert lat/lon to approximate km coordinates for KDTree
    mean_lat = np.mean(slats) if ndet > 0 else 0.0
    lonscale = np.cos(np.radians(mean_lat))
    coords_km = np.column_stack([
        slons * lonscale * 111.11,
        slats * 111.11
    ])
    
    # Build KDTree for efficient neighbor queries
    tree = cKDTree(coords_km)
    
    for jf in range(ndet):
        # Query neighbors within nearkm radius
        neighbors_idx = tree.query_ball_point(coords_km[jf], r=nearkm)
        # Exclude self
        neighbors_idx = [i for i in neighbors_idx if i != jf]
        
        if len(neighbors_idx) < minpts:
            continue
        
        # Compute actual distances for tmax calculation
        neighbor_coords = coords_km[neighbors_idx]
        dists = np.sqrt(np.sum((neighbor_coords - coords_km[jf])**2, axis=1))
        max_dist = np.max(dists) if len(dists) > 0 else 0.0
        
        # Find tmax = max allowable time
        tmax = max_dist / celermin if celermin > 0 else np.inf

        # Find arrival time differences within this group
        timediff = np.abs(sigtimes[jf] - sigtimes[neighbors_idx])
        ind = np.where(timediff < timecutspace)[0]
        if len(ind) >= minpts:
            flag[jf] = 0  # This point is not a loner

        # Check if there are enough detections within max allowable time
        ind = np.where(timediff < tmax)[0]
        if len(ind) > mincluster:
            flag2[jf] = 0  # This point belongs to a large enough group

    # Subset of iii that are loners
    ind = np.where((flag == 1) | (flag2 == 1))[0]
    iloner = iii[ind]

    return iloner
