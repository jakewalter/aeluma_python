import numpy as np
from scipy.spatial.distance import pdist, squareform

def distmatrix(stalat, stalon):
    """Compute distance matrix between stations using lat/lon coordinates.
    
    Uses scipy pdist for O(n^2/2) efficiency instead of nested Python loops.
    """
    npts = len(stalat)
    if npts != len(stalon):
        print('WARNING: must be equal number of station latitudes and longitudes')
        return None, None, None, None

    stalat = np.asarray(stalat).flatten()
    stalon = np.asarray(stalon).flatten()
    
    # Create coordinate array for pdist
    # Use approximate km conversion (lat scale ~111.11 km/deg, lon scaled by cos(lat))
    mean_lat = np.mean(stalat)
    lonscale = np.cos(np.radians(mean_lat))
    
    # Convert to approximate km coordinates for distance calculation
    coords_km = np.column_stack([
        stalon * lonscale * 111.11,
        stalat * 111.11
    ])
    
    # Use scipy pdist for efficient pairwise distances
    pairwise_dists = pdist(coords_km, metric='euclidean')
    distmat = squareform(pairwise_dists)
    
    # Set diagonal to max distance (as per original behavior)
    dmax = np.max(distmat)
    np.fill_diagonal(distmat, dmax)

    distmin = np.min(distmat, axis=1)
    sdmat = np.sort(distmat, axis=1)
    distmin2 = sdmat[:, 1] if npts > 1 else np.zeros(npts)
    distmin3 = sdmat[:, 2] if npts > 2 else np.zeros(npts)

    return distmat, distmin, distmin2, distmin3
