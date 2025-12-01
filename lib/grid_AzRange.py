import numpy as np
from geopy.distance import geodesic
from pyproj import Geod

def grid_AzRange(trilat, trilon, testlat, testlon):
    """
    Finds the distance and azimuth grids for the count_group routine.
    The matrix distgrid is the matrix of distances from ALL triad centers to gridpoints.
    The size of distgrid is (nlat * nlon, len(trilat)).

    Args:
        trilat (list): Vector of triad detection latitudes.
        trilon (list): Vector of triad detection longitudes.
        testlat (list): Vector defining the search grid latitudes.
        testlon (list): Vector defining the search grid longitudes.

    Returns:
        tuple: distgrid (matrix of distances), azgrid (matrix of azimuths).
    """
    geod = Geod(ellps="WGS84")  # Define the WGS84 ellipsoid
    nlon = len(testlon)
    nlat = len(testlat)

    distgrid = np.zeros((nlat * nlon, len(trilat)))
    azgrid = np.zeros((nlat * nlon, len(trilat)))

    # Combine trilat and trilon into a single array and find unique rows
    y = np.column_stack((trilat, trilon))
    unique_coords, indices, inverse_indices = np.unique(y, axis=0, return_index=True, return_inverse=True)

    icount = 0
    for ilat in range(nlat):
        for ilon in range(nlon):
            # Compute distances and azimuths for unique coordinates
            kmdist = []
            az = []
            for coord in unique_coords:
                az12, az21, dist = geod.inv(coord[1], coord[0], testlon[ilon], testlat[ilat])
                kmdist.append(dist / 1000)  # Convert meters to kilometers
                az.append(az12)

            # Map back to the original indices
            kmdist = np.array(kmdist)[inverse_indices]
            az = np.array(az)[inverse_indices]

            distgrid[icount, :] = kmdist
            azgrid[icount, :] = az
            icount += 1

    return distgrid, azgrid

# Example usage:
# trilat = [34.0, 35.0]
# trilon = [-118.0, -117.0]
# testlat = [33.0, 34.0]
# testlon = [-119.0, -118.0]
# distgrid, azgrid = grid_AzRange(trilat, trilon, testlat, testlon)
# print("Distance Grid:", distgrid)
# print("Azimuth Grid:", azgrid)