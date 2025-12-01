import numpy as np

def distmatrix(stalat, stalon):
    npts = len(stalat)
    if npts != len(stalon):
        print('WARNING: must be equal number of station latitudes and longitudes')
        return None, None, None, None

    stalon = np.array(stalon).reshape(-1, 1)
    stalat = np.array(stalat).reshape(-1, 1)
    xy = np.hstack((stalon, stalat))

    distmat = np.zeros((npts, npts))
    for count1 in range(npts):
        for count2 in range(count1 + 1):
            x1, y1 = xy[count1]
            x2, y2 = xy[count2]
            lonscale = np.cos((y1 + y2) / 2 * np.pi / 180)
            distmat[count1, count2] = np.sqrt((lonscale * (x1 - x2)) ** 2 + (y1 - y2) ** 2) * 111.11
            distmat[count2, count1] = distmat[count1, count2]
        distmat[count1, count1] = np.max(distmat[count1, :])

    dmax = np.max(distmat)
    for ii in range(npts):
        distmat[ii, ii] = dmax

    distmin = np.min(distmat, axis=1)
    sdmat = np.sort(distmat, axis=1)
    distmin2 = sdmat[:, 1]
    distmin3 = sdmat[:, 2]

    return distmat, distmin, distmin2, distmin3
