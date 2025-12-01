import numpy as np
from scipy.spatial import Delaunay
from geopy.distance import geodesic

def maketriads(xx, yy, icull, minang, maxang, rmax, icase):
	if icase == 2:
		centlat = np.median(yy)
		centlon = np.median(xx)
		scale = np.cos(np.radians(centlat))
		yy = centlat + (yy - centlat) * 111.11
		xx = centlon + scale * (xx - centlon) * 111.11

	x = np.array(xx).flatten()
	y = np.array(yy).flatten()

	points = np.vstack((x, y)).T
	dt = Delaunay(points)
	indtri = dt.simplices
	ntri = indtri.shape[0]

	if icull == 1:
		if icase == 1 or icase == 2:
			for jj in range(ntri - 1, -1, -1):
				triyy = yy[indtri[jj, :]]
				trixx = xx[indtri[jj, :]]
				rlen = [
					np.sqrt((triyy[0] - triyy[1]) ** 2 + (trixx[0] - trixx[1]) ** 2),
					np.sqrt((triyy[0] - triyy[2]) ** 2 + (trixx[0] - trixx[2]) ** 2),
					np.sqrt((triyy[1] - triyy[2]) ** 2 + (trixx[1] - trixx[2]) ** 2)
				]
				ang = [
					np.degrees(np.arccos((rlen[1] ** 2 + rlen[2] ** 2 - rlen[0] ** 2) / (2 * rlen[1] * rlen[2]))),
					np.degrees(np.arccos((rlen[0] ** 2 + rlen[2] ** 2 - rlen[1] ** 2) / (2 * rlen[0] * rlen[2]))),
					np.degrees(np.arccos((rlen[0] ** 2 + rlen[1] ** 2 - rlen[2] ** 2) / (2 * rlen[0] * rlen[1])))
				]
				if min(ang) < minang or max(ang) > maxang or max(rlen) > rmax:
					indtri = np.delete(indtri, jj, axis=0)
		elif icase == 3:
			for jj in range(ntri - 1, -1, -1):
				trilats = yy[indtri[jj, :]]
				trilons = xx[indtri[jj, :]]
				arclen = [
					geodesic((trilats[0], trilons[0]), (trilats[1], trilons[1])).km,
					geodesic((trilats[0], trilons[0]), (trilats[2], trilons[2])).km,
					geodesic((trilats[1], trilons[1]), (trilats[2], trilons[2])).km
				]
				ang = [
					np.degrees(np.arccos((arclen[1] ** 2 + arclen[2] ** 2 - arclen[0] ** 2) / (2 * arclen[1] * arclen[2]))),
					np.degrees(np.arccos((arclen[0] ** 2 + arclen[2] ** 2 - arclen[1] ** 2) / (2 * arclen[0] * arclen[2]))),
					np.degrees(np.arccos((arclen[0] ** 2 + arclen[1] ** 2 - arclen[2] ** 2) / (2 * arclen[0] * arclen[1])))
				]
				if min(ang) < minang or max(ang) > maxang or max(arclen) > rmax:
					indtri = np.delete(indtri, jj, axis=0)
		else:
			print('wrong case')
			return None, None

	ntri = indtri.shape[0]
	return ntri, indtri
