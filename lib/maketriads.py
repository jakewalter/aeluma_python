import numpy as np
from scipy.spatial import Delaunay
from geopy.distance import geodesic
import logging

logger = logging.getLogger(__name__)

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
	indtri = np.array(dt.simplices, dtype=int)

	# Defensive cleanup: remove triangles with duplicate vertex indices (degenerate)
	mask_unique = np.array([len(set(row)) == 3 for row in indtri])
	if not np.all(mask_unique):
		nremove = np.sum(~mask_unique)
		logger.warning(f"maketriads: removing {nremove} degenerate triads with duplicate station indices")
		indtri = indtri[mask_unique]

	# Remove triangles with indices out of range (safety check)
	npts = points.shape[0]
	mask_inrange = np.all((indtri >= 0) & (indtri < npts), axis=1)
	if not np.all(mask_inrange):
		nremove = np.sum(~mask_inrange)
		logger.warning(f"maketriads: removing {nremove} triads with indices out of range (npts={npts})")
		indtri = indtri[mask_inrange]

	# Remove triangles with very small area (colinear or near-degenerate)
	def _triangle_area(tri):
		p0 = points[tri[0]]
		p1 = points[tri[1]]
		p2 = points[tri[2]]
		# area = 0.5 * |(p1-p0) x (p2-p0)|
		return 0.5 * abs(np.cross(p1 - p0, p2 - p0))

	if indtri.size > 0:
		areas = np.array([_triangle_area(tri) for tri in indtri])
		# Threshold small area to detect near-colinear triangles - use a small value in coordinate units (km squared)
		area_threshold = 1e-6
		mask_area = areas > area_threshold
		if not np.all(mask_area):
			nremove = np.sum(~mask_area)
			logger.warning(f"maketriads: removing {nremove} near-degenerate triads with area <= {area_threshold}")
			indtri = indtri[mask_area]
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
				# Clamp arccos arguments to [-1, 1] to avoid domain errors from floating-point rounding
				ang = [
					np.degrees(np.arccos(np.clip((rlen[1] ** 2 + rlen[2] ** 2 - rlen[0] ** 2) / (2 * rlen[1] * rlen[2]), -1.0, 1.0))),
					np.degrees(np.arccos(np.clip((rlen[0] ** 2 + rlen[2] ** 2 - rlen[1] ** 2) / (2 * rlen[0] * rlen[2]), -1.0, 1.0))),
					np.degrees(np.arccos(np.clip((rlen[0] ** 2 + rlen[1] ** 2 - rlen[2] ** 2) / (2 * rlen[0] * rlen[1]), -1.0, 1.0)))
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
				# Clamp arccos arguments to [-1, 1] to avoid domain errors from floating-point rounding
				ang = [
					np.degrees(np.arccos(np.clip((arclen[1] ** 2 + arclen[2] ** 2 - arclen[0] ** 2) / (2 * arclen[1] * arclen[2]), -1.0, 1.0))),
					np.degrees(np.arccos(np.clip((arclen[0] ** 2 + arclen[2] ** 2 - arclen[1] ** 2) / (2 * arclen[0] * arclen[2]), -1.0, 1.0))),
					np.degrees(np.arccos(np.clip((arclen[0] ** 2 + arclen[1] ** 2 - arclen[2] ** 2) / (2 * arclen[0] * arclen[1]), -1.0, 1.0)))
				]
				if min(ang) < minang or max(ang) > maxang or max(arclen) > rmax:
					indtri = np.delete(indtri, jj, axis=0)
		else:
			print('wrong case')
			return None, None

	ntri = indtri.shape[0]
	# Final dedupe: remove identical triads (same vertex set, any order)
	if indtri.size > 0:
		sorted_rows = np.sort(indtri, axis=1)
		# use numpy unique with axis=0 to identify unique triangles (unordered)
		_, unique_idx = np.unique(sorted_rows, axis=0, return_index=True)
		if unique_idx.size != indtri.shape[0]:
			nremoved = indtri.shape[0] - unique_idx.size
			logger.warning(f"maketriads: removed {nremoved} duplicate triad rows (unordered duplicates)")
			indtri = indtri[unique_idx]
			ntri = indtri.shape[0]

	return ntri, indtri
