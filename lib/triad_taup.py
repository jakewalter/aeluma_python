import numpy as np
#triad_taup(tridat, fsenv, sloc, Tcons, mwin, ibeg, iend, snrcut)
from pyproj import Geod
from .Csetminmax import Csetminmax
from .Nxcorr import Nxcorr
from .beamformer import beamformer

_WGS84_GEOD = Geod(ellps='WGS84')


def _project_triad_to_local_km(XR):
    """Project triad station coordinates (lon, lat) in degrees to local East/North
    Cartesian coordinates in kilometers relative to the triad centroid using WGS84 geodesics.
    """
    lons = np.asarray(XR[:, 0], dtype=np.float64)
    lats = np.asarray(XR[:, 1], dtype=np.float64)
    # Circular mean for longitude handles antimeridian wraparound cleanly
    lons_rad = np.deg2rad(lons)
    clon = float(np.rad2deg(np.arctan2(np.mean(np.sin(lons_rad)), np.mean(np.cos(lons_rad)))))
    clat = float(np.mean(lats))

    x_km = np.zeros_like(lons)
    y_km = np.zeros_like(lats)
    for i in range(len(lons)):
        az12, _, dist_m = _WGS84_GEOD.inv(clon, clat, float(lons[i]), float(lats[i]))
        dist_km = dist_m / 1000.0
        az_rad = np.deg2rad(az12)
        x_km[i] = dist_km * np.sin(az_rad)
        y_km[i] = dist_km * np.cos(az_rad)
    return np.column_stack([x_km, y_km])


def triad_taup(filtdat, fsamp, XR, mwin, ibeg, iend, snrcutm1, ifenv,
               vmin=1.0, tmiscut=0.1, coords_in_deg=True):
    """
    Finds best plane wave back-azimuth (degrees clockwise from North) &
    apparent phase velocity (km/s) for a three-station triad.

    Parameters:
        filtdat: ndarray, shape (nt, 3)
        fsamp: float (Hz)
        XR: ndarray, shape (3, 2)
            Station coordinates: (lon, lat) in degrees when coords_in_deg=True,
            or local (East_km, North_km) relative to centroid when coords_in_deg=False.
        mwin: int
        ibeg, iend: arrays of window indices
        snrcutm1: float
        ifenv: int
        vmin: float, optional
            Minimum apparent phase velocity in km/s used to set max cross-correlation lag
            (default: 1.0 km/s).
        tmiscut: float, optional
            Maximum relative closure residual |tau0 + tau2 - tau1| / sum(|tau|) (default: 0.1).
        coords_in_deg: bool, optional
            If True (default), project XR (lon, lat) degrees to local tangent-plane km.

    Returns:
        plvec (km/s), azvec (deg), xcor, fitvec, ttvec (s), ampvec: arrays of length mwin
    """
    xlen, msta = filtdat.shape
    nrow = msta * (msta - 1) // 2

    XR_arr = np.asarray(XR, dtype=np.float64)
    if coords_in_deg:
        XR_km = _project_triad_to_local_km(XR_arr)
    else:
        XR_km = XR_arr - np.mean(XR_arr, axis=0, keepdims=True)

    xloc = XR_km[:, 0]
    yloc = XR_km[:, 1]

    # construct Amat - relative position matrix in km
    Amat = np.zeros((nrow, 2), dtype=np.float64)
    rdist = np.zeros(nrow, dtype=np.float64)
    icount = 0
    for ksta in range(msta - 1):
        for kk in range(ksta + 1, msta):
            Amat[icount, 0] = xloc[kk] - xloc[ksta]
            Amat[icount, 1] = yloc[kk] - yloc[ksta]
            rdist[icount] = np.hypot(Amat[icount, 0], Amat[icount, 1])
            icount += 1

    # initialize output arrays
    plvec = -10.0 * np.ones(mwin)
    azvec = 380.0 * np.ones(mwin)
    ttvec = np.zeros(mwin)
    ampvec = np.zeros(mwin)
    xcor = np.zeros(mwin)
    fitvec = np.ones(mwin)

    # Guard against degenerate / collinear triad geometry
    ata = Amat.T @ Amat
    if np.max(rdist) <= 1e-9 or abs(np.linalg.det(ata)) <= 1e-12:
        return plvec, azvec, xcor, fitvec, ttvec, ampvec

    solMatrix = np.linalg.inv(ata) @ Amat.T
    vmin_eff = max(float(vmin), 0.1)
    # rdist is in km, vmin_eff is in km/s -> rdist / vmin_eff is in seconds
    maxlagn = max(1, int(np.ceil(fsamp * 1.5 * np.max(rdist) / vmin_eff)))

    for jwin in range(mwin):
        nr1 = int(ibeg[jwin])
        nr2 = int(iend[jwin])
        dataseg = filtdat[nr1:nr2 + 1, :]  # Python is exclusive, so +1
        xseglen = dataseg.shape[0]
        if xseglen < 3:
            continue
        # Cap maxlag to at most half the window length so correlation retains >=50% overlap
        maxlag = min(maxlagn, max(1, xseglen // 2))

        if ifenv:
            # ALL 3 envelopes within the triad must have a given minimum snr
            if np.min(np.max(np.abs(dataseg), axis=0)) < snrcutm1:
                continue

        tau, xmag = Nxcorr(dataseg, fsamp, maxlag, nrow)
        xcor[jwin] = np.mean(xmag)

        tau_sum = float(np.sum(np.abs(tau)))
        if tau_sum <= 1e-12:
            # All lags zero -> slowness vector is zero (infinite velocity, undefined azimuth)
            fitvec[jwin] = 1.0
            continue

        fitvec[jwin] = float(np.abs(tau[0] + tau[2] - tau[1]) / tau_sum)
        if not np.isfinite(fitvec[jwin]) or fitvec[jwin] > tmiscut:
            continue

        # fit is acceptable, compute phase velocity (km/s), back-azimuth (deg), etc.
        psol = solMatrix @ tau
        px, py = float(psol[0]), float(psol[1])
        p_norm = float(np.hypot(px, py))
        if p_norm <= 1e-12 or not np.isfinite(p_norm):
            fitvec[jwin] = 1.0
            continue

        theta = np.arctan2(px, py) * 180.0 / np.pi
        plazm = float(Csetminmax(theta, 0.0, 360.0))
        plvel = 1.0 / p_norm

        azvec[jwin] = plazm
        plvec[jwin] = plvel

        # make a beam-formed waveform for the given velocity (km/s) & azimuth using local km coords
        obeam = beamformer(dataseg, fsamp, plazm, plvel, XR_km)
        omax = float(np.max(obeam))
        itt = int(np.argmax(obeam))
        ttvec[jwin] = (nr1 + itt) / fsamp
        ampvec[jwin] = omax

    return plvec, azvec, xcor, fitvec, ttvec, ampvec

# Helper functions Nxcorr, Csetminmax, and beamform must be implemented elsewhere.

