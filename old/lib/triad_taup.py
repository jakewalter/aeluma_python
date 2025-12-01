import numpy as np
#triad_taup(tridat, fsenv, sloc, Tcons, mwin, ibeg, iend, snrcut)
from scipy.signal import correlate
from .Csetminmax import Csetminmax
from .Nxcorr import Nxcorr
from .beamformer import beamformer

def triad_taup(filtdat, fsamp, XR, mwin, ibeg, iend, snrcutm1, ifenv):
    """
    Finds best plane wave azimuth & velocities for an array at 1 frequency.

    Parameters:
        filtdat: ndarray, shape (nt, 3)
        fsamp: float
        XR: ndarray, shape (nseries, 2)
        mwin: int
        ibeg, iend: arrays of window indices
        vmin: float
        tmiscut: float
        snrcutm1: float
        ifenv: int

    Returns:
        plvec, azvec, xcor, fitvec, ttvec, ampvec: arrays
    """
    
    #filtdat = tridat; fsamp=fsenv; XR=sloc; snrcutm1=1;
    vmin = 2.0
    tmiscut = 0.1
    xlen, msta = filtdat.shape
    nrow = 3
    xloc = XR[:, 0]
    yloc = XR[:, 1]

    # construct Amat - relative position matrix
    Amat = np.zeros((nrow, 2))
    rdist = np.zeros(nrow)
    icount = 0
    for ksta in range(msta - 1):
        for kk in range(ksta + 1, msta):
            Amat[icount, 0] = xloc[kk] - xloc[ksta]
            Amat[icount, 1] = yloc[kk] - yloc[ksta]
            rdist[icount] = np.sqrt(Amat[icount, 0] ** 2 + Amat[icount, 1] ** 2)
            icount += 1
    solMatrix = np.linalg.inv(Amat.T @ Amat) @ Amat.T
    maxlagn = int(np.ceil(fsamp * 1.5 * np.max(rdist / 1000) / vmin))

    # initialize output arrays
    plvec = -10 * np.ones(mwin)
    azvec = 380 * np.ones(mwin)
    ttvec = np.zeros(mwin)
    ampvec = np.zeros(mwin)
    xcor = np.zeros(mwin)
    fitvec = np.ones(mwin)

    for jwin in range(mwin):
        #print(jwin)
        nr1 = int(ibeg[jwin])
        nr2 = int(iend[jwin])
        xseglen = nr2 - nr1 + 1
        maxlag = min(maxlagn, xseglen - 1)
        dataseg = filtdat[nr1:nr2+1, :]  # Python is exclusive, so +1

        if ifenv:
            # ALL 3 envelopes within the triad must have a given minimum snr
            if np.min(np.max(np.abs(dataseg), axis=0)) < snrcutm1:
                continue

        tau, xmag = Nxcorr(dataseg, fsamp, maxlag, nrow)
        fitvec[jwin] = np.abs(tau[0] + tau[2] - tau[1]) / np.sum(np.abs(tau))
        xcor[jwin] = np.mean(xmag)

        if fitvec[jwin] > tmiscut:
            continue

        # fit is acceptable, compute phase velocity, azimuth, etc
        psol = solMatrix @ tau
        px, py = psol[0], psol[1]
        theta = np.arctan2(px, py) * 180 / np.pi
        plazm = Csetminmax(theta, 0.0, 360.0)

        plvel = np.sqrt(1 / (px ** 2 + py ** 2))
        azvec[jwin] = plazm
        plvec[jwin] = plvel

        # make a beam-formed waveform for the given velocity & azimuth
        obeam = beamformer(dataseg, fsamp, plazm, plvel, XR)
        omax = np.max(obeam)
        itt = np.argmax(obeam)
        ttvec[jwin] = (nr1 + itt) / fsamp
        ampvec[jwin] = omax

    return plvec, azvec, xcor, fitvec, ttvec, ampvec

# Helper functions Nxcorr, Csetminmax, and beamform must be implemented elsewhere.

