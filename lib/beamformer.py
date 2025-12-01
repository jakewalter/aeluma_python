import numpy as np

def beamformer(data, fsamp, plazm, plvel, XR):
    """
    Make a beam-formed waveform for the given azimuth & velocity.

    Parameters:
        data : ndarray (nt x nsites)
        fsamp : float
        plazm : float (degrees)
        plvel : float
        XR : ndarray (nsites x 2), locations of stations wrt center of array

    Returns:
        obeam : ndarray (nt,)
    """
    xlen, nsites = data.shape
    slowvel = 1.0 / plvel
    slowvec = slowvel * np.array([np.sin(np.deg2rad(plazm)), np.cos(np.deg2rad(plazm))])
    rtdel = -np.round(fsamp * (XR @ slowvec)).astype(int)  # delay times in number of samples

    obeam = np.zeros(xlen)
    for ns in range(nsites):
        delay = rtdel[ns]
        if delay >= 0:
            if xlen - delay > 0:
                obeam[:xlen - delay] += data[delay:, ns]
        else:
            if xlen + delay > 0:
                obeam[-delay:] += data[:xlen + delay, ns]
    return obeam
