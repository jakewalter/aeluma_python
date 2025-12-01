from scipy.signal import correlate
import numpy as np
def Nxcorr(dseg, fs, maxlag, nrow):
    """
    Multi-channel cross-correlation for an arbitrary number of stations.

    Parameters:
        dseg : ndarray (nt x N)
            Data segments.
        fs : float
            Sample rate.
        maxlag : int
            Maximum lag (in samples).
        nrow : int
            Number of cross-correlations to do.

    Returns:
        tau : ndarray (nrow,)
            Vector of time delays for each pair.
        xmag : ndarray (nrow,)
            Vector of cross-correlation maxima for each pair.
    """
    nsta = dseg.shape[1]
    xmag = np.zeros(nrow)
    tau = np.zeros(nrow)
    icount = 0
    for jj in range(nsta - 1):
        for kk in range(jj + 1, nsta):
            icount += 1
            # Normalized cross-correlation ('coeff' in MATLAB)
            c = correlate(dseg[:, jj], dseg[:, kk], mode='full', method='auto')
            # Normalize
            c = c / (np.linalg.norm(dseg[:, jj]) * np.linalg.norm(dseg[:, kk]) + 1e-12)
            lags = np.arange(-dseg.shape[0] + 1, dseg.shape[0])
            # Restrict to maxlag
            mask = (lags >= -maxlag) & (lags <= maxlag)
            c = c[mask]
            lags = lags[mask]
            cmax_idx = np.argmax(c)
            cmax = c[cmax_idx]
            lag_at_max = lags[cmax_idx]
            xmag[icount - 1] = cmax
            tau[icount - 1] = lag_at_max / fs
    return tau, xmag