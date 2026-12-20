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
            # Demean segments before normalized cross-correlation so positive
            # STA/LTA envelopes (baseline ~1.0) do not produce a DC triangle
            # peaking artificially at zero lag with xc ~0.97.
            s1 = np.asarray(dseg[:, jj], dtype=np.float64)
            s2 = np.asarray(dseg[:, kk], dtype=np.float64)
            s1 = s1 - np.mean(s1)
            s2 = s2 - np.mean(s2)
            norm_prod = np.linalg.norm(s1) * np.linalg.norm(s2)
            if norm_prod <= 1e-12:
                xmag[icount - 1] = 0.0
                tau[icount - 1] = 0.0
                continue
            # Normalized cross-correlation ('coeff' in MATLAB)
            c = correlate(s1, s2, mode='full', method='auto') / norm_prod
            lags = np.arange(-dseg.shape[0] + 1, dseg.shape[0])
            # Restrict to maxlag
            mask = (lags >= -maxlag) & (lags <= maxlag)
            c = c[mask]
            lags = lags[mask]
            cmax_idx = int(np.argmax(c))
            cmax = float(c[cmax_idx])
            lag_at_max = float(lags[cmax_idx])
            # Sub-sample parabolic interpolation around interior peak to reduce
            # lag quantization error on compact triads
            if 0 < cmax_idx < len(c) - 1:
                y0, y1, y2 = float(c[cmax_idx - 1]), float(c[cmax_idx]), float(c[cmax_idx + 1])
                denom = y0 - 2.0 * y1 + y2
                if denom < -1e-12:
                    delta = float(np.clip(0.5 * (y0 - y2) / denom, -0.5, 0.5))
                    lag_at_max += delta
            xmag[icount - 1] = cmax
            tau[icount - 1] = lag_at_max / fs
    return tau, xmag