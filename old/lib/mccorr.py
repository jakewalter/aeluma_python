import numpy as np
from scipy.signal import correlate

def mccorr(dseg, fs, maxlag):
    nsens = dseg.shape[1]
    if nsens != 3:
        print('WARNING: This is for triads, only using first 3 stations')
    nx = dseg.shape[0]

    c = correlate(dseg[:, 0], dseg[:, 1], 'full', method='auto')
    max_c12 = np.max(c)
    i12 = np.argmax(c)
    t12 = (i12 - maxlag - 1) / fs

    c = correlate(dseg[:, 1], dseg[:, 2], 'full', method='auto')
    max_c23 = np.max(c)
    i23 = np.argmax(c)
    t23 = (i23 - maxlag - 1) / fs

    c = correlate(dseg[:, 0], dseg[:, 2], 'full', method='auto')
    max_c13 = np.max(c)
    i13 = np.argmax(c)
    t13 = (i13 - maxlag - 1) / fs

    t123 = t12 + t23 - t13
    x123a = (max_c12 + max_c23 + max_c13) / 3

    tave = abs(t123)
    xave = x123a
    ttrav = [t12, t13, t23]

    return ttrav, tave, xave
