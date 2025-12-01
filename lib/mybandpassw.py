import numpy as np
from scipy.signal import butter, filtfilt
from scipy.signal.windows import tukey

def mybandpassw(sin, fs, flo, fhi):
    sin = np.asarray(sin, dtype=np.float64).flatten()
    nyq = fs / 2
    xlen = len(sin)
    
    if xlen < 10:
        raise ValueError("Input signal too short for filtering.")
    if fhi >= nyq:
        raise ValueError("High cutoff must be less than Nyquist frequency.")
    if flo >= fhi:
        raise ValueError("Low cutoff must be less than high cutoff.")
    
    twin = tukey(xlen, alpha=0.1)
    
    # Lowpass filter
    B, A = butter(4, fhi / nyq, btype='low')
    lpsig1 = filtfilt(B, A, sin * twin)
    
    # Highpass if flo > 0
    if flo > 0:
        B, A = butter(4, flo / nyq, btype='high')
        outdat = filtfilt(B, A, lpsig1)
    else:
        outdat = lpsig1
    
    return outdat