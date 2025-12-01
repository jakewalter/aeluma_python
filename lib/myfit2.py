import numpy as np

def myfit2(x, y, sig, mwt):
    ndata = len(x)

    if mwt != 0:
        wt = 1.0 / (sig * sig)
        ss = np.sum(wt)
        sx = np.sum(x * wt)
        sy = np.sum(y * wt)
    else:
        sx = np.sum(x)
        sy = np.sum(y)
        ss = ndata

    sxoss = sx / ss

    if mwt != 0:
        t = (x - sxoss) / sig
        st2 = np.sum(t * t)
        b = np.sum(t * y / sig)
    else:
        t = x - sxoss
        st2 = np.sum(t * t)
        b = np.sum(t * y)

    b = b / st2
    a = (sy - sx * b) / ss
    siga = np.sqrt((1.0 + sx * sx / (ss * st2)) / ss)
    sigb = np.sqrt(1.0 / st2)

    if mwt == 0:
        misfit = (y - a - b * x)
        chi2 = np.sum(misfit * misfit)
        sigdat = np.sqrt(chi2 / (ndata - 2))
        siga = siga * sigdat
        sigb = sigb * sigdat
    else:
        misfit = (y - a - b * x) / sig
        chi2 = np.sum(misfit * misfit)

    return a, b, siga, sigb, chi2, misfit

