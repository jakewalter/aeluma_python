import numpy as np

def Csetminmax(value, lowlim, uplim):
    """
    Resets value to within given limits (wraps into [lowlim, uplim)).
    Useful for ensuring that longitude is in correct range.

    Parameters:
        value : float or array-like
        lowlim : float
        uplim : float

    Returns:
        value : float or ndarray, wrapped into [lowlim, uplim)
    """
    value = np.asarray(value)
    diff = uplim - lowlim
    if diff <= 0:
        raise ValueError("upper limit must be higher than lower limit")
    # Wrap values into [lowlim, uplim)
    value = (value - lowlim) % diff + lowlim
    return value
