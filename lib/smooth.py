import numpy as np
from scipy.signal import savgol_filter
from scipy.interpolate import UnivariateSpline

def smooth(*args):
    if len(args) < 1:
        raise ValueError('SMOOTH needs at least one argument.')

    if len(args) == 1 or (len(args) > 1 and (isinstance(args[1], (int, float)) or isinstance(args[1], str))):
        is_x = False
        # Ensure y is float to avoid in-place operations trying to cast to integer
        y = np.asarray(args[0], dtype=np.float64)
        x = np.arange(1, len(y) + 1)
    else:
        is_x = True
        # Use float arrays to prevent integer in-place ops causing casting errors
        x = np.asarray(args[0], dtype=np.float64)
        y = np.asarray(args[1], dtype=np.float64)

    span = None
    if len(args) == 1 + is_x or isinstance(args[1 + is_x], str):
        is_span = False
    else:
        is_span = True
        span = args[1 + is_x]

    method = None
    # Method (if provided) follows y/x and optional span. Index it accordingly.
    # method index = 1 + is_x + is_span
    if len(args) >= 1 + is_x + is_span + 1:
        method = args[1 + is_x + is_span]

    t = len(y)
    if t == 0:
        return y, ''

    if len(x) != t:
        raise ValueError('X and Y must be the same length.')

    if method is None:
        if uniformx(np.diff(x), x, y):
            method = 'moving'
        else:
            method = 'lowess'

    if span is None:
        span = 5

    if span <= 0:
        raise ValueError('SPAN must be positive.')
    if span < 1:
        span = int(np.ceil(span * t))
    if span % 2 == 0:
        span -= 1

    if method == 'moving':
        c = moving(x, y, span)
    elif method in ['lowess', 'loess', 'rlowess', 'rloess']:
        robust = method.startswith('r')
        method = method[1:] if robust else method
        c = lowess(x, y, span, method, robust, 5)
    elif method == 'sgolay':
        degree = args[3 + is_x + is_span] if len(args) >= 3 + is_x + is_span else 2
        if degree < 0 or degree >= span:
            raise ValueError('Degree must be an integer between 0 and span-1.')
        c = sgolay(x, y, span, degree)
    else:
        raise ValueError('SMOOTH: Unrecognized method.')

    return c

def moving(x, y, span):
    span = int(span)
    n = len(y)
    span = min(span, n)
    width = span - 1 + span % 2
    if width == 1:
        return y
    c = np.convolve(y, np.ones(width) / width, mode='same')
    return c

def lowess(x, y, span, method, robust, iter):
    n = len(y)
    span = int(span)
    span = min(span, n)
    c = np.copy(y)
    if span == 1:
        return c

    use_loess = method == 'loess'
    for i in range(n):
        left = max(0, i - span // 2)
        right = min(n, i + span // 2 + 1)
        # Operate on float arrays
        x1 = np.asarray(x[left:right] - x[i], dtype=np.float64)
        y1 = np.asarray(y[left:right], dtype=np.float64)

        # Protect against degenerate x1 where range == 0
        denom = (x1[-1] - x1[0]) if x1.size > 1 else 0.0
        if denom == 0.0:
            weight = np.ones_like(x1, dtype=np.float64)
        else:
            weight = (1.0 - (np.abs(x1) / denom) ** 3) ** 1.5
            weight = np.clip(weight, 0.0, 1.0)

        # Design matrix
        v = np.vstack([np.ones_like(x1, dtype=np.float64), x1])
        if use_loess:
            v = np.vstack([v, x1 ** 2])

        # Multiply weight as column vector to ensure correct broadcasting
        v = (weight[:, np.newaxis] * v.T).T
        y1 = weight * y1

        # Solve weighted least squares; handle potential numerical failures
        try:
            b = np.linalg.lstsq(v.T, y1, rcond=None)[0]
            c[i] = b[0]
        except Exception:
            # Fallback: no fit, set to local mean
            c[i] = float(np.mean(y1)) if y1.size > 0 else 0.0

    if robust:
        for _ in range(iter):
            r = y - c
            for i in range(n):
                left = max(0, i - span // 2)
                right = min(n, i + span // 2 + 1)
                # Ensure float typed slices for weight calculations
                x1 = np.asarray(x[left:right] - x[i], dtype=np.float64)
                y1 = np.asarray(y[left:right], dtype=np.float64)
                r1 = np.asarray(r[left:right], dtype=np.float64)

                denom = (x1[-1] - x1[0]) if x1.size > 1 else 0.0
                if denom == 0.0:
                    weight = np.ones_like(x1, dtype=np.float64)
                else:
                    weight = (1.0 - (np.abs(x1) / denom) ** 3) ** 1.5
                    weight = np.clip(weight, 0.0, 1.0)

                med = np.median(np.abs(r1))
                if med <= np.finfo(float).eps:
                    rweight = np.ones_like(r1, dtype=np.float64)
                else:
                    rweight = (1.0 - (np.abs(r1) / (6.0 * med)) ** 2) ** 2
                    rweight = np.clip(rweight, 0.0, 1.0)

                weight = weight * rweight

                v = np.vstack([np.ones_like(x1, dtype=np.float64), x1])
                if use_loess:
                    v = np.vstack([v, x1 ** 2])
                v = (weight[:, np.newaxis] * v.T).T
                y1 = weight * y1
                try:
                    b = np.linalg.lstsq(v.T, y1, rcond=None)[0]
                    c[i] = b[0]
                except Exception:
                    c[i] = float(np.mean(y1)) if y1.size > 0 else 0.0

    return c

def sgolay(x, y, f, k):
    return savgol_filter(y, f, k)

def uniformx(diffx, x, y):
    return np.all(np.abs(np.diff(diffx)) <= np.finfo(float).eps * max(np.abs([x[0], x[-1]])))
