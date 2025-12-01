def epoch(iy, id, ih, im, sec):
    """
    Converts yr, day, hr, mn, sec to epochal time which is defined by CSS to
    be the time in seconds from 1970 day 0.
    Note that this version computes the real number of seconds since 1970.
    On input, sec can be greater than 60.

    Parameters:
        iy (int): year
        id (int): day of year (often called Julian day)
        ih (int): hour
        im (int): minute
        sec (float): seconds

    Returns:
        float: epoch time in seconds since the beginning of 1970
    """
    ky = iy
    if ky < 100:
        ky += 1900
    if ky < 1970:
        raise ValueError("ERROR: year < 1970 in epoch")

    time = (((id - 1) * 24.0 + ih) * 60.0 + im) * 60.0 + sec
    while ky > 1970:
        ky -= 1
        idpy = 365
        # Correct leap year check: divisible by 4 but not 100, unless also divisible by 400
        if (ky % 4 == 0 and ky % 100 != 0) or (ky % 400 == 0):
            idpy = 366
        time += 86400.0 * idpy

    return time
