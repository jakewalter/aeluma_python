def ep2dat(time):
    """
    Converts epochal time to year, day, hour, minute, second.
    Epochal time is defined as the time in seconds from 1970 day 0.

    Args:
        time (float): Epochal time in seconds.

    Returns:
        tuple: (year, day_of_year, hour, minute, second)
    """
    if time < 0.0:
        raise ValueError("ERROR in ep2dat -- epochal time < 0")

    nd = time / 86400.0
    kd = int(nd)
    sec = time - (86400.0 * kd)

    # Workaround for rounding issues
    if sec < 0:
        kd -= 1
        sec = time - (86400.0 * kd)

    ky = 1970
    idpy = 365

    while kd >= idpy:
        ky += 1
        kd -= idpy
        # Correct leap year check: divisible by 4 but not 100, unless also divisible by 400
        idpy = 366 if ((ky % 4 == 0 and ky % 100 != 0) or (ky % 400 == 0)) else 365

    iy = ky
    id = kd + 1
    nh = sec / 3600.0
    ih = int(nh)
    nm = (sec - (3600.0 * ih)) / 60.0

    # Workaround for rounding issues
    if nm < 0:
        ih -= 1
        nm = (sec - (3600.0 * ih)) / 60.0

    im = int(nm)
    ss = sec - 3600.0 * ih - 60.0 * im

    # Workaround for rounding issues
    if ss < 0:
        im -= 1
        ss = sec - 3600.0 * ih - 60.0 * im

    return iy, id, ih, im, ss
