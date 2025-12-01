def jul2cal(year, jday):
    """
    Converts from Julian day to calendar day.

    Args:
        year (int): Calendar year.
        jday (int): Julian day.

    Returns:
        tuple: (month, day) where month is the number of the month and day is the day of the month.

    Example:
        month, day = jul2cal(2003, 355)
    """
    from calendar import isleap

    if isleap(year):
        if 1 <= jday <= 31:
            month = 1
            day = jday
        elif 32 <= jday <= 60:
            month = 2
            day = jday - 31
        elif 61 <= jday <= 91:
            month = 3
            day = jday - 60
        elif 92 <= jday <= 121:
            month = 4
            day = jday - 91
        elif 122 <= jday <= 152:
            month = 5
            day = jday - 121
        elif 153 <= jday <= 182:
            month = 6
            day = jday - 152
        elif 183 <= jday <= 213:
            month = 7
            day = jday - 182
        elif 214 <= jday <= 244:
            month = 8
            day = jday - 213
        elif 245 <= jday <= 274:
            month = 9
            day = jday - 244
        elif 275 <= jday <= 305:
            month = 10
            day = jday - 274
        elif 306 <= jday <= 335:
            month = 11
            day = jday - 305
        elif 336 <= jday <= 366:
            month = 12
            day = jday - 335
        else:
            raise ValueError("Invalid Julian day for a leap year.")
    else:
        if 1 <= jday <= 31:
            month = 1
            day = jday
        elif 32 <= jday <= 59:
            month = 2
            day = jday - 31
        elif 60 <= jday <= 90:
            month = 3
            day = jday - 59
        elif 91 <= jday <= 120:
            month = 4
            day = jday - 90
        elif 121 <= jday <= 151:
            month = 5
            day = jday - 120
        elif 152 <= jday <= 181:
            month = 6
            day = jday - 151
        elif 182 <= jday <= 212:
            month = 7
            day = jday - 181
        elif 213 <= jday <= 243:
            month = 8
            day = jday - 212
        elif 244 <= jday <= 273:
            month = 9
            day = jday - 243
        elif 274 <= jday <= 304:
            month = 10
            day = jday - 273
        elif 305 <= jday <= 334:
            month = 11
            day = jday - 304
        elif 335 <= jday <= 365:
            month = 12
            day = jday - 334
        else:
            raise ValueError("Invalid Julian day for a non-leap year.")

    return month, day

if __name__ == "__main__":
    jul2cal()
# Example usage:
# month, day = jul2cal(2003, 355)
# print(f"Month: {month}, Day: {day}")
