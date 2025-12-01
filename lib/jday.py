from datetime import datetime

def jday(year, month, day):
    """
    Converts year, month, and day to the day-of-year (Julian day).

    Args:
        year (int): The year.
        month (int): The month.
        day (int): The day.

    Returns:
        int: The day-of-year (Julian day).

    Example:
        jday = jday(2025, 4, 7)
        print(jday)  # Output: 97
    """
    date = datetime(year, month, day)
    start_of_year = datetime(year, 1, 1)
    jday = (date - start_of_year).days + 1
    return jday

# Example usage:
# jday_value = jday(2025, 4, 7)
# print(f"Julian day: {jday_value}")