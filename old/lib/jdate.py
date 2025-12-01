from datetime import datetime

def jdate(dates):
    """
    Converts a list of calendar date strings to Julian date integers.

    Args:
        dates (list): A list of date strings in the format 'YYYY-MM-DD'.

    Returns:
        list: A list of Julian date integers.

    Example:
        dates = ['2025-04-07', '2025-01-01', None]
        julian_dates = jdate(dates)
        print(julian_dates)  # Output: [2025097, 2025001, 2030001]
    """
    jdates = []
    for date in dates:
        if date is None or date.strip() == "":
            jdates.append(2030001)
        else:
            year, month, day = map(int, date.split('-'))
            start_of_year = datetime(year, 1, 1)
            current_date = datetime(year, month, day)
            julian_day = (current_date - start_of_year).days + 1
            jdates.append(year * 1000 + julian_day)
    return jdates

# Example usage:
# dates = ['2025-04-07', '2025-01-01', None]
# julian_dates = jdate(dates)
# print(julian_dates)  # Output: [2025097, 2025001, 2030001]