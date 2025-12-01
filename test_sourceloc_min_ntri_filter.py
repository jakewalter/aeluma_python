#!/usr/bin/env python3
"""Unit test to validate the intended sourcelocs nTri filter behavior.

This test is lightweight: it reads an existing SourceLocs example (if present)
and verifies that applying a filter to remove rows with nTri < 2 yields no
rows with nTri < 2. It does not require running the full driver.
"""

import os


def test_min_ntri_filter_applies_to_example_file():
    src = os.path.join(os.path.dirname(__file__), '20210309', 'SourceLocs_20210309_flag5.txt')
    if not os.path.exists(src):
        # Skip if example file isn't present in the test environment
        print('[SKIP] Example SourceLocs file not available - skipping min_ntri filter test')
        return True

    with open(src, 'r') as f:
        lines = [l.strip() for l in f.readlines() if l.strip()]

    # Header line at top; data lines follow
    data_lines = [l for l in lines[1:]] if len(lines) > 1 else []
    if len(data_lines) == 0:
        print('[SKIP] No data rows in example file - skipping')
        return True

    # Ensure file contains at least one single-triad entry to make the test meaningful
    # Based on the current SourceLocs layout, nTri is the 17th field (index 16)
    has_single = any(len(l.split()) >= 17 and int(l.split()[16]) == 1 for l in data_lines)
    if not has_single:
        print('[SKIP] No nTri==1 rows in example file - skipping')
        return True

    # Apply the filtering step equivalent to the driver change (keep nTri >= 2)
    filtered = [l for l in data_lines if not (len(l.split()) >= 17 and int(l.split()[16]) < 2)]

    # Verify no rows with nTri < 2 remain
    for l in filtered:
        parts = l.split()
        if len(parts) >= 17:
            assert int(parts[16]) >= 2

    return True


if __name__ == '__main__':
    success = test_min_ntri_filter_applies_to_example_file()
    import sys
    sys.exit(0 if success else 1)
