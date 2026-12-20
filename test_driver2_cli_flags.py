#!/usr/bin/env python3
"""Test AELUMA_driver2 CLI flags behavior.

This test ensures that the driver accepts command-line flags and exits successfully.
"""

import os
import sys
import subprocess
import importlib

def test_driver2_cli_flags():
    """Run AELUMA_driver2.py via subprocess with CLI flags and check exit code."""
    script = os.path.join(os.path.dirname(__file__), 'AELUMA_driver2.py')
    if not os.path.exists(script):
        print(f"[SKIP] Script not found: {script}")
        return True

    cmd = [sys.executable, script,
           '--project-folder', os.path.dirname(__file__),
           '--dirname', '20131007',
            '--date', '20131007',
           '--seismic-flag', '3',
           '--makeplots', '0'
           ]

    # If necessary dependencies are missing (e.g. matplotlib), skip the test
    try:
        importlib.import_module('matplotlib')
    except Exception:
        print('[SKIP] matplotlib not installed in test environment; skipping execution of full driver')
        return True

    print(f"Running: {' '.join(cmd)}")
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)

    print(proc.stdout)
    if proc.returncode != 0:
        print(proc.stderr)
        print(f"[FAIL] AELUMA_driver2.py failed with exit code {proc.returncode}")
        return False

    # Confirm that the driver recognized the date we passed via --date
    if 'Processing date: 20131007' in proc.stdout:
        print("[PASS] AELUMA_driver2.py returned 0 and recognized --date flag")
    else:
        print("[FAIL] AELUMA_driver2.py did not use the provided --date flag as expected")
        print(proc.stderr)
        return False
    return True

if __name__ == '__main__':
    result = test_driver2_cli_flags()
    sys.exit(0 if result else 1)
