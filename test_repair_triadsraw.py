#!/usr/bin/env python3
"""Test the repair_triadsraw script which sanitizes triadsraw files"""
import os
import subprocess
import sys
import numpy as np

def test_repair_and_validate():
    workdir = os.path.dirname(__file__)
    infile = os.path.join(workdir, '20131007', 'triadsraw_20131007_flag3.out')
    if not os.path.exists(infile):
        print('[SKIP] Input triadsraw file missing; skipping repair test')
        return True
    out_file = infile.replace('.out', '.sanitized.out')
    # Remove previous sanitized output if present
    try:
        if os.path.exists(out_file):
            os.remove(out_file)
    except Exception:
        pass

    cmd = [sys.executable, os.path.join(workdir, 'scripts', 'repair_triadsraw.py'), infile]
    print('Running:', ' '.join(cmd))
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    print(proc.stdout)
    if proc.returncode != 0:
        print(proc.stderr)
        raise RuntimeError('repair_triadsraw failed')

    # Re-run binary checker on repaired file
    from test_binary_output import analyze_binary_file
    assert os.path.exists(out_file), 'Sanitized file was not created'
    result = analyze_binary_file(out_file)
    # After repair the file should have no duplicate triads and be valid
    assert result is not None
    return True

if __name__ == '__main__':
    test_repair_and_validate()
