#!/usr/bin/env python3
import os
import sys
import numpy as np

# Ensure repo root is on path so tests can import final_plotting
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))
from final_plotting import compute_event_quality, evaluate_vslow_acceptance


def test_quality_passes_for_good_event():
    row = np.array([-75.0, 0.0, 10.0, 20.0, 0.0, 0.2, 4])
    ok, flags = compute_event_quality(row)
    assert ok and flags == []


def test_zero_vslow_flagged():
    row = np.array([-75.0, 0.0, 10.0, 20.0, 0.0, 0.0, 4])
    ok, flags = compute_event_quality(row)
    assert not ok
    assert 'ZERO_VSLOW' in flags


def test_low_ntri_flagged():
    row = np.array([-75.0, 0.0, 10.0, 20.0, 0.0, 0.2, 1])
    ok, flags = compute_event_quality(row, min_ntri=3)
    assert not ok
    assert 'LOW_NTRI' in flags


def test_large_emaj_flagged():
    row = np.array([-75.0, 0.0, 10.0, 500.0, 0.0, 0.2, 4])
    ok, flags = compute_event_quality(row, max_emaj_km=200.0)
    assert not ok
    assert 'LARGE_EMAJ' in flags


def test_emaj_ratio_flagged():
    row = np.array([-75.0, 0.0, 1.0, 10.0, 0.0, 0.2, 4])
    ok, flags = compute_event_quality(row, max_emaj_ratio=6.0)
    assert not ok
    assert 'EMAJ_RATIO' in flags


def test_vslow_acceptance_phase_P_within_range():
    # canonical P slowness ~0.1667 s/km. 0.17 should be accepted with default tol 40%
    ok, scaled, units, reason = evaluate_vslow_acceptance(0.17, vslow_phase='P')
    assert ok
    assert units.startswith('s')


def test_vslow_rejected_when_out_of_range():
    # value far from P or S should be rejected for P check
    ok, scaled, units, reason = evaluate_vslow_acceptance(0.05, vslow_phase='P')
    assert not ok
    assert 'OUT_OF_RANGE' in reason


def test_vslow_auto_detect_and_convert_units():
    # Represent 0.17 s/km as 0.00017 s/m; with auto-detect the function should convert
    ok, scaled, units, reason = evaluate_vslow_acceptance(0.00017, vslow_phase='P', auto_detect_units=True)
    assert ok
    assert units.startswith('s/m') or units.endswith('s/km')


def test_vslow_negative_is_rejected():
    ok, scaled, units, reason = evaluate_vslow_acceptance(-0.01, vslow_phase='P')
    assert not ok
    assert 'NONPOSITIVE' in reason
