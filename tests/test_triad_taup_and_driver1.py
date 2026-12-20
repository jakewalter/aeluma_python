import os
import sys
import struct
import tempfile
import numpy as np
import pytest
from pyproj import Geod

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from lib.triad_taup import triad_taup, _project_triad_to_local_km
from lib.read_rawTriads_simple import read_rawTriads


def _make_synthetic_plane_wave(sloc_lonlat, fsamp, duration_s, true_az_deg, true_vel_kms,
                               t0_s=60.0, pulse_width_s=2.0, add_dc_baseline=0.0):
    """Generate a 3-station synthetic Gaussian pulse arriving from true_az_deg at true_vel_kms."""
    nt = int(round(duration_s * fsamp))
    t = np.arange(nt) / fsamp
    xr_km = _project_triad_to_local_km(sloc_lonlat)

    # Back-azimuth unit vector pointing toward source: [sin(az), cos(az)]
    # Station further toward the source receives the wave EARLIER by (x*sin(az) + y*cos(az)) / v
    az_rad = np.deg2rad(true_az_deg)
    slowvec = np.array([np.sin(az_rad), np.cos(az_rad)]) / true_vel_kms
    arrival_times = t0_s - (xr_km @ slowvec)

    data = np.zeros((nt, 3), dtype=np.float64)
    for k in range(3):
        pulse = 5.0 * np.exp(-0.5 * ((t - arrival_times[k]) / pulse_width_s) ** 2)
        data[:, k] = add_dc_baseline + pulse
    return data


@pytest.mark.parametrize("true_az", [0.0, 45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0])
@pytest.mark.parametrize("true_vel", [1.5, 3.5, 6.0])
def test_triad_taup_antarctic_plane_wave_recovery(true_az, true_vel):
    """At Antarctic latitude (-77.3S), triad_taup recovers true back-azimuth and velocity (km/s)."""
    # Realistic ~6 km Antarctic triad near the 2E TIME array
    geod = Geod(ellps='WGS84')
    clat, clon = -77.30, -100.50
    offsets = [(0.0, 0.0), (6.0, 30.0), (6.0, 145.0)]  # (dist_km, az_deg)
    sloc = []
    for dist_km, az in offsets:
        lon, lat, _ = geod.fwd(clon, clat, az, dist_km * 1000.0)
        sloc.append([lon, lat])
    sloc = np.array(sloc)

    fsamp = 5.0  # Flag 6 envelope rate
    # Test with positive STA/LTA baseline = 1.0 (ifenv=1)
    tridat = _make_synthetic_plane_wave(
        sloc, fsamp=fsamp, duration_s=150.0,
        true_az_deg=true_az, true_vel_kms=true_vel,
        t0_s=75.0, pulse_width_s=2.5, add_dc_baseline=1.0
    )

    ibeg = np.array([0])
    iend = np.array([tridat.shape[0] - 1])
    plvec, azvec, xcor, fitvec, ttvec, ampvec = triad_taup(
        tridat, fsamp, sloc, mwin=1, ibeg=ibeg, iend=iend,
        snrcutm1=1.4, ifenv=1, vmin=1.0, coords_in_deg=True
    )

    assert np.isfinite(plvec[0]) and plvec[0] > 0
    assert xcor[0] > 0.95
    assert fitvec[0] < 0.05

    # Circular azimuth error < 2 degrees
    az_err = abs((azvec[0] - true_az + 180.0) % 360.0 - 180.0)
    assert az_err < 2.0, f"Azimuth error {az_err:.2f} deg (got {azvec[0]:.2f}, expected {true_az})"

    # Velocity error < 5%
    vel_rel_err = abs(plvec[0] - true_vel) / true_vel
    assert vel_rel_err < 0.05, f"Velocity error {vel_rel_err*100:.1f}% (got {plvec[0]:.3f}, expected {true_vel})"

    # Beamformed amplitude should constructively stack (~3x single-station peak = 3 * 6 = 18)
    assert ampvec[0] > 15.0


def test_triad_taup_zero_lag_noise_rejected():
    """Identical zero-lag / constant-baseline signals must NOT yield vel=inf, az=0, rms=NaN."""
    sloc = np.array([
        [-100.50, -77.30],
        [-100.30, -77.30],
        [-100.40, -77.25],
    ])
    fsamp = 5.0
    nt = 500
    # Identical pulse on all 3 stations simultaneously (zero lag) on a 1.0 baseline
    t = np.arange(nt) / fsamp
    sig = 1.0 + 3.0 * np.exp(-0.5 * ((t - 50.0) / 2.0) ** 2)
    tridat = np.column_stack([sig, sig, sig])

    plvec, azvec, xcor, fitvec, ttvec, ampvec = triad_taup(
        tridat, fsamp, sloc, mwin=1, ibeg=np.array([0]), iend=np.array([nt - 1]),
        snrcutm1=1.4, ifenv=1, vmin=1.0, coords_in_deg=True
    )

    assert np.isfinite(plvec[0]) and plvec[0] == -10.0
    assert azvec[0] == 380.0
    assert np.isfinite(fitvec[0]) and fitvec[0] == 1.0


def test_fortran_order_matrix_roundtrip_preserves_cells():
    """Verify non-uniform (ntri x mwin) matrices written in Fortran order read back unscrambled."""
    nsta = 6
    indtri = np.array([[0, 1, 2], [3, 4, 5], [0, 2, 4]], dtype=np.int32)
    ntri = indtri.shape[0]
    mwin = 5

    stalats = np.array([-77.3, -77.3, -77.25, -76.55, -76.55, -76.50], dtype=np.float32)
    stalons = np.array([-100.5, -100.3, -100.4, -103.3, -103.1, -103.2], dtype=np.float32)
    tt = np.array([150.0, 300.0, 450.0, 600.0, 750.0], dtype=np.float32)

    velsave = np.full((ntri, mwin), -10.0, dtype=np.float32)
    azsave = np.full((ntri, mwin), 380.0, dtype=np.float32)
    xcsave = np.zeros((ntri, mwin), dtype=np.float32)
    rmssave = np.ones((ntri, mwin), dtype=np.float32)
    asave = np.zeros((ntri, mwin), dtype=np.float32)
    tritsum = np.full((ntri, mwin), -10.0, dtype=np.float32)
    ttbeam = np.zeros((ntri, mwin), dtype=np.float32)
    ampbeam = np.zeros((ntri, mwin), dtype=np.float32)

    # Plant one distinct detection at (triad=1, win=3)
    velsave[1, 3] = 3.75
    azsave[1, 3] = 123.5
    xcsave[1, 3] = 0.88
    rmssave[1, 3] = 0.02
    ttbeam[1, 3] = 612.4
    ampbeam[1, 3] = 9.5

    with tempfile.NamedTemporaryFile(suffix='.out', delete=False) as tf:
        fname = tf.name
        tf.write(struct.pack('f', nsta))
        tf.write(stalats.tobytes())
        tf.write(stalons.tobytes())
        tf.write(struct.pack('f', ntri))
        tf.write(indtri.tobytes(order='F'))
        tf.write(np.array([1.0, 4.0], dtype=np.float32).tobytes())
        tf.write(struct.pack('f', mwin))
        tf.write(tt.tobytes())
        for mat in [velsave, azsave, xcsave, rmssave, asave, tritsum, ttbeam, ampbeam]:
            tf.write(mat.tobytes(order='F'))

    try:
        with open(fname, 'rb') as fid:
            detectv, _, _, _, _ = read_rawTriads(
                fid, xccut=0.5, fcut=0.0, Tconscut=0.5, vphmin=1.0, vphmax=10.0,
                Afit=45.0, hr1=0.0, hr2=24.0
            )
        assert detectv.shape == (11, 1)
        assert np.isclose(detectv[2, 0], 612.4)   # ttbeam[1, 3]
        assert np.isclose(detectv[3, 0], 9.5)     # ampbeam
        assert np.isclose(detectv[4, 0], 0.88)    # xcsave
        assert np.isclose(detectv[5, 0], 3.75)    # velsave
        assert np.isclose(detectv[6, 0], 123.5)   # azsave
        assert int(detectv[10, 0]) == 2           # 1-based triad index for triad 1
    finally:
        os.remove(fname)


def test_event_viewer_parses_vslow_not_vslowerr(tmp_path):
    """Ensure parse_sourcelocs_for_day maps Vslow (not VslowErr) to event['vslow']."""
    import importlib.util
    ev_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'scripts', 'event_viewer.py'))
    spec = importlib.util.spec_from_file_location('event_viewer_mod', ev_path)
    event_viewer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(event_viewer)

    sl_file = tmp_path / "SourceLocs_20200904_flag6.txt"
    sl_file.write_text(
        "        ID     Date   HH   MM   SS     Lat      Lon   EMinAx  EMajAx  ElAngl   Azfit   Vslow  VslowErr   rVal nFit Quality  nTri  nSta  minR(km)  Azmths gridFit\n"
        "1599241332 20200904   17   42   12   -73.41   -98.83  61.362 294.324    5.63    9.19  0.2850  24.9798  0.512  15   0.630    15    11    370.65    14.0    0\n"
    )
    events = event_viewer.parse_sourcelocs_for_day(str(tmp_path), seismicflag=6)
    assert len(events) == 1
    assert np.isclose(events[0]['lat'], -73.41)
    assert np.isclose(events[0]['lon'], -98.83)
    assert np.isclose(events[0]['vslow'], 0.2850), f"Expected Vslow=0.2850, got {events[0]['vslow']}"
    assert events[0]['nTri'] == 15


def test_count_group2_icount_no_drift_after_lnear_skip():
    """Regression test: grid points skipped for lnear < mincluster must not shift icount for later points."""
    from lib.Count_group2 import Count_group2
    from lib.grid_AzRange import grid_AzRange

    # Realistic 0.5 deg grid with true source at (-74.0, -98.0) and distractor at (-78.0, -104.0)
    testlat = np.array([-78.0, -77.5, -74.5, -74.0])
    testlon = np.array([-104.0, -103.5, -98.5, -98.0])

    # 4 triad centroids around (-77.0, -101.0)
    trilat = np.array([-77.30, -77.25, -76.55, -76.58])
    trilon = np.array([-100.50, -100.40, -103.30, -103.20])
    ntriad = np.array([1, 2, 3, 4])

    distgrid, azgrid = grid_AzRange(trilat, trilon, testlat, testlon)

    # Plant 4 detections matching (-74.0, -98.0) at t0=36000s, v=3.5 km/s
    # PLUS 4 azimuth-aligned detections for (-78.0, -104.0) spread hours apart so (0,0) passes njj>=3
    # but FAILS lnear < mincluster (which previously skipped icount += 1!)
    target_idx = 3 * len(testlon) + 3
    distr_idx = 0 * len(testlon) + 0

    all_lat = np.concatenate([trilat, trilat])
    all_lon = np.concatenate([trilon, trilon])
    all_ntri = np.concatenate([ntriad, ntriad])
    all_az = np.concatenate([azgrid[target_idx, :], azgrid[distr_idx, :]])
    all_tt = np.concatenate([
        36000.0 + distgrid[target_idx, :] / 3.5,
        np.array([1000.0, 10000.0, 20000.0, 30000.0]),  # spread far apart -> lnear=1 < 3
    ])

    distgrid_all, azgrid_all = grid_AzRange(all_lat, all_lon, testlat, testlon)
    onoffgrid = np.ones((len(testlon), len(testlat)))
    iii = np.arange(len(all_lat))

    _, bestlat, bestlon, _, _, _, cluster_idx, _, _, _ = Count_group2(
        all_lat, all_lon, all_az, all_tt, testlat, testlon, all_ntri,
        Afit=5.0, mincluster=3, iii=iii,
        distgrid=distgrid_all, azgrid=azgrid_all,
        XA=0.0, XB=1000.0, celermin=1.5, celermax=12.0, tinc=120.0,
        onoffgrid=onoffgrid, seismicflag=6
    )

    assert sorted(np.asarray(cluster_idx).tolist()) == [0, 1, 2, 3]
    assert abs(bestlat - (-74.0)) <= 0.5, f"Expected bestlat near -74.0, got {bestlat}"
    assert abs(bestlon - (-98.0)) <= 0.5, f"Expected bestlon near -98.0, got {bestlon}"


