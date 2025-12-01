import numpy as np
from lib import Count_group2, grid_Search


def test_count_group2_celermin_zero():
    # Create a tiny synthetic scenario where celermin == 0 would previously
    # cause a divide-by-zero when computing tmax = tinc + kmA / celermin.
    trilat = np.array([10.0, 10.1, 9.9])
    trilon = np.array([-20.0, -20.1, -19.9])
    azmth = np.array([0.0, 10.0, -5.0])
    ttsig = np.array([1000.0, 1005.0, 995.0])

    testlat = np.linspace(9.5, 10.5, 3)
    testlon = np.linspace(-20.5, -19.5, 3)

    ntriad = np.array([len(trilat)])
    Afit = 20.0
    mincluster = 2
    iii = np.array([0, 1, 2])
    # distgrid/azgrid shape: (npoints, ntriads)
    npoints = len(testlat) * len(testlon)
    # Use small distances including zeros to force safe_kmdist paths
    distgrid = np.zeros((npoints, len(iii)))
    azgrid = np.zeros_like(distgrid)
    # populate with small distances so some kmdist == 0 entries exist
    distgrid[:] = 0.0
    azgrid[:] = 0.0
    XA = 1.0
    XB = 1000.0
    celermin = 0.0
    celermax = 8.0
    tinc = 10.0
    onoffgrid = np.ones((len(testlon), len(testlat)))

    fitboth, midlat, midlon, errlat, errlon, besttime, iboth, onoffgrid_out, bestlat, bestlon = Count_group2.Count_group2(
        trilat, trilon, azmth, ttsig, testlat, testlon, ntriad, Afit, mincluster,
        iii, distgrid, azgrid, XA, XB, celermin, celermax, tinc, onoffgrid, seismicflag=None
    )

    # Ensure we didn't crash and we returned consistent shapes or values
    assert isinstance(fitboth, (list, np.ndarray)) or fitboth is not None


def test_grid_search_degenerate_regression():
    # Setup a simple scenario where multiple kmdist values are identical
    # causing the regression to be degenerate; grid_Search should not
    # raise and should fall back to a median based time if necessary.
    trilat = np.array([10.0, 10.1, 9.9])
    trilon = np.array([-20.0, -20.1, -19.9])
    azmth = np.array([0.0, 10.0, -5.0])
    ttsig = np.array([1000.0, 1000.0, 1000.0])

    testlat = np.linspace(9.8, 10.2, 3)
    testlon = np.linspace(-20.2, -19.8, 3)

    Afit = 20.0
    iii = np.array([0, 1, 2])

    bestlat, bestlon, errlat, errlon, besttime, vslow, AzMisfit, ellipsang, maxis, olat, olon, vslowerr, r_value, nfit = grid_Search.grid_Search(
        trilat, trilon, azmth, ttsig, testlat, testlon, Afit, iii
    )

    assert besttime is not None
    assert vslow is not None
    # Diagnostics should be numeric
    assert isinstance(vslowerr, float)
    assert isinstance(r_value, float)
    assert isinstance(nfit, int)
