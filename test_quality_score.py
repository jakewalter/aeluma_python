from lib.quality import compute_quality


def test_quality_high_good_fit():
    # Good fit: small vslowerr, strong correlation, many points
    q = compute_quality(0.1, 0.95, 8, nfit_max=12.0)
    assert 0.7 <= q <= 1.0


def test_quality_degenerate_low_confidence():
    # Degenerate: zero slope error (degenerate fit), zero correlation, single point
    q = compute_quality(0.0, 0.0, 1, nfit_max=12.0)
    # Should be low quality
    assert 0.0 <= q <= 0.4


def test_quality_medium():
    # Moderate fit: moderate r, few points, moderate error
    q = compute_quality(0.5, 0.6, 4, nfit_max=12.0)
    assert 0.2 <= q <= 0.7
