"""Quality scoring helper for AELUMA source locations

This module provides a small helper to compute a compact quality score from
the grid_Search fit diagnostics returned by the refinement stage:
- vslowerr: standard error of the slope fit
- r_value: correlation coefficient of the slope fit
- nfit: number of points used in the fit

The returned score is a floating point value in [0, 1], with higher == better.
The formula is intentionally simple and meant to be a reasonable starting point
for ranking/refining SourceLocs; weights and scales can be tuned later.
"""

def compute_quality(vslowerr, r_value, nfit, nfit_max=12.0):
    """Compute a compact quality score (0..1) from fit diagnostics.

    Args:
        vslowerr (float): standard error of the slowness (s/km or s/m; relative scale is used)
        r_value (float): Pearson correlation coefficient from linear fit ([-1, 1])
        nfit (int): number of points used in the fit
        nfit_max (float): normalization constant for nfit (default 12)

    Returns:
        float: quality score in range [0, 1]
    """
    try:
        r_score = abs(float(r_value)) if r_value is not None else 0.0
    except Exception:
        r_score = 0.0

    # Normalize nfit to [0, 1]
    try:
        nfit_val = float(nfit)
        nfit_norm = min(1.0, max(0.0, nfit_val / float(nfit_max)))
    except Exception:
        nfit_norm = 0.0

    # Convert vslowerr into a bounded score: lower error -> higher score
    try:
        verr = float(vslowerr)
        if verr > 0.0:
            vscore = 1.0 / (1.0 + verr)  # maps (0..inf) -> (1..0]
        else:
            # vslowerr == 0 may be returned for degenerate fits; don't treat this as perfect
            vscore = 1.0
    except Exception:
        vscore = 0.0

    # Penalize vscore somewhat when there are too few fit points or correlation is tiny
    if nfit is None or nfit < 3 or r_score < 0.1:
        vscore *= 0.5

    # Weighted combination (weights sum to 1)
    w_r = 0.60
    w_n = 0.25
    w_v = 0.15

    quality = w_r * r_score + w_n * nfit_norm + w_v * vscore

    # Ensure the score is bounded
    if quality < 0.0:
        quality = 0.0
    if quality > 1.0:
        quality = 1.0

    return float(quality)
