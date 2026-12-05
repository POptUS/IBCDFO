import warnings

import numpy as np


def snap_to_bounds(x, Low, Upp, snap_tol):
    r"""
    Snap a point onto the bounds :math:`[Low, Upp]`.

    The rules for when a point is snapped, and how ``snap_tol`` limits that, are
    given in the "Snapping Points onto the Bounds" section of the User Guide.
    Every refusal to snap issues a warning, so callers that stop when ``ok`` is
    ``False`` do not have to report the reason themselves.

    :param x: 1D NumPy array that provides the point to snap.
    :param Low: 1D NumPy array that provides the lower bounds.
    :param Upp: 1D NumPy array that provides the upper bounds.
    :param snap_tol: largest violation of the bounds that is snapped.
    :return: ``(x, ok)`` where ``ok`` is ``True`` if the point
        was already feasible or was successfully snapped onto
        the bounds. If ``ok`` is ``False``, the point was
        rejected and is returned unchanged.
    """
    assert isinstance(x, np.ndarray), "x is not a NumPy array"
    assert isinstance(Low, np.ndarray), "Low is not a NumPy array"
    assert isinstance(Upp, np.ndarray), "Upp is not a NumPy array"
    assert x.ndim == 1, "x, Low, and Upp must be 1D arrays"
    assert x.shape == Low.shape == Upp.shape, "x, Low, and Upp must be the same shape"
    assert np.isscalar(snap_tol) and snap_tol >= 0, "snap_tol must be a nonnegative scalar"

    if not np.all(np.isfinite(x)):
        warnings.warn("A point contains a NaN or +/-Inf.  Not snapping it onto the bounds.")
        return x, False

    viol = max(np.max(Low - x), np.max(x - Upp))
    noise_tol = min(snap_tol, 1e3 * np.finfo(float).eps * max(1.0, np.max(np.abs(x))))
    if viol > noise_tol:
        if viol > snap_tol:
            warnings.warn(f"A point violates its bounds by {viol:g} > snap_tol = {snap_tol:g}.  Not snapping it onto the bounds.")
            return x, False
        warnings.warn(f"A point violates its bounds by {viol:g}.  Snapping it onto the bounds.")

    return np.minimum(Upp, np.maximum(Low, x)), True
