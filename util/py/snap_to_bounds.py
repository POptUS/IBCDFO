import warnings

import numpy as np


def snap_to_bounds(x, Low, Upp, snap_tol):
    """
    Snaps a point onto the bounds [Low, Upp]. The point should already be in
    the bounds (up to rounding), so with viol the largest bound violation:

    * viol <= noise_tol: snap
    * viol <= snap_tol: warn, then snap
    * otherwise: warn; do not snap; ok is False

    where noise_tol = min(snap_tol, 1e3 * eps * max(1, max(abs(x)))). Taking
    the min makes snap_tol a hard ceiling: no violation larger than snap_tol
    is snapped, whatever the size of x, and snap_tol = 0 refuses every
    violation rather than allowing rounding-sized ones. A point containing a
    NaN or +/-Inf is never snapped; ok is False.

    Every refusal warns, so a caller that stops on ok being False does not
    have to report the reason itself.

    :param x: Point to snap (length :math:`\\np` array)
    :param Low: Lower bounds (length :math:`\\np` array)
    :param Upp: Upper bounds (length :math:`\\np` array)
    :param snap_tol: Largest bound violation that is snapped

    :return: ``(x, ok)`` where ``x`` is the snapped point (unchanged if ``ok``
        is False) and ``ok`` is False if ``x`` was not snapped
    """
    assert isinstance(x, np.ndarray) and isinstance(Low, np.ndarray) and isinstance(Upp, np.ndarray)
    assert x.shape == Low.shape == Upp.shape, "x, Low, and Upp must be the same shape"
    assert x.ndim == 1, "x, Low, and Upp must be 1-D arrays"
    assert snap_tol >= 0, "snap_tol must be nonnegative"

    if not np.all(np.isfinite(x)):
        warnings.warn("A point contains a NaN or +/-Inf; not snapping it onto the bounds.", stacklevel=2)
        return x, False

    viol = max(np.max(Low - x), np.max(x - Upp))
    noise_tol = min(snap_tol, 1e3 * np.finfo(float).eps * max(1.0, np.max(np.abs(x))))
    if viol > noise_tol:
        if viol > snap_tol:
            warnings.warn(f"A point violates its bounds by {viol:g} > snap_tol = {snap_tol:g}; not snapping it onto the bounds.", stacklevel=2)
            return x, False
        warnings.warn(f"A point violates its bounds by {viol:g}; snapping it onto the bounds.", stacklevel=2)

    return np.minimum(Upp, np.maximum(Low, x)), True
