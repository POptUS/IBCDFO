import numpy as np

from ._variable_checks import (
    is_finite_real,
    is_finite_real_numpy_array,
    is_extended_real_numpy_array,
)


def snap_to_bounds(x, Low, Upp, snap_tol):
    """
    Restrict the given point **x** to the region specified by [**Low**, **Upp**].

    The rules for when a point is snapped to the bounds of the region, and how
    **snap_tol** controls that, are given in
    :numref:`ibcdfo_wide_design_section` of the User Guide.


    :param x: 1D NumPy array that provides the point to restrict.
    :param Low: 1D NumPy array that provides the lower bounds.
    :param Upp: 1D NumPy array that provides the upper bounds.
    :param snap_tol: nonnegative number that specifies the largest violation
        of the bounds that is acceptable.
    :return: (**x_bdd**, **msg**) where

        * **x_bdd** is ``None`` if **x** contained a NaN or +/-Inf or if it was
          unacceptably far from the region.  Otherwise, it is the restriction of
          the given point to the region.
        * **msg** is ``None`` if **x_bdd** was already contained in the region
          or was within round-off noise of the region.  Otherwise, it is a
          string that identifies issues associated with snapping **x**.

        Calling code would typically print a warning if neither **x_bdd** or
        **msg** is ``None``.  It would handle as an error the case when
        **x_bdd** is ``None``.
    """
    EPS = np.finfo(float).eps

    if not is_finite_real_numpy_array(x, 1):
        return None, "Point is not a finite real array"
    assert is_extended_real_numpy_array(Low, 1)
    assert is_extended_real_numpy_array(Upp, 1)
    assert x.shape == Low.shape == Upp.shape, "x, Low, and Upp must be the same shape"
    assert all(Low <= Upp)
    assert is_finite_real(snap_tol) and snap_tol >= 0, "snap_tol must be a nonnegative scalar"

    msg = None
    viol = max(np.max(Low - x), np.max(x - Upp))
    noise_tol = min(snap_tol, 1.0e3 * EPS * max(1.0, np.max(np.fabs(x))))
    if viol > snap_tol:
        msg = f"A point violates its bounds by {viol:g} > snap_tol = {snap_tol:g}"
        return None, msg
    elif viol > noise_tol:
        msg = f"Point violates its bounds by {viol:g}.  Snapping it onto the bounds."

    return np.minimum(Upp, np.maximum(Low, x)), msg
