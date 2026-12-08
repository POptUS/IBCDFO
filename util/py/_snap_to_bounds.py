import numpy as np

from ._variable_checks import (
    is_finite_real,
    is_finite_real_numpy_array,
    is_extended_real_numpy_array,
)


def snap_to_bounds(x, Low, Upp, snap_tol):
    """
    Restrict the given point **x** to the region specified by [**Low**, **Upp**].

    The snapping rules are given in :numref:`ibcdfo_wide_design_section`
    of the User Guide.


    :param x: 1D NumPy array containing the point to restrict.
    :param Low: 1D NumPy array containing the lower bounds.
    :param Upp: 1D NumPy array containing the upper bounds.
    :param snap_tol: nonnegative finite scalar specifying the largest
        acceptable violation of the bounds.
    :return: (**x_bdd**, **msg**) where

        * **x_bdd** is ``None`` if **x** contains a NaN or +/-Inf or if it
          violates its bounds by more than **snap_tol**. Otherwise, it
          is the projection of **x** onto the region.
        * **msg** is ``None`` if **x** is feasible or its bound violation
          is small enough to permit silent snapping. Otherwise, it
          contains a diagnostic message explaining the snapping or rejection.

        Calling code should terminate with ``flag = -7`` if **x_bdd**
        is ``None`` and issue a warning if neither **x_bdd** nor **msg**
        is ``None``.
    """
    EPS = np.finfo(float).eps

    if not is_finite_real_numpy_array(x, 1):
        return None, "Point is not a finite real array"

    assert is_extended_real_numpy_array(Low, 1)
    assert is_extended_real_numpy_array(Upp, 1)
    assert x.shape == Low.shape == Upp.shape, "x, Low, and Upp must be the same shape"
    assert np.all(Low <= Upp)
    assert is_finite_real(snap_tol) and snap_tol >= 0, "snap_tol must be a nonnegative scalar"

    viol = max(np.max(Low - x), np.max(x - Upp))
    noise_tol = min(snap_tol, 1.0e3 * EPS * max(1.0, np.max(np.fabs(x))))

    msg = None
    if viol > snap_tol:
        msg = f"A point violates its bounds by {viol:g} > snap_tol = {snap_tol:g}"
        return None, msg
    elif viol > noise_tol:
        msg = f"Point violates its bounds by {viol:g}.  Snapping it onto the bounds."

    return np.minimum(Upp, np.maximum(Low, x)), msg
