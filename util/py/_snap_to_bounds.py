import numpy as np

from ._variable_checks import (
    is_finite_real,
    is_finite_real_numpy_array,
    is_extended_real_numpy_array,
)


def project_onto_feasible_set(x, Low, Upp, proj_tol):
    """
    Project the given point **x** onto the region specified by [**Low**, **Upp**].

    The projection rules are given in :numref:`ibcdfo_wide_design_section` of
    the User Guide.

    :param x: 1D NumPy array containing the point to project.
    :param Low: 1D NumPy array containing the lower bounds.
    :param Upp: 1D NumPy array containing the upper bounds.
    :param proj_tol: nonnegative finite scalar specifying the largest
        acceptable violation of the bounds.
    :return: (**x_bdd**, **msg**) where

        * **x_bdd** is ``None`` if **x** contains a NaN or +/-Inf or if it
          violates its bounds by more than **proj_tol**. Otherwise, it
          is the projection of **x** onto the region.
        * **msg** is ``None`` if **x** is feasible or its bound violation
          is small enough to permit silently projecting onto the region's
          boundary. Otherwise, it contains a diagnostic message detailing
          potential projection issues or rejection of **x**.
    """
    EPS = np.finfo(float).eps

    if not is_finite_real_numpy_array(x, 1):
        # Since this is an internal function, we assume that this would only
        # happen in practice if x has non-finite elements.
        return None, "Point is not a finite real array"

    assert is_extended_real_numpy_array(Low, 1)
    assert is_extended_real_numpy_array(Upp, 1)
    assert x.shape == Low.shape == Upp.shape, "x, Low, and Upp must be the same shape"
    assert np.all(Low <= Upp)
    assert is_finite_real(proj_tol) and proj_tol >= 0, "proj_tol must be a nonnegative scalar"

    viol = max(np.max(Low - x), np.max(x - Upp))
    noise_tol = min(proj_tol, 1.0e3 * EPS * max(1.0, np.max(np.fabs(x))))

    msg = None
    if viol > proj_tol:
        msg = f"A point violates its bounds by {viol:g} > proj_tol = {proj_tol:g}"
        return None, msg
    elif viol > noise_tol:
        msg = f"A point violates its bounds by {viol:g} > noise_tol = {noise_tol:g}.  Projecting it onto the bounds."

    return np.minimum(Upp, np.maximum(Low, x)), msg
