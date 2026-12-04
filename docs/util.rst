Shared Utilities
================
The ``util`` sub-package contains routines that more than one |ibcdfo| method
needs.  Nothing in it is part of the public interface of any method, and the
Python half is exposed only as an internal interface, but the behavior of
these routines is visible through the methods that call them and is therefore
documented here.

The sub-package also contains the checks of the variables that the methods
accept from users and the checks of a |minq| installation against the commit
that this version of |ibcdfo| requires.

Snapping Points onto the Bounds
-------------------------------
A method generates each point that it evaluates from a trust-region subproblem
solution or from a geometry step, so each such point is bound feasible by
construction.  Forming the point in floating point can nevertheless leave it a
rounding error outside :math:`[Low, Upp]`, which ``snap_to_bounds`` cleans up.

With ``viol`` the largest violation of the bounds by the point and

.. math::
    \mathtt{noise\_tol} = \min\left(\mathtt{snap\_tol},\;
        10^3 \varepsilon \max(1, \|x\|_\infty)\right),

the three outcomes are

* ``viol`` :math:`\leq` ``noise_tol`` -- the violation is the size of rounding
  error and the point is snapped onto the bounds silently,
* ``viol`` :math:`\leq` ``snap_tol`` -- the point is snapped onto the bounds
  and a warning is issued, and
* otherwise, or if the point contains a ``NaN`` or :math:`\pm\infty` -- the
  point is not snapped and a warning is issued.

Taking the minimum above makes ``snap_tol`` a hard ceiling.  No violation
larger than ``snap_tol`` is snapped, whatever the magnitude of the point.
Setting ``snap_tol`` to zero therefore refuses every violation, including one
caused by rounding, which is the strictest available setting rather than the
most permissive one.

Callers supply ``snap_tol`` and decide what to do with a point that was not
snapped.  No |ibcdfo| method calls this function yet.

Python
^^^^^^
.. autofunction:: ibcdfo.util.snap_to_bounds.snap_to_bounds

|matlab|
^^^^^^^^
.. mat:autofunction:: util.m.snap_to_bounds
