Common Design and Functionality
===============================

Problem Formulation
-------------------
|ibcdfo| methods are designed to solve the optimization problem

.. math::
    \min_{\psp \in \R^{\np}} \hfun(\Ffun(\psp))

subject to

.. math::
    Low_j \leq \pspcomp{j} \le Upp_j, j=1,...,\np,

where

* :math:`\Ffun : \R^{\np} \to \R^{\nd}` is a vector-valued blackbox function,
* :math:`\hfun : \R^{\nd} \to \R` is a possibly nonsmooth function,
* :math:`Low` is a boundary constraint that permits values of
  :math:`-\infty` to specify that the problem is unconstrained for the
  associated parameter, and
* :math:`Upp` is a boundary constraint that permits values of
  :math:`+\infty` to specify that the problem is unconstrained for the
  associated parameter.

*Composite* refers to the structure :math:`\hfun(\Ffun(\psp))`: the methods
treat :math:`\Ffun` as an expensive blackbox whose derivatives are not assumed
to be available, while the outer function :math:`\hfun` is known to the method,
which can exploit it.  *Interpolation-based* refers to methods that build local
models of :math:`\Ffun` (or of its components) from previously evaluated points
and use those models to decide where to evaluate next.

The methods differ by which :math:`\hfun` functions they are compatible with and
by their algorithmic approaches to solving these problems.  Each method's page
states the specific assumptions it places on :math:`\hfun` and :math:`\Ffun`.

Ffun
----
The vector-valued function :math:`\Ffun` is the blackbox that a method evaluates
at points :math:`\psp` that it chooses, for example a simulation output or a
vector of residuals.  Its programmatic implementation, which the user passes to
a method so that the method can evaluate it at different points, is referred to
as **Ffun**.

In Python, a single-evaluation Ffun has the form

.. code:: python

    def my_Ffun(x):
        """
        Parameters:
            x - n-element 1D NumPy array
        Returns:
            F - m-element 1D NumPy array
        """
        ...
        # expensive computation of the vector output F for the given point x
        ...
        return F

POUNDERS also accepts a batched Ffun that evaluates many points at once; see the
POUNDERS section of the User Guide for details.

In |matlab|, Ffun takes and returns row vectors, as in

.. code:: matlab

    function [F] = myFfun(x)
        % Parameters:
        %     x: 1 x n row vector
        % Returns:
        %     F: 1 x m row vector

        ...
        % expensive computation of the vector output F for the given point x
        ...
    end

Snapping Points onto the Bounds
-------------------------------
.. note::
    The integration of this technique is a work in progress.  No |ibcdfo| method
    implements this functionality yet.

|ibcdfo| methods generate each point that it evaluates from a trust-region
subproblem solution or from a geometry step.  Therefore each point is bound
feasible by construction.  Rounding error resulting from forming the point in a
floating point number system can nevertheless leave it outside :math:`[Low,
Upp]`.  All |ibcdfo| methods address this technical issue by error checking each
point and, when necessary, snapping it to the bounds in accordance with the same
set of rules.

For a given point :math:`\psp` the "snap-to" check does not snap a point that
contains a ``NaN`` or a :math:`\pm\infty`; it issues a warning and reports that
the point was not snapped.  If :math:`\psp` does not violate the bounds, then
:math:`\psp` is accepted without change.

Otherwise, let ``viol`` :math:`> 0` be the largest violation of the bounds and
``snap_tol`` be a user-provided non-negative tolerance.  Define

.. math::
    0 \le \mathtt{noise\_tol} = \min\left(\mathtt{snap\_tol},\;
        10^3 \varepsilon \max(1, \norm{\psp}_\infty)\right) \le
        \mathtt{snap\_tol}.

The outcomes of the "snap-to" correction are

* :math:`\mathtt{viol} > \mathtt{snap\_tol} \ge 0` - the point is not snapped
  and a warning is issued, regardless of the magnitude of :math:`\psp`.
* :math:`\mathtt{noise\_tol} < \mathtt{viol} \le \mathtt{snap\_tol}` -- the point
  is snapped onto the bounds and a warning is issued.
* :math:`0 < \mathtt{viol} \le \mathtt{noise\_tol}` -- the violation is treated
  as rounding error and the point is snapped onto the bounds silently.

Note that the definition of ``noise_tol`` makes ``snap_tol`` a hard ceiling.
Setting ``snap_tol`` to zero therefore refuses every violation, including one
caused by rounding, which is the strictest available setting.

Users supply ``snap_tol`` to |ibcdfo| methods (or accept default values if
provided). Users are responsible for assessing whether warnings associated with
successful snapping are acceptable. If a point is rejected because it contains
a nonfinite value or violates its bounds by more than ``snap_tol``, the method
terminates with ``flag = -7`` without evaluating the point.
