.. _ibcdfo_wide_design_section:

Common Design and Functionality
===============================

Problem Formulation
-------------------
|ibcdfo| methods are designed to solve the optimization problem

.. math::
    \min_{\psp \in \R^{\np}} \hfun(\Ffun(\psp))

subject to

.. math::
    Low_j \le \pspcomp{j} \le Upp_j, j=1,...,\np,

where

* :math:`\Ffun : \R^{\np} \to \R^{\nd}` is a vector-valued blackbox function,
* :math:`\hfun : \R^{\nd} \to \R` is a possibly nonsmooth function,
* :math:`Low` defines a bound constraint that permits values of
  :math:`-\infty` to specify that the associated problem parameter is
  unbounded below, and
* :math:`Upp` defines a bound constraint that permits values of
  :math:`+\infty` to specify that the associated problem parameter is
  unbounded above.

The word *Composite* in the acronym |ibcdfo| refers to optimizing functions
defined by the particular composition :math:`\hfun(\Ffun(\psp))` of two key
functions: the methods treat :math:`\Ffun` as an expensive blackbox whose
derivatives are assumed to be unavailable, but can exploit specific knowledge
of the outer function :math:`\hfun`.  *Interpolation-based*
refers to methods that build local models of :math:`\Ffun`
that interpolate previously evaluated points and that use those
models to decide which feasible point to evaluate next.

The methods differ by which :math:`\hfun` functions they are compatible with and
by their algorithmic approaches to solving these problems.  Each method's page
states the specific assumptions it places on :math:`\hfun` and :math:`\Ffun`.

Ffun
----
The vector-valued function :math:`\Ffun` is the blackbox that a method evaluates
at points :math:`\psp` that it chooses.  Its programmatic implementation, which
the user passes to a method so that the method can evaluate it at different
points, is referred to as **Ffun**.

In Python, single-evaluation **Ffuns** must adhere to the interface

.. code:: python

    def my_Ffun(x):
        """
        Parameters:
            x - IBCDFO methods always pass an n-element 1D NumPy array
        Returns:
            F - Provided Ffuns must return an m-element 1D NumPy array,
                a 1 x m 2D NumPy array, or an m x 1 2D NumPy array.  If m=1,
                then Ffuns can optionally return a scalar.
        """
        ...
        # expensive computation of the vector output F for the given point x
        ...
        return F

|pounders| also accepts a batched **Ffun** that evaluates multiple points at
once; see the :ref:`pounders_section` section for more details.

In |matlab|, **Ffuns** must take and return row vectors, as in

.. code:: matlab

    function [F] = myFfun(x)
        % Parameters:
        %     x: 1 x n row vector
        % Returns:
        %     F: 1 x m row vector

        ...
        % F = expensive computation of the vector output F for the given point x
        ...
    end

Projecting Points onto the Bounds
---------------------------------
.. note::
    The integration of this technique is a work in progress.  No |ibcdfo| method
    implements this functionality yet.

|ibcdfo| methods generate each point that they evaluate from a trust-region
subproblem solution or from a geometry step.  Therefore each point is bound
feasible by construction.  Rounding error resulting from forming the point in a
floating point number system can nevertheless leave it outside :math:`[Low,
Upp]`.  All |ibcdfo| methods address this technical issue by error checking each
point and, when necessary, projecting it onto the bounds in accordance with the
same set of rules.

For a given point :math:`\psp`, methods will terminate with ``flag = -7`` if
:math:`\psp` contains a ``NaN`` or a :math:`\pm\infty`.  If :math:`\psp` does
not violate the bounds, then the projection accepts :math:`\psp` without change.

Otherwise, let :math:`\mathtt{viol} > 0` be the largest violation of the bounds
and :math:`\mathtt{proj\_tol}` be a user-provided non-negative tolerance.
Define

.. math::
    0 \le \mathtt{noise\_tol} = \min\left(\mathtt{proj\_tol},\;
        10^3 \varepsilon \max(1, \norm{\psp}_\infty)\right) \le
        \mathtt{proj\_tol}.

The outcomes of the projection are

* :math:`\mathtt{viol} > \mathtt{proj\_tol}` -- methods terminate with
  ``flag = -7`` regardless of the magnitude of :math:`\psp`.
* :math:`\mathtt{noise\_tol} < \mathtt{viol} \le \mathtt{proj\_tol}` -- the point
  is projected onto the bounds and a warning is issued.
* :math:`\mathtt{viol} \le \mathtt{noise\_tol}` -- the violation is treated
  as rounding error and the point is projected onto the bounds silently.

Note that the definition of :math:`\mathtt{noise\_tol}` makes
:math:`\mathtt{proj\_tol}` a hard ceiling.  Setting :math:`\mathtt{proj\_tol}`
to zero therefore converts every violation into an error, including one caused
by rounding, which is the strictest available setting.

Users supply :math:`\mathtt{proj\_tol}` to |ibcdfo| methods or accept default
values if provided.  Please refer to each method's documentation for specific
details.
