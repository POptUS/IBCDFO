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

The methods differ by which :math:`h` functions they are compatible with and
their algorithmic approaches to solving these problems.

.. todo::
    * Explain what "interpolation-based" and "composite" mean?

Ffun
----
The vector-valued function :math:`\Ffun` is a ...  The programmatic
implementation of this function, which must be passed to methods so that they
can evaluate the simulation at different points, is referred to as **Ffun**.

.. todo::
    Explain serial vs. batched here?

In Python, this must be a function of the form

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

In |matlab|, this must be a function of the form

.. code:: matlab

    function [F] = myFfun(x)
        % Parameters:
        %     x: n x 1 vector
        % Returns:
        %     F: m x 1 vector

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

For a given point :math:`\psp` the "snap-to" check will trigger a failure if the
point contains a ``NaN`` or a :math:`\pm\infty`.  If :math:`\psp` does not
violate the bounds, then :math:`\psp` is accepted without change.

Otherwise, let ``viol`` :math:`> 0` be the largest violation of the bounds and
``snap_tol`` be a user-provided non-negative tolerance.  Define

.. math::
    0 \le \mathtt{noise\_tol} = \min\left(\mathtt{snap\_tol},\;
        10^3 \varepsilon \max(1, \norm{\psp}_\infty)\right) \le
        \mathtt{snap\_tol}.

The outcomes of the "snap-to" correction are

* ``viol`` :math:`>` ``snap_tol`` :math:`\ge 0` - an error is raised regardless
  of the magnitude of :math:`\psp`.
* :math:`0 <` ``noise_tol`` :math:`\le` ``viol`` :math:`\leq` ``snap_tol`` -- the point is
  snapped onto the bounds and a warning is issued
* :math:`0 <` ``viol`` :math:`<` ``noise_tol`` -- the violation is the size of rounding
  error and the point is snapped onto the bounds silently

Note that the definition of ``noise_tol`` makes ``snap_tol`` a hard ceiling.
Setting ``snap_tol`` to zero therefore refuses every violation, including one
caused by rounding, which is the strictest available setting.

Users supply ``snap_tol`` to |ibcdfo| methods (or accept default values if
provided).  They are responsible for assessing if snap-to warnings are
acceptable and must decide how to proceed if a point could not be snapped.
