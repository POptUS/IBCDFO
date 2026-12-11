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

|pounders| also accepts a batched **Ffun** that evaluates multiple points at once;
 see the :ref:`pounders_section` section for more details.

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
