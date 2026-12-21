"""
Tests how manifold sampling behaves when the linear program inside
minimize_affine_envelope fails.

The LP failure is forced by replacing scipy's linprog (as imported by
minimize_affine_envelope) with a stub. That keeps the tests deterministic: they
check the failure *policy* and do not depend on finding an LP that some solver
version happens to fail on.

Policy tested here: if linprog fails, even after the rescaled retry,
minimize_affine_envelope reports failure and run_MSP exits with flag -2
without spending further evaluations.

The MATLAB counterpart is manifold_sampling/m/tests/test_manifold_sampling_lp_failure.m.
"""

import importlib
import unittest
from unittest import mock

import ibcdfo
import numpy as np
from scipy.optimize import OptimizeResult
from scipy.optimize import linprog as real_linprog

# ibcdfo.manifold_sampling.minimize_affine_envelope is the function, which
# shadows the module of the same name, so fetch the module explicitly.
mae_module = importlib.import_module("ibcdfo.manifold_sampling.minimize_affine_envelope")

# Must support both res.success and res["success"]; OptimizeResult does.
FAILED_LP = OptimizeResult(success=False, status=4, message="forced failure")


def envelope_args(f=0.0, H=None, delta=1.0):
    """A small, well-posed subproblem (n = 2 variables, p = 2 generators)."""
    n = 2
    f_bar = np.array([0.1, 0.2])
    beta = 0.0
    G_k = np.array([[1.0, -1.0], [0.0, 0.5]])
    H = np.eye(n) if H is None else H
    Lows = -delta * np.ones(n)
    Upps = delta * np.ones(n)
    H_k = np.zeros((2, n + 1, n + 1))
    return (f, f_bar, beta, G_k, H, delta, Lows, Upps, H_k, "linprog", None)


class TestMinimizeAffineEnvelopeFailure(unittest.TestCase):
    def test_unforced_solve_reports_success(self):
        # Guards the tests below: the problem is solvable, so a failure flag
        # there is due to the stub and not to a bad test problem.
        *_, lp_fail_flag = mae_module.minimize_affine_envelope(*envelope_args())
        self.assertFalse(lp_fail_flag)

    def test_failed_lp_returns_failure_flag(self):
        with mock.patch.object(mae_module, "linprog", return_value=FAILED_LP) as stub:
            with mock.patch("builtins.print"):  # the function prints its errors
                *_, lp_fail_flag = mae_module.minimize_affine_envelope(*envelope_args())
        self.assertTrue(lp_fail_flag)
        # The original solve and the rescaled retry were both attempted.
        self.assertEqual(stub.call_count, 2)

    def test_rescaled_retry_can_recover(self):
        # First solve fails, the rescaled retry is a real solve and succeeds.
        # Note that the retry runs after *any* failed solve here; the MATLAB
        # version only retries if linprog throws.
        calls = []

        def fail_once(*args, **kwargs):
            calls.append(1)
            if len(calls) == 1:
                return FAILED_LP
            return real_linprog(*args, **kwargs)

        with mock.patch.object(mae_module, "linprog", side_effect=fail_once):
            with mock.patch("builtins.print"):
                *_, lp_fail_flag = mae_module.minimize_affine_envelope(*envelope_args())
        self.assertEqual(len(calls), 2)
        self.assertFalse(lp_fail_flag)


class TestRescaledRetryDuals(unittest.TestCase):
    # Under the rescaled retry the constraint matrix is divided by
    # normA = norm(G_k). The multipliers on the constraints (which sum to 1)
    # are unchanged by this, but the bound multipliers must be multiplied by
    # normA to be multipliers for the original problem; the MATLAB version does
    # this and the Python version does not.
    #
    # The check below is not tied to either implementation: when the retry and
    # the direct solve end with the same active set, both must report the same
    # stationarity measure chi. In this problem (verified by hand) one bound is
    # active and the active set agrees, and a scale-sensitive |bound| < 1 is used
    # since with |bound| == 1 the error cancels out of chi.
    #
    # Remove the expectedFailure marker when the Python version is fixed.
    @unittest.expectedFailure
    def test_chi_from_rescaled_retry_matches_direct_solve(self):
        # f is chosen so that there is a descent direction (tau < 0), H = 0 as
        # in the chi computation in manifold_sampling_primal, and delta = 0.5.
        args = envelope_args(f=1.0, H=np.zeros((2, 2)), delta=0.5)

        with mock.patch("builtins.print"):
            direct = mae_module.minimize_affine_envelope(*args)
        chi_direct = direct[2]
        self.assertFalse(direct[-1])
        self.assertGreater(chi_direct, 0.5)  # guards against a vacuous problem

        calls = []

        def fail_once(*a, **k):
            calls.append(1)
            return FAILED_LP if len(calls) == 1 else real_linprog(*a, **k)

        with mock.patch.object(mae_module, "linprog", side_effect=fail_once):
            with mock.patch("builtins.print"):
                retry = mae_module.minimize_affine_envelope(*args)

        self.assertEqual(len(calls), 2, "the rescaled retry was not exercised")
        self.assertFalse(retry[-1])
        self.assertAlmostEqual(retry[2], chi_direct, places=10)


class TestMSPExitsOnLPFailure(unittest.TestCase):
    def test_run_msp_returns_flag_minus_2_without_further_evaluations(self):
        n_evals = []
        evals_at_first_lp = []

        def Ffun(x):
            n_evals.append(1)
            return np.array([x[0] ** 2 + x[1] ** 2, (x[0] - 1) ** 2 + x[1] ** 2])

        def failing_linprog(*args, **kwargs):
            if not evals_at_first_lp:
                evals_at_first_lp.append(len(n_evals))
            return FAILED_LP

        x0 = np.array([2.0, 2.0])
        Low = -np.inf * np.ones(2)
        Upp = np.inf * np.ones(2)

        with mock.patch.object(mae_module, "linprog", side_effect=failing_linprog):
            with mock.patch("builtins.print"):
                X, F, hF, xk_in, flag = ibcdfo.run_MSP(ibcdfo.manifold_sampling.h_pw_maximum, Ffun, x0, Low, Upp, 50)

        self.assertEqual(flag, -2)
        self.assertTrue(evals_at_first_lp, "the subproblem was never solved")
        # No evaluation was spent after the subproblem failed (for example,
        # re-evaluating the current center with a zero step).
        self.assertEqual(len(n_evals), evals_at_first_lp[0])


if __name__ == "__main__":
    unittest.main()
