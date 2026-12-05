"""
Test that a point MSP cannot place within [Low, Upp] ends the run with flag
-7 rather than an error, that the points evaluated before the refusal are
returned, and that Options["snap_tol"] reaches snap_to_bounds.

A refusal is forced by displacing one requested point past the upper bound.
snap_to_bounds itself is not mocked, so the tier it picks and the warning it
issues are the real ones.
"""

import contextlib
import io
import unittest
import warnings
from unittest import mock

import ibcdfo
import ibcdfo.manifold_sampling.call_user_scripts as cus
import numpy as np

N = 3
X0 = np.array([10.0, 20.0, 30.0])
LOW = np.zeros(N)
UPP = 50.0 * np.ones(N)
NF_MAX = 30

# Calls 1 to N come from the geometry loop in update_models; later calls are
# the trust-region step taken in manifold_sampling_primal itself.
IN_UPDATE_MODELS = 1
IN_THE_STEP = N + 1


class TestManifoldSamplingSnapToBounds(unittest.TestCase):
    def setUp(self):
        self.hfun = ibcdfo.manifold_sampling.h_pw_maximum_squared
        self.Ffun = lambda x: np.copy(x)
        self.real_snap = cus.snap_to_bounds
        self.snap_tols = []
        self.printed = ""
        self.warned = []

    def run_msp(self, Options=None, displace_call=None, displace_by=0.0):
        """
        Run MSP, replacing the point requested on call displace_call with one
        that sits displace_by above the upper bound. The snap_tol values
        snap_to_bounds was given, the output, and the warnings raised are left
        in self.snap_tols, self.printed, and self.warned, each replaced rather
        than appended to, so that a test may call this more than once.
        """
        self.snap_tols = []

        def displacing(x, Low, Upp, snap_tol):
            self.snap_tols.append(snap_tol)
            if len(self.snap_tols) == displace_call:
                x = Upp + displace_by
            return self.real_snap(x, Low, Upp, snap_tol)

        out = io.StringIO()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with mock.patch.object(cus, "snap_to_bounds", side_effect=displacing):
                with contextlib.redirect_stdout(out):
                    X, F, hF, _, flag = ibcdfo.run_MSP(self.hfun, self.Ffun, X0, LOW, UPP, NF_MAX, Options)
        self.printed = out.getvalue()
        self.warned = [str(w.message) for w in caught]
        return X, F, hF, flag

    def assert_history_is(self, X, F, hF, nf):
        # call_user_scripts advances nf once per accepted point, so refusing
        # the kth point leaves k rows: x0 and the k - 1 that were accepted
        self.assertEqual(X.shape, (nf, N))
        self.assertEqual(F.shape[0], nf)
        self.assertEqual(len(hF), nf)
        self.assertTrue(np.all(X >= LOW) and np.all(X <= UPP))

    def test_refusal_in_update_models_gives_minus_7(self):
        X, F, hF, flag = self.run_msp({"printf": 0}, IN_UPDATE_MODELS, 1.0)
        self.assertEqual(flag, -7)
        self.assert_history_is(X, F, hF, IN_UPDATE_MODELS)
        self.assertTrue(np.array_equal(X[0], X0))

    def test_refusal_in_the_step_gives_minus_7(self):
        X, F, hF, flag = self.run_msp({"printf": 0}, IN_THE_STEP, 1.0)
        self.assertEqual(flag, -7)
        self.assert_history_is(X, F, hF, IN_THE_STEP)

    def test_refused_point_is_not_evaluated_or_stored(self):
        X = self.run_msp({"printf": 0}, IN_THE_STEP, 1.0)[0]
        self.assertFalse(np.any(np.all(np.isclose(X, UPP + 1.0), axis=1)))

    def test_refusal_warns_and_reports_the_exit(self):
        self.run_msp(None, IN_THE_STEP, 1.0)
        self.assertTrue(any("not snapping it" in w for w in self.warned))
        self.assertIn("could not be placed within [Low, Upp]", self.printed)

    def test_printf_zero_stays_silent_on_a_refusal(self):
        self.run_msp({"printf": 0}, IN_THE_STEP, 1.0)
        self.assertEqual(self.printed, "")

    def test_snap_tol_option_reaches_snap_to_bounds(self):
        self.run_msp({"printf": 0, "snap_tol": 1.0e-4})
        self.assertTrue(len(self.snap_tols) > 0)
        self.assertTrue(all(t == 1.0e-4 for t in self.snap_tols))

    def test_snap_tol_decides_between_snapping_and_refusing(self):
        # A violation of 1e-5 is above the default snap_tol, so the run ends
        flag = self.run_msp({"printf": 0}, IN_THE_STEP, 1.0e-5)[3]
        self.assertEqual(flag, -7)
        self.assertTrue(any("not snapping it" in w for w in self.warned))

        # The same violation under a larger snap_tol is warned about, snapped,
        # and the run carries on to a normal termination
        flag = self.run_msp({"printf": 0, "snap_tol": 1.0e-4}, IN_THE_STEP, 1.0e-5)[3]
        self.assertNotEqual(flag, -7)
        self.assertTrue(any("snapping it onto the bounds" in w for w in self.warned))

    def test_zero_snap_tol_refuses_a_rounding_sized_violation(self):
        displaced = np.finfo(float).eps * UPP[0]
        flag = self.run_msp({"printf": 0, "snap_tol": 0.0}, IN_THE_STEP, displaced)[3]
        self.assertEqual(flag, -7)

    def test_normal_bounded_run_never_warns(self):
        # Guards against the warn tier firing on points the method generates
        # itself, which are bound-feasible by construction
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            with contextlib.redirect_stdout(io.StringIO()):
                flag = ibcdfo.run_MSP(self.hfun, self.Ffun, X0, LOW, UPP, NF_MAX, {"printf": 0})[4]
        self.assertNotEqual(flag, -7)

    def test_bad_snap_tol_is_rejected(self):
        for bad in [-1.0, np.nan, np.inf, True, "small", np.array([1.0e-6, 1.0e-6])]:
            with self.assertRaisesRegex(ValueError, "snap_tol must be a nonnegative finite real"):
                ibcdfo.run_MSP(self.hfun, self.Ffun, X0, LOW, UPP, NF_MAX, {"snap_tol": bad})
