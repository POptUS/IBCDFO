import unittest
import warnings

import numpy as np
from ibcdfo.util.snap_to_bounds import snap_to_bounds

LOW = np.array([-1.0, -1.0, -1.0])
UPP = np.array([1.0, 1.0, 1.0])
SNAP_TOL = 1.0e-6


class TestSnapToBounds(unittest.TestCase):
    def snap_quietly(self, x, Low=LOW, Upp=UPP, snap_tol=SNAP_TOL):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            return snap_to_bounds(x, Low, Upp, snap_tol)

    def test_feasible_point_is_unchanged(self):
        x = np.array([-1.0, 0.25, 1.0])
        y, ok, _ = self.snap_quietly(x)
        self.assertTrue(ok)
        self.assertTrue(np.array_equal(y, x))

    def test_noise_is_snapped_silently(self):
        x = np.array([-1.0 - 1.0e-15, 0.0, 1.0 + 1.0e-15])
        y, ok, _ = self.snap_quietly(x)
        self.assertTrue(ok)
        self.assertTrue(np.array_equal(y, np.array([-1.0, 0.0, 1.0])))

    def test_noise_scales_with_x(self):
        # At |x| = 1e10 the noise floor is 1e3 * eps * 1e10 = 2.2e-3, so a
        # violation of 2e-3 is rounding-sized and snaps silently, provided
        # snap_tol leaves room for it.
        Upp = np.full(3, 1.0e10)
        x = np.array([0.0, 0.0, 1.0e10 + 2.0e-3])
        y, ok, _ = self.snap_quietly(x, -Upp, Upp, snap_tol=1.0e-2)
        self.assertTrue(ok)
        self.assertTrue(np.array_equal(y, np.array([0.0, 0.0, 1.0e10])))

    def test_snap_tol_caps_the_noise_floor(self):
        # The same point and bounds, but with the default snap_tol, which is
        # below the noise floor. snap_tol wins: the point is refused rather
        # than snapped silently.
        Upp = np.full(3, 1.0e10)
        x = np.array([0.0, 0.0, 1.0e10 + 2.0e-3])
        y, ok, viol = self.snap_quietly(x, -Upp, Upp)
        self.assertFalse(ok)
        self.assertTrue(np.array_equal(y, x))
        # The violation is above snap_tol but below the unclamped noise floor
        self.assertGreater(viol, SNAP_TOL)
        self.assertLess(viol, 1.0e3 * np.finfo(float).eps * 1.0e10)

    def test_zero_snap_tol_refuses_even_one_ulp(self):
        x = np.array([0.0, 0.0, np.nextafter(1.0, np.inf)])
        y, ok, _ = self.snap_quietly(x, snap_tol=0.0)
        self.assertFalse(ok)
        self.assertTrue(np.array_equal(y, x))

    def test_violation_within_snap_tol_warns_and_snaps(self):
        x = np.array([0.0, -1.0 - 1.0e-10, 1.0 + 1.0e-10])
        with self.assertWarns(UserWarning):
            y, ok, viol = snap_to_bounds(x, LOW, UPP, SNAP_TOL)
        self.assertTrue(ok)
        self.assertAlmostEqual(viol, 1.0e-10, delta=1.0e-15)
        self.assertTrue(np.array_equal(y, np.array([0.0, -1.0, 1.0])))

    def test_violation_beyond_snap_tol_is_not_ok(self):
        for x in [np.array([0.0, 0.0, 1.1]), np.array([-1.1, 0.0, 0.0])]:
            y, ok, viol = snap_to_bounds(x, LOW, UPP, SNAP_TOL)
            self.assertFalse(ok)
            self.assertTrue(np.array_equal(y, x))
            self.assertAlmostEqual(viol, 0.1, delta=1.0e-15)

    def test_nan_and_inf_are_not_ok(self):
        Low = np.full(3, -np.inf)
        Upp = np.full(3, np.inf)
        for x in [np.array([0.0, np.nan, 0.0]), np.array([0.0, np.inf, 0.0]), np.array([-np.inf, 0.0, 0.0])]:
            _, ok, viol = snap_to_bounds(x, Low, Upp, SNAP_TOL)
            self.assertFalse(ok)
            self.assertTrue(np.isnan(viol))

    def test_infinite_bounds_are_never_violated(self):
        x = np.array([-1.0e300, 0.0, 1.0e300])
        y, ok, _ = self.snap_quietly(x, np.full(3, -np.inf), np.full(3, np.inf))
        self.assertTrue(ok)
        self.assertTrue(np.array_equal(y, x))

    def test_bad_inputs_assert(self):
        with self.assertRaises(AssertionError):
            snap_to_bounds(np.zeros(2), LOW, UPP, SNAP_TOL)
        with self.assertRaises(AssertionError):
            snap_to_bounds(np.zeros(3), LOW, UPP, -1.0)
        with self.assertRaises(AssertionError):
            snap_to_bounds([0.0, 0.0, 0.0], LOW, UPP, SNAP_TOL)
