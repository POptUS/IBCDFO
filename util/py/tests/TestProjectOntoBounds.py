import unittest
import warnings

import numpy as np
from ibcdfo._util._project_onto_bounds import project_onto_bounds

LOW = np.array([-1.0, -1.0, -1.0])
UPP = np.array([1.0, 1.0, 1.0])
PROJ_TOL = 1.0e-6


class TestProjectOntoBounds(unittest.TestCase):
    def project_quietly(self, x, Low=LOW, Upp=UPP, proj_tol=PROJ_TOL):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            return project_onto_bounds(x, Low, Upp, proj_tol)

    def test_feasible_point_is_unchanged(self):
        x = np.array([-1.0, 0.25, 1.0])
        y, ok = self.project_quietly(x)
        self.assertTrue(ok)
        self.assertTrue(np.array_equal(y, x))

    def test_noise_is_snapped_silently(self):
        x = np.array([-1.0 - 1.0e-15, 0.0, 1.0 + 1.0e-15])
        y, ok = self.project_quietly(x)
        self.assertTrue(ok)
        self.assertTrue(np.array_equal(y, np.array([-1.0, 0.0, 1.0])))

    def test_noise_floor_scales_with_x(self):
        # At |x| = 1e10 the noise floor is 1e3 * eps * 1e10 = 2.2e-3, so a
        # violation of 2e-3 is the size of rounding error and is snapped
        # silently so long as proj_tol leaves room for it.
        Upp = np.full(3, 1.0e10)
        x = np.array([0.0, 0.0, 1.0e10 + 2.0e-3])
        y, ok = self.project_quietly(x, -Upp, Upp, proj_tol=1.0e-2)
        self.assertTrue(ok)
        self.assertTrue(np.array_equal(y, np.array([0.0, 0.0, 1.0e10])))

    def test_violation_equal_to_noise_tol_is_silent(self):
        # A violation exactly equal to noise_tol is still rounding error, so it
        # is snapped without a warning.  project_quietly turns any warning into an
        # error, so this fails if the comparison ever becomes >=.
        noise_tol = 1.0e3 * np.finfo(float).eps
        x = np.array([0.0, 0.0, noise_tol])
        Upp = np.zeros(3)
        y, ok = self.project_quietly(x, LOW, Upp, PROJ_TOL)
        self.assertTrue(ok)
        self.assertTrue(np.array_equal(y, np.zeros(3)))

    def test_proj_tol_caps_the_noise_floor(self):
        # The same point and bounds as above, but with a proj_tol below the
        # noise floor.  proj_tol wins and the point is refused rather than
        # snapped silently.
        Upp = np.full(3, 1.0e10)
        x = np.array([0.0, 0.0, 1.0e10 + 2.0e-3])
        with self.assertWarns(UserWarning):
            y, ok = project_onto_bounds(x, -Upp, Upp, PROJ_TOL)
        self.assertFalse(ok)
        self.assertTrue(np.array_equal(y, x))

    def test_zero_proj_tol_refuses_one_ulp(self):
        x = np.array([0.0, 0.0, np.nextafter(1.0, np.inf)])
        with self.assertWarns(UserWarning):
            y, ok = project_onto_bounds(x, LOW, UPP, 0.0)
        self.assertFalse(ok)
        self.assertTrue(np.array_equal(y, x))

    def test_violation_within_proj_tol_warns_and_snaps(self):
        x = np.array([0.0, -1.0 - 1.0e-10, 1.0 + 1.0e-10])
        with self.assertWarns(UserWarning):
            y, ok = project_onto_bounds(x, LOW, UPP, PROJ_TOL)
        self.assertTrue(ok)
        self.assertTrue(np.array_equal(y, np.array([0.0, -1.0, 1.0])))

    def test_violation_equal_to_proj_tol_is_snapped(self):
        # The violation is exactly proj_tol here, which is snapped.
        Upp = np.array([0.0, 0.0, 0.0])
        x = np.array([0.0, 0.0, PROJ_TOL])
        with self.assertWarns(UserWarning):
            y, ok = project_onto_bounds(x, LOW, Upp, PROJ_TOL)
        self.assertTrue(ok)
        self.assertTrue(np.array_equal(y, np.zeros(3)))

    def test_violation_beyond_proj_tol_is_refused(self):
        for x in [np.array([0.0, 0.0, 1.1]), np.array([-1.1, 0.0, 0.0])]:
            with self.assertWarnsRegex(UserWarning, "Not snapping it"):
                y, ok = project_onto_bounds(x, LOW, UPP, PROJ_TOL)
            self.assertFalse(ok)
            self.assertTrue(np.array_equal(y, x))

    def test_nan_and_inf_are_refused(self):
        Low = np.full(3, -np.inf)
        Upp = np.full(3, np.inf)
        for x in [np.array([0.0, np.nan, 0.0]), np.array([0.0, np.inf, 0.0]), np.array([-np.inf, 0.0, 0.0])]:
            with self.assertWarnsRegex(UserWarning, "NaN or"):
                y, ok = project_onto_bounds(x, Low, Upp, PROJ_TOL)
            self.assertFalse(ok)
            self.assertTrue(np.array_equal(y, x, equal_nan=True))

    def test_infinite_bounds_are_never_violated(self):
        x = np.array([-1.0e300, 0.0, 1.0e300])
        y, ok = self.project_quietly(x, np.full(3, -np.inf), np.full(3, np.inf))
        self.assertTrue(ok)
        self.assertTrue(np.array_equal(y, x))

    def test_bad_inputs_assert(self):
        # Only 1D arrays, matching the 1-by-n contract asserted by the MATLAB
        # implementation
        with self.assertRaises(AssertionError):
            project_onto_bounds(np.zeros((3, 1)), LOW.reshape(3, 1), UPP.reshape(3, 1), PROJ_TOL)
        with self.assertRaises(AssertionError):
            project_onto_bounds(np.zeros(2), LOW, UPP, PROJ_TOL)
        with self.assertRaises(AssertionError):
            project_onto_bounds(np.zeros(3), LOW, UPP, -1.0)
        with self.assertRaises(AssertionError):
            project_onto_bounds(np.zeros(3), LOW, UPP, np.zeros(1))
        with self.assertRaises(AssertionError):
            project_onto_bounds([0.0, 0.0, 0.0], LOW, UPP, PROJ_TOL)
