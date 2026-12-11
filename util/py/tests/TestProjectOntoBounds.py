import unittest

import numpy as np
from ibcdfo._util._project_onto_bounds import project_onto_bounds


class TestProjectOntoBounds(unittest.TestCase):
    def setUp(self):
        self.__EPS = np.finfo(float).eps
        self.__MSG_BAD_X = "Point is not a finite real array"
        self.__MSG_TOO_FAR = "A point violates its bounds by"
        self.__MSG_TOO_LARGE = "A point violates its bounds by"

        self.__LOW = np.array([-1.0, -1.0, -1.0])
        self.__UPP = np.array([1.0, 1.0, 1.0])
        self.__N = len(self.__LOW)
        self.__PROJ_TOL = 1.0e-6

        self.__MIN_THRESHOLD = 1.0e3 * self.__EPS

        # Confirm good inputs
        self.__X_IN = np.array([-1.0, 0.25, 1.0])
        x, msg = project_onto_bounds(self.__X_IN, self.__LOW, self.__UPP, self.__PROJ_TOL)
        self.assertTrue(msg is None)
        self.assertTrue(np.array_equal(x, self.__X_IN))

    def testBadX(self):
        bad = self.__X_IN.reshape((self.__N, 1))
        x, msg = project_onto_bounds(bad, self.__LOW, self.__UPP, self.__PROJ_TOL)
        self.assertTrue(x is None)
        self.assertEqual(msg, self.__MSG_BAD_X)

        bad = self.__X_IN.reshape((1, self.__N))
        x, msg = project_onto_bounds(bad, self.__LOW, self.__UPP, self.__PROJ_TOL)
        self.assertTrue(x is None)
        self.assertEqual(msg, self.__MSG_BAD_X)

        for i in range(len(self.__X_IN)):
            bad = self.__X_IN.copy()
            for each in [np.nan, np.inf, -np.inf]:
                bad[i] = each
                x, msg = project_onto_bounds(bad, self.__LOW, self.__UPP, self.__PROJ_TOL)
                self.assertTrue(x is None)
                self.assertEqual(msg, self.__MSG_BAD_X)

    def testBadBounds(self):
        # Low
        bad_low = (
            self.__LOW.reshape((self.__N, 1)),
            self.__LOW.reshape((1, self.__N)),
            np.full(self.__N - 1, -np.inf, float),
            np.full(self.__N + 1, -np.inf, float),
        )
        for bad in bad_low:
            with self.assertRaises(AssertionError):
                project_onto_bounds(self.__X_IN, bad, self.__UPP, self.__PROJ_TOL)

        # Upp
        bad_upp = (
            self.__UPP.reshape((self.__N, 1)),
            self.__UPP.reshape((1, self.__N)),
            np.full(self.__N - 1, np.inf, float),
            np.full(self.__N + 1, np.inf, float),
        )
        for bad in bad_upp:
            with self.assertRaises(AssertionError):
                project_onto_bounds(self.__X_IN, self.__LOW, bad, self.__PROJ_TOL)

        # Low vs Upp
        for i in range(self.__N):
            bad = self.__LOW.copy()
            bad[i] = self.__UPP[i] + self.__EPS
            with self.assertRaises(AssertionError):
                project_onto_bounds(self.__X_IN, bad, self.__UPP, self.__PROJ_TOL)

    def testBadProjTol(self):
        for bad in (-1.0, -np.finfo(float).smallest_normal, np.nan, np.inf, -np.inf, np.zeros(1)):
            with self.assertRaises(AssertionError):
                project_onto_bounds(self.__X_IN, self.__LOW, self.__UPP, bad)

    def testLowEqualsUpp(self):
        x, msg = project_onto_bounds(self.__X_IN, self.__LOW, self.__LOW, self.__PROJ_TOL)
        self.assertTrue(x is None)
        self.assertTrue(msg.startswith(self.__MSG_TOO_FAR))
        x, msg = project_onto_bounds(self.__LOW, self.__LOW, self.__LOW, self.__PROJ_TOL)
        self.assertTrue(np.array_equal(x, self.__LOW))
        self.assertTrue(msg is None)

        x, msg = project_onto_bounds(self.__X_IN, self.__UPP, self.__UPP, self.__PROJ_TOL)
        self.assertTrue(x is None)
        self.assertTrue(msg.startswith(self.__MSG_TOO_FAR))
        x, msg = project_onto_bounds(self.__UPP, self.__UPP, self.__UPP, self.__PROJ_TOL)
        self.assertTrue(np.array_equal(x, self.__UPP))
        self.assertTrue(msg is None)

    def testInfiniteRegion(self):
        NO_PROJECTION = 0.0
        LOW = np.full(self.__N, -np.inf, float)
        UPP = np.full(self.__N, np.inf, float)
        COORDINATES = np.finfo(float).min * np.linspace(-1.0, 1.0, 25)

        self.assertEqual(np.min(COORDINATES), np.finfo(float).min)
        self.assertEqual(np.max(COORDINATES), np.finfo(float).max)

        X_1, X_2, X_3 = np.meshgrid(COORDINATES, COORDINATES, COORDINATES)
        for x in zip(X_1.ravel(), X_2.ravel(), X_3.ravel()):
            x_proj, msg = project_onto_bounds(np.array(x), LOW, UPP, NO_PROJECTION)
            self.assertTrue(np.array_equal(x_proj, x))
            self.assertTrue(msg is None)

    def testIdentityInRegion(self):
        X_1, X_2, X_3 = np.meshgrid(
            np.linspace(self.__LOW[0], self.__UPP[0], 10),
            np.linspace(self.__LOW[1], self.__UPP[1], 10),
            np.linspace(self.__LOW[2], self.__UPP[2], 10)
        )
        for x in zip(X_1.ravel(), X_2.ravel(), X_3.ravel()):
            for proj_tol in np.linspace(0.0, 1.0, 50):
                x_proj, msg = project_onto_bounds(np.array(x), self.__LOW, self.__UPP, proj_tol)
                self.assertTrue(np.array_equal(x_proj, x))
                self.assertTrue(msg is None)

    def testZeroTolerance(self):
        ZERO_TOL = 0.0
        MSG_END = "> proj_tol = 0"

        # Just check that one bad component is sufficient for error
        for n in range(1, 100):
            bad = self.__X_IN.copy()
            for i in range(self.__N):
                bad[i] = self.__LOW[i] * (1.0 + n * self.__EPS)
                self.assertTrue(bad[i] < self.__LOW[i])
                x, msg = project_onto_bounds(bad, self.__LOW, self.__UPP, ZERO_TOL)
                self.assertTrue(x is None)
                self.assertTrue(msg.startswith(self.__MSG_TOO_LARGE))
                self.assertTrue(msg.endswith(MSG_END))

                bad[i] = self.__UPP[i] * (1.0 + n * self.__EPS)
                self.assertTrue(bad[i] > self.__UPP[i])
                x, msg = project_onto_bounds(bad, self.__LOW, self.__UPP, ZERO_TOL)
                self.assertTrue(x is None)
                self.assertTrue(msg.startswith(self.__MSG_TOO_LARGE))
                self.assertTrue(msg.endswith(MSG_END))

    def testSilentProjection(self):
        # silent_tol is set by ||x||_inf:
        #
        # |Low - delta_x| >= 1 with Low < 0 and 0 < delta_x < silent_tol <= proj_tol
        i = 0
        x = self.__X_IN.copy()
        expected = self.__X_IN.copy()
        expected[i] = self.__LOW[i]

        silent_tol_all = np.linspace(
            1.0e3 * self.__EPS * np.fabs(self.__LOW[i]),
            1.0e3 * self.__EPS * (1.0 + np.fabs(self.__LOW[i])),
            12)
        for silent_tol in silent_tol_all[1:-1]:
            delta_x_max = 1.0e3 * self.__EPS / (1.0 - 1.0e3 * self.__EPS) * np.fabs(self.__LOW[i])
            self.assertTrue(0.0 < delta_x_max < silent_tol)

            delta_x_all = np.linspace(0.0, delta_x_max, 10)
            for delta_x in delta_x_all[1:]:
                x[i] = self.__LOW[i] - delta_x
                self.assertTrue(x[i] < self.__LOW[i])
                self.assertTrue(np.fabs(x[i]) >= 1.0)

                for proj_tol in np.linspace(silent_tol, 10.0*silent_tol, 10):
                    x_proj, msg = project_onto_bounds(x, self.__LOW, self.__UPP, proj_tol)
                    self.assertTrue(msg is None)
                    self.assertTrue(np.array_equal(x_proj, expected))

    def _test_noise_floor_scales_with_x(self):
        # At |x| = 1e10 the noise floor is 1e3 * eps * 1e10 = 2.2e-3, so a
        # violation of 2e-3 is the size of rounding error and is snapped
        # silently so long as proj_tol leaves room for it.
        Upp = np.full(3, 1.0e10)
        x = np.array([0.0, 0.0, 1.0e10 + 2.0e-3])
        y, ok = self.project_quietly(x, -Upp, Upp, proj_tol=1.0e-2)
        self.assertTrue(ok)
        self.assertTrue(np.array_equal(y, np.array([0.0, 0.0, 1.0e10])))

    def _test_violation_equal_to_noise_tol_is_silent(self):
        # A violation exactly equal to noise_tol is still rounding error, so it
        # is snapped without a warning.  project_quietly turns any warning into an
        # error, so this fails if the comparison ever becomes >=.
        noise_tol = 1.0e3 * np.finfo(float).eps
        x = np.array([0.0, 0.0, noise_tol])
        Upp = np.zeros(3)
        y, ok = self.project_quietly(x, LOW, Upp, PROJ_TOL)
        self.assertTrue(ok)
        self.assertTrue(np.array_equal(y, np.zeros(3)))

    def _test_proj_tol_caps_the_noise_floor(self):
        # The same point and bounds as above, but with a proj_tol below the
        # noise floor.  proj_tol wins and the point is refused rather than
        # snapped silently.
        Upp = np.full(3, 1.0e10)
        x = np.array([0.0, 0.0, 1.0e10 + 2.0e-3])
        with self.assertWarns(UserWarning):
            y, ok = project_onto_bounds(x, -Upp, Upp, PROJ_TOL)
        self.assertFalse(ok)
        self.assertTrue(np.array_equal(y, x))

    def _test_violation_within_proj_tol_warns_and_snaps(self):
        x = np.array([0.0, -1.0 - 1.0e-10, 1.0 + 1.0e-10])
        with self.assertWarns(UserWarning):
            y, ok = project_onto_bounds(x, LOW, UPP, PROJ_TOL)
        self.assertTrue(ok)
        self.assertTrue(np.array_equal(y, np.array([0.0, -1.0, 1.0])))

    def _test_violation_equal_to_proj_tol_is_snapped(self):
        # The violation is exactly proj_tol here, which is snapped.
        Upp = np.array([0.0, 0.0, 0.0])
        x = np.array([0.0, 0.0, PROJ_TOL])
        with self.assertWarns(UserWarning):
            y, ok = project_onto_bounds(x, LOW, Upp, PROJ_TOL)
        self.assertTrue(ok)
        self.assertTrue(np.array_equal(y, np.zeros(3)))

    def _test_violation_beyond_proj_tol_is_refused(self):
        for x in [np.array([0.0, 0.0, 1.1]), np.array([-1.1, 0.0, 0.0])]:
            with self.assertWarnsRegex(UserWarning, "Not snapping it"):
                y, ok = project_onto_bounds(x, LOW, UPP, PROJ_TOL)
            self.assertFalse(ok)
            self.assertTrue(np.array_equal(y, x))
