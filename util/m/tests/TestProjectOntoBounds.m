% From MATLAB and the directory containing this file, execute
%     >> runtests
%
% If you would like to run this from a different folder that includes these
% tests as a subfolder, then from that folder execute
%     >> runtests("IncludeSubfolders", true)
%
% To execute the test suite with coverage enabled and to generate an HTML-format
% coverage report, execute from /path/to/IBCDFO/util/m
%     >> runtests("IncludeSubfolders", true, "ReportCoverageFor", pwd)
%

classdef TestProjectOntoBounds < matlab.unittest.TestCase
    properties (Constant)
        WARNING_ID = 'IBCDFO:projectOntoBounds'
        LOW = [-1.0, -1.0, -1.0]
        UPP = [1.0, 1.0, 1.0]
        PROJ_TOL = 1e-6
    end

    properties
        oldpath
        oldwarn
    end

    methods (TestMethodSetup)

        function setUp(testCase)
            [here_path, ~, ~] = fileparts(mfilename('fullpath'));
            testCase.oldpath = addpath(fullfile(here_path, '..'));
            % Enable only the warning under test and remember the prior state
            % so that teardown can restore it.
            testCase.oldwarn = warning('on', testCase.WARNING_ID);
        end

    end

    methods (TestMethodTeardown)

        function tearDown(testCase)
            warning(testCase.oldwarn);
            path(testCase.oldpath);
        end

    end

    methods (Test)

        function testFeasiblePointIsUnchanged(testCase)
            x = [-1.0, 0.25, 1.0];
            [y, ok] = testCase.verifyWarningFree(@() project_onto_bounds(x, testCase.LOW, testCase.UPP, testCase.PROJ_TOL));
            testCase.verifyTrue(ok);
            testCase.verifyEqual(y, x);
        end

        function testNoiseIsProjectedSilently(testCase)
            x = [-1.0 - 1e-15, 0.0, 1.0 + 1e-15];
            [y, ok] = testCase.verifyWarningFree(@() project_onto_bounds(x, testCase.LOW, testCase.UPP, testCase.PROJ_TOL));
            testCase.verifyTrue(ok);
            testCase.verifyEqual(y, [-1.0, 0.0, 1.0]);
        end

        function testNoiseFloorScalesWithX(testCase)
            % At |x| = 1e10 the noise floor is 1e3 * eps * 1e10 = 2.2e-3, so a
            % violation of 2e-3 is the size of rounding error and is snapped
            % silently so long as proj_tol leaves room for it.
            Upp = 1e10 * ones(1, 3);
            x = [0.0, 0.0, 1e10 + 2e-3];
            [y, ok] = testCase.verifyWarningFree(@() project_onto_bounds(x, -Upp, Upp, 1e-2));
            testCase.verifyTrue(ok);
            testCase.verifyEqual(y, [0.0, 0.0, 1e10]);
        end

        function testViolationEqualToNoiseTolIsSilent(testCase)
            % A violation exactly equal to noise_tol is still rounding error, so it
            % is snapped without a warning.  verifyWarningFree fails on any warning,
            % so this fails if the comparison ever becomes >=.
            noise_tol = 1e3 * eps;
            x = [0.0, 0.0, noise_tol];
            Upp = zeros(1, 3);
            [y, ok] = testCase.verifyWarningFree(@() project_onto_bounds(x, testCase.LOW, Upp, testCase.PROJ_TOL));
            testCase.verifyTrue(ok);
            testCase.verifyEqual(y, zeros(1, 3));
        end

        function testProjTolCapsTheNoiseFloor(testCase)
            % The same point and bounds as above, but with a proj_tol below the
            % noise floor.  proj_tol wins and the point is refused rather than
            % snapped silently.
            Upp = 1e10 * ones(1, 3);
            x = [0.0, 0.0, 1e10 + 2e-3];
            [y, ok] = testCase.verifyWarning(@() project_onto_bounds(x, -Upp, Upp, testCase.PROJ_TOL), testCase.WARNING_ID);
            testCase.verifyFalse(ok);
            testCase.verifyEqual(y, x);
        end

        function testZeroProjTolRefusesOneUlp(testCase)
            x = [0.0, 0.0, 1.0 + eps(1.0)];
            [y, ok] = testCase.verifyWarning(@() project_onto_bounds(x, testCase.LOW, testCase.UPP, 0.0), testCase.WARNING_ID);
            testCase.verifyFalse(ok);
            testCase.verifyEqual(y, x);
        end

        function testViolationWithinProjTolWarnsAndProjects(testCase)
            x = [0.0, -1.0 - 1e-10, 1.0 + 1e-10];
            [y, ok] = testCase.verifyWarning(@() project_onto_bounds(x, testCase.LOW, testCase.UPP, testCase.PROJ_TOL), testCase.WARNING_ID);
            testCase.verifyTrue(ok);
            testCase.verifyEqual(y, [0.0, -1.0, 1.0]);
        end

        function testViolationEqualToProjTolIsSnapped(testCase)
            % The violation is exactly proj_tol here, which is snapped.
            Upp = [0.0, 0.0, 0.0];
            x = [0.0, 0.0, testCase.PROJ_TOL];
            [y, ok] = testCase.verifyWarning(@() project_onto_bounds(x, testCase.LOW, Upp, testCase.PROJ_TOL), testCase.WARNING_ID);
            testCase.verifyTrue(ok);
            testCase.verifyEqual(y, [0.0, 0.0, 0.0]);
        end

        function testViolationBeyondProjTolIsRefused(testCase)
            bad = {[0.0, 0.0, 1.1], [-1.1, 0.0, 0.0]};
            for i = 1:numel(bad)
                [y, ok] = testCase.verifyWarning(@() project_onto_bounds(bad{i}, testCase.LOW, testCase.UPP, testCase.PROJ_TOL), testCase.WARNING_ID);
                testCase.verifyFalse(ok);
                testCase.verifyEqual(y, bad{i});
            end
        end

        function testNanAndInfAreRefused(testCase)
            Low = -inf(1, 3);
            Upp = inf(1, 3);
            bad = {[0.0, NaN, 0.0], [0.0, inf, 0.0], [-inf, 0.0, 0.0]};
            for i = 1:numel(bad)
                [y, ok] = testCase.verifyWarning(@() project_onto_bounds(bad{i}, Low, Upp, testCase.PROJ_TOL), testCase.WARNING_ID);
                testCase.verifyFalse(ok);
                testCase.verifyEqual(y, bad{i});
            end
        end

        function testInfiniteBoundsAreNeverViolated(testCase)
            x = [-1.0e300, 0.0, 1.0e300];
            [y, ok] = testCase.verifyWarningFree(@() project_onto_bounds(x, -inf(1, 3), inf(1, 3), testCase.PROJ_TOL));
            testCase.verifyTrue(ok);
            testCase.verifyEqual(y, x);
        end

        function testBadInputsError(testCase)
            % Columns are refused rather than mishandled silently.  max reduces
            % column-wise, so the violation would come back as a 1-by-2 row.
            testCase.verifyError(@() project_onto_bounds(zeros(3, 1), testCase.LOW', testCase.UPP', testCase.PROJ_TOL), ?MException);
            testCase.verifyError(@() project_onto_bounds([0.0, 0.0], testCase.LOW, testCase.UPP, testCase.PROJ_TOL), ?MException);
            testCase.verifyError(@() project_onto_bounds([0.0, 0.0, 0.0], testCase.LOW, testCase.UPP, -1.0), ?MException);
            testCase.verifyError(@() project_onto_bounds([0.0, 0.0, 0.0], testCase.LOW, testCase.UPP, [1.0, 1.0]), ?MException);
        end

    end
end
