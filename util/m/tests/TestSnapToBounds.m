% From MATLAB and the directory containing this file, execute
%     >> runtests
%
% If you would like to run this from a different folder that includes these
% tests as a subfolder, then from that folder execute
%     >> runtests("IncludeSubfolders", true)
%

classdef TestSnapToBounds < matlab.unittest.TestCase
    properties (Constant)
        WARNING_ID = 'IBCDFO:snapToBounds'
        LOW = [-1.0, -1.0, -1.0]
        UPP = [1.0, 1.0, 1.0]
        SNAP_TOL = 1e-6
    end

    properties
        oldpath
    end

    methods (TestMethodSetup)

        function setUp(testCase)
            warning("on");
            [here_path, ~, ~] = fileparts(mfilename('fullpath'));
            testCase.oldpath = addpath(fullfile(here_path, '..'));
        end

    end

    methods (TestMethodTeardown)

        function tearDown(testCase)
            path(testCase.oldpath);
        end

    end

    methods (Test)

        function testFeasiblePointIsUnchanged(testCase)
            x = [-1.0, 0.25, 1.0];
            [y, ok] = testCase.verifyWarningFree(@() snap_to_bounds(x, testCase.LOW, testCase.UPP, testCase.SNAP_TOL));
            testCase.verifyTrue(ok);
            testCase.verifyEqual(y, x);
        end

        function testNoiseIsSnappedSilently(testCase)
            x = [-1.0 - 1e-15, 0.0, 1.0 + 1e-15];
            [y, ok] = testCase.verifyWarningFree(@() snap_to_bounds(x, testCase.LOW, testCase.UPP, testCase.SNAP_TOL));
            testCase.verifyTrue(ok);
            testCase.verifyEqual(y, [-1.0, 0.0, 1.0]);
        end

        function testNoiseScalesWithX(testCase)
            Upp = 1e10 * ones(1, 3);
            x = [0.0, 0.0, 1e10 + eps(1e10)];
            [y, ok] = testCase.verifyWarningFree(@() snap_to_bounds(x, -Upp, Upp, testCase.SNAP_TOL));
            testCase.verifyTrue(ok);
            testCase.verifyEqual(y, [0.0, 0.0, 1e10]);
        end

        function testViolationWithinSnapTolWarnsAndSnaps(testCase)
            x = [0.0, -1.0 - 1e-10, 1.0 + 1e-10];
            [y, ok, viol] = testCase.verifyWarning(@() snap_to_bounds(x, testCase.LOW, testCase.UPP, testCase.SNAP_TOL), testCase.WARNING_ID);
            testCase.verifyTrue(ok);
            testCase.verifyEqual(viol, 1e-10, 'RelTol', 1e-5);
            testCase.verifyEqual(y, [0.0, -1.0, 1.0]);
        end

        function testViolationBeyondSnapTolIsNotOk(testCase)
            bad = {[0.0, 0.0, 1.1], [-1.1, 0.0, 0.0]};
            for i = 1:numel(bad)
                [y, ok, viol] = snap_to_bounds(bad{i}, testCase.LOW, testCase.UPP, testCase.SNAP_TOL);
                testCase.verifyFalse(ok);
                testCase.verifyEqual(y, bad{i});
                testCase.verifyEqual(viol, 0.1, 'AbsTol', 1e-15);
            end
        end

        function testNanAndInfAreNotOk(testCase)
            Low = -inf(1, 3);
            Upp = inf(1, 3);
            bad = {[0.0, NaN, 0.0], [0.0, inf, 0.0], [-inf, 0.0, 0.0]};
            for i = 1:numel(bad)
                [~, ok, viol] = snap_to_bounds(bad{i}, Low, Upp, testCase.SNAP_TOL);
                testCase.verifyFalse(ok);
                testCase.verifyTrue(isnan(viol));
            end
        end

        function testInfiniteBoundsAreNeverViolated(testCase)
            x = [-1.0e300, 0.0, 1.0e300];
            [y, ok] = snap_to_bounds(x, -inf(1, 3), inf(1, 3), testCase.SNAP_TOL);
            testCase.verifyTrue(ok);
            testCase.verifyEqual(y, x);
        end

        function testBadInputsAssert(testCase)
            testCase.verifyError(@() snap_to_bounds([0.0, 0.0], testCase.LOW, testCase.UPP, testCase.SNAP_TOL), ?MException);
            testCase.verifyError(@() snap_to_bounds([0.0, 0.0, 0.0], testCase.LOW, testCase.UPP, -1.0), ?MException);
        end

    end
end
