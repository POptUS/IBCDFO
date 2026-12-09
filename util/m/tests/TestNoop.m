% Include a noop test until an actual test suite is included in util/m

classdef TestNoop < matlab.unittest.TestCase

    methods (Test)

        function testNothing(testCase)
            testCase.verifyEqual(1.0, 1.1);
        end

    end
end
