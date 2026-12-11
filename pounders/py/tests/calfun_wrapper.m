% Declares global variables (nprob,m,probtype) used within calfun.m and
% evaluates calfun at x.

function [fvec] = calfun_wrapper(x, m, nprob, probtype, fvals, nfev, np)
    % This could be used at some point by TestPoundersExtensive (see commented
    % out code).  We comment out code here as well for now since this function
    % is included in the MATLAB coverage report.
    % BenDFO.nprob = nprob;
    % BenDFO.m = m;
    % BenDFO.n = length(x);

    % [~, fvec] = calfun(x, BenDFO, probtype);
end
