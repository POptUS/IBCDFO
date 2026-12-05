% Checks what call_user_scripts does with a point that snap_to_bounds will
% not place within [Low, Upp]: the point is neither evaluated nor stored, nf
% is left alone, and ok comes back false. A violation small enough to snap is
% evaluated at the snapped point instead.
%
% The real snap_to_bounds is used, so this also covers that tol.snap_tol is
% the value call_user_scripts passes down.

function [] = test_call_user_scripts_bounds()

[here_path, ~, ~] = fileparts(mfilename('fullpath'));
ms_path = fullfile(here_path, '..');
repo_root = fullfile(ms_path, '..', '..');
oldpath = addpath(ms_path);
addpath(fullfile(repo_root, 'util', 'm'));
addpath(fullfile(ms_path, 'general_nonsmooth_h_funs'));
oldwarn = warning('off', 'IBCDFO:snapToBounds'); % several cases below warn
cleanup = onCleanup(@() restore(oldpath, oldwarn));

n = 3;
nf_max = 10;
Low = zeros(1, n);
Upp = ones(1, n);
Ffun = @(x)x;
hfun = @h_pw_maximum_squared;

tol.hfun_test_mode = 0;
tol.snap_tol = 1e-6;

X = zeros(nf_max, n);
F = zeros(nf_max, n);
hF = zeros(nf_max, 1);
Hash = cell(nf_max, 1);

% A feasible point is evaluated and stored
x_ok = [0.25, 0.5, 0.75];
[nf, X1, F1, ~, ~, ~, ok] = call_user_scripts(0, X, F, hF, Hash, Ffun, hfun, x_ok, tol, Low, Upp, 1);
assert(ok, "a feasible point should be accepted");
assert(nf == 1, "a feasible point should be evaluated");
assert(isequal(X1(1, :), x_ok) && isequal(F1(1, :), x_ok), "the point should be stored");

% A violation within snap_tol is snapped onto the bound and evaluated there
x_small = [0.5, 0.5, 1.0 + 1e-10];
[nf, X2, ~, ~, ~, ~, ok] = call_user_scripts(0, X, F, hF, Hash, Ffun, hfun, x_small, tol, Low, Upp, 1);
assert(ok, "a violation within snap_tol should be accepted");
assert(nf == 1, "the snapped point should be evaluated");
assert(isequal(X2(1, :), [0.5, 0.5, 1.0]), "the stored point should be snapped onto the bound");

% A violation beyond snap_tol is refused: nothing is evaluated or stored
x_bad = [0.5, 0.5, 1.5];
[nf, X3, F3, ~, ~, ~, ok] = call_user_scripts(0, X, F, hF, Hash, Ffun, hfun, x_bad, tol, Low, Upp, 1);
assert(~ok, "a violation beyond snap_tol should be refused");
assert(nf == 0, "a refused point should not advance nf");
assert(all(X3(1, :) == 0) && all(F3(1, :) == 0), "a refused point should not be stored");

% A larger snap_tol accepts the same point
tol_loose = tol;
tol_loose.snap_tol = 1.0;
[nf, X4, ~, ~, ~, ~, ok] = call_user_scripts(0, X, F, hF, Hash, Ffun, hfun, x_bad, tol_loose, Low, Upp, 1);
assert(ok, "tol.snap_tol should decide whether the point is refused");
assert(nf == 1 && isequal(X4(1, :), [0.5, 0.5, 1.0]), "the point should be snapped onto the bound");

% A non-finite point is refused whatever snap_tol is
x_nan = [0.5, NaN, 0.5];
[nf, ~, ~, ~, ~, ~, ok] = call_user_scripts(0, X, F, hF, Hash, Ffun, hfun, x_nan, tol_loose, Low, Upp, 1);
assert(~ok, "a point with a NaN should be refused");
assert(nf == 0, "a refused point should not advance nf");

disp('test_call_user_scripts_bounds: all cases passed');
end

function [] = restore(oldpath, oldwarn)
    warning(oldwarn);
    path(oldpath);
end
