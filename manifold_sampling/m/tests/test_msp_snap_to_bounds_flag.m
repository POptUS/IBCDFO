% Checks that a point which cannot be placed within [Low, Upp] ends
% manifold_sampling_primal with flag -7, keeps the history that was
% evaluated before the refusal, and reports the exit when printf is on.
%
% snap_to_bounds is shadowed by a spy that refuses the k-th point it is asked
% about. Which violations snap_to_bounds snaps, warns about, or refuses is
% covered by util/m/tests/TestSnapToBounds.m; what is covered here is that a
% refusal propagates out of update_models and build_p_models to a -7 exit.
%
% The spy must live in the current folder, which MATLAB searches ahead of the
% path, because manifold_sampling_primal prepends util/m to the path itself.
%
% call_user_scripts advances nf exactly once per accepted point, so refusing
% the k-th point leaves k rows in X: x0 plus the k - 1 that were accepted.

function [] = test_msp_snap_to_bounds_flag()

clear global h_activity_tol;
global SNAP_CALLS SNAP_REFUSE_AT

[here_path, ~, ~] = fileparts(mfilename('fullpath'));
ms_path = fullfile(here_path, '..');
oldpath = addpath(ms_path);
addpath(fullfile(ms_path, 'general_nonsmooth_h_funs'));

spy_dir = tempname;
mkdir(spy_dir);
fid = fopen(fullfile(spy_dir, 'snap_to_bounds.m'), 'w');
fprintf(fid, '%s\n', ...
    'function [x, ok] = snap_to_bounds(x, Low, Upp, snap_tol)', ...
    '    global SNAP_CALLS SNAP_REFUSE_AT', ...
    '    SNAP_CALLS = SNAP_CALLS + 1;', ...
    '    ok = SNAP_CALLS ~= SNAP_REFUSE_AT;', ...
    '    if ok', ...
    '        x = min(Upp, max(Low, x));', ...
    '    end', ...
    'end');
fclose(fid);

old_dir = pwd;
cleanup = onCleanup(@() restore_and_remove(oldpath, old_dir, spy_dir));
cd(spy_dir);
rehash;

n = 3;
x0 = [10, 20, 30];
Low = zeros(1, n);
Upp = 50 * ones(1, n);
hfun = @h_pw_maximum_squared;
Ffun = @(x)x;
nf_max = 30;
Options = struct('printf', 0);

% Refusing the first point asked about, which is a geometry point requested
% from within update_models: only x0 is ever evaluated
SNAP_CALLS = 0;
SNAP_REFUSE_AT = 1;
[X, F, hF, ~, flag] = manifold_sampling_primal(hfun, Ffun, x0, Low, Upp, nf_max, Options);
assert(flag == -7, "flag should be -7 when a point cannot be placed within the bounds");
assert(size(X, 1) == 1 && size(F, 1) == 1 && numel(hF) == 1, "only x0 should be in the history");
assert(isequal(X(1, :), x0), "x0 should be the first row of X");

% Refusing a later point: everything evaluated before it is kept
SNAP_CALLS = 0;
SNAP_REFUSE_AT = n + 1;
[X, F, hF, ~, flag] = manifold_sampling_primal(hfun, Ffun, x0, Low, Upp, nf_max, Options);
assert(flag == -7, "flag should be -7 when a later point cannot be placed within the bounds");
assert(size(X, 1) == n + 1, "the points evaluated before the refusal should be kept");
assert(size(F, 1) == size(X, 1) && numel(hF) == size(X, 1), "outputs should have nf rows");
assert(all(all(X >= Low)) && all(all(X <= Upp)), "every stored point should be within the bounds");

% The exit is reported when printf is on
SNAP_CALLS = 0;
SNAP_REFUSE_AT = n + 1;
out = evalc('manifold_sampling_primal(hfun, Ffun, x0, Low, Upp, nf_max);');
assert(contains(out, 'could not be placed within [Low, Upp]'), "the -7 exit should be reported");

% Nothing is refused: the run reaches a normal termination
SNAP_CALLS = 0;
SNAP_REFUSE_AT = 0;
[X, ~, ~, ~, flag] = manifold_sampling_primal(hfun, Ffun, x0, Low, Upp, nf_max, Options);
assert(flag ~= -7, "no point was refused, so the flag should not be -7");
assert(size(X, 1) >= n + 1, "the run should have completed model building");

clear global SNAP_CALLS SNAP_REFUSE_AT;
disp('test_msp_snap_to_bounds_flag: all cases passed');
end

function [] = restore_and_remove(oldpath, old_dir, spy_dir)
    cd(old_dir);
    path(oldpath);
    rmdir(spy_dir, 's');
end
