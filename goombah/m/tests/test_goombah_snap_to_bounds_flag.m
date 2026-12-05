% Checks that a point which cannot be placed within [Low, Upp] ends goombah
% with flag -7, keeps the history that was evaluated before the refusal, and
% reports the exit when printf is on.
%
% goombah reaches a -7 from four places: the two build_p_models calls and the
% two call_user_scripts calls (its own step and the MS-P step). This covers
% the first two, which are the ones a short run reaches.
%
% snap_to_bounds is shadowed by a spy that refuses the k-th point it is asked
% about. The spy must live in the current folder, which MATLAB searches ahead
% of the path, because goombah prepends util/m to the path itself.
%
% call_user_scripts advances nf exactly once per accepted point, so refusing
% the k-th point leaves k rows in X: x0 plus the k - 1 that were accepted.

function [] = test_goombah_snap_to_bounds_flag()

clear global h_activity_tol;
global SNAP_CALLS SNAP_REFUSE_AT

[here_path, ~, ~] = fileparts(mfilename('fullpath'));
repo_root = fullfile(here_path, '..', '..', '..');
oldpath = addpath(fullfile(repo_root, 'goombah', 'm'));
addpath(fullfile(repo_root, 'manifold_sampling', 'm', 'general_nonsmooth_h_funs'));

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
TRSP_options.solver = 'lhs';
Options = struct('TRSP', TRSP_options, 'printf', 0);
oldwarn = warning('off', 'GOOMBAH:lhsTrspSolver');

% Refusing the first point asked about, which is a geometry point requested
% from within update_models: only x0 is ever evaluated
rand('seed', 1);
SNAP_CALLS = 0;
SNAP_REFUSE_AT = 1;
[X, F, hF, ~, flag] = goombah(hfun, Ffun, x0, Low, Upp, nf_max, Options);
assert(flag == -7, "flag should be -7 when a point cannot be placed within the bounds");
assert(size(X, 1) == 1 && size(F, 1) == 1 && numel(hF) == 1, "only x0 should be in the history");
assert(isequal(X(1, :), x0), "x0 should be the first row of X");

% Refusing a later point: everything evaluated before it is kept
rand('seed', 1);
SNAP_CALLS = 0;
SNAP_REFUSE_AT = n + 1;
[X, F, hF, ~, flag] = goombah(hfun, Ffun, x0, Low, Upp, nf_max, Options);
assert(flag == -7, "flag should be -7 when a later point cannot be placed within the bounds");
assert(size(X, 1) == n + 1, "the points evaluated before the refusal should be kept");
assert(size(F, 1) == size(X, 1) && numel(hF) == size(X, 1), "outputs should have nf rows");
assert(all(all(X >= Low)) && all(all(X <= Upp)), "every stored point should be within the bounds");

% The exit is reported when printf is on
rand('seed', 1);
SNAP_CALLS = 0;
SNAP_REFUSE_AT = n + 1;
Options_printf = struct('TRSP', TRSP_options);
out = evalc('goombah(hfun, Ffun, x0, Low, Upp, nf_max, Options_printf);');
assert(contains(out, 'could not be placed within [Low, Upp]'), "the -7 exit should be reported");

% Nothing is refused: the run reaches a normal termination
rand('seed', 1);
SNAP_CALLS = 0;
SNAP_REFUSE_AT = 0;
[X, ~, ~, ~, flag] = goombah(hfun, Ffun, x0, Low, Upp, nf_max, Options);
assert(flag ~= -7, "no point was refused, so the flag should not be -7");
assert(size(X, 1) >= n + 1, "the run should have completed model building");

warning(oldwarn);
clear global SNAP_CALLS SNAP_REFUSE_AT;
disp('test_goombah_snap_to_bounds_flag: all cases passed');
end

function [] = restore_and_remove(oldpath, old_dir, spy_dir)
    cd(old_dir);
    path(oldpath);
    rmdir(spy_dir, 's');
end
