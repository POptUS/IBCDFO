% Checks what manifold_sampling_primal does when the linear program inside
% minimize_affine_envelope fails: the run exits with flag -2 and spends no
% further function evaluations (matching the Python version, see
% manifold_sampling/py/tests/TestMinimizeAffineEnvelopeFailure.py).
%
% linprog is replaced by a stub written to a temporary folder, as in
% test_evaluate_points_bounds.m, so the failure is deterministic and does not
% depend on finding an LP that some solver version happens to fail on. The
% stub's behavior is selected by LP_STUB_STATE.mode:
%     'exitflag' - return exitflag = -4 (solver reports failure)
%     'throw'    - throw an error (the "linprog just hard fails" case)

function [] = test_manifold_sampling_lp_failure()

clear global h_activity_tol;
global LP_STUB_STATE

[here_path, ~, ~] = fileparts(mfilename('fullpath'));
ms_path = fullfile(here_path, '..');

stub_dir = tempname;
mkdir(stub_dir);
write_linprog_stub(stub_dir);
oldpath = addpath(stub_dir, ms_path, fullfile(ms_path, 'general_nonsmooth_h_funs'));
cleanup = onCleanup(@() restore_and_remove(oldpath, stub_dir));
rehash;

n = 2;
x0 = [2, 2];
Low = -Inf(1, n);
Upp = Inf(1, n);
hfun = @h_pw_maximum;
nf_max = 50;
Options.printf = 0;

for mode = {'exitflag', 'throw'}
    LP_STUB_STATE = struct('mode', mode{1}, 'calls', 0, 'nevals', 0, 'nevals_at_first_call', NaN);

    try
        [X, ~, ~, ~, flag] = manifold_sampling_primal(hfun, @counting_Ffun, x0, Low, Upp, nf_max, Options);
    catch ME
        error('mode %s: manifold_sampling_primal threw instead of returning flag -2: %s', mode{1}, ME.message);
    end

    assert(LP_STUB_STATE.calls > 0, 'mode %s: the stub linprog was never called', mode{1});
    % Nothing may be evaluated after the subproblem failed (for example, the
    % current center re-evaluated with a zero step).
    assert(LP_STUB_STATE.nevals == LP_STUB_STATE.nevals_at_first_call, ...
           'mode %s: %d evaluation(s) were spent after linprog failed', mode{1}, ...
           LP_STUB_STATE.nevals - LP_STUB_STATE.nevals_at_first_call);
    assert(flag == -2, 'mode %s: flag should be -2 when linprog fails, got %d', mode{1}, flag);
    assert(size(X, 1) == LP_STUB_STATE.nevals, 'mode %s: X should have one row per evaluation', mode{1});
end

disp('test_manifold_sampling_lp_failure: all cases passed');
end

function [fvec] = counting_Ffun(x)
    global LP_STUB_STATE
    LP_STUB_STATE.nevals = LP_STUB_STATE.nevals + 1;
    fvec = [x(1)^2 + x(2)^2, (x(1) - 1)^2 + x(2)^2];
end

function write_linprog_stub(stub_dir)
    fid = fopen(fullfile(stub_dir, 'linprog.m'), 'w');
    fprintf(fid, '%s\n', ...
        'function [x, fval, exitflag, output, lambda] = linprog(f, A, b, Aeq, beq, lb, ub, varargin)', ...
        '    global LP_STUB_STATE', ...
        '    LP_STUB_STATE.calls = LP_STUB_STATE.calls + 1;', ...
        '    if LP_STUB_STATE.calls == 1', ...
        '        LP_STUB_STATE.nevals_at_first_call = LP_STUB_STATE.nevals;', ...
        '    end', ...
        '    if strcmp(LP_STUB_STATE.mode, ''throw'')', ...
        '        error(''stub:linprog'', ''Intentional failure of linprog'');', ...
        '    end', ...
        '    x = zeros(size(f)); fval = 0; exitflag = -4; output = struct();', ...
        '    lambda = struct(''ineqlin'', zeros(size(A, 1), 1), ''lower'', zeros(size(f)), ''upper'', zeros(size(f)));', ...
        'end');
    fclose(fid);
end

function restore_and_remove(oldpath, stub_dir)
    path(oldpath);
    rmdir(stub_dir, 's');
    clear global LP_STUB_STATE;
end
