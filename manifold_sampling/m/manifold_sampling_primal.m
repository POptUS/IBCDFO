function [X, F, hF, xk_in, flag] = manifold_sampling_primal(hfun, Ffun, x0, Low, Upp, nf_max, Options, Prior)
% Run manifold sampling to solve the composite nonsmooth optimization problem.
%
% :param hfun: Handle to function that, given a :math:`p \times 1` point
%     :math:`\zvec`, returns
%
%     * the value :math:`h(\zvec)`
%     * :math:`p \times l` matrix that contains gradients for all
%       :math:`l` active selections at :math:`\zvec`
%     * :math:`1 \times l` vector of hashes for each manifold active at :math:`\zvec`
%
%     Given point :math:`\zvec` and :math:`l` hashes :math:`H`, returns
%
%     * An :math:`1 \times l` vector that contains the values :math:`h_i(\zvec)`
%       for each hash in :math:`H`
%     * A :math:`p \times l` matrix that contains the gradients of
%       :math:`h_i(\zvec)` for each hash in :math:`H`
%
% :param Ffun: Function that returns the value :math:`\Ffun(\psp)` of the
%     blackbox simulation as an :math:`1 \times p` vector for given
%     :math:`\psp`
% :param x0: :math:`1 \times \np` vector that specifies the starting point
% :param Low: :math:`1 \times \np` vector of lower bounds
% :param Upp: :math:`1 \times \np` vector of upper bounds
% :param nf_max: [int] Maximum number of function evaluations
% :param Options: [struct] (optional) Solver options. Omit or pass ``[]`` for
%     the defaults. Any missing field takes its default:
%
%     * **printf**         [int] 0 for no output, 1 for standard output (1)
%     * **delta_0**        [dbl] Initial trust-region radius (0.1)
%     * **delta_max**      [dbl] Maximum trust-region radius (1e8)
%     * **delta_min**      [dbl] Minimum trust-region radius (1e-13)
%     * **g_tol**          [dbl] Tolerance on the stationary measure (1e-13)
%     * **eta_1**          [dbl] In (0, 1); rho at or above this is a successful iteration (0.01)
%     * **eta_3**          [dbl] rho above this allows the radius to grow (0.5)
%     * **gamma_dec**      [dbl] In (0, 1); factor for shrinking delta (0.5)
%     * **gamma_inc**      [dbl] >= 1; factor for increasing delta (2)
%     * **hfun_test_mode** [bool] Check the hfun implementation on every call (1)
%     * **h_activity_tol** [dbl] Tolerance for declaring an hfun manifold active (min(1e-8, delta_0))
%     * **snap_tol**       [dbl] Largest bound violation of a point that is snapped
%       onto the bounds; a larger one ends the run with flag -7. This is a hard
%       ceiling, so snap_tol = 0 refuses any violation at all, including one
%       caused by rounding (1e-6)
%     * **subprob_switch** [str] Solver for the manifold sampling subproblem (``'linprog'``):
%
%       * ``'linprog'`` - Solve the linear program with ``linprog``
%         (requires the |matlab| Optimization Toolbox).
%       * ``'GAMS_LP'`` - Solve the linear program with GAMS.
%       * ``'GAMS_QCP'`` - Solve, with GAMS, the quadratically constrained
%         problem that includes the Hessians of the models.
%
% :param Prior: [struct] (optional) Past evaluations of ``Ffun``. Omit or pass
%     ``[]`` if there are none. Otherwise, all fields must be given:
%
%     * **nfs**    [int] Number of past evaluations
%     * **X_init** [:math:`\mathrm{nfs} \times \np` dbl] Distinct points :math:`\psp_k`
%     * **F_init** [:math:`\mathrm{nfs} \times p` dbl] Values :math:`\Ffun(\psp_k)`
%     * **xk_in**  [int] One-based index into ``X_init`` and ``F_init`` of the
%       initial point, which must equal ``x0``
%
%     ``nf_max`` counts only new evaluations of ``Ffun``.
%
% :return:
%      * **X** - :math:`\mathrm{nf} \times \np` matrix containing the
%        points in ``Prior.X_init`` followed by the points evaluated in the
%        order in which they were evaluated
%      * **F** - :math:`\mathrm{nf} \times p` matrix containing the
%        blackbox function values :math:`\Ffun(\psp)` for all points in ``X``
%        with matching ordering
%      * **hF** - :math:`\mathrm{nf} \times 1` matrix containing the values
%        :math:`\hfun(\Ffun(\psp))` for all points in ``X`` with matching
%        ordering.
%      * **xk_in** - One-based index of current trust region center.
%      * **flag** - Termination criteria flag (See general documentation):
%        0 for normal termination, 1 if the budget was exhausted, -1 if model
%        building failed, -6 if ``delta_min`` was reached without satisfying
%        ``g_tol``, -7 if a point requested by the method could not be placed
%        within [Low, Upp]. A flag of -6 is a common way for a successful run to end;
%        check the final ``chi_k`` that is displayed, and ``hF``.

% Some other values
%  n:       [int]     Dimension of the domain of F (deduced from x0)
%  p:       [int]     Dimension of the domain of h (deduced from evaluating F(x0))
%  delta:   [dbl]     Positive starting trust region radius
% Intermediate Variables:
%   nf    [int]         Counter for the number of function evaluations
%   s_k   [dbl]         Step from current iterate to approx. TRSP solution
%   norm_g [dbl]        Stationary measure ||g||
%   Gres [n x p]        Model gradients for each of the p outputs from Ffun
%   Hres [n x n x p]    Model Hessians for each of the p outputs from Ffun
%   Hash [cell]         Contains the hashes active at each evaluated point in X
%   Act_Z_k [l cell]      Set of hashes for active selection functions in TR
%   G_k  [n x l]        Matrix of model gradients composed with gradients of elements in Act_Z_k
%   D_k  [p x l_2]      Matrix of gradients of selection functions at different points in p-space

% We use POUNDERS checkinputss function
[here_path, ~, ~] = fileparts(mfilename('fullpath'));
addpath(fullfile(here_path, '..', '..', 'pounders', 'm'));
addpath(fullfile(here_path, '..', '..', 'util', 'm'));

if nargin < 7
    Options = [];
end
if nargin < 8 || isempty(Prior)
    Prior = struct();
    Prior.nfs = 0;
end
assert(isstruct(Prior), "Prior must be a struct");

if Prior.nfs == 0
    % Deduce p from evaluating Ffun at x0
    try
        F0 = Ffun(x0);
    catch e
        fprintf(1, 'The identifier was:\n%s\n\n', e.identifier);
        fprintf(1, 'There was an error! The message was:\n%s\n', e.message);
        warning('Problem using Ffun. Exiting');
        X = [];
        F = [];
        hF = [];
        xk_in = [];
        flag = -1;
        return
    end
    X_init = x0;
    F_init = F0;
    xk_in = 1;
else
    assert(size(Prior.F_init, 1) == Prior.nfs, "Prior.F_init must have Prior.nfs rows");
    X_init = Prior.X_init;
    F_init = Prior.F_init;
    xk_in = Prior.xk_in;
    nf_max = nf_max + Prior.nfs;
end

[n, delta, printf, fq_pars, tol, X, F, hF, Hash, nf, successful, xk_in, Hres, subprob_switch] = check_inputs_and_initialize(x0, X_init, F_init, xk_in, nf_max, Options);
[flag, x0, ~, F0, Low, Upp] = checkinputss(hfun, X_init, n, fq_pars.npmax, nf_max, tol.gtol, delta, nf, size(F_init, 2), F_init, xk_in, Low, Upp);
if flag == -1 % Problem with the input
    X = x0;
    F = F0;
    hF = [];
    return
end

% Evaluate hfun at the points already evaluated
for i = 1:nf
    [hF(i), ~, hashes_at_i] = hfun(F(i, :));
    Hash(i, 1:length(hashes_at_i)) = hashes_at_i;
end

H_mm = zeros(n);
chi_k = inf; % Stationary measure; set whenever it is computed

while nf < nf_max && delta > tol.mindelta
    bar_delta = delta;

    successful = false;

    % Line 3: manifold sampling while loop
    while nf < nf_max

        % Line 4: build models
        [Gres, Hres, X, F, hF, nf, Hash, ok] = build_p_models(nf, nf_max, xk_in, delta, F, X, hF, Hres, fq_pars, tol, hfun, Ffun, Hash, Low, Upp);
        if ~ok
            [X, F, hF, flag] = prepare_ms_outputs_before_return(X, F, hF, nf, -7, printf);
            return
        end
        if isempty(Gres)
            [X, F, hF, flag] = prepare_ms_outputs_before_return(X, F, hF, nf, -1, printf);
            return
        end
        if nf >= nf_max
            [X, F, hF, flag] = prepare_ms_outputs_before_return(X, F, hF, nf, 1, printf); % Budget exceeded
            return
        end

        % Line 5: Build set of activities Act_Z_k, gradients D_k, G_k, and beta
        [D_k, Act_Z_k, f_bar] = choose_generator_set(X, Hash, xk_in, nf, delta, F, hfun);
        G_k = Gres * D_k;
        beta = max(0, f_bar' - hF(xk_in));

        % Line 6: Choose Hessians
        H_k = zeros(size(G_k, 2), n + 1, n + 1);
        for i = 1:size(G_k, 2) % would like to vectorize this tensor product ...
            for j = 1:size(Hres, 3) % p
                H_k(i, 2:end, 2:end) = squeeze(H_k(i, 2:end, 2:end)) + D_k(j, i) * Hres(:, :, j);
            end
        end

        % Line 7: Find a candidate s_k by solving QP
        Lows = max(Low - X(xk_in, :), -delta);
        Upps = min(Upp - X(xk_in, :), delta);
        [s_k, tau_k, ~, lambda_k] = minimize_affine_envelope(hF(xk_in), f_bar, beta, G_k, H_mm, delta, Lows, Upps, H_k, subprob_switch);

        % Line 8: Compute stationary measure chi_k
        Lows = max(Low - X(xk_in, :), -1.0);
        Upps = min(Upp - X(xk_in, :), 1.0);
        [~, ~, chi_k] = minimize_affine_envelope(hF(xk_in), f_bar, beta, G_k, zeros(n), delta, Lows, Upps, zeros(size(G_k, 2), n + 1, n + 1), subprob_switch);

        % Lines 9-11: Convergence test: tiny master model gradient and tiny delta
        if chi_k <= tol.gtol && delta <= tol.mindelta
            [X, F, hF, flag] = prepare_ms_outputs_before_return(X, F, hF, nf, 0, printf);
            return
        end

        if printf
            trsp_fun = @(x) max_affine(x, hF(xk_in), f_bar, beta, G_k, H_mm);
%             plot_again_j(X, xk_in, delta, s_k, [], nf, trsp_fun, Low, Upp);
        end

        % Line 12: Evaluate F
        [nf, X, F, hF, Hash, hashes_at_nf, ok] = ...
            call_user_scripts(nf, X, F, hF, Hash, Ffun, hfun, X(xk_in, :) + s_k', tol, Low, Upp, 1);
        if ~ok
            [X, F, hF, flag] = prepare_ms_outputs_before_return(X, F, hF, nf, -7, printf);
            return
        end

        % Line 13: Compute rho_k
        ared = hF(xk_in) - hF(nf);
        pred = -tau_k;
        rho_k = ared / pred;

        % Lines 14-16: Check for success
        if rho_k >= tol.eta1 && pred > 0
            successful = true; % iteration is successful
            break
        else % Line 17: Stay in the manifold sampling loop

            % Line 18: Check temporary activities after adding TRSP solution to X
            [~, tmp_Act_Z_k, ~] = choose_generator_set(X, Hash, xk_in, nf, delta, F, hfun);

            % Lines 19: See if any new activities
            if all(ismember(tmp_Act_Z_k, Act_Z_k))

                % Line 20: See if intersection is nonempty
                if any(ismember(hashes_at_nf, Act_Z_k))
                    break
                else
                    % Line 24: Shrink delta
                    delta = tol.gamma_dec * delta;
                end
            end
        end
    end

    if successful
        xk_in = nf; % Line 15: Update TR center and radius
        if rho_k > tol.eta3 && norm(s_k, "inf") > 0.8 * bar_delta
            % Update delta if rho is sufficiently large
            delta = bar_delta * tol.gamma_inc;
            % h_activity_tol = min(1e-8, delta);
        end
    else
        % Line 21: iteration is unsuccessful; shrink Delta
        delta = max(bar_delta * tol.gamma_dec, tol.mindelta);
        % h_activity_tol = min(1e-8, delta);
    end

    if printf
        fprintf('nf: %8d; fval: %8e; chi: %8e; radius: %8e; \n', nf, hF(xk_in), chi_k, delta);
    end

    % Build primal master model Hessian for next iteration
    % H_mm = zeros(n);
    % for i = 1:size(G_k,2) % would like to vectorize this tensor product ...
    %    Hg = zeros(n);
    %    for j = 1:size(Hres,3) %p
    %        Hg = Hg + D_k(j,i)*Hres(:,:,j);
    %    end
    %    H_mm = H_mm + lambda_k(i)*Hg;
    % end
end

if nf >= nf_max
    exit_flag = 1; % Budget exceeded
elseif chi_k <= tol.gtol
    exit_flag = 0;
else
    exit_flag = -6; % delta_min reached without satisfying g_tol
end
[X, F, hF, flag] = prepare_ms_outputs_before_return(X, F, hF, nf, exit_flag, printf, chi_k);
end
