% The last output, lp_fail_flag, is true if the linear program could not be
% solved (with linprog, this means both the original solve and the retry with a
% rescaled constraint matrix failed, either by returning an exitflag other than
% 1 or by throwing an error). In that case s, tau, chi, and lambda_star are
% returned as zeros and should not be used; callers should stop, as
% manifold_sampling_primal and goombah do with exit flag -2.

function [s, tau, chi, lambda_star, lp_fail_flag] = minimize_affine_envelope(f, f_bar, beta, G_k, H, delta, Lows, Upps, H_k, subprob_switch)

    lp_fail_flag = false;

    [G_k_smaller, cols] = uniquetol(G_k', 'ByRows', true);
    G_k_smaller = G_k_smaller';

    [n, p] = size(G_k_smaller);

    bk = -(f_bar' - f - beta);
    bk_smaller = bk(cols);
    H_k_smaller = H_k(cols, :, :);

    % check first if mu = 0 (i.e. TR is not active)
    A  = [-ones(p, 1) G_k_smaller'];
    ff = [1; zeros(n, 1)];
    HH = [0 zeros(1, n); zeros(n, 1) H];
    x0 = [max(-bk_smaller); zeros(n, 1)];

    if strcmp(subprob_switch, 'GAMS_QCP')
        [x, duals_g, duals_u, duals_l] = solve_matts_QCP(ff, A, bk_smaller, x0, delta, Lows, Upps, H_k_smaller);
        duals_u = duals_u(2:n + 1);
        duals_l = duals_l(2:n + 1);
    elseif strcmp(subprob_switch, 'GAMS_LP')
        [x, duals_g, duals_u, duals_l] = solve_matts_LP(ff, A, bk_smaller, x0, Lows, Upps);
        duals_u = duals_u(2:n + 1);
        duals_l = duals_l(2:n + 1);
    elseif strcmp(subprob_switch, 'linprog')
        options = optimoptions('linprog', 'Display', 'none');
        try
            [x, ~, exitflag, ~, lambda] = linprog(ff, A, bk_smaller, [], [], [-Inf, Lows]', [Inf, Upps]', options);
            if exitflag ~= 1 % unsuccessful termination
                error('minimize_affine_envelope:linprogFailed', 'linprog returned exitflag %d', exitflag);
            end
            duals_g = lambda.ineqlin;
            duals_u = lambda.upper(2:n + 1);
            duals_l = lambda.lower(2:n + 1);
        catch % linprog either returned an exitflag other than 1 or hard failed.
            % it appears that failures are often related to the scaling of A. so we suggest:
            try
                normA = norm(A(:, 2:end));
                rescaledA = zeros(size(A));
                rescaledA(:, 1) = -ones(p, 1);
                rescaledA(:, 2:end) = A(:, 2:end) / normA;
                [x, ~, exitflag, ~, lambda] = linprog(ff, rescaledA, bk_smaller, [], [], [-Inf, Lows]', [Inf, Upps]', options);
                if exitflag ~= 1 % unsuccessful termination
                    error('minimize_affine_envelope:linprogFailed', 'linprog returned exitflag %d after rescaling', exitflag);
                end
                % The constraint multipliers are unchanged by the rescaling, but
                % the bound multipliers must be scaled back to be multipliers for
                % the original problem.
                duals_g = lambda.ineqlin;
                duals_u = lambda.upper(2:n + 1) * normA;
                duals_l = lambda.lower(2:n + 1) * normA;
            catch
                s = zeros(n, 1);
                tau = 0;
                chi = 0;
                lambda_star = sparse(size(G_k, 2), 1);
                lp_fail_flag = true;
                return
            end
        end
    else
        error('Unrecognized subprob_switch');
    end

    lambda_star = sparse(size(G_k, 2), 1);
    lambda_star(cols) = duals_g;

    s = x(2:end);
    tau = max(-bk + G_k' * s) + 0.5 * s' * H * s;
    if tau > 0
        % something went wrong
        tau = 0;
        s = zeros(n, 1);
    end
    Lows(duals_l <= 0) = 0;
    Upps(duals_u <= 0) = 0;
    chi = norm(G_k * lambda_star - duals_l + duals_u) + bk' * lambda_star - Lows * duals_l + Upps * duals_u;
end
