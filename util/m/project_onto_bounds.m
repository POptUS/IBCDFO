function [x, ok] = project_onto_bounds(x, Low, Upp, proj_tol)
    % Project the given point **x** onto the region specified by [**Low**, **Upp**].
    %
    % The projection rules are given in :numref:`ibcdfo_wide_design_section` of
    % the User Guide.
    %
    % :param x:        [:math:`1 \times \np` dbl] Point to project
    % :param Low:      [:math:`1 \times \np` dbl] Lower bounds
    % :param Upp:      [:math:`1 \times \np` dbl] Upper bounds
    % :param proj_tol: [dbl] Nonnegative finite scalar specifying the largest
    %   acceptable violation of the bounds.
    %
    % :return: * **x_proj**  [:math:`1 \times \np` dbl] Projected point.  Unchanged if **ok** is ``false``.
    %          * **ok**      [bool] ``false`` if the point was not snapped

    assert(isrow(x), 'x, Low, and Upp must be 1-by-n row vectors');
    assert(isequal(size(x), size(Low), size(Upp)), 'x, Low, and Upp must be the same size');
    assert(isscalar(proj_tol) && proj_tol >= 0, 'proj_tol must be a nonnegative scalar');

    ok = all(isfinite(x));
    if ~ok
        warning('IBCDFO:projectOntoBounds', 'A point contains a NaN or +/-Inf.  Not projecting it onto the bounds.');
        return
    end

    viol = max([Low - x, x - Upp]);
    noise_tol = min(proj_tol, 1e3 * eps * max(1, max(abs(x))));
    if viol > noise_tol
        if viol > proj_tol
            ok = false;
            warning('IBCDFO:projectOntoBounds', 'A point violates its bounds by %g > proj_tol = %g.  Not projecting it onto the bounds.', viol, proj_tol);
            return
        end
        warning('IBCDFO:projectOntoBounds', 'A point violates its bounds by %g.  Projecting it onto the bounds.', viol);
    end

    x = min(Upp, max(Low, x));
end
