function [x, ok] = snap_to_bounds(x, Low, Upp, snap_tol)
    % Snap a point onto the bounds :math:`[Low, Upp]`.
    %
    % The rules for when a point is snapped, and how ``snap_tol`` limits that, are
    % given in the "Snapping Points onto the Bounds" section of the User Guide.
    % Every refusal to snap issues a warning, so callers that stop when **ok** is
    % ``false`` do not have to report the reason themselves.
    %
    % :param x:        [:math:`1 \times \np` dbl] Point to snap
    % :param Low:      [:math:`1 \times \np` dbl] Lower bounds
    % :param Upp:      [:math:`1 \times \np` dbl] Upper bounds
    % :param snap_tol: [dbl] Largest violation of the bounds that is snapped
    %
    % :return: * **x**  [:math:`1 \times \np` dbl] Snapped point.  Unchanged if **ok** is ``false``.
    %          * **ok** [bool] ``false`` if the point was not snapped

    assert(isrow(x), 'x, Low, and Upp must be 1-by-n row vectors');
    assert(isequal(size(x), size(Low), size(Upp)), 'x, Low, and Upp must be the same size');
    assert(isscalar(snap_tol) && snap_tol >= 0, 'snap_tol must be a nonnegative scalar');

    ok = all(isfinite(x));
    if ~ok
        warning('IBCDFO:snapToBounds', 'A point contains a NaN or +/-Inf.  Not snapping it onto the bounds.');
        return
    end

    viol = max([Low - x, x - Upp]);
    noise_tol = min(snap_tol, 1e3 * eps * max(1, max(abs(x))));
    if viol > noise_tol
        if viol > snap_tol
            ok = false;
            warning('IBCDFO:snapToBounds', 'A point violates its bounds by %g > snap_tol = %g.  Not snapping it onto the bounds.', viol, snap_tol);
            return
        end
        warning('IBCDFO:snapToBounds', 'A point violates its bounds by %g.  Snapping it onto the bounds.', viol);
    end

    x = min(Upp, max(Low, x));
end
