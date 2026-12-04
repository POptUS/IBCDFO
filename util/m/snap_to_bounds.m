function [x, ok] = snap_to_bounds(x, Low, Upp, snap_tol)
    % Snaps a point onto the bounds [Low, Upp]. The point should already be in
    % the bounds (up to rounding), so with viol the largest bound violation:
    %
    %   * viol <= noise_tol: snap
    %   * viol <= snap_tol:  warn, then snap
    %   * otherwise:         warn; do not snap; ok is false
    %
    % where noise_tol = min(snap_tol, 1e3 * eps * max(1, max(abs(x)))). Taking
    % the min makes snap_tol a hard ceiling: no violation larger than snap_tol
    % is snapped, whatever the size of x, and snap_tol = 0 refuses every
    % violation rather than allowing rounding-sized ones. A point containing a
    % NaN or +/-Inf is never snapped; ok is false.
    %
    % Every refusal warns, so a caller that stops on ok being false does not
    % have to report the reason itself.
    %
    % :param x:        [:math:`1 \times \np` dbl] Point to snap
    % :param Low:      [:math:`1 \times \np` dbl] Lower bounds
    % :param Upp:      [:math:`1 \times \np` dbl] Upper bounds
    % :param snap_tol: [dbl] Largest bound violation that is snapped
    %
    % :return: * **x**  [:math:`1 \times \np` dbl] Snapped point (unchanged if ok is false)
    %          * **ok** [bool] False if x was not snapped

    assert(isequal(size(x), size(Low), size(Upp)), 'x, Low, and Upp must be the same size');
    assert(isrow(x), 'x, Low, and Upp must be 1-by-n row vectors');
    assert(snap_tol >= 0, 'snap_tol must be nonnegative');

    ok = all(isfinite(x));
    if ~ok
        warning('IBCDFO:snapToBounds', 'A point contains a NaN or +/-Inf; not snapping it onto the bounds.');
        return
    end

    viol = max([Low - x, x - Upp]);
    noise_tol = min(snap_tol, 1e3 * eps * max(1, max(abs(x))));
    if viol > noise_tol
        if viol > snap_tol
            ok = false;
            warning('IBCDFO:snapToBounds', 'A point violates its bounds by %g > snap_tol = %g; not snapping it onto the bounds.', viol, snap_tol);
            return
        end
        warning('IBCDFO:snapToBounds', 'A point violates its bounds by %g; snapping it onto the bounds.', viol);
    end

    x = min(Upp, max(Low, x));
end
