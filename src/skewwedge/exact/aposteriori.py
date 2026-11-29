"""aposteriori.py — a posteriori tests of a spectrum for the exact classes (mpmath): (a) residual, (b) pole count, (c) growth.

The tests do not look at HOW the solution was derived; it uses only the spectral function (spectrum(alpha') -> tuple)
and the functional equations of the solution object itself (residuals(alpha)).

(a) RESIDUAL: relative residual of the functional difference equations at given complex points alpha.
    Scope: the equations are meromorphic identities; they are checked at a finite number of random points.

(b) POLE COUNT: moments on the boundary of the rectangle C = {|Re alpha'| <= Phi, |Im alpha'| <= T}
        mu_m = (1/2 pi j) oint_C (alpha'/L)^m s(alpha') d alpha'  =  sum_poles r_p (alpha_p/L)^m ,      m = 0 ... 2K - 1
    For the Hankel matrix H0 = [mu_{i+j}] (K x K), rank(H0) = number of poles inside C (simple poles; pole version of the
    Delves-Lyness / Kravanja-Van Barel approach). Numerical rank: singular values whose ratio to the largest exceeds a threshold.
    Pole positions: generalized eigenvalues of (H1, H0), H1 = [mu_{i+j+1}]; residues from a Vandermonde solve.
    Expected: only the geometrical-optics pole of the incident wave alpha' = phi0 (residue = incident amplitude).
    Extra: the winding number of s along C = (number of zeros - number of poles) (argument principle).
    Scope: the region |Im alpha'| > T is not counted (its behaviour is sampled by (c)); the count is invalid if a pole lies on C.

(c) GROWTH: is s(a +- jT) bounded as T grows; exponential decay rate mu of s(a + j(T+1)) - s(a + jT) (edge condition:
    field ~ constant + O(rho^mu)). Expected mu: both faces impedance/Neumann type -> pi/2Phi; one face Dirichlet type -> pi/4Phi; at most 1.
    The rate is estimated with Prony's method (five exponential terms, ten equally spaced samples, T = 2 ... 16.5; leading
    term = the root with the largest contribution at the last sample); the raw two-point estimate is also recorded.

(C1) RESIDUE AT NON-PHYSICAL POLES (skew incidence only): residue of the spectrum at the zeros of Delta = 1 - sin(beta)^2 sin(alpha'-Phi)^2
    (residue_at_point). Those inside the strip vanish by the pole elimination condition; those just outside the strip must vanish
    without a condition, as a consequence of the functional equations. These residues are the amplitudes of exp(+-k_z x) type
    waves that would violate the tangential boundary condition.
"""
import mpmath as mp

from .basics import gl_segment


def residual(sol, alphas, spectrum=None):
    """(a) Largest relative residual over all equations and points, with details.
    When `spectrum` is given, the equations are those of `sol` and the spectral function comes from outside (negative control)."""
    detail = []
    mx = mp.mpf(0)
    for a in alphas:
        r = sol.residuals(a, spectrum) if spectrum is not None else sol.residuals(a)
        detail.append((a, r))
        mx = max(mx, max(r.values()))
    eq_max = {}
    for _, r in detail:
        for k, v in r.items():
            eq_max[k] = max(eq_max.get(k, mp.mpf(0)), v)
    return dict(max=mx, max_per_equation=eq_max, detail=detail)


def _rectangle(Phi, T, h):
    """Counter-clockwise segments of the rectangle (corners +-Phi +- jT)."""
    k = [mp.mpc(Phi, -T), mp.mpc(Phi, T), mp.mpc(-Phi, T), mp.mpc(-Phi, -T), mp.mpc(Phi, -T)]
    segments = []
    for P, Q in zip(k[:-1], k[1:]):
        L = abs(Q - P)
        n = int(mp.ceil(L/h))
        n += n % 2                       # even number of segments: the mid-side point (real axis) is a segment end
        for i in range(n):
            segments.append((P + (Q - P)*i/n, P + (Q - P)*(i + 1)/n))
    return segments


def pole_count(sol, T=None, K=6, h=mp.mpf(1)/4, ngl=30, thresh=mp.mpf(10)**(-12)):
    """(b) Pole count in the rectangle of the basic strip (separately for every spectral component)."""
    Phi = sol.Phi
    if T is None:
        T = sol.singularity_height + mp.mpf(3)/2
    L = max(Phi, T)
    nb = len(sol.component_names)
    mom = [[mp.mpc(0)]*(2*K) for _ in range(nb)]
    samples = [[] for _ in range(nb)]
    max_value = [mp.mpf(0)]*nb
    for P, Q in _rectangle(Phi, T, h):
        xs, ws = gl_segment(P, Q, ngl)
        for a, wq in zip(xs, ws):
            s = sol.spectrum(a)
            al = a/L
            for i in range(nb):
                samples[i].append(s[i])
                max_value[i] = max(max_value[i], abs(s[i]))
                power = wq*s[i]
                for m in range(2*K):
                    mom[i][m] += power
                    power *= al
    result = []
    for i in range(nb):
        mu = [v/(2j*mp.pi) for v in mom[i]]
        H0 = mp.matrix(K, K)
        H1 = mp.matrix(K, K)
        for r in range(K):
            for c in range(K):
                H0[r, c] = mu[r + c]
                H1[r, c] = mu[r + c + 1] if r + c + 1 < 2*K else 0
        scale = max(max_value[i], mp.mpf(1))
        sv = sorted([abs(x) for x in mp.svd_c(H0, compute_uv=False)], reverse=True)
        absolute_thresh = thresh*scale
        rank = sum(1 for x in sv if x > absolute_thresh)
        poles = []
        if rank >= 1:
            # pole positions: rank x rank Hankel sub-pair
            A0 = mp.matrix(rank, rank)
            A1 = mp.matrix(rank, rank)
            for r in range(rank):
                for c in range(rank):
                    A0[r, c] = mu[r + c]
                    A1[r, c] = mu[r + c + 1]
            try:
                if rank == 1:
                    loc = [mu[1]/mu[0]*L]
                else:
                    # mp.lu_solve takes only a vector right-hand side; the inverse is used for the small rank x rank system
                    ev = mp.eig(mp.inverse(A0)*A1, left=False, right=False)
                    loc = [mp.mpc(e)*L for e in ev]
                V = mp.matrix(rank, rank)
                for r in range(rank):
                    for c in range(rank):
                        V[r, c] = (loc[c]/L)**r
                resid = mp.lu_solve(V, mp.matrix([mu[r] for r in range(rank)]))
                poles = [(loc[c], resid[c]) for c in range(rank)]
            except ZeroDivisionError:
                poles = []
        # winding number (argument principle): phase increments between consecutive samples
        winding = None
        if all(abs(v) > 0 for v in samples[i]):
            top = mp.mpf(0)
            for u, v in zip(samples[i], samples[i][1:] + samples[i][:1]):
                top += mp.arg(v/u)
            winding = int(mp.nint(top/(2*mp.pi)))
        result.append(dict(component=sol.component_names[i], rank=rank, singular_values=sv, poles=poles,
                          winding=winding, mu0=mu[0], max_s=max_value[i]))
    return dict(T=T, L=L, K=K, components=result)


def pole_summary(sol, ks, tol=mp.mpf(10)**(-10)):
    """(b) verdict: are the poles found only the expected geometrical-optics pole?
    For a component whose expected residue is zero (e.g. e0 = 0) rank 0 is expected."""
    expected_res = sol.incident_residues()
    passed = True
    rows = []
    for i, b in enumerate(ks['components']):
        expected = [(loc, resid[i]) for loc, resid in expected_res if abs(resid[i]) > 0]
        ok = (b['rank'] == len(expected))
        dev = mp.mpf(0)
        if ok:
            for loc, resid in expected:
                nearest = min(b['poles'], key=lambda t: abs(t[0] - loc)) if b['poles'] else None
                if nearest is None:
                    ok = False
                    break
                dev = max(dev, abs(nearest[0] - loc), abs(nearest[1] - resid)/max(abs(resid), mp.mpf(1)))
            ok = ok and dev < tol
        passed = passed and ok
        second = b['singular_values'][len(expected)] if len(b['singular_values']) > len(expected) else mp.mpf(0)
        rows.append(dict(component=b['component'], rank=b['rank'], expected_poles=len(expected), loc_residue_dev=dev,
                             excess_sv_ratio=second/max(b['max_s'], mp.mpf(1)), winding=b['winding'], passed=ok))
    return dict(passed=passed, rows=rows)


def residue_at_point(sol, ap, radius=None, n=96):
    """Residue (Res) of the spectral components at alpha' = ap: trapezoidal rule on a small circle
    (exponentially convergent for an analytic integrand). Returns a tuple of complex residues, one per component."""
    if radius is None:
        radius = mp.mpf(1)/5
    nb = len(sol.component_names)
    top = [mp.mpc(0)]*nb
    for k in range(n):
        e = mp.exp(2j*mp.pi*k/n)
        s = sol.spectrum(ap + radius*e)
        for i in range(nb):
            top[i] += s[i]*e
    return tuple(t*radius/n for t in top)


def _prony(samples_, dT, M):
    """Exponential rates mu_i for 2M equally spaced complex samples x_n = sum_i c_i exp(-mu_i n dT) (Prony's method)."""
    A = mp.matrix(M, M)
    b = mp.matrix(M, 1)
    for i in range(M):
        for j in range(M):
            A[i, j] = samples_[i + j]
        b[i] = -samples_[i + M]
    p = mp.lu_solve(A, b)                                  # x_{n+M} + p_{M-1} x_{n+M-1} + ... + p_0 x_n = 0
    root_list = mp.polyroots([mp.mpc(1)] + [p[M - 1 - k] for k in range(M)], maxsteps=500, extraprec=300)
    # amplitudes: x_n = sum c_i z_i^n (Vandermonde solve from the first M samples). LEADING term = root with the largest contribution at the last sample.
    # (Choosing only the "smallest Re mu" can promote a spurious root of negligible amplitude.)
    V = mp.matrix(M, M)
    for n in range(M):
        for i in range(M):
            V[n, i] = root_list[i]**n
    try:
        c = mp.lu_solve(V, mp.matrix([samples_[n] for n in range(M)]))
        weight = [abs(c[i]*root_list[i]**(2*M - 1)) for i in range(M)]
    except ZeroDivisionError:
        weight = [mp.mpf(1)]*M
    order = sorted(range(M), key=lambda i: -weight[i])
    return [-mp.log(root_list[i])/dT for i in order]


def growth(sol, a_list=None, T0=2, dT=mp.mpf(3)/2, M=5):
    """(c) behaviour for |Im alpha'| -> inf: boundedness and exponential approach rate.
    Samples: Delta_n = s(a +- j(T_n + 1)) - s(a +- jT_n), T_n = T0 + n dT, n = 0 ... 2M - 1.
    Rate estimates: (i) raw: ln|Delta_n/Delta_{n+1}|/dT from the last two samples; (ii) Prony (M exponential terms): the root
    with the largest contribution at the last sample = leading mu (amplitude-weighted choice).
    When the exponents after the leading one (e.g. 1, 2 mu) are close, the raw estimate converges slowly; the verdict uses the Prony value."""
    Phi = sol.Phi
    if a_list is None:
        a_list = [-mp.mpf(6)/10*Phi, mp.mpf(0), mp.mpf(7)/10*Phi]
    nb = len(sol.component_names)
    T_list = [T0 + n*dT for n in range(2*M)]
    out = []
    for i in range(nb):
        out.append(dict(component=sol.component_names[i], max=mp.mpf(0), rate_raw=[], rate_prony=[], prony_all=[],
                        bound_upper=None, bound_lower=None, bound_spread=mp.mpf(0)))
    for sgn, bound_key in ((1, 'bound_upper'), (-1, 'bound_lower')):
        end = [[] for _ in range(nb)]
        for a in a_list:
            lower_val = [sol.spectrum(mp.mpc(a, sgn*T)) for T in T_list]
            upper_val = [sol.spectrum(mp.mpc(a, sgn*(T + 1))) for T in T_list]
            for i in range(nb):
                for v in lower_val + upper_val:
                    out[i]['max'] = max(out[i]['max'], abs(v[i]))
                D = [u[i] - v[i] for u, v in zip(upper_val, lower_val)]
                if all(abs(x) > 0 for x in D):
                    out[i]['rate_raw'].append(mp.log(abs(D[-2])/abs(D[-1]))/dT)
                    try:
                        mu = _prony(D, dT, M)
                        out[i]['rate_prony'].append(mu[0])
                        out[i]['prony_all'].append(mu)
                    except (ZeroDivisionError, mp.libmp.libhyper.NoConvergence):
                        out[i]['rate_prony'].append(None)
                end[i].append(upper_val[-1][i])
        for i in range(nb):
            out[i][bound_key] = end[i][0]
            out[i]['bound_spread'] = max(out[i]['bound_spread'], max(abs(v - end[i][0]) for v in end[i]))
    return out
