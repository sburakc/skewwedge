"""aposteriori.py — a posteriori tests of a spectrum (double precision; numpy counterpart of skewwedge.exact.aposteriori).

The tests do not look at HOW the solution was found: its input is a spectrum function sf(alpha) -> (..., 2) and the problem
definition (only Phi, beta, sin(theta_pm), phi0, e0, h0 are read from the Wedge object). A corrupted spectrum can thus be measured
with the equations of the CORRECT problem.

(a) RESIDUAL. Upper face: A_+(a) S(Phi + a) - A_+(-a) S(Phi - a); lower face: A_-(a) S(-Phi + a) - A_-(-a) S(-Phi - a); PEC face: s_e even,
    s_h odd. Relative for each equation: |left - right| / max|terms|. For the residual to be meaningful in the general solver, the values
    S(+-Phi +- a) are computed ONLY with the representation formula (no analytic continuation; Wedge.S_strip): the analytic continuation
    uses the face equation and satisfies it by construction. The representation formula is valid in the strip Pi_eps; the test points
    are drawn with a fixed seed from |Re a| <= R = Phi_c - |eps| - 5.5 h (Phi_c: half angle of the core problem) and |Im a| <= 3
    (trapezoidal error near the strip edge <= e^{-2 pi 5.5} ~ 1e-15).
(b) POLE COUNT. Moments mu_m = (1/2 pi j) oint (alpha/L)^m s(alpha) d alpha, m = 0 ... 2K - 1, on the boundary of the rectangle
    {|Re alpha| <= Phi, |Im alpha| <= T}; numerical rank of the Hankel matrix = number of poles; positions and residues from generalized
    eigenvalues. Expected: only the pole of the incident wave (position phi0, residue e0 / h0; no pole in a component with zero residue).
(c) GROWTH / EDGE CONDITION. s(a +- jT), T = 2, 4, ..., 36: (c1) boundedness: G = max_{T >= 20}|s| / max_{T <= 12}|s|; (c2) approach rate:
    two-exponential Prony fit to Delta_n = s(a +- jT_{n+1}) - s(a +- jT_n) (last four acceptable samples, |Delta| >= 1e-9 max|s|); the
    smaller rate mu_hat is compared with the expected edge exponent mu (field = constant + O(rho^mu)). A solution violating the edge
    condition grows like e^{+mu |Im alpha|}: G >> 1, mu_hat < 0.

Thresholds (frozen before the survey): (a) <= 1e-10; (b) Hankel singular-value threshold 1e-9, position/residue deviation <= 1e-7;
(c) G <= 2 and |mu_hat - mu| <= 0.01.
"""
import numpy as np

THRESH_A = 1e-10
THRESH_B_SV = 1e-9
THRESH_B_DEV = 1e-7
THRESH_C_G = 2.0
THRESH_C_MU = 0.01


def _relative(left_terms, right_terms):
    diff = sum(left_terms) - sum(right_terms)
    scale = np.maximum(np.max(np.abs(np.array(left_terms + right_terms)), axis=0), 1e-300)
    return np.abs(diff)/scale


def valid_radius(*wedges):
    """Bound on |Re a| for which the representation formula (S_strip) is valid for both face equations; the smallest over several solvers."""
    return min(k.core.Phi - abs(k.core.eps) - 5.5*k.core.h for k in wedges)


def point_set(R, n=40, seed=11, im=3.0):
    """(a) test points: Re a in [-R, R], Im a in [-im, im] uniformly random (fixed seed) + six real points."""
    rng = np.random.default_rng(seed)
    a = rng.uniform(-R, R, n) + 1j*rng.uniform(-im, im, n)
    return np.concatenate([a, np.linspace(-0.9*R, 0.9*R, 6).astype(complex)])        # 6 points: no a = 0 (the equations are identities there)


def residual(wedge, sf, alphas):
    """(a) Relative residual of the four equations at the given points a."""
    a = np.asarray(alphas, dtype=complex)
    Phi, sb, cb = wedge.Phi, wedge.sb, wedge.cb
    sa, ca = np.sin(a), np.cos(a)
    out = {}
    small = 1e-300
    Sp, Sm = sf(Phi + a), sf(Phi - a)
    if wedge.upper_pec:
        scale = np.maximum(np.maximum(np.abs(Sp).max(axis=-1), np.abs(Sm).max(axis=-1)), small)      # vector scale (an odd function vanishes at a -> 0)
        out['upper_e'] = np.abs(Sp[..., 0] - Sm[..., 0])/scale
        out['upper_h'] = np.abs(Sp[..., 1] + Sm[..., 1])/scale
    else:
        st = wedge.stp
        out['upper_e'] = _relative([(sa + sb*st)*Sp[..., 0], -cb*ca*Sp[..., 1]], [(-sa + sb*st)*Sm[..., 0], -cb*ca*Sm[..., 1]])
        out['upper_h'] = _relative([(sa + sb/st)*Sp[..., 1], cb*ca*Sp[..., 0]], [(-sa + sb/st)*Sm[..., 1], cb*ca*Sm[..., 0]])
    Sp, Sm = sf(-Phi + a), sf(-Phi - a)
    if wedge.lower_pec:
        scale = np.maximum(np.maximum(np.abs(Sp).max(axis=-1), np.abs(Sm).max(axis=-1)), small)      # vector scale (an odd function vanishes at a -> 0)
        out['lower_e'] = np.abs(Sp[..., 0] - Sm[..., 0])/scale
        out['lower_h'] = np.abs(Sp[..., 1] + Sm[..., 1])/scale
    else:
        st = wedge.stm
        out['lower_e'] = _relative([(sa - sb*st)*Sp[..., 0], -cb*ca*Sp[..., 1]], [(-sa - sb*st)*Sm[..., 0], -cb*ca*Sm[..., 1]])
        out['lower_h'] = _relative([(sa - sb/st)*Sp[..., 1], cb*ca*Sp[..., 0]], [(-sa - sb/st)*Sm[..., 1], cb*ca*Sm[..., 0]])
    # identically zero component (single polarization at normal incidence): 0/0 -> 0
    out = {k: np.nan_to_num(v, nan=0.0) for k, v in out.items()}
    mx = max(float(np.max(v)) for v in out.values())
    return dict(max=mx, max_per_equation={k: float(np.max(v)) for k, v in out.items()}, n_points=int(a.size), passed=bool(mx <= THRESH_A))


def _rectangle(Phi, T, hc, ngl):
    x, w = np.polynomial.legendre.leggauss(ngl)
    k = [complex(Phi, -T), complex(Phi, T), complex(-Phi, T), complex(-Phi, -T), complex(Phi, -T)]
    D, W = [], []
    for P, Q in zip(k[:-1], k[1:]):
        m = int(np.ceil(abs(Q - P)/hc))
        m += m % 2
        ends_ = P + (Q - P)*np.arange(m + 1)/m
        a, b = ends_[:-1], ends_[1:]
        D.append((((a + b)/2)[:, None] + ((b - a)/2)[:, None]*x[None, :]).ravel())
        W.append((((b - a)/2)[:, None]*w[None, :]).ravel())
    return np.concatenate(D), np.concatenate(W)


def pole_count(wedge, sf, T=None, K=6, hc=0.25, ngl=30, thresh=THRESH_B_SV, tol=THRESH_B_DEV):
    """(b) Pole count in the rectangle of the basic strip (per component) and verdict: only the pole of the incident wave?"""
    Phi = wedge.Phi
    if T is None:
        T = wedge.singularity_height + 1.5
    L = max(Phi, T)
    a, w = _rectangle(Phi, T, hc, ngl)
    S = sf(a)
    global_scale = max(float(np.abs(S).max()), 1.0)
    expected_all = wedge.incident_residues()
    rows, passed = [], True
    for i, name in enumerate(("s_e", "s_h")):
        s = S[:, i]
        mu = np.array([np.sum(w*s*(a/L)**m) for m in range(2*K)])/(2j*np.pi)
        H0 = np.array([[mu[r + c] for c in range(K)] for r in range(K)])
        sv = np.linalg.svd(H0, compute_uv=False)
        rank = int(np.sum(sv > thresh*global_scale))
        poles = []
        if rank >= 1:
            A0 = np.array([[mu[r + c] for c in range(rank)] for r in range(rank)])
            A1 = np.array([[mu[r + c + 1] for c in range(rank)] for r in range(rank)])
            try:
                loc = np.linalg.eigvals(np.linalg.solve(A0, A1))*L
                V = np.array([[(loc[c]/L)**r for c in range(rank)] for r in range(rank)])
                resid = np.linalg.solve(V, mu[:rank])
                poles = [(complex(loc[c]), complex(resid[c])) for c in range(rank)]
            except np.linalg.LinAlgError:
                poles = []
        expected = [(loc, resid[i]) for loc, resid in expected_all if abs(resid[i]) > 0]
        ok = (rank == len(expected))
        dev = 0.0
        if ok:
            for loc, resid in expected:
                if not poles:
                    ok = False
                    break
                y, k = min(poles, key=lambda t: abs(t[0] - loc))
                dev = max(dev, abs(y - loc), abs(k - resid)/max(abs(resid), 1.0))
            ok = ok and dev < tol
        excess = sv[len(expected)]/global_scale if len(sv) > len(expected) else 0.0
        passed = passed and ok
        rows.append(dict(component=name, rank=rank, expected_poles=len(expected), loc_residue_dev=float(dev),
                             excess_sv_ratio=float(excess), singular_values=[float(v) for v in sv[:4]],
                             poles=[[k[0].real, k[0].imag, abs(k[1])] for k in poles], passed=bool(ok)))
    return dict(T=float(T), K=K, thresh=thresh, scale=global_scale, rows=rows, passed=bool(passed))


def _prony2(x, dT):
    """Four samples x_n = c_1 z_1^n + c_2 z_2^n: rates mu_i = -ln(z_i)/dT (complex)."""
    A = np.array([[x[1], x[0]], [x[2], x[1]]])
    b = -np.array([x[2], x[3]])
    p = np.linalg.solve(A, b)
    z = np.roots([1.0, p[0], p[1]])
    return -np.log(z)/dT


def growth(wedge, sf, a_list=None, T_start=2.0, T_end=36.0, dT=2.0, base=1e-9):
    """(c) behaviour for |Im alpha| -> inf: boundedness G and approach rate mu_hat (Prony-2); worst values per component and verdict."""
    Phi = wedge.Phi
    if a_list is None:
        a_list = [0.0, 0.5*Phi]
    T = np.arange(T_start, T_end + 1e-9, dT)
    mu_exp = wedge.edge_exponent()
    rows, passed = [], True
    for i, name in enumerate(("s_e", "s_h")):
        G_max, dev_max, mu_list, zero = 0.0, 0.0, [], False
        for sgn in (1, -1):
            for a in a_list:
                s = sf(a + 1j*sgn*T)[:, i]
                peak = float(np.abs(s).max())
                if peak < 1e-13:
                    zero = True
                    continue
                G = float(np.abs(s[T >= 20]).max()/np.abs(s[T <= 12]).max())
                G_max = max(G_max, G)
                D1 = s[1:] - s[:-1]
                n = len(D1) - 1
                while n > 3 and abs(D1[n]) < base*peak:
                    n -= 1
                try:
                    mu = _prony2(D1[n - 3:n + 1], dT)
                    m = float(min(mu.real))
                except np.linalg.LinAlgError:
                    m = float('nan')
                mu_list.append(m)
                dev_max = max(dev_max, abs(m - mu_exp[i]) if np.isfinite(m) else np.inf)
        if zero and not mu_list:
            rows.append(dict(component=name, identically_zero=True, passed=True))
            continue
        ok = (G_max <= THRESH_C_G) and (dev_max <= THRESH_C_MU)
        passed = passed and ok
        rows.append(dict(component=name, G_max=G_max, mu_expected=float(mu_exp[i]), mu_est=mu_list, mu_dev_max=float(dev_max), passed=bool(ok)))
    return dict(T=[float(T[0]), float(T[-1]), float(dT)], rows=rows, passed=bool(passed))


def aposteriori(wedge, sf, R=None, n=40, seed=11):
    """All three parts. wedge: PROBLEM definition (the correct problem); sf: spectrum under test (at the level of the representation formula). R: radius of the (a) points."""
    if R is None:
        R = valid_radius(wedge)
    a = residual(wedge, sf, point_set(R, n=n, seed=seed))
    b = pole_count(wedge, sf)
    c = growth(wedge, sf)
    return dict(a=a, b=b, c=c, R=float(R), passed=bool(a['passed'] and b['passed'] and c['passed']),
                summary="(a) %.1e %s | (b) rank %s deviation %.1e %s | (c) G %.2f, |mu_hat - mu| %.1e %s" % (
                    a['max'], "PASSED" if a['passed'] else "FAILED",
                    "/".join(str(s['rank']) for s in b['rows']), max(s['loc_residue_dev'] for s in b['rows']), "PASSED" if b['passed'] else "FAILED",
                    max([s.get('G_max', 0.0) for s in c['rows']]), max([s.get('mu_dev_max', 0.0) for s in c['rows']]),
                    "PASSED" if c['passed'] else "FAILED"))
