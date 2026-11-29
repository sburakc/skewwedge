"""sommerfeld.py — field and derivatives from the Sommerfeld contour integral.

    I_m[i](rho, phi) = (1/2 pi j) int_gamma exp(j kappa cos(alpha)) m(alpha) s_i(alpha + phi) d alpha,   kappa = k_t rho,   m in {1, cos(alpha), sin(alpha)}
    u = I_1,      du/d(k_t rho) = j I_cos,      (1/(k_t rho)) du/dphi = j I_sin   (integration by parts; end terms vanish)

Contour (time exp(+jwt); the exponential factor decays where Im cos(alpha) > 0):
    gamma_+: 3pi/2 + j inf -> 3pi/2 + j b0 -> -pi/2 + j b0 -> -pi/2 + j inf,    gamma_- = -gamma_+ (same orientation)
    =>  int_gamma g d alpha = int_{gamma_+} [g(alpha) - g(-alpha)] d alpha.
b0 must lie above all singularities of s (the solution object gives `singularity_height`; a margin is added). Hence the pole
positions need not be known: geometrical optics, surface waves and diffraction are summed in one integral.
On the vertical parts cos(3pi/2) = cos(-pi/2) = 0, so the integrand does not oscillate and decays as exp(-kappa sinh(b)).
On the horizontal part the integrand reaches exp(kappa sinh(b0)); the result is O(1), so about kappa sinh(b0)/ln 10 digits are lost.
The computation is therefore done with that many (+8) digits above the caller's precision, and the solution object is rebuilt
at that precision.
Checks: against the closed forms of closed_forms.py (PEC half-plane, Fresnel; reflection at a plane). Convergence: repeat with
a larger `refine`.
"""
import mpmath as mp

from .basics import gl_segment


def _segment_list(P, Q, step_fn):
    """Split the segment P -> Q into sub-intervals according to the local step function (complex end points)."""
    L = abs(Q - P)
    dir_ = (Q - P)/L
    ends = [mp.mpf(0)]
    while ends[-1] < L:
        h = step_fn(P + dir_*ends[-1])
        ends.append(min(L, ends[-1] + h))
        if L - ends[-1] < h/20:
            ends[-1] = L
    return [(P + dir_*a, P + dir_*b) for a, b in zip(ends[:-1], ends[1:])]


def integrals(sol, phi, rho, b0_margin=mp.mpf(1)/2, refine=1, extra_digits=None, multipliers=('1', 'cos', 'sin')):
    """Sommerfeld integrals. sol: solution object (spectrum(alpha') -> tuple; kt_over_k; singularity_height; rebuild()).
    rho: distance in wavelengths (k = 2 pi). Returns {'1': [...], 'cos': [...], 'sin': [...], 'kappa': kappa, 'dps': working precision}.
    refine: 1 (normal), 2 (convergence check: shorter segments, more nodes)."""
    dps0 = mp.mp.dps
    kappa0 = 2*mp.pi*mp.mpf(rho)*sol.kt_over_k
    b0_0 = sol.singularity_height + b0_margin
    extra = int(kappa0*mp.sinh(b0_0)/mp.log(10)) + 8 if extra_digits is None else extra_digits
    with mp.workdps(dps0 + extra):
        c = sol.rebuild()
        phi = mp.mpf(phi)
        kappa = 2*mp.pi*mp.mpf(rho)*c.kt_over_k
        b0 = c.singularity_height + b0_margin
        bmax = mp.asinh((dps0 + 10)*mp.log(10)/kappa)
        ngl = 40 if refine == 1 else 56
        div = mp.mpf(1) if refine == 1 else mp.mpf(3)/2
        hy = min(mp.mpf(3)/10, 4/(kappa*mp.cosh(b0)))/div          # step on the horizontal part
        segments = []
        if bmax > b0:
            hd = lambda a: min(mp.mpf(1)/2, 4/(kappa*mp.cosh(mp.im(a))))/div      # noqa: E731
            hd_down = lambda a: min(mp.mpf(1)/2, 4/(kappa*mp.cosh(mp.im(a))))/div/2   # noqa: E731  (downward: the step is chosen at the upper end)
            segments += _segment_list(mp.mpc(3*mp.pi/2, bmax), mp.mpc(3*mp.pi/2, b0), hd_down)
        segments += _segment_list(mp.mpc(3*mp.pi/2, b0), mp.mpc(-mp.pi/2, b0), lambda a: hy)
        if bmax > b0:
            segments += _segment_list(mp.mpc(-mp.pi/2, b0), mp.mpc(-mp.pi/2, bmax), hd)
        nb = None
        top = None
        for P, Q in segments:
            xs, ws = gl_segment(P, Q, ngl)
            for a, wq in zip(xs, ws):
                E = mp.exp(1j*kappa*mp.cos(a))*wq
                sp = c.spectrum(a + phi)
                sm = c.spectrum(-a + phi)
                if top is None:
                    nb = len(sp)
                    top = {m: [mp.mpc(0)]*nb for m in multipliers}
                ca, sa = mp.cos(a), mp.sin(a)
                for i in range(nb):
                    if '1' in top:
                        top['1'][i] += E*(sp[i] - sm[i])
                    if 'cos' in top:
                        top['cos'][i] += E*ca*(sp[i] - sm[i])
                    if 'sin' in top:
                        top['sin'][i] += E*sa*(sp[i] + sm[i])
        out = {m: [v/(2j*mp.pi) for v in top[m]] for m in multipliers}
        out['kappa'] = kappa
        out['dps'] = dps0 + extra
        out['n_nodes'] = len(segments)*ngl
    out = {k: ([+x for x in v] if isinstance(v, list) else v) for k, v in out.items()}
    return out


# ---- multi-core helper (field points are independent) ---------------------------------------------------------
def _worker(g):
    cls, par, phi_def, rho, dps, kw = g
    mp.mp.dps = dps
    c = cls(**par)
    phi = phi_def(c) if callable(phi_def) else phi_def
    return integrals(c, phi, rho, **kw)


def integrals_multi(cls, par, points, dps=None, nproc=6, **kw):
    """points: [(phi, rho), ...]; phi is a number or a function giving the angle from the solution object (e.g. lambda c: c.Phi).
    The functions must be defined at module level (works by forking)."""
    import multiprocessing as mpx
    from .maliuzhinets import warm_up
    dps = dps or mp.mp.dps
    tasks = [(cls, par, phi, rho, dps, kw) for phi, rho in points]
    # fill the psi coefficient cache before forking (the workers inherit it): for the working precision of every task
    with mp.workdps(dps):
        c0 = cls(**par)
        b0 = c0.singularity_height + kw.get('b0_margin', mp.mpf(1)/2)
        for _, rho in points:
            extra = int(2*mp.pi*mp.mpf(rho)*c0.kt_over_k*mp.sinh(b0)/mp.log(10)) + 8
            warm_up(c0.Phi, dps + extra)
    if nproc <= 1 or len(tasks) == 1:
        return [_worker(g) for g in tasks]
    with mpx.get_context("fork").Pool(min(nproc, len(tasks))) as pool:
        return pool.map(_worker, tasks, chunksize=1)


def upper_face(c):
    return c.Phi


def lower_face(c):
    return -c.Phi
