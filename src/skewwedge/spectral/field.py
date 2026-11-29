"""field.py — field from the Sommerfeld contour integral (double precision).

    u_i(rho, phi) = (1/2 pi j) int_gamma exp(j kappa cos(alpha)) s_i(alpha + phi) d alpha,   kappa = k_t rho = 2 pi sin(beta) rho   (rho in wavelengths)
    gamma = gamma_+ U gamma_-, gamma_- = -gamma_+  =>  int_gamma g d alpha = int_{gamma_+} [g(alpha) - g(-alpha)] d alpha   (same definition as skewwedge.exact.sommerfeld)

LOW CONTOUR. The exact library puts the horizontal part of gamma_+ above all singularities (Im alpha = b0); there the integrand grows like
exp(kappa sinh(b0)) and about kappa sinh(b0)/ln 10 digits are lost (the exact library compensates with high precision). This route cannot
be used in double precision. Here gamma_+ is taken as
    3pi/2 + j inf -> 3pi/2 + j b_u -> pi + j b_u -> pi + j b_l -> -pi/2 + j b_l -> -pi/2 + j inf
|exp(j kappa cos(alpha))| = exp(kappa sin(Re alpha) sinh(Im alpha)): Re alpha in [pi, 3pi/2] and Re alpha in [-pi/2, 0] are valleys (no growth);
only on the ridge Re alpha in (0, pi) it grows like exp(kappa sinh(b_l)) (b_l = 0.2; at most e^{2.6} ~ 13 for rho = 2 lambda).
Validity: no singularity may lie between the two contours. The complex poles of s(alpha + phi) and s(-alpha + phi) in the band
-pi/2 <= Re alpha <= 3pi/2 are face poles only: alpha = (Phi - phi) + pi + v_+ and alpha = (Phi + phi) + pi + v_- (v: generalized Brewster angles),
i.e. Re alpha >= pi + Re v > pi; the geometrical-optics poles are real. b_u = max(b_l, max Im v + margin) is taken; the contour is thus
obtained from the contour of the exact library without crossing any singularity.
(Check: comparison with the high-precision field of the exact library for the exact classes.)
"""
import numpy as np

_GL = {}


def _gl(n):
    if n not in _GL:
        _GL[n] = np.polynomial.legendre.leggauss(n)
    return _GL[n]


def _segment(P, Q, step, ngl):
    """Segment P -> Q; sub-interval length <= step. Returns nodes, weights (complex)."""
    L = abs(Q - P)
    m = max(1, int(np.ceil(L/step)))
    x, w = _gl(ngl)
    ends_ = P + (Q - P)*np.arange(m + 1)/m
    a, b = ends_[:-1], ends_[1:]
    nodes_ = ((a + b)/2)[:, None] + ((b - a)/2)[:, None]*x[None, :]
    weights_ = ((b - a)/2)[:, None]*w[None, :]
    return nodes_.ravel(), weights_.ravel()


def _vertical(x0, y1, y2, kappa, ngl):
    """x0 + jy, y: y1 -> y2 (vertical leg); step scaled to exp(-kappa sinh(y))."""
    sgn = 1 if y2 > y1 else -1
    ylo, yhi = min(y1, y2), max(y1, y2)
    ends_ = [ylo]
    while ends_[-1] < yhi - 1e-12:
        hy = min(0.5, 3.0/(kappa*np.cosh(ends_[-1])))
        hy = max(hy, 0.02)
        ends_.append(min(yhi, ends_[-1] + hy))
    ends_ = np.array(ends_)
    x, w = _gl(ngl)
    a, b = ends_[:-1], ends_[1:]
    y = ((a + b)/2)[:, None] + ((b - a)/2)[:, None]*x[None, :]
    wy = ((b - a)/2)[:, None]*w[None, :]
    nodes_ = x0 + 1j*y.ravel()
    weights_ = 1j*wy.ravel()*sgn
    return nodes_, weights_


def contour(kappa, b_u, b_l=0.2, ngl=24, tail=40.0):
    """Nodes and weights of gamma_+."""
    ymax = max(np.arcsinh(tail/kappa), b_u + 0.5)
    D, W = [], []
    d, w = _vertical(1.5*np.pi, ymax, b_u, kappa, ngl)
    D.append(d), W.append(w)
    if b_u > b_l + 1e-12:
        d, w = _segment(1.5*np.pi + 1j*b_u, np.pi + 1j*b_u, 0.2, ngl)
        D.append(d), W.append(w)
        d, w = _segment(np.pi + 1j*b_u, np.pi + 1j*b_l, 0.2, ngl)
        D.append(d), W.append(w)
        d, w = _segment(np.pi + 1j*b_l, -0.5*np.pi + 1j*b_l, b_l, ngl)
        D.append(d), W.append(w)
    else:
        d, w = _segment(1.5*np.pi + 1j*b_l, -0.5*np.pi + 1j*b_l, b_l, ngl)
        D.append(d), W.append(w)
    d, w = _vertical(-0.5*np.pi, b_l, ymax, kappa, ngl)
    D.append(d), W.append(w)
    return np.concatenate(D), np.concatenate(W)


def field(sol, rho, phi, b_l=0.2, ngl=24, margin=0.4, deriv=False, spectrum=None):
    """Total field (e, h) = (E_z, Z0 H_z) at a point. sol: Wedge (S(alpha), sb, face_pole_im). spectrum: external function (negative control).
    deriv=True: also (d/d(k_t rho), (1/k_t rho) d/dphi) -> dict."""
    sf = spectrum if spectrum is not None else sol.S
    kappa = 2*np.pi*sol.sb*float(rho)
    b_u = max(b_l, sol.face_pole_im + margin)
    a, w = contour(kappa, b_u, b_l, ngl)
    E = np.exp(1j*kappa*np.cos(a))*w
    sp = sf(a + phi)
    sm = sf(-a + phi)
    u = (E[:, None]*(sp - sm)).sum(axis=0)/(2j*np.pi)
    if not deriv:
        return u
    ca, sa = np.cos(a), np.sin(a)
    u_cos = ((E*ca)[:, None]*(sp - sm)).sum(axis=0)/(2j*np.pi)
    us = ((E*sa)[:, None]*(sp + sm)).sum(axis=0)/(2j*np.pi)
    return dict(u=u, u_r=1j*u_cos, u_f=1j*us)


def fields(sol, points, **kw):
    """points: [(rho, phi)] -> (n, 2) complex array (e, h)."""
    return np.array([field(sol, r, p, **kw) for r, p in points])


def transverse(sol, T):
    """Transverse fields from the deriv=True output (same formulas as skewwedge.exact.skew_incidence.SkewIncidence.fields). Returns a dict."""
    e, h = T['u']
    ec, hc = T['u_r']/1j
    es, hs = T['u_f']/1j
    sb, cb = sol.sb, sol.cb
    return dict(e=e, h=h, E_rho=(cb*ec + hs)/sb, E_phi=(cb*es - hc)/sb, H_rho=(-es + cb*hc)/sb, H_phi=(ec + cb*hs)/sb)
