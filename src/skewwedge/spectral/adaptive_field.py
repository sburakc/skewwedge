"""adaptive_field.py — ADAPTIVE contour for the Sommerfeld field (generalization of the contour of field.py; that file is unchanged).

    u_i(rho, phi) = (1/2 pi j) int_{gamma_+} exp(j kappa cos(alpha)) [s_i(alpha + phi) - s_i(-alpha + phi)] d alpha,   kappa = k_t rho = 2 pi sin(beta) rho

Why: the vertical leg of the fixed contour of field.py lies on the line Re alpha = pi. The complex poles of the integrand in the band are
face poles: alpha = pi + (Phi -+ phi) + v (v: generalized Brewster angles, sin(v_H) = sin(theta)/sin(beta), sin(v_E) = 1/(sin(theta) sin(beta))).
On a purely reactive face Re v = 0; with the observation point on that face the pole falls EXACTLY on the leg and the fixed contour does not converge.

Adaptation (contour deformation; no residue is added, no new analytic input):
  1. The vertical leg is shifted to the left: Re alpha = pi - c, c = min(0.1, 2/(kappa sinh(b_u))). There is no singularity between the old
     and the new leg (the poles have Re alpha >= pi). Cost: on the leg the integrand grows at most by exp(kappa sin(c) sinh(b_u)) <= e^2
     (loss < 1 digit).
  2. Every panel longer than its distance to the nearest face pole is halved (Gauss-Legendre, ngl nodes per panel). The quadrature thus
     converges also when a pole is within c of the contour (length <= distance -> Bernstein ellipse parameter >= 2 + sqrt(5)).
  3. Settings deliberately DIFFERENT from the fixed contour (for an independent self-consistency check): b_l = 0.15 (instead of 0.2),
     margin = 0.5 (instead of 0.4), ngl = 32 (instead of 24), step on the vertical legs <= 2/(kappa cosh(y)) (instead of 3/(kappa cosh(y))).
The validity condition is the same as for the fixed contour: no singularity between the contour of the exact library (above all
singularities) and this contour.
Only for a wedge with two impedance faces (no PEC face; see mirror.py for a PEC face)."""
import numpy as np

_GL = {}
B_LOW = 0.15
MARGIN = 0.5
NGL = 32
C_MAX = 0.1
GROWTH = 2.0


def _gl(n):
    if n not in _GL:
        _GL[n] = np.polynomial.legendre.leggauss(n)
    return _GL[n]


def face_poles(sol, phi):
    """Face poles of the integrand in the alpha plane (near the band): upper face for S(alpha + phi), lower face for S(-alpha + phi)."""
    assert not (sol.upper_pec or sol.lower_pec), "the adaptive contour is only for a wedge with two impedance faces"
    out = []
    for name, ofs in (("upper", sol.Phi - phi), ("lower", sol.Phi + phi)):
        for v in sol.vartheta[name]:
            out.append(complex(ofs + np.pi + v))
            out.append(complex(ofs + 2*np.pi - v))
    return out


def _dist_to_segment(z, a, b):
    """Distance of the point z to the segment [a, b] (complex plane)."""
    ab = b - a
    t = ((z - a)*np.conj(ab)).real/abs(ab)**2
    t = min(1.0, max(0.0, t))
    return abs(z - (a + t*ab))


def _panels(ends, poles, min_len=1e-6):
    """Panels from a sequence of break points; every panel is halved until its length <= distance to the nearest pole."""
    out = []
    stack = [(complex(a), complex(b)) for a, b in zip(ends[:-1], ends[1:])][::-1]
    while stack:
        a, b = stack.pop()
        L = abs(b - a)
        d = min([_dist_to_segment(z, a, b) for z in poles], default=np.inf)
        if d < min_len:
            raise RuntimeError("pole on the contour (distance %.1e)" % d)
        if L > d and L > min_len:
            m = (a + b)/2
            stack.append((m, b))
            stack.append((a, m))
        else:
            out.append((a, b))
    return out


def _nodes(panels, ngl):
    x, w = _gl(ngl)
    a = np.array([p[0] for p in panels])
    b = np.array([p[1] for p in panels])
    nodes_ = ((a + b)/2)[:, None] + ((b - a)/2)[:, None]*x[None, :]
    weights_ = ((b - a)/2)[:, None]*w[None, :]
    return nodes_.ravel(), weights_.ravel()


def _vertical_ends(y1, y2, kappa, step_max):
    """Break heights from y1 to y2; step <= min(step_max, 2/(kappa cosh(y))), at least 0.01."""
    ylo, yhi = min(y1, y2), max(y1, y2)
    ends_ = [ylo]
    while ends_[-1] < yhi - 1e-12:
        hy = max(min(step_max, 2.0/(kappa*np.cosh(ends_[-1]))), 0.01)
        ends_.append(min(yhi, ends_[-1] + hy))
    ends_ = np.array(ends_)
    return ends_ if y2 > y1 else ends_[::-1]


def contour(kappa, b_u, poles, b_l=B_LOW, ngl=NGL, tail=40.0, c_max=C_MAX, growth=GROWTH):
    """Nodes and weights of gamma_+ (adaptive). Returns (nodes, weights, info)."""
    ymax = max(np.arcsinh(tail/kappa), b_u + 0.5)
    x_right, x_left = 1.5*np.pi, -0.5*np.pi
    P = []
    P += _panels(x_right + 1j*_vertical_ends(ymax, b_u, kappa, 0.4), poles)
    if b_u > b_l + 1e-12:
        c = min(c_max, growth/(kappa*np.sinh(b_u)))
        x_l = np.pi - c
        n = max(1, int(np.ceil((x_right - x_l)/0.2)))
        P += _panels(x_right + (x_l - x_right)*np.arange(n + 1)/n + 1j*b_u, poles)
        P += _panels(x_l + 1j*_vertical_ends(b_u, b_l, kappa, 0.2), poles)
    else:
        c = 0.0
        x_l = x_right
    n = max(1, int(np.ceil((x_l - x_left)/b_l)))
    P += _panels(x_l + (x_left - x_l)*np.arange(n + 1)/n + 1j*b_l, poles)
    P += _panels(x_left + 1j*_vertical_ends(b_l, ymax, kappa, 0.4), poles)
    d, w = _nodes(P, ngl)
    nearest = min([min(_dist_to_segment(z, a, b) for a, b in P) for z in poles], default=np.inf)
    return d, w, dict(c=float(c), panel=len(P), nearest_pole=float(nearest), shortest_panel=float(min(abs(b - a) for a, b in P)))


def field(sol, rho, phi, info=False, **kw):
    """Total field (e, h) = (E_z, Z0 H_z) with the adaptive contour. sol: Wedge (two impedance faces)."""
    kappa = 2*np.pi*sol.sb*float(rho)
    b_l = kw.pop("b_l", B_LOW)
    margin = kw.pop("margin", MARGIN)
    b_u = max(b_l, sol.face_pole_im + margin)
    a, w, bl = contour(kappa, b_u, face_poles(sol, float(phi)), b_l=b_l, **kw)
    E = np.exp(1j*kappa*np.cos(a))*w
    u = (E[:, None]*(sol.S(a + phi) - sol.S(-a + phi))).sum(axis=0)/(2j*np.pi)
    if info:
        bl.update(n_nodes=int(a.size), b_u=float(b_u), growth_exponent=float(kappa*np.sin(bl["c"])*np.sinh(b_u)))
        return u, bl
    return u


def fields(sol, points, **kw):
    return np.array([field(sol, r, p, **kw) for r, p in points])
