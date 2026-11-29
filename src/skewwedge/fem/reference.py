"""reference.py — reference field from the exact-solution library (skewwedge.exact); it does NOT enter the FEM, it is used only for comparison.

field_normal(par, points)  -> Class 1 (NormalIncidence): u
field_skew(par, points)    -> Classes 2/3 (SkewIncidence): (e, h)  [negative-control solution with corrupt=...]
points: [(rho, phi)] (wavelengths, radians). Multi-core (forked pool, at most `nproc` processes).
"""
import mpmath as mp

from skewwedge.exact import sommerfeld as S
from skewwedge.exact.normal_incidence import NormalIncidence
from skewwedge.exact.skew_incidence import SkewIncidence


def _c(z):
    return complex(z)


def field_normal(par, points, dps=20, nproc=8, deriv=False):
    """par: NormalIncidence parameters (Phi=(num, den) or a number, phi0, upper, lower, polarization). Returns [u] (deriv: [(u, u_rho/k, u_phi/(k rho))])."""
    mp.mp.dps = dps
    factors = ("1", "cos", "sin") if deriv else ("1",)
    Is = S.integrals_multi(NormalIncidence, par, [(mp.mpf(p), mp.mpf(r)) for r, p in points], dps=dps, nproc=nproc, multipliers=factors)
    if deriv:
        return [(_c(I["1"][0]), _c(1j*I["cos"][0]), _c(1j*I["sin"][0])) for I in Is]
    return [_c(I["1"][0]) for I in Is]


def field_skew(par, points, dps=20, nproc=8, deriv=False):
    """par: SkewIncidence parameters. Returns [(e, h)] (deriv: [dict(e, h, e_r, e_f, h_r, h_f)], derivatives divided by k_t: d/d(k_t rho), (1/k_t rho) d/dphi)."""
    mp.mp.dps = dps
    factors = ("1", "cos", "sin") if deriv else ("1",)
    Is = S.integrals_multi(SkewIncidence, par, [(mp.mpf(p), mp.mpf(r)) for r, p in points], dps=dps, nproc=nproc, multipliers=factors)
    if deriv:
        return [dict(e=_c(I["1"][0]), h=_c(I["1"][1]), e_r=_c(1j*I["cos"][0]), h_r=_c(1j*I["cos"][1]),
                     e_f=_c(1j*I["sin"][0]), h_f=_c(1j*I["sin"][1])) for I in Is]
    return [(_c(I["1"][0]), _c(I["1"][1])) for I in Is]


def n34(Phi):
    """Frozen point set N34: rho in {0.1, 0.3, 1, 2} lambda, (7, 7, 13, 7) equally spaced angles (faces included)."""
    import numpy as np
    out = []
    for r, n in ((0.1, 7), (0.3, 7), (1.0, 13), (2.0, 7)):
        for j in range(n):
            out.append((r, -Phi + 2*Phi*j/(n - 1)))
    return out


def leontovich_library(par, rho_list, dps=20, nproc=8):
    """Field-level Leontovich residual of the library solution (correct or corrupted), two faces x rho_list. Returns [dict(face, rho, Ez, Erho)]."""
    mp.mp.dps = dps
    tasks = [(S.upper_face, mp.mpf(r)) for r in rho_list] + [(S.lower_face, mp.mpf(r)) for r in rho_list]
    Is = S.integrals_multi(SkewIncidence, par, tasks, dps=dps, nproc=nproc)
    c = SkewIncidence(**par)
    out = []
    for (f, r), I in zip(tasks, Is):
        face = "upper" if f is S.upper_face else "lower"
        rk = c.boundary_residual(face, I)
        out.append(dict(face=face, rho=float(r), Ez=float(rk["Ez"]), Erho=float(rk["Erho"])))
    return out


def diffraction_coefficient(kind, par, phis, dps=20):
    """Exact (non-uniform) diffraction coefficient from the spectrum:  u_d ~ D e^{-j kappa}/sqrt(kappa), kappa = k_t rho,
        D(phi) = e^{-j pi/4} [s(phi - pi) - s(phi + pi)] / sqrt(2 pi)      (saddle points alpha = +-pi of the Sommerfeld contour).
    kind: 'normal' | 'skew'. Returns a list of complex arrays, one per component."""
    mp.mp.dps = dps
    c = NormalIncidence(**par) if kind == "normal" else SkewIncidence(**par)
    out = None
    for ph in phis:
        a = c.spectrum(mp.mpf(ph) - mp.pi)
        b = c.spectrum(mp.mpf(ph) + mp.pi)
        v = [complex(mp.exp(-1j*mp.pi/4)*(x - y)/mp.sqrt(2*mp.pi)) for x, y in zip(a, b)]
        if out is None:
            out = [[] for _ in v]
        for i, z in enumerate(v):
            out[i].append(z)
    return out
