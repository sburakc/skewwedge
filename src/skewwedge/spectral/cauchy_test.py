"""Test (d) of the a posteriori tests: the pointwise Cauchy residual in the rectangle of test (b).

    E(z) = (1/2 pi j) oint_G s(alpha)/(alpha - z) d alpha - s(z) - r0/(phi0 - z)  =  sum_q r_q/(alpha_q - z)   (all poles other than the incident one)
    E_d  = max_i ||E(z_i)||_inf / max(a0, max_G ||s||_inf),   64 stratified random interior points,   pass: E_d <= 1e-9.

The contour G and its quadrature are those of test (b) (aposteriori._rectangle). Before the quadrature, the term of the incident pole and,
if the incidence is within 1 rad of a face, the term of the once-reflected pole are subtracted in closed form. E(z) does not change.
subtract=False gives the raw form (cross-check). The criterion was fixed before it was computed (see DATA_CARD.md, "test (d)").
"""
import numpy as np

from .core import M_matrix
from .aposteriori import _rectangle

THRESH_D = 1e-9
SEED = 20261129
SEEDS_REDRAW = (20261130, 20261131, 20261132, 20261133, 20261134)
N_CELL = 8
MARGIN = 0.3
EXCLUDE = 0.05
HC, NGL = 0.25, 30
REFLECTION_DISTANCE = 1.0


def d_points(Phi, T_b, phi0, seed=SEED, n=N_CELL, margin=MARGIN, exclude=EXCLUDE):
    """n x n stratified random interior points of the rectangle |Re z| <= Phi - margin, |Im z| <= T_b - margin."""
    rng = np.random.default_rng(seed)
    X, Y = Phi - margin, T_b - margin
    dx, dy = 2*X/n, 2*Y/n
    z = []
    for iy in range(n):
        for ix in range(n):
            while True:
                u = rng.uniform(size=2)
                c = complex(-X + (ix + u[0])*dx, -Y + (iy + u[1])*dy)
                if abs(c - phi0) >= exclude:
                    break
            z.append(c)
    return np.array(z)


def _M(wedge, face, a):
    """Face reflection matrix M+-(a) from the DEFINITION of the problem (perfectly conducting face: diag(1, -1))."""
    if face == "+":
        st = "PEC" if getattr(wedge, "upper_pec", False) else wedge.stp
    else:
        st = "PEC" if getattr(wedge, "lower_pec", False) else -wedge.stm
    return M_matrix(np.asarray(a, dtype=complex), wedge.sb, wedge.cb, st)


def subtracted_terms(wedge):
    """[(position, residue vector)]: incident pole and, within 1 rad of a face, the once-reflected geometrical-optics pole."""
    Phi, phi0 = wedge.Phi, wedge.phi0
    r0 = np.array([wedge.e0, wedge.h0], dtype=complex)
    out = [(complex(phi0), r0)]
    if Phi - phi0 < REFLECTION_DISTANCE:
        out.append((complex(2*Phi - phi0), -_M(wedge, "+", Phi - phi0) @ r0))
    if Phi + phi0 < REFLECTION_DISTANCE:
        out.append((complex(-2*Phi - phi0), -_M(wedge, "-", -Phi - phi0) @ r0))
    return out


def contour(wedge):
    T_b = float(wedge.singularity_height) + 1.5
    a, w = _rectangle(wedge.Phi, T_b, HC, NGL)
    return T_b, a, w


def cauchy_test(wedge, sf, seed=SEED, subtract=True, S_contour=None, details=False):
    """Test (d). wedge: problem definition (Phi, phi0, e0, h0, sb, cb, stp, stm, optional upper_pec/lower_pec, singularity_height);
    sf: the spectrum under test, sf(alpha) -> array (n, 2). Returns a dict with E_d and the verdict."""
    Phi, phi0 = float(wedge.Phi), float(wedge.phi0)
    T_b, a, w = contour(wedge)
    S = sf(a) if S_contour is None else S_contour
    r0 = np.array([wedge.e0, wedge.h0], dtype=complex)
    a0 = float(max(abs(wedge.e0), abs(wedge.h0)))
    scale = max(a0, float(np.abs(S).max()))
    z = d_points(Phi, T_b, phi0, seed=seed)
    Sz = sf(z)
    if subtract:
        G, Gz = S.copy(), Sz.copy()
        for pos, res in subtracted_terms(wedge):
            G = G - res[None, :]/(a - pos)[:, None]
            Gz = Gz - res[None, :]/(z - pos)[:, None]
        I = ((w[None, :]/(a[None, :] - z[:, None]))[:, :, None]*G[None, :, :]).sum(axis=1)/(2j*np.pi)
        E = I - Gz
    else:
        I = ((w[None, :]/(a[None, :] - z[:, None]))[:, :, None]*S[None, :, :]).sum(axis=1)/(2j*np.pi)
        E = I - Sz - r0[None, :]/(phi0 - z)[:, None]
    Eb = np.abs(E).max(axis=1)
    i = int(np.argmax(Eb))
    out = dict(E_d=float(Eb.max()/scale), passed=bool(Eb.max()/scale <= THRESH_D), abs_over_a0=float(Eb.max()/a0), scale=scale, T_b=T_b,
               n_nodes=int(a.size), worst_z=[float(z[i].real), float(z[i].imag)], seed=int(seed), subtracted=bool(subtract))
    if details:
        out["E"] = E
        out["z"] = z
    return out


def cauchy_test_all(wedge, sf, redraw=True):
    """Fixed seed (verdict) + raw form (cross-check) + redrawn seeds (diagnosis). The contour values are computed once."""
    T_b, a, w = contour(wedge)
    S = sf(a)
    main = cauchy_test(wedge, sf, S_contour=S)
    raw = cauchy_test(wedge, sf, subtract=False, S_contour=S)
    out = dict(E_d=main["E_d"], passed=main["passed"], abs_over_a0=main["abs_over_a0"], scale=main["scale"], T_b=T_b, n_nodes=main["n_nodes"],
               worst_z=main["worst_z"], E_d_raw=raw["E_d"], passed_raw=raw["passed"])
    if redraw:
        out["E_d_redraw"] = [cauchy_test(wedge, sf, seed=t, S_contour=S)["E_d"] for t in SEEDS_REDRAW]
    return out


class WedgeDefinition:
    """Problem definition for spectra without a solver object (exact library and others). A face given as a string is perfectly conducting."""

    def __init__(self, Phi, beta, phi0, upper, lower, e0, h0):
        self.Phi, self.beta, self.phi0 = float(Phi), float(beta), float(phi0)
        self.sb, self.cb = float(np.sin(beta)), float(np.cos(beta))
        if abs(self.cb) < 1e-15:
            self.cb = 0.0
        self.e0, self.h0 = complex(e0), complex(h0)
        self.upper_pec, self.lower_pec = isinstance(upper, str), isinstance(lower, str)
        self.stp = None if self.upper_pec else complex(np.sin(complex(upper)))
        self.stm = None if self.lower_pec else complex(np.sin(complex(lower)))
        im = []
        for st in (self.stp, self.stm):
            if st is not None:
                im += [abs(complex(np.arcsin(st/self.sb)).imag), abs(complex(np.arcsin(1/(st*self.sb))).imag)]
        self.singularity_height = max(im + [float(np.arccosh(1/self.sb))])
