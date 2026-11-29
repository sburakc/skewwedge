"""common.py — shared settings and converters of the error survey.

SETTING_RULES: 'base' (frozen FEM settings) and 'A_scaled' (pre-announced alternative: PML strength A_eff = 3/sin(beta) at skew incidence).
ALT_SETTINGS: the four alternative FEM settings whose spread defines delta_F (p_1, pml, L40, h025).
FAR: FEM settings of the far-field runs; RHO_U, RHO_L: radii of the far-field fit and of the near-field check; MASK_DEG: angular
mask around transition boundaries. n34: the dense 34-point set; far_angles: far-field angles; get_settings: settings of one run.
"""
import numpy as np

SETTING_RULES = ("base", "A_scaled")


def cz(z):
    z = np.asarray(z)
    return [[float(v.real), float(v.imag)] for v in z.ravel()]


def zc(L):
    return np.array([complex(a, b) for a, b in L])


def c(v):
    return complex(v[0], v[1])


def library_params(d):
    """Exact-library parameters (mpmath) from a plan case. Class 1: NormalIncidence; the others: SkewIncidence."""
    import mpmath as mp
    Phi = d["Phi_library"]
    Phi = tuple(Phi) if isinstance(Phi, list) else mp.mpf(Phi)
    yu = mp.mpc(*d["face_upper"])
    ya = d["face_lower"] if isinstance(d["face_lower"], str) else mp.mpc(*d["face_lower"])
    if d["case_class"] == "class1":
        return "normal", dict(Phi=Phi, phi0=mp.mpf(d["phi0"]), upper=yu, lower=ya, polarization=d["polarization"])
    return "skew", dict(Phi=Phi, beta=mp.mpf(d["beta"]), phi0=mp.mpf(d["phi0"]), upper=yu, lower=ya, e0=mp.mpc(*d["e0"]), h0=mp.mpc(*d["h0"]))


def fem_problem(d):
    """The 'prob' field of a skewwedge.fem.run job from a plan case (sin(theta) enters the FEM)."""
    def st(v):
        return [float(np.sin(c(v)).real), float(np.sin(c(v)).imag)]
    if d["case_class"] == "class1":
        sv = [np.sin(c(v)) if d["polarization"] == "E" else 1/np.sin(c(v)) for v in (d["face_upper"], d["face_lower"])]
        return dict(mode="scalar", Phi=d["Phi"], phi0=d["phi0"], upper=["Z", [sv[0].real, sv[0].imag]], lower=["Z", [sv[1].real, sv[1].imag]])
    lower = "PEC" if isinstance(d["face_lower"], str) else st(d["face_lower"])
    return dict(mode="skew", Phi=d["Phi"], phi0=d["phi0"], upper=st(d["face_upper"]), lower=lower, beta=d["beta"], e0=d["e0"], h0=d["h0"])


ALT_SETTINGS = dict(p_1=dict(p=11), pml=dict(A=2.4), L40=dict(L=40), h025=dict(h=0.25))


FAR = dict(Ri=7.25, p=10, symmetric=True)


RHO_U = np.linspace(3.0, 7.0, 41)


RHO_L = [0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0]


MASK_DEG = 20.0


def n34(Phi):
    """The N34 set: rho in {0.1, 0.3, 1, 2} lambda, (7, 7, 13, 7) equally spaced angles (faces included)."""
    out = []
    for r, n in ((0.1, 7), (0.3, 7), (1.0, 13), (2.0, 7)):
        for j in range(n):
            out.append((r, -Phi + 2*Phi*j/(n - 1)))
    return out


def far_angles(Phi):
    """Far-field angles: faces included, step <= 5 degrees."""
    n = int(np.ceil(2*Phi/np.radians(5.0) - 1e-9)) + 1
    return np.linspace(-Phi, Phi, n)


def mask(Phi, transition):
    a = far_angles(Phi)
    m = np.ones(len(a), bool)
    for g in transition:
        m &= np.abs(a - g) >= np.radians(MASK_DEG) - 1e-9
    return m


def get_settings(d, label, settings_rule="base"):
    """Settings of a run. settings_rule = 'base' (FROZEN) | 'A_scaled' (pre-announced possible setting: A_eff = 3/sin(beta))."""
    if label == "base":
        a = {}
    elif label == "far":
        a = dict(FAR)
    else:
        a = dict(ALT_SETTINGS[label])
    if settings_rule == "A_scaled" and d["skew"]:
        sb = np.sin(d["beta"])
        a["A"] = (2.4 if label == "pml" else 3.0)/sb
    return a
