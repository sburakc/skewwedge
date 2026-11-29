"""Exact classes (mpmath, arbitrary precision) against the general spectral solver.

Class 2: half-plane (Phi = pi) with two different impedance faces, skew incidence (case X2a of Table 3).
Class 4: unit-impedance wedge (Z_+ = Z_- = Z0) of arbitrary angle (closed form, single integral).
Class 1: normal incidence (Maliuzhinets solution).
Run: python examples/exact_classes.py     (about 40 s on one core)
"""
import mpmath as mp
import numpy as np

from skewwedge.exact.skew_incidence import SkewIncidence
from skewwedge.exact.normal_incidence import NormalIncidence
from skewwedge.exact.unit_impedance import UnitImpedanceMp
from skewwedge.exact import sommerfeld
from skewwedge.spectral.core import Wedge
from skewwedge.spectral import field

# ---- Class 2 (X2a): exact D(0) and near field at (lambda, 0) against the spectral solver
mp.mp.dps = 30
c = SkewIncidence(Phi=(1, 1), beta=mp.pi*50/180, phi0=mp.mpf("0.7"), upper=mp.mpc("0.9", "0.3"), lower=mp.mpc("0.5", "-0.2"),
                  e0=mp.mpc(1), h0=mp.mpc("0.3", "-0.6"))
print(c.class_name, "| constants:", len(c.C_E) + len(c.C_H))
a, b = c.spectrum(-mp.pi), c.spectrum(mp.pi)
D_exact = np.array([complex(mp.exp(-1j*mp.pi/4)*(x - y)/mp.sqrt(2*mp.pi)) for x, y in zip(a, b)])
mp.mp.dps = 20
I = sommerfeld.integrals(c.rebuild(), mp.mpf(0), mp.mpf(1), multipliers=("1",))
u_exact = np.array([complex(v) for v in I["1"]])
k = Wedge(Phi=np.pi, beta=np.radians(50), phi0=0.7, upper=0.9 + 0.3j, lower=0.5 - 0.2j, e0=1.0, h0=0.3 - 0.6j)
D_spec = np.exp(-1j*np.pi/4)/np.sqrt(2*np.pi)*(k.S(np.array([-np.pi]))[0] - k.S(np.array([np.pi]))[0])
u_spec = field.field(k, 1.0, 0.0)
print("D exact   ", D_exact, "\nD spectral", D_spec, "| diff %.1e" % np.abs(D_exact - D_spec).max())
print("u exact   ", u_exact, "\nu spectral", u_spec, "| diff %.1e" % np.abs(u_exact - u_spec).max())

# ---- Class 4: closed form against the general solver (which does not know the class)
mp.mp.dps = 25
cm = UnitImpedanceMp(Phi=(3, 4), beta=(5, 18), phi0=mp.mpf("0.5"), e0=1, h0=0)
k4 = Wedge(Phi=3*np.pi/4, beta=5*np.pi/18, phi0=0.5, upper=np.pi/2 + 0j, lower=np.pi/2 + 0j, e0=1.0, h0=0.0)
pts = np.array([0.2 + 0.4j, -1.5 + 1.0j, 2.9 - 0.7j])
S4 = np.array([[complex(v) for v in cm.spectrum(mp.mpc(p))] for p in pts])
print("Class 4: max |S_closed - S_solver| = %.1e" % np.abs(S4 - k4.S(pts)).max())

# ---- Class 1: Maliuzhinets solution, E polarization
c1 = NormalIncidence(Phi=(3, 4), phi0=0.4, upper=mp.mpc("1.2", "0.3"), lower=mp.mpc("0.8", "-0.1"), polarization="E")
k1 = Wedge(Phi=3*np.pi/4, beta=np.pi/2, phi0=0.4, upper=1.2 + 0.3j, lower=0.8 - 0.1j, e0=1.0, h0=0.0)
s1 = np.array([complex(c1.s(mp.mpc(p))) for p in pts])
print("Class 1: max |s_exact - s_e,solver| = %.1e" % np.abs(s1 - k1.S(pts)[:, 0]).max())
