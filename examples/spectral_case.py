"""One general case with the spectral solver: spectrum, near field, diffraction coefficient, a posteriori tests.

Case C1 of the paper (Table 3): Phi = 3pi/4 (interior angle pi/2), beta = 50 deg, phi0 = 0.7 rad,
theta_+ = 0.9 + 0.3j, theta_- = 0.5 - 0.2j (sin(theta) = Z0/Z), e0 = 1, h0 = 0.3 - 0.6j. Lengths in wavelengths (lambda = 1).
Run: python examples/spectral_case.py      (about 1 s on one core)
"""
import time

import numpy as np

from skewwedge.spectral.core import Wedge
from skewwedge.spectral import field, mirror, far_field, aposteriori

t0 = time.time()
k = Wedge(Phi=3*np.pi/4, beta=np.radians(50), phi0=0.7, upper=0.9 + 0.3j, lower=0.5 - 0.2j, e0=1.0, h0=0.3 - 0.6j)
print("unknowns of the Fredholm system:", k.core.n_unknowns, "| eps = %.3f, h = %.4f" % (k.core.eps, k.core.h))

# spectrum S(alpha) = (s_e, s_h) at a few complex points (analytic continuation outside |Re alpha| <= Phi)
alpha = np.array([0.3 + 0.5j, -1.0 - 0.2j, 3.0 + 1.0j])
print("S(alpha) =\n", k.S(alpha))

# near field (e, h) = (E_z, Z0 H_z) at (rho, phi) = (lambda, 0): fixed low contour and adaptive contour
u = field.field(k, 1.0, 0.0)
uu = mirror.adaptive_fields(k, [(1.0, 0.0)])[0]
print("e, h at (1, 0):", u, "| two contours differ by %.1e" % np.abs(u - uu).max())

# diffraction coefficient D(phi) = e^{-j pi/4} [S(phi - pi) - S(phi + pi)] / sqrt(2 pi)
D = far_field.D_direct(k, np.array([0.0]))[0]
print("D_e(0), D_h(0):", D)

# a posteriori tests on the representation formula (no analytic continuation)
c = aposteriori.aposteriori(k, k.S_strip)
print("a posteriori tests:", c["summary"], "| passed:", c["passed"])
print("time %.1f s" % (time.time() - t0))

# values of Table 3 of the paper (8 decimals)
ref_D = np.array([0.01528928 - 0.13848163j, -0.00124651 + 0.11522902j])
ref_u = np.array([-0.79990290 - 0.50647943j, -0.62206803 + 0.36112945j])
assert np.abs(D - ref_D).max() < 1e-8 and np.abs(u - ref_u).max() < 1e-8
print("agrees with Table 3 to 8 decimals")
