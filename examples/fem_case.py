"""FEM-PML second solver (NGSolve) for case C1 and comparison with the spectral solver at (lambda, 0).

Requires NGSolve (pip install "skewwedge[fem]"). Base settings of the paper (p = 12, PML strength A = 3, Ri = 2.25 lambda).
Run: python examples/fem_case.py [nthreads]      (367 634 degrees of freedom; about 15 s on one core, peak memory about 3 GB)
"""
import sys
import time

import numpy as np

from skewwedge.fem import wedge_fem
from skewwedge.spectral.core import Wedge
from skewwedge.spectral import field

nthreads = int(sys.argv[1]) if len(sys.argv) > 1 else 1
Phi, beta, phi0 = 3*np.pi/4, np.radians(50), 0.7
th_u, th_l, e0, h0 = 0.9 + 0.3j, 0.5 - 0.2j, 1.0, 0.3 - 0.6j
# the FEM takes sin(theta) = Z0/Z of each face
P = wedge_fem.Problem(Phi, phi0, complex(np.sin(th_u)), complex(np.sin(th_l)), mode="skew", beta=beta, e0=e0, h0=h0)
print("transition boundaries (rad):", P.transition_boundaries())
t0 = time.time()
C = wedge_fem.solve(P, {}, nthreads=nthreads)
e, h = C.total(np.array([1.0]), np.array([0.0]))
print("FEM: ndof %d, %.1f s" % (C.ndof, time.time() - t0))
u_fem = np.array([e[0], h[0]])
k = Wedge(Phi=Phi, beta=beta, phi0=phi0, upper=th_u, lower=th_l, e0=e0, h0=h0)
u_spec = field.field(k, 1.0, 0.0)
print("e, h FEM      ", u_fem, "\ne, h spectral ", u_spec, "\n|difference| / |amplitude| = %.1e" % (np.abs(u_fem - u_spec).max()/max(abs(e0), abs(h0))))
