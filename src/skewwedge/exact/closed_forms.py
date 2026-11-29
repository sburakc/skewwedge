"""closed_forms.py — closed-form references INDEPENDENT of the Sommerfeld-Maliuzhinets machinery.

1. fresnel_F(x):  F[x] = (e^{j pi/4}/sqrt(pi)) int_x^inf exp(-j t^2) dt  (Umul's notation F[x]; F[-inf] = 1, F[0] = 1/2).
   Computed as F[x] = (1/2) erfc(e^{j pi/4} x).
2. pec_half_plane: Sommerfeld's exact half-plane solution (time exp(+jwt)); in the coordinates of this library
   (half-plane on the negative x axis, faces phi = +-pi):
       u = e^{j kappa cos(phi-phi0)} F[-sqrt(2 kappa) cos((phi-phi0)/2)] -+ e^{j kappa cos(phi+phi0)} F[sqrt(2 kappa) cos((phi+phi0)/2)],   kappa = k_t rho
   upper sign Dirichlet (u = 0), lower sign Neumann.
3. plane_reflection: uniform impedance Z on the plane x = 0 (field region x > 0, i.e. Phi = pi/2); reflected wave of a plane
   wave at skew incidence. By Cartesian vector algebra: the reflected E vector (3 unknowns) solves the linear system
   {k_r . E_r = 0, E_y = -Z H_z, E_z = Z H_y}; H = k x E/(w mu). The E_z-H_z splitting, the cylindrical field formulas, the
   normal-component reduction and the Sommerfeld integral are NOT used. Output: amplitudes (E_z, Z0 H_z) of the reflected wave.
4. scalar_reflection: reflection coefficient of a plane impedance surface at normal incidence R = (cos(phi0) - sin(v))/(cos(phi0) + sin(v))
   (phi0 measured from the normal; directly from du/dn = jk sin(v) u).
"""
import mpmath as mp


def fresnel_F(x):
    return mp.erfc(mp.exp(1j*mp.pi/4)*x)/2


def pec_half_plane(rho, phi, phi0, kind='D', kt_over_k=1):
    kappa = 2*mp.pi*mp.mpf(rho)*kt_over_k
    root = mp.sqrt(2*kappa)
    a = mp.exp(1j*kappa*mp.cos(phi - phi0))*fresnel_F(-root*mp.cos((phi - phi0)/2))
    b = mp.exp(1j*kappa*mp.cos(phi + phi0))*fresnel_F(root*mp.cos((phi + phi0)/2))
    return a - b if kind == 'D' else a + b


def scalar_reflection(phi0, sin_vartheta):
    return (mp.cos(phi0) - sin_vartheta)/(mp.cos(phi0) + sin_vartheta)


def _cross(a, b):
    return [a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2], a[0]*b[1] - a[1]*b[0]]


def plane_reflection(beta, phi0, e0, h0, Z_over_Z0):
    """Returns dict(e_r, h_r, E_g, E_r, H_g, H_r, K_g, K_r) (g: incident, r: reflected). Units: k = 2 pi, Z0 = 1."""
    k = 2*mp.pi
    kt, kz = k*mp.sin(beta), k*mp.cos(beta)
    Z = mp.mpc(Z_over_Z0)
    Kg = [-kt*mp.cos(phi0), -kt*mp.sin(phi0), kz]
    Kr = [kt*mp.cos(phi0), -kt*mp.sin(phi0), kz]
    # incident E vector: K_g . E = 0 and (K_g x E)_z / k = h0
    A = mp.matrix([[Kg[0], Kg[1]], [-Kg[1], Kg[0]]])
    b = mp.matrix([-kz*mp.mpc(e0), k*mp.mpc(h0)])
    xy = mp.lu_solve(A, b)
    Eg = [xy[0], xy[1], mp.mpc(e0)]
    Hg = [v/k for v in _cross(Kg, Eg)]
    # reflected: unknown E_r = (x, y, z)
    # H_r = K_r x E_r / k  ->  H_ry = (Kr_z x - Kr_x z)/k,  H_rz = (Kr_x y - Kr_y x)/k
    M = mp.matrix(3, 3)
    r = mp.matrix(3, 1)
    M[0, 0], M[0, 1], M[0, 2] = Kr[0], Kr[1], Kr[2]
    r[0] = 0
    # E_y + Z H_z = 0:  (Eg_y + y) + Z (Hg_z + (Kr_x y - Kr_y x)/k) = 0
    M[1, 0], M[1, 1], M[1, 2] = -Z*Kr[1]/k, 1 + Z*Kr[0]/k, 0
    r[1] = -(Eg[1] + Z*Hg[2])
    # E_z - Z H_y = 0:  (Eg_z + z) - Z (Hg_y + (Kr_z x - Kr_x z)/k) = 0
    M[2, 0], M[2, 1], M[2, 2] = -Z*Kr[2]/k, 0, 1 + Z*Kr[0]/k
    r[2] = -(Eg[2] - Z*Hg[1])
    Er = mp.lu_solve(M, r)
    Er = [Er[0], Er[1], Er[2]]
    Hr = [v/k for v in _cross(Kr, Er)]
    return dict(e_r=Er[2], h_r=Hr[2], E_g=Eg, E_r=Er, H_g=Hg, H_r=Hr, K_g=Kg, K_r=Kr)
