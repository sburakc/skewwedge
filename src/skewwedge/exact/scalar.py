"""scalar.py — kernel functions of the scalar Maliuzhinets problem.

Scalar problem (time exp(+jwt); u satisfies the Helmholtz equation with wavenumber kappa; faces at phi = +-Phi):
    Z face (impedance):  (1/rho) du/dphi +- j kappa sin(v_pm) u = 0   (phi = +-Phi)   <=>  du/dn = j kappa sin(v) u, n into the field region
    D face (Dirichlet):  u = 0
    N face (Neumann):    du/dphi = 0
With the Sommerfeld representation u = (1/2 pi j) int_gamma exp(j kappa rho cos(alpha)) s(alpha + phi) d alpha the boundary conditions
become the functional equations of the spectral function
    Z:  (sin(alpha) +- sin(v_pm)) s(alpha +- Phi) = (-sin(alpha) +- sin(v_pm)) s(-alpha +- Phi)
    D:  s(alpha +- Phi) =  s(-alpha +- Phi)
    N:  s(alpha +- Phi) = -s(-alpha +- Phi)
((1/rho) d/dphi -> j kappa sin(alpha) by integration by parts; gamma is point symmetric, so the integral vanishes for every rho
when the integrand is even in alpha, under the growth condition).

General solution:  s(alpha') = Psi(alpha') * F(w),   w = sin(pi alpha'/2Phi)   (w is even about both faces)
    Psi = Psi_upper * Psi_lower,
    Z face:  Psi_upper = psi_Phi(alpha' + Phi + pi/2 - v_+) psi_Phi(alpha' + Phi - pi/2 + v_+),
             Psi_lower = psi_Phi(alpha' - Phi - pi/2 + v_-) psi_Phi(alpha' - Phi + pi/2 - v_-)
    N face:  Psi_upper = cos(pi(alpha' + Phi)/4Phi),   Psi_lower = cos(pi(alpha' - Phi)/4Phi)
    D face:  1
Growth: for |Im alpha'| -> inf the Z and N factors grow as exp(pi |Im alpha'|/4Phi), the D factor as 1; |w| ~ exp(pi |Im alpha'|/2Phi)/2.
For Re v in (0, pi/2], Psi has neither zeros nor poles in the closed strip |Re alpha'| <= Phi (zeros at alpha' = +-(Phi + v), ...).

Face notation: ('Z', v) | ('N',) | ('D',).
"""
import mpmath as mp

from .maliuzhinets import psi


def w_value(ap, Phi):
    return mp.sin(mp.pi*ap/(2*Phi))


def face_factor(ap, Phi, face, upper, corrupt=None):
    """Kernel factor of one face. upper=True: face phi = +Phi; False: face phi = -Phi.
    corrupt (negative control): {'psi_sign': True} v -> -v in one psi argument;  {'Phi_psi': Phi'} wrong angle in psi."""
    kind = face[0]
    sgn = 1 if upper else -1
    if kind == 'D':
        return mp.mpc(1)
    if kind == 'N':
        return mp.cos(mp.pi*(ap + sgn*Phi)/(4*Phi))
    th = face[1]
    Phi_psi = Phi
    s1 = 1
    if corrupt:
        if corrupt.get('Phi_psi') is not None:
            Phi_psi = corrupt['Phi_psi']
        if corrupt.get('psi_sign'):
            s1 = -1
    return psi(ap + sgn*Phi + sgn*(mp.pi/2 - s1*th), Phi_psi)*psi(ap + sgn*Phi - sgn*(mp.pi/2 - th), Phi_psi)


def kernel(ap, Phi, upper, lower, corrupt_upper=None, corrupt_lower=None):
    """Psi(alpha') = Psi_upper(alpha') Psi_lower(alpha')."""
    return face_factor(ap, Phi, upper, True, corrupt_upper)*face_factor(ap, Phi, lower, False, corrupt_lower)


def growth_exponent(Phi, upper, lower):
    """Psi ~ exp(g |Im alpha'|):  g = (pi/4Phi) * (number of non-Dirichlet faces)."""
    n = (0 if upper[0] == 'D' else 1) + (0 if lower[0] == 'D' else 1)
    return n*mp.pi/(4*Phi)


def max_degree(Phi, upper, lower, upper_bound=1):
    """Largest degree of the polynomial part of F(w): the largest integer p with Psi*w^p = O(exp(upper_bound*|Im alpha'|))
    (p < 0: no polynomial part). upper_bound = 1: normal-component spectrum at skew incidence; 0: bounded spectrum."""
    g = growth_exponent(Phi, upper, lower)
    p = (upper_bound - g)/(mp.pi/(2*Phi))
    return int(mp.floor(p + mp.mpf(10)**(-12)))


def solve_angle(sin_val):
    """sin(v) = value -> v (principal branch; for Re sin(v) > 0, Re v in (0, pi/2])."""
    return mp.asin(mp.mpc(sin_val))
