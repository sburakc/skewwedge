"""skewwedge.exact — exact-solution library of the impedance wedge (Python/mpmath, arbitrary precision).

Notation and sign conventions (all modules):
  * Time dependence exp(+jwt). k = 2*pi/lambda, lambda = 1 (lengths in wavelengths; no specific frequency).
  * Edge on the z axis. Faces at phi = +Phi (upper) and phi = -Phi (lower); field region |phi| < Phi, exterior angle 2*Phi.
    Phi = pi is a half plane (on the negative x axis), Phi = 3*pi/4 a right-angled wedge, Phi = pi/2 a plane.
  * Impedance written with a capital Z; sin(theta_pm) = Z0/Z_pm (theta may be complex; Re sin(theta) > 0 for a passive surface).
    PEC: Z = 0.
  * Leontovich condition: E_tan = Z (n x H), n the unit normal pointing from the surface into the field region.
  * Incident plane wave from the direction phi0: exp[j k_t rho cos(phi - phi0)] exp(-j k_z z), k_t = k sin(beta),
    k_z = k cos(beta), beta the skewness angle (beta = pi/2: incidence normal to the edge).
  * Sommerfeld representation: u(rho, phi) = (1/2 pi j) int_gamma exp(j k_t rho cos(alpha)) s(alpha + phi) d alpha, gamma = gamma_+ U gamma_-;
    gamma_+: 3pi/2 + j inf -> 3pi/2 + j b0 -> -pi/2 + j b0 -> -pi/2 + j inf;  gamma_- = -gamma_+ (point symmetry).
    s(alpha') is the spectral function; in the basic strip |Re alpha'| <= Phi its only pole is alpha' = phi0 (residue = incident amplitude).
  * Maliuzhinets function psi_Phi(z): maliuzhinets.py.

Modules: basics (Gauss-Legendre, helpers), maliuzhinets (psi_Phi), scalar (scalar Maliuzhinets kernel), normal_incidence (Class 1),
skew_incidence (Classes 2, 3 and side classes), unit_impedance (Class 4), sommerfeld (field), aposteriori (residual, pole count, growth),
closed_forms (independent closed-form references: plane reflection, PEC half plane).
"""
