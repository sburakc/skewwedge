"""skewwedge.spectral — spectral solver for the GENERAL wedge with two impedance faces at skew incidence (numpy, double precision).

Notation and sign conventions are the SAME as in skewwedge.exact:
  * Time exp(+jwt). k = 2 pi/lambda, lambda = 1 (lengths in wavelengths; no specific frequency).
  * Edge on the z axis; faces phi = +Phi (upper) and phi = -Phi (lower); field region |phi| < Phi; exterior wedge angle 2Phi.
  * Impedance with capital Z; sin(theta_pm) = Z0/Z_pm. PEC: Z = 0.
  * Incident plane wave from the direction phi0: exp[j k_t rho cos(phi - phi0)] exp(-j k_z z), k_t = k sin(beta), k_z = k cos(beta)
    (beta = pi/2: incidence normal to the edge). Amplitudes e0 = E_z, h0 = Z0 H_z.
  * Sommerfeld representation: u(rho, phi) = (1/2 pi j) int_gamma exp(j k_t rho cos(alpha)) s(alpha + phi) d alpha; spectra S = (s_e, s_h).
  * Face conditions (coupled functional equations; Nepa et al. 2007, Eqs. (5a)-(5b)):
        A_+(a) S(Phi + a) = A_+(-a) S(Phi - a),      A_-(a) S(-Phi + a) = A_-(-a) S(-Phi - a),
        A_pm(a) = [[sin(a) +- sin(beta) sin(theta_pm), -cos(beta) cos(a)], [cos(beta) cos(a), sin(a) +- sin(beta)/sin(theta_pm)]].
    PEC face: s_e even, s_h odd (about that face).

Modules:
  core        — reflection matrices M_pm(a) = A_pm(a)^-1 A_pm(-a); vector Fredholm equation (second kind, smooth kernel); representation
                formula inside the strip and analytic continuation outside; mirror reduction for a PEC face (symmetric wedge of double angle).
  field       — Sommerfeld contour integral (low contour; no loss of digits in double precision).
  aposteriori — (a) functional-equation residual, (b) pole count in the strip, (c) growth / edge exponent.
  adaptive_field — field on a contour whose height adapts to the spectrum (used for the error survey).
  mirror      — PEC-face wrapper for the survey cases (mirror reduction + adaptive field).
  far_field   — diffraction coefficient D(phi) from the spectrum.
"""
