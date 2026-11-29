"""skewwedge — diffraction of a skew-incident plane wave by a wedge with two different impedance faces.

Subpackages
  exact     exact solutions of the solvable classes (Python/mpmath, arbitrary precision): Maliuzhinets function,
            Class 1 (normal incidence), Classes 2 and 3 and side classes (skew incidence), Class 4 (unit impedance),
            Sommerfeld integral, a posteriori checks, closed-form references.
  spectral  general spectral solver for two impedance faces (numpy, double precision): vector Fredholm equation of
            the second kind, Sommerfeld field on low and adaptive contours, diffraction coefficient, spectral checks.
  fem       independent second solver, FEM-PML (NGSolve; optional dependency), and far-field coefficient fitting.
  survey    the Sobol plan of the 1 000-case error survey and the case -> solver/job conversions.

Conventions (all modules)
  * Time dependence exp(+jwt). k = 2*pi/lambda with lambda = 1: lengths are in wavelengths; no specific frequency.
  * Edge on the z axis; faces at phi = +Phi (upper) and phi = -Phi (lower); field region |phi| < Phi; exterior angle 2*Phi.
  * Surface impedance Z with sin(theta) = Z0/Z (theta complex in general; Re sin(theta) > 0 for a passive face). PEC: Z = 0.
  * Incident plane wave from the direction phi0: exp[j k_t rho cos(phi - phi0)] exp(-j k_z z), k_t = k sin(beta),
    k_z = k cos(beta); beta = pi/2 is normal incidence. Amplitudes e0 = E_z, h0 = Z0 H_z.
"""
__version__ = "1.0.0"
