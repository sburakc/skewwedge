"""skew_incidence.py — CLASSES 2 and 3: exactly solvable impedance wedges at incidence skew to the edge.

Geometries covered (the upper face phi = +Phi is always an impedance face Z_+):
  CLASS 2  Phi = pi,     lower face impedance Z_- (Z_+ != Z_- free): half-plane with two impedance faces        (4 constants)
  CLASS 3  Phi = 3pi/4,  lower face PEC: right-angled wedge (interior angle pi/2) with one PEC face            (3 constants)
  side classes (same code): Phi = pi/2, lower Z_- -> two-part impedance plane (2 constants; for Z_+ = Z_- a uniform
  plane, checked against the independent plane reflection solution); Phi = pi, lower PEC (4); Phi = pi/2, lower PEC (2);
  Phi = pi/4, lower PEC (1).
Not covered: a wedge with two impedance faces whose normals are not parallel (general case; no closed form is known).

FORMULATION
Fields exp(jwt - j k_z z), k_t = k sin(beta), k_z = k cos(beta). e = E_z, h = Z0 H_z; both satisfy the Helmholtz equation with k_t.
Transverse fields (cylindrical):
    E_rho = -(j/k_t^2)(k_z de/drho + (k/rho) dh/dphi)        Z0 H_rho = (j/k_t^2)((k/rho) de/dphi - k_z dh/drho)
    E_phi = -(j/k_t^2)((k_z/rho) de/dphi - k dh/drho)        Z0 H_phi = -(j/k_t^2)(k de/drho + (k_z/rho) dh/dphi)
Leontovich (E_tan = Z n x H; on the upper face n = -phi_hat):  E_z = Z_+ H_rho, E_rho = -Z_+ H_z   (signs reversed on the lower face).
With the Sommerfeld representation of e and h (spectra s_e, s_h) the upper-face conditions are (sin(theta) = Z0/Z)
    F1(alpha) = (sin(alpha) + sin(beta) sin(theta_+)) s_e(alpha+Phi) - cos(beta) cos(alpha) s_h(alpha+Phi)     EVEN in alpha
    F2(alpha) = (sin(alpha) + sin(beta)/sin(theta_+)) s_h(alpha+Phi) + cos(beta) cos(alpha) s_e(alpha+Phi)     EVEN in alpha
Lower impedance face: sin(theta_+) -> -sin(theta_-), Phi -> -Phi;  lower PEC face: s_e(alpha-Phi) even, s_h(alpha-Phi) odd.
These are COUPLED functional difference equations (they decouple at cos(beta) = 0).

NORMAL-COMPONENT REDUCTION. Spectra of the components normal to the upper face (times sin(beta)):
    t_E(alpha') = -cos(beta) sin(alpha'-Phi) s_e(alpha') + cos(alpha'-Phi) s_h(alpha')          (E_n)
    t_H(alpha') = -cos(alpha'-Phi) s_e(alpha') - cos(beta) sin(alpha'-Phi) s_h(alpha')          (Z0 H_n)
satisfy DECOUPLED scalar Maliuzhinets equations on the upper face:
    t_H: sin(v) = sin(theta_+)/sin(beta),      t_E: sin(v) = 1/(sin(theta_+) sin(beta))
(because (sin(alpha) + sin(v)) t(alpha+Phi) is a combination of F1 and F2 with even coefficients). They also decouple on the lower
face when its normal is parallel to the upper normal (Phi = pi, pi/2; lower Z_-: same form with v_-; lower PEC: t_E Neumann,
t_H Dirichlet) or when the lower face is PEC and normal to the upper normal (Phi = 3pi/4, pi/4: t_E Dirichlet, t_H Neumann).
General solution (scalar.py):  t_X(alpha') = Psi_X(alpha') [ A_X/(w - w0) + sum_{p=0}^{P_X} C_{X,p} w^p ],  w = sin(pi alpha'/2Phi),
A_X from the pole of the incident wave; the polynomial degree from t = O(exp|Im alpha'|) (i.e. s_e, s_h = O(1)).

POLE ELIMINATION. The inverse transformation
    s_e = (-cos(beta) sin(alpha'-Phi) t_E - cos(alpha'-Phi) t_H)/Delta,   s_h = (cos(alpha'-Phi) t_E - cos(beta) sin(alpha'-Phi) t_H)/Delta,
    Delta = 1 - sin(beta)^2 sin(alpha'-Phi)^2
has poles at the zeros of Delta, alpha_p = alpha_c +- j kappa_beta (alpha_c = Phi + pi/2 + m pi, cosh(kappa_beta) = 1/sin(beta)).
They correspond to non-physical waves of the type exp(+-k_z rho). A zero residue at every alpha_p in the closed strip gives
        t_E(alpha_c + j s kappa_beta) - j s t_H(alpha_c + j s kappa_beta) = 0,      s = +-1
(the pair at the strip boundary alpha_c = -Phi reduces to one condition by the PEC symmetry). Number of conditions = number of
constants; the constants follow from a linear system. At beta = pi/2 the system does not degenerate (the two conditions become
t_E(alpha_c) = t_H(alpha_c) = 0) and the solution reduces to Class 1.
SIGN OF kappa_beta. kappa_beta in the condition is SIGNED: kappa_beta = ln cot(beta/2), i.e. cosh(kappa_beta) = 1/sin(beta) AND
sinh(kappa_beta) = cot(beta) (beta < pi/2: kappa_beta > 0; beta > pi/2: kappa_beta < 0). Reason: at x = alpha'-Phi = pi/2 + m pi + j y,
cosh(y) = 1/sin(beta), sin(x) = sigma/sin(beta) and cos(x) = -j sigma sinh(y) (sigma = (-1)^m); the numerator of s_e is
-sigma[cot(beta) t_E - j sinh(y) t_H] and that of s_h is -j sigma[sinh(y) t_E - j cot(beta) t_H]; both are proportional to
t_E - j s t_H only when sinh(y) = s cot(beta). With the unsigned choice kappa_beta = acosh(1/sin(beta)) the wrong pole is eliminated
for beta > pi/2: the spectrum is then not O(1), although the functional equations still hold.

RELATION TO THE LITERATURE. This is the route "solve with the normal components and fix the constants by eliminating the
non-physical poles" of the line Senior (1975-1986), Bucci-Franceschetti (1976), Vaccaro (1981), Senior-Volakis (1986) (described in
Lueneburg-Serbest 2000). The formulas here were set up from the derivation above and checked by the a posteriori tests, by the
Leontovich residual of the tangential fields (E_z, E_rho, H_z, H_rho) and by the independent plane reflection solution.
F1, F2 coincide sign by sign with Eqs. (5a)-(5b) of Nepa, Manara, Armogida, Osipov 2007 (Radio Sci. 42, RS6S33); their case (c)
solution is the isotropic subfamily sin(theta_+) sin(theta_-) = 1 of Class 2.
NOTE (constant freedom): a spectrum independent of alpha' gives zero field in the Sommerfeld representation. For impedance faces
F1, F2 (zero right-hand side) remove this freedom; in the full PEC limit s_e differs from the closed form by a constant
(measured: -(pi/2Phi) cos(beta) h0).

Usage:
    c = SkewIncidence(Phi=(1, 1), beta=mp.pi/3, phi0=0.4, upper=theta_plus, lower=theta_minus, e0=1, h0=0)
    c.spectrum(a) -> (s_e, s_h);  c.residuals(a);  c.constants;  c.condition_number
"""
import mpmath as mp

from . import scalar
from .normal_incidence import phi_value


class SkewIncidence:
    component_names = ("s_e", "s_h")

    def __init__(self, Phi, beta, phi0, upper, lower, e0=1, h0=0, corrupt=None):
        self.params = dict(Phi=Phi, beta=beta, phi0=phi0, upper=upper, lower=lower, e0=e0, h0=h0, corrupt=corrupt)
        self.Phi = phi_value(Phi)
        self.beta = mp.pi*beta[0]/beta[1] if isinstance(beta, tuple) else mp.mpf(beta)
        self.phi0 = mp.mpf(phi0)
        self.e0, self.h0 = mp.mpc(e0), mp.mpc(h0)
        self.corrupt = corrupt or {}
        self.sb, self.cb = mp.sin(self.beta), mp.cos(self.beta)
        self.kt_over_k = self.sb
        # signed kappa = ln cot(beta/2) (sinh(kappa) = cot(beta)) only at the condition/pole points (pole_points, delta_zeros);
        # kappa_beta = |kappa| is a sign-independent HEIGHT (singularity_height, ring radius).
        self.kappa_signed = mp.log(mp.cot(self.beta/2))
        self.kappa_beta = abs(self.kappa_signed)
        if isinstance(upper, str):
            raise ValueError("the upper face must be an impedance face (theta_+)")
        self.sin_upper = mp.sin(mp.mpc(upper))
        self.lower_pec = isinstance(lower, str)
        if self.lower_pec and lower.upper() != 'PEC':
            raise ValueError("lower face: theta_- or 'PEC'")
        self.sin_lower = None if self.lower_pec else mp.sin(mp.mpc(lower))
        if self.corrupt.get('swap_faces') and not self.lower_pec:          # negative control: Z_+ <-> Z_-
            self.sin_upper, self.sin_lower = self.sin_lower, self.sin_upper
        # geometry: 2Phi/pi integer -> parallel normals; only 4Phi/pi integer -> perpendicular (PEC required)
        q = 4*self.Phi/mp.pi
        qi = int(mp.nint(q))
        if abs(q - qi) > mp.mpf(10)**(-mp.mp.dps + 5) or qi not in (1, 2, 3, 4):
            raise ValueError("this method gives an exact solution only for Phi in {pi/4, pi/2, 3pi/4, pi}")
        self.parallel = (qi % 2 == 0)
        if not self.lower_pec and not self.parallel:
            raise ValueError("an impedance lower face requires Phi = pi/2 or pi (parallel normals); otherwise the lower face must be PEC")
        if qi == 4 and self.lower_pec:
            self.class_name = "side class: half-plane, lower face PEC, skew incidence"
        elif qi == 4:
            self.class_name = "Class 2: skew incidence, half-plane with two impedance faces"
        elif qi == 3:
            self.class_name = "Class 3: skew incidence, right-angled wedge with one PEC face (interior angle pi/2)"
        elif qi == 2:
            self.class_name = "side class: two-part plane (Phi = pi/2), skew incidence"
        else:
            self.class_name = "side class: concave right-angled corner (Phi = pi/4), lower face PEC, skew incidence"
        # scalar face types
        self.vH_upper = scalar.solve_angle(self.sin_upper/self.sb)
        self.vE_upper = scalar.solve_angle(1/(self.sin_upper*self.sb))
        self.H_upper, self.E_upper = ('Z', self.vH_upper), ('Z', self.vE_upper)
        if self.lower_pec:
            self.H_lower, self.E_lower = (('D',), ('N',)) if self.parallel else (('N',), ('D',))
        else:
            self.H_lower = ('Z', scalar.solve_angle(self.sin_lower/self.sb))
            self.E_lower = ('Z', scalar.solve_angle(1/(self.sin_lower*self.sb)))
        im = [abs(mp.im(y[1])) for y in (self.H_upper, self.E_upper, self.H_lower, self.E_lower) if y[0] == 'Z']
        self.singularity_height = max(im + [self.kappa_beta])
        self.w0 = scalar.w_value(self.phi0, self.Phi)
        x0 = self.phi0 - self.Phi
        res_E = -self.cb*mp.sin(x0)*self.e0 + mp.cos(x0)*self.h0
        res_H = -mp.cos(x0)*self.e0 - self.cb*mp.sin(x0)*self.h0
        factor = (mp.pi/(2*self.Phi))*mp.cos(mp.pi*self.phi0/(2*self.Phi))
        self.A_E = res_E*factor/self._Psi_E(self.phi0)
        self.A_H = res_H*factor/self._Psi_H(self.phi0)
        self.P_E = scalar.max_degree(self.Phi, self.E_upper, self.E_lower, 1)
        self.P_H = scalar.max_degree(self.Phi, self.H_upper, self.H_lower, 1)
        self._solve_constants()

    def rebuild(self):
        return type(self)(**self.params)

    # ---- scalar kernels
    def _Psi_E(self, ap):
        return scalar.kernel(ap, self.Phi, self.E_upper, self.E_lower, self.corrupt.get('E_upper'), self.corrupt.get('E_lower'))

    def _Psi_H(self, ap):
        return scalar.kernel(ap, self.Phi, self.H_upper, self.H_lower, self.corrupt.get('H_upper'), self.corrupt.get('H_lower'))

    # ---- pole elimination constants
    def pole_points(self):
        """Zeros of Delta in the closed strip: [(alpha_p, s)], condition t_E(alpha_p) - j s t_H(alpha_p) = 0; alpha_p = alpha_c + j s kappa, kappa SIGNED (ln cot(beta/2))."""
        out = []
        tol = mp.mpf(10)**(-mp.mp.dps + 6)
        kap = self.kappa_signed                            # signed: negative for beta > pi/2 (see the module header)
        m = -6
        while m <= 6:
            ac = self.Phi + mp.pi/2 + m*mp.pi
            if abs(ac + self.Phi) < tol:                     # on the line of the lower face: the pair reduces to one condition
                out.append((mp.mpc(-self.Phi, kap), 1))
            elif -self.Phi < ac < self.Phi:
                out.append((mp.mpc(ac, kap), 1))
                out.append((mp.mpc(ac, -kap), -1))
            m += 1
        return out

    def delta_zeros(self):
        """Zeros of Delta = 1 - sin(beta)^2 sin(alpha'-Phi)^2 in the band |Re alpha'| <= Phi + pi: [(alpha_p, s, position)], position in {'inside', 'bound', 'outer'}.
        For the correct solution the spectrum is regular at all of them (zero residue); 'inside' and 'bound' by the condition, 'outer' by itself.
        The label s has the same meaning as in pole_points (alpha_p = alpha_c + j s kappa, kappa signed); the point set does not depend on the sign."""
        out = []
        tol = mp.mpf(10)**(-mp.mp.dps + 6)
        for m in range(-8, 9):
            ac = self.Phi + mp.pi/2 + m*mp.pi
            if abs(ac) > self.Phi + mp.pi + tol:
                continue
            if abs(abs(ac) - self.Phi) < tol:
                position = 'bound'
            else:
                position = 'inside' if abs(ac) < self.Phi else 'outer'
            for s in (1, -1):
                out.append((mp.mpc(ac, s*self.kappa_signed), s, position))
        return out

    def _solve_constants(self):
        nE, nH = max(self.P_E + 1, 0), max(self.P_H + 1, 0)
        kn = self.pole_points()
        self.condition_number, self.n_constants = len(kn), nE + nH
        self.C_E, self.C_H = [mp.mpc(0)]*nE, [mp.mpc(0)]*nH
        self.system_condition_number = None
        if self.corrupt.get('no_constants'):                       # negative control: no pole elimination
            return
        if self.condition_number != self.n_constants:
            raise ValueError("number of conditions (%d) != number of constants (%d)" % (self.condition_number, self.n_constants))
        n = self.n_constants
        if n == 0:
            return
        sgn = -1 if self.corrupt.get('coupling_sign') else 1  # negative control: -j s -> +j s
        M = mp.matrix(n, n)
        r = mp.matrix(n, 1)
        for i, (ap, s) in enumerate(kn):
            pe, ph = self._Psi_E(ap), self._Psi_H(ap)
            w = scalar.w_value(ap, self.Phi)
            for p in range(nE):
                M[i, p] = pe*w**p
            for p in range(nH):
                M[i, nE + p] = -sgn*1j*s*ph*w**p
            r[i] = -(pe*self.A_E - sgn*1j*s*ph*self.A_H)/(w - self.w0)
        c = mp.lu_solve(M, r)
        self.C_E = [c[p] for p in range(nE)]
        self.C_H = [c[nE + p] for p in range(nH)]
        try:
            self.system_condition_number = mp.cond(M)
        except Exception:                                      # noqa: BLE001
            self.system_condition_number = None

    @property
    def constants(self):
        return dict(C_E=self.C_E, C_H=self.C_H)

    # ---- spectra
    def t_EH(self, ap):
        ap = mp.mpc(ap)
        w = scalar.w_value(ap, self.Phi)
        fe = self.A_E/(w - self.w0)
        fh = self.A_H/(w - self.w0)
        wp = mp.mpc(1)
        for p in range(max(len(self.C_E), len(self.C_H))):
            if p < len(self.C_E):
                fe += self.C_E[p]*wp
            if p < len(self.C_H):
                fh += self.C_H[p]*wp
            wp *= w
        return self._Psi_E(ap)*fe, self._Psi_H(ap)*fh

    def spectrum(self, ap):
        ap = mp.mpc(ap)
        tE, tH = self.t_EH(ap)
        S, C = mp.sin(ap - self.Phi), mp.cos(ap - self.Phi)
        D = 1 - self.sb**2*S*S
        return (-self.cb*S*tE - C*tH)/D, (C*tE - self.cb*S*tH)/D

    def incident_residues(self):
        return [(self.phi0, (self.e0, self.h0))]

    # ---- (a) residuals of the coupled functional equations
    def residuals(self, a, spectrum=None):
        """Relative residuals of the coupled functional equations of this problem. When `spectrum` is given (negative control),
        the equations are those of this object and the spectral function comes from outside."""
        a = mp.mpc(a)
        sf = spectrum if spectrum is not None else self.spectrum
        sa, ca = mp.sin(a), mp.cos(a)
        out = {}
        ep, hp = sf(a + self.Phi)
        em, hm = sf(-a + self.Phi)
        st = self.sin_upper

        def even(terms_plus, terms_minus):
            diff = sum(terms_plus) - sum(terms_minus)
            return abs(diff)/max(abs(v) for v in terms_plus + terms_minus)
        out['upper_e'] = even([(sa + self.sb*st)*ep, -self.cb*ca*hp], [(-sa + self.sb*st)*em, -self.cb*ca*hm])
        out['upper_h'] = even([(sa + self.sb/st)*hp, self.cb*ca*ep], [(-sa + self.sb/st)*hm, self.cb*ca*em])
        ep, hp = sf(a - self.Phi)
        em, hm = sf(-a - self.Phi)
        if self.lower_pec:
            out['lower_e'] = abs(ep - em)/max(abs(ep), abs(em))
            out['lower_h'] = abs(hp + hm)/max(abs(hp), abs(hm))
        else:
            st = self.sin_lower
            out['lower_e'] = even([(sa - self.sb*st)*ep, -self.cb*ca*hp], [(-sa - self.sb*st)*em, -self.cb*ca*hm])
            out['lower_h'] = even([(sa - self.sb/st)*hp, self.cb*ca*ep], [(-sa - self.sb/st)*hm, self.cb*ca*em])
        return out

    # ---- field components and Leontovich residual (coupled, with the TANGENTIAL components)
    def fields(self, I):
        """I: output of sommerfeld.integrals. Returns e = E_z, h = Z0 H_z, E_rho, E_phi, Z0 H_rho, Z0 H_phi."""
        e, h = I['1']
        ec, hc = I['cos']
        es, hs = I['sin']
        sb, cb = self.sb, self.cb
        return dict(e=e, h=h, E_rho=(cb*ec + hs)/sb, E_phi=(cb*es - hc)/sb, H_rho=(-es + cb*hc)/sb, H_phi=(ec + cb*hs)/sb)

    def boundary_residual(self, face_name, I):
        """Leontovich residuals on a face (phi = +-Phi): {'Ez': |E_z -+ Z H_rho|, 'Erho': |E_rho +- Z H_z|}, relative.
        On a PEC face |E_z| and |E_rho| (relative to the incident amplitude)."""
        F = self.fields(I)
        amp = max(abs(self.e0), abs(self.h0))
        if face_name == 'upper':
            zb = 1/self.sin_upper                                   # Z_+/Z0
            r1 = abs(F['e'] - zb*F['H_rho'])/max(abs(F['e']), abs(zb*F['H_rho']), amp*mp.mpf(10)**(-6))
            r2 = abs(F['E_rho'] + zb*F['h'])/max(abs(F['E_rho']), abs(zb*F['h']), amp*mp.mpf(10)**(-6))
        elif self.lower_pec:
            r1, r2 = abs(F['e'])/amp, abs(F['E_rho'])/amp
        else:
            zb = 1/self.sin_lower
            r1 = abs(F['e'] + zb*F['H_rho'])/max(abs(F['e']), abs(zb*F['H_rho']), amp*mp.mpf(10)**(-6))
            r2 = abs(F['E_rho'] - zb*F['h'])/max(abs(F['E_rho']), abs(zb*F['h']), amp*mp.mpf(10)**(-6))
        return dict(Ez=r1, Erho=r2)
