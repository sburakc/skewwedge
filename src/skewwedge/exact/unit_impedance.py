"""unit_impedance.py — CLASS 4: unit-impedance wedge (Z_+ = Z_- = Z0, sin(theta_pm) = 1), arbitrary Phi, skew incidence. Closed form (single integral).

NOTATION: as in the rest of the package (exp(+jwt), faces phi = +-Phi, sin(theta) = Z0/Z, S = (s_e, s_h), s_e = spectrum of E_z, s_h = spectrum of Z0 H_z).

DERIVATION. For sin(theta_pm) = 1 the face matrix (Eq. (7) of the paper)
    A_pm(a) = (sin(a) +- sin(beta)) I + cos(beta) cos(a) [[0, -1], [1, 0]]
commutes with the same constant matrix on both faces; eigenvectors (1, -+j). For u_sigma = (s_e + j sigma s_h)/2 (sigma = +-1; S = u_+ (1, -j) + u_- (1, j))
    [1 + sin(a + c)] u_sigma(Phi + a) = [1 - sin(a - c)] u_sigma(Phi - a),      [1 - sin(a + c)] u_sigma(-Phi + a) = [1 + sin(a - c)] u_sigma(-Phi - a),
    c = j sigma kappa,  kappa = ln cot(beta/2)  (cosh(kappa) = 1/sin(beta), sinh(kappa) = cot(beta);  sin(a) + j sigma cos(beta) cos(a) = sin(beta) sin(a + j sigma kappa)).
These are two DECOUPLED scalar first-order difference equations. The coefficients are NOT rational functions of sin(a) (the shift c has the
same sign in numerator and denominator), so the solution cannot be written with products of psi_Phi; by Fourier transformation
(Maliuzhinets / Tuzhilin route):
    ln Psi_sigma(alpha) = -2 int_0^inf { sinh((pi/2 - c)s) [cosh(s(alpha + Phi)) - 1] + sinh((pi/2 + c)s) [cosh(s(alpha - Phi)) - 1] } / [ s sinh(pi s) sinh(2 Phi s) ] ds,
    |Re alpha| < Phi + pi/2;      Psi_sigma has no zeros and no poles in the strip,  Psi_sigma = O(exp(pi |Im alpha|/2Phi)).
    u_sigma(alpha) = r_sigma sigma0(alpha) Psi_sigma(alpha)/Psi_sigma(phi0),   sigma0(alpha) = mu cos(mu phi0)/(sin(mu alpha) - sin(mu phi0)),  mu = pi/2Phi,   r_sigma = (e0 + j sigma h0)/2.
    s_e = u_+ + u_-,   s_h = -j (u_+ - u_-).
(Building block: the solution of w(Phi + a) - w(Phi - a) = ln[sin((v - a)/2)/sin((v + a)/2)], w(-Phi + a) = w(-Phi - a) is
 w(alpha) = -int_0^inf sinh((pi - v)s)[cosh(s(alpha + Phi)) - 1]/[s sinh(pi s) sinh(2 Phi s)] ds; v = pi/2 + c on the upper face, v = pi/2 - c on
 the lower face, both squared. The product of the v and pi - v blocks is the Maliuzhinets factor psi_Phi(alpha + Phi + pi/2 - v) psi_Phi(alpha + Phi - pi/2 + v)/psi_Phi(pi/2 - v)^2.)
Outside the strip: u(alpha) = R_+(alpha - Phi) u(2Phi - alpha) (Re alpha > Phi), u(alpha) = R_-(alpha + Phi) u(-2Phi - alpha) (Re alpha < -Phi);
    R_+(a) = [1 - sin(a - c)]/[1 + sin(a + c)],  R_-(a) = [1 + sin(a - c)]/[1 - sin(a + c)].

PUBLISHED FORM (Bernard 1998, Eqs. (16a), (21a), (23); isotropic limit case with eta_h = eta_e = 1): Bernard's balanced hybrid class
(eta_h eta_e = 1) at theta1_pm = pi/2 is this class;  Psi_sigma = Psi_an * exp(-j sigma v_an)  (bernard_mp below, coded as printed in the source).

COMPACT FORM (same solution; writing out c = j sigma kappa separates the sigma-dependent part; ln Psi_sigma = L_M + j sigma V):
    S(alpha) = sigma0(alpha) * [Psi_M(alpha)/Psi_M(phi0)] * [[cos(Delta), -sin(Delta)], [sin(Delta), cos(Delta)]] * (e0, h0)^T,      Delta(alpha) = V(alpha) - V(phi0),
    Psi_M(alpha) = psi_Phi(alpha + Phi + j kappa) psi_Phi(alpha + Phi - j kappa) psi_Phi(alpha - Phi + j kappa) psi_Phi(alpha - Phi - j kappa)
                   (Maliuzhinets product, v_pm = pi/2 -+ j kappa, sin(v) = 1/sin(beta)),
    V(alpha) = int_0^inf sin(kappa s) sinh(alpha s) / [ s sinh(pi s/2) cosh(Phi s) ] ds,      |Re alpha| < Phi + pi/2      (odd function; V = 0 at beta = pi/2).
WITH MALIUZHINETS FUNCTIONS ONLY (scaling s -> 2 Phi s/pi; agreement to 2.3e-30 in our checks):
    V(alpha) = j ln[ psi_Phi'(mu(alpha + j kappa)) / psi_Phi'(mu(alpha - j kappa)) ],      Phi' = pi^2/(8Phi),  mu = pi/(2Phi);      for real alpha V(alpha) = -2 arg psi_Phi'(mu(alpha + j kappa)).
    Hence e^{j Delta(alpha)} = T(phi0)/T(alpha),  T(alpha) = psi_Phi'(mu(alpha + j kappa))/psi_Phi'(mu(alpha - j kappa)).  (Phi = pi/2: psi_{pi/4}(z) = cos(z/2) -> T trigonometric.)
UnitImpedanceMp uses this form (psi_Phi and psi_Phi' from maliuzhinets.py); V_mp (Gauss-Legendre) and _lnPsi_mp (first form, mp.quad) are for cross checks only.

Two implementations: UnitImpedanceMp (mpmath, arbitrary precision; interface of exact.sommerfeld / exact.aposteriori) and UnitImpedanceNp
(numpy, double precision; interface of spectral.aposteriori).
"""
import mpmath as mp
import numpy as np


# ====================================================================================================== mpmath
def _lnPsi_mp(al, Phi, c):
    """ln Psi(alpha), |Re alpha| < Phi + pi/2 (mp.quad)."""
    al = mp.mpc(al)
    b1, b2 = mp.pi/2 - c, mp.pi/2 + c
    z1, z2 = al + Phi, al - Phi
    ratio = mp.pi/2 + 2*Phi - max(abs(z1.real), abs(z2.real))
    if ratio <= 0:
        raise ValueError("_lnPsi_mp: |Re alpha| < Phi + pi/2 is required")

    def f(s):
        s1, s2 = mp.sinh(z1*s/2), mp.sinh(z2*s/2)
        return (mp.sinh(b1*s)*2*s1*s1 + mp.sinh(b2*s)*2*s2*s2)/(s*mp.sinh(mp.pi*s)*mp.sinh(2*Phi*s))
    end = (mp.mp.dps + 8)*mp.log(10)/ratio
    step = min(mp.mpf(1)/2, 2/(1 + abs(al.imag)))
    point = [mp.mpf(0)]
    while point[-1] < end:
        point.append(point[-1] + step)
    return -2*mp.quad(f, point, maxdegree=10)


def _gl_mp(n):
    from skewwedge.exact.basics import gl
    return gl(n)


def V_mp(al, Phi, kappa, ngl=40):
    """V(alpha) = int_0^inf sin(kappa s) sinh(alpha s)/[s sinh(pi s/2) cosh(Phi s)] ds, |Re alpha| < Phi + pi/2. Composite Gauss-Legendre (panel <= 0.5; singularities s = +-j pi/2Phi, +-2j)."""
    al = mp.mpc(al)
    ratio = mp.pi/2 + Phi - abs(al.real)
    if ratio <= 0:
        raise ValueError("V_mp: |Re alpha| < Phi + pi/2 is required")
    if kappa == 0:
        return mp.mpc(0)
    end = (mp.mp.dps + 8)*mp.log(10)/ratio
    step = min(mp.mpf(1)/2, 2/(1 + abs(al.imag) + abs(kappa)))
    m = int(mp.ceil(end/step))
    x, w = _gl_mp(ngl)
    top = mp.mpc(0)
    half = step/2
    for i in range(m):
        mid = step*i + half
        for t, ww in zip(x, w):
            sv = mid + half*t
            top += ww*mp.sin(kappa*sv)*mp.sinh(al*sv)/(sv*mp.sinh(mp.pi*sv/2)*mp.cosh(Phi*sv))
    return top*half


def PsiM_mp(al, Phi, kappa):
    """Psi_M(alpha) = psi_Phi(alpha + Phi + j kappa) psi_Phi(alpha + Phi - j kappa) psi_Phi(alpha - Phi + j kappa) psi_Phi(alpha - Phi - j kappa)  (psi_Phi of maliuzhinets.py)."""
    from skewwedge.exact.maliuzhinets import psi
    al = mp.mpc(al)
    jk = mp.mpc(0, kappa)
    return psi(al + Phi + jk, Phi)*psi(al + Phi - jk, Phi)*psi(al - Phi + jk, Phi)*psi(al - Phi - jk, Phi)


class UnitImpedanceMp:
    """Class 4 (unit impedance), mpmath. Same interface as SkewIncidence (spectrum, residuals, rebuild, singularity_height)."""
    component_names = ("s_e", "s_h")

    def __init__(self, Phi, beta, phi0, e0=1, h0=0, corrupt=None):
        self.params = dict(Phi=Phi, beta=beta, phi0=phi0, e0=e0, h0=h0, corrupt=corrupt)
        self.Phi = mp.pi*Phi[0]/Phi[1] if isinstance(Phi, tuple) else mp.mpf(Phi)
        self.beta = mp.pi*beta[0]/beta[1] if isinstance(beta, tuple) else mp.mpf(beta)
        self.phi0 = mp.mpf(phi0)
        self.e0, self.h0 = mp.mpc(e0), mp.mpc(h0)
        self.corrupt = corrupt or {}
        self.sb, self.cb = mp.sin(self.beta), mp.cos(self.beta)
        self.kt_over_k = self.sb
        self.kappa = mp.log(mp.cot(self.beta/2))
        if self.corrupt.get('kappa_sign'):                    # NEGATIVE CONTROL: sigma <-> -sigma (sign of c reversed)
            self.kappa = -self.kappa
        self.kappa_beta = abs(self.kappa)
        self.singularity_height = self.kappa_beta
        self.mu = mp.pi/(2*self.Phi)
        self.sin_upper = self.sin_lower = mp.mpc(1)
        self.lower_pec = False
        self.Phid = mp.pi**2/(8*self.Phi)
        self._V0 = self._V(self.phi0)
        self._P0 = PsiM_mp(self.phi0, self.Phi, self.kappa)
        self._cache = {}

    def rebuild(self):
        return type(self)(**self.params)

    def _V(self, al):
        if self.kappa == 0:
            return mp.mpc(0)
        if self.corrupt.get('V_integral'):                       # cross check: V from the integral (slow)
            return V_mp(al, self.Phi, self.kappa)
        from skewwedge.exact.maliuzhinets import psi
        jk = mp.mpc(0, self.kappa)
        return 1j*mp.log(psi(self.mu*(al + jk), self.Phid)/psi(self.mu*(al - jk), self.Phid))

    def _common(self, al):
        """(g, Delta): g = sigma0 Psi_M(alpha)/Psi_M(phi0), Delta = V(alpha) - V(phi0); once per alpha (shared by both sigma)."""
        al = mp.mpc(al)
        an = (mp.nstr(al.real, mp.mp.dps), mp.nstr(al.imag, mp.mp.dps), mp.mp.dps)
        if an not in self._cache:
            if len(self._cache) > 4000:
                self._cache.clear()
            g = self.mu*mp.cos(self.mu*self.phi0)/(mp.sin(self.mu*al) - mp.sin(self.mu*self.phi0))*PsiM_mp(al, self.Phi, self.kappa)/self._P0
            D = self._V(al) - self._V0
            if self.corrupt.get('no_V'):                        # NEGATIVE CONTROL: no rotation (Maliuzhinets product only)
                D = mp.mpc(0)
            self._cache[an] = (g, D)
        return self._cache[an]

    def _u_strip(self, al, s):
        g, D = self._common(al)
        return (self.e0 + 1j*s*self.h0)/2*g*mp.exp(1j*s*D)

    def u(self, al, s):
        al = mp.mpc(al)
        c = 1j*s*self.kappa
        factor = mp.mpc(1)
        for _ in range(40):
            if al.real > self.Phi:
                a = al - self.Phi
                factor *= (1 - mp.sin(a - c))/(1 + mp.sin(a + c))
                al = 2*self.Phi - al
            elif al.real < -self.Phi:
                a = al + self.Phi
                factor *= (1 + mp.sin(a - c))/(1 - mp.sin(a + c))
                al = -2*self.Phi - al
            else:
                return factor*self._u_strip(al, s)
        raise RuntimeError("analytic continuation depth exceeded")

    def spectrum(self, al):
        up, um = self.u(al, 1), self.u(al, -1)
        return up + um, -1j*(up - um)

    def spectrum_integral(self, al):
        """From the integral representation only (no analytic continuation); |Re alpha| < Phi + pi/2. The (a) residual is measured with this: the continuation uses the face equation itself."""
        up, um = self._u_strip(mp.mpc(al), 1), self._u_strip(mp.mpc(al), -1)
        return up + um, -1j*(up - um)

    def incident_residues(self):
        return [(self.phi0, (self.e0, self.h0))]

    def residuals(self, a, spectrum=None):
        """Relative residual of Eqs. (6)-(7) of the paper (coupled, vector); same structure as SkewIncidence.residuals (sin(theta_pm) = 1)."""
        a = mp.mpc(a)
        sf = spectrum if spectrum is not None else self.spectrum
        sa, ca = mp.sin(a), mp.cos(a)
        sb, cb = self.sb, self.cb
        out = {}

        def even(p, m):
            return abs(sum(p) - sum(m))/max(abs(v) for v in p + m)
        ep, hp = sf(a + self.Phi)
        em, hm = sf(-a + self.Phi)
        out['upper_e'] = even([(sa + sb)*ep, -cb*ca*hp], [(-sa + sb)*em, -cb*ca*hm])
        out['upper_h'] = even([(sa + sb)*hp, cb*ca*ep], [(-sa + sb)*hm, cb*ca*em])
        ep, hp = sf(a - self.Phi)
        em, hm = sf(-a - self.Phi)
        out['lower_e'] = even([(sa - sb)*ep, -cb*ca*hp], [(-sa - sb)*em, -cb*ca*hm])
        out['lower_h'] = even([(sa - sb)*hp, cb*ca*ep], [(-sa - sb)*hm, cb*ca*em])
        return out

    def fields(self, I):
        e, h = I['1']
        ec, hc = I['cos']
        es, hs = I['sin']
        sb, cb = self.sb, self.cb
        return dict(e=e, h=h, E_rho=(cb*ec + hs)/sb, E_phi=(cb*es - hc)/sb, H_rho=(-es + cb*hc)/sb, H_phi=(ec + cb*hs)/sb)

    def boundary_residual(self, face_name, I):
        """Leontovich (Z = Z0): upper E_z = Z0 H_rho, E_rho = -Z0 H_z; signs reversed on the lower face. Relative."""
        F = self.fields(I)
        amp = max(abs(self.e0), abs(self.h0))
        sgn = 1 if face_name == 'upper' else -1
        r1 = abs(F['e'] - sgn*F['H_rho'])/max(abs(F['e']), abs(F['H_rho']), amp*mp.mpf(10)**(-6))
        r2 = abs(F['E_rho'] + sgn*F['h'])/max(abs(F['E_rho']), abs(F['h']), amp*mp.mpf(10)**(-6))
        return dict(Ez=r1, Erho=r2)


def bernard_mp(al, Phi, beta, phi0, D1, D2, theta1p=None, theta1m=None):
    """Bernard 1998, Eqs. (23) + (16a) + (21a), AS PRINTED IN THE SOURCE. theta1_pm = pi/2 -> Z_pm = Z0.
    v_an(alpha) = i sum_pm sum_eps eps int [e^{-nu(theta1_pm - i eps delta)} - e^{-nu(pi - theta1_pm + i eps delta)}]/(2(1 - e^{-nu pi})) * [-+(cosh(nu(alpha +- Phi)) - 1)]/(nu sinh(2 nu Phi)) d nu
    Psi_an(alpha) = prod_eps prod_pm exp int [e^{-nu(theta1_pm - i eps delta)} + e^{-nu(pi - theta1_pm + i eps delta)}]/(2(1 + e^{-nu pi})) * [1 - cosh(nu(alpha +- Phi))]/(nu sinh(2 nu Phi)) d nu
    delta = ln tan(beta/2);  (f1, f2) = Psi_an(alpha)/Psi_an(phi0) [[cos(Delta), sin(Delta)], [-sin(Delta), cos(Delta)]] (D1, D2) sigma(alpha),  Delta = v_an(alpha) - v_an(phi0).
    Only |Re alpha| <= Phi. Returns (f1, f2) = (s_e, s_h)."""
    Phi, beta, phi0 = mp.mpf(Phi), mp.mpf(beta), mp.mpf(phi0)
    th = {+1: mp.pi/2 if theta1p is None else mp.mpc(theta1p), -1: mp.pi/2 if theta1m is None else mp.mpc(theta1m)}
    dl = mp.log(mp.tan(beta/2))
    I = mp.mpc(0, 1)

    def van_lnpsi(a):
        a = mp.mpc(a)
        step = min(mp.mpf(1)/2, 2/(1 + abs(a.imag)))
        end = (mp.mp.dps + 8)*mp.log(10)/(mp.pi/2)
        point = [mp.mpf(0)]
        while point[-1] < end:
            point.append(point[-1] + step)

        def fv(nu):
            t = mp.mpc(0)
            for pm in (+1, -1):
                for ep in (+1, -1):
                    k1 = (mp.exp(-nu*(th[pm] - I*ep*dl)) - mp.exp(-nu*(mp.pi - th[pm] + I*ep*dl)))/(2*(1 - mp.exp(-nu*mp.pi)))
                    sh = mp.sinh(nu*(a + pm*Phi)/2)
                    t += ep*k1*(-pm*2*sh*sh)/(nu*mp.sinh(2*nu*Phi))
            return t

        def fp(nu):
            t = mp.mpc(0)
            for pm in (+1, -1):
                for ep in (+1, -1):
                    k2 = (mp.exp(-nu*(th[pm] - I*ep*dl)) + mp.exp(-nu*(mp.pi - th[pm] + I*ep*dl)))/(2*(1 + mp.exp(-nu*mp.pi)))
                    sh = mp.sinh(nu*(a + pm*Phi)/2)
                    t += k2*(-2*sh*sh)/(nu*mp.sinh(2*nu*Phi))
            return t
        return I*mp.quad(fv, point, maxdegree=10), mp.quad(fp, point, maxdegree=10)

    v, lp = van_lnpsi(al)
    v0, lp0 = van_lnpsi(phi0)
    mu = mp.pi/(2*Phi)
    sig = mu*mp.cos(mu*phi0)/(mp.sin(mu*mp.mpc(al)) - mp.sin(mu*phi0))
    D = v - v0
    g = mp.exp(lp - lp0)*sig
    return g*(mp.cos(D)*D1 + mp.sin(D)*D2), g*(-mp.sin(D)*D1 + mp.cos(D)*D2)


# ====================================================================================================== numpy
class UnitImpedanceNp:
    """Class 4 (unit impedance), double precision; S(alpha) -> (..., 2). ln Psi: composite Gauss-Legendre (s in [0, S_upper]), overflow-free exponential form."""

    def __init__(self, Phi, beta, phi0, e0=1.0, h0=0.0, S_upper=44.0, panel=0.2, ngl=16):
        self.Phi, self.beta, self.phi0 = float(Phi), float(beta), float(phi0)
        self.sb, self.cb = float(np.sin(beta)), float(np.cos(beta))
        self.e0, self.h0 = complex(e0), complex(h0)
        self.kappa = float(np.log(1/np.tan(self.beta/2))) if abs(self.beta - np.pi/2) > 1e-15 else 0.0
        self.mu = np.pi/(2*self.Phi)
        m = int(round(S_upper/panel))
        x, w = np.polynomial.legendre.leggauss(ngl)
        ends_ = panel*np.arange(m + 1)
        a, b = ends_[:-1], ends_[1:]
        self._s = (((a + b)/2)[:, None] + ((b - a)/2)[:, None]*x[None, :]).ravel()
        self._w = (((b - a)/2)[:, None]*w[None, :]).ravel()
        self._l0 = {s: self._lnPsi(np.array([self.phi0], complex), s)[0] for s in (1, -1)}

    def _lnPsi(self, al, sg, segment=400):
        al = np.asarray(al, complex).ravel()
        out = np.empty(al.size, complex)
        s, w, Phi = self._s, self._w, self.Phi
        c = 1j*sg*self.kappa
        small_ = s < 1.0
        sk, sb_ = s[small_], s[~small_]
        for i in range(0, al.size, segment):
            A = al[i:i + segment][:, None]
            top = np.zeros(A.shape[0], complex)
            for b, z in ((np.pi/2 - c, A + Phi), (np.pi/2 + c, A - Phi)):
                sh = np.sinh(z*sk[None, :]/2)
                f1 = np.sinh(b*sk)[None, :]*2*sh*sh/(sk*np.sinh(np.pi*sk)*np.sinh(2*Phi*sk))[None, :]
                top += f1 @ w[small_]
                e0_ = np.exp((b - np.pi - 2*Phi)*sb_)[None, :]
                f2 = (1 - np.exp(-2*b*sb_))[None, :]*(np.exp((b + z - np.pi - 2*Phi)*sb_[None, :]) + np.exp((b - z - np.pi - 2*Phi)*sb_[None, :]) - 2*e0_) \
                    / (sb_*(1 - np.exp(-2*np.pi*sb_))*(1 - np.exp(-4*Phi*sb_)))[None, :]
                top += f2 @ w[~small_]
            out[i:i + segment] = -2*top
        return out

    def _u_strip(self, al, sg):
        r = (self.e0 + 1j*sg*self.h0)/2
        L = self._lnPsi(al, sg) - self._l0[sg]
        return r*self.mu*np.cos(self.mu*self.phi0)/(np.sin(self.mu*al) - np.sin(self.mu*self.phi0))*np.exp(L)

    def u(self, al, sg, _depth=0):
        al = np.asarray(al, complex)
        flat = al.ravel()
        out = np.empty(flat.size, complex)
        c = 1j*sg*self.kappa
        x = flat.real
        inside = np.abs(x) <= self.Phi
        if inside.any():
            out[inside] = self._u_strip(flat[inside], sg)
        if _depth > 12:
            raise RuntimeError("analytic continuation depth exceeded")
        right = x > self.Phi
        if right.any():
            a = flat[right] - self.Phi
            out[right] = (1 - np.sin(a - c))/(1 + np.sin(a + c))*self.u(2*self.Phi - flat[right], sg, _depth + 1)
        left = x < -self.Phi
        if left.any():
            a = flat[left] + self.Phi
            out[left] = (1 + np.sin(a - c))/(1 - np.sin(a + c))*self.u(-2*self.Phi - flat[left], sg, _depth + 1)
        return out.reshape(al.shape)

    def S(self, al):
        al = np.asarray(al, complex)
        up, um = self.u(al, 1), self.u(al, -1)
        return np.stack([up + um, -1j*(up - um)], axis=-1)

    def S_integral(self, al):
        """From the integral representation only (no analytic continuation); |Re alpha| < Phi + pi/2 (full precision for |Re alpha| <= Phi + 0.7 with S_upper = 44).
        Test (a) is measured with this: the analytic continuation uses the face equation and satisfies it by construction."""
        al = np.asarray(al, complex)
        up, um = self._u_strip(al.ravel(), 1).reshape(al.shape), self._u_strip(al.ravel(), -1).reshape(al.shape)
        return np.stack([up + um, -1j*(up - um)], axis=-1)

    def D(self, phi):
        phi = np.asarray(phi, float)
        return np.exp(-1j*np.pi/4)/np.sqrt(2*np.pi)*(self.S(phi - np.pi) - self.S(phi + np.pi))
