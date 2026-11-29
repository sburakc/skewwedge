"""core.py — general wedge with two impedance faces at skew incidence: vector Fredholm equation (second kind) and evaluation of the spectrum.

METHOD (checked against the exact-solution library, the a posteriori tests and FEM)

1. Functional equations. S = (s_e, s_h)^T, face conditions
        S(Phi + a) = M_+(a) S(Phi - a),      S(-Phi + a) = M_-(a) S(-Phi - a),      M_pm(a) = A_pm(a)^-1 A_pm(-a)           (1)
   (A_pm: see __init__.py; coupled equations of Nepa et al. 2007, Eqs. (5a)-(5b), Osipov-Senior 2008, Eqs. (12)-(17)).
   Closed form (st = sin(theta_+); for the lower face st -> -sin(theta_-)):
        M(a) = { [1 - (1 + cos(beta)^2) sin(a)^2] I + sin(beta) (st - 1/st) sin(a) diag(1, -1) - cos(beta) sin(2a) J } / D(a),
        D(a) = det A(a) = (sin(beta) sin(a) + st)(sin(beta) sin(a) + 1/st),      J = [[0, 1], [-1, 0]].
   For |Im a| -> inf the matrices of both faces tend to the SAME constant: M_inf = -[(1 + cos(beta)^2) I - 2j cos(beta) J]/sin(beta)^2
   (Im a -> +inf); the difference is O(e^{-|Im a|}).

2. Double strip. Putting a = Phi + alpha and a = alpha - Phi in (1) gives
        S(alpha + 2Phi) = M_+(Phi + alpha) S(-alpha),      S(alpha - 2Phi) = M_-(alpha - Phi) S(-alpha)                    (2)
   i.e. the values on both edges of a strip of width 4Phi are tied to the values on ONE line inside the strip (structure of
   Lyalinov-Zhu 2007, Eq. (8)). No elimination is made here; the difference is taken:
        S(alpha + 2Phi) - S(alpha - 2Phi) = dM(alpha) S(-alpha),      dM(alpha) = M_+(Phi + alpha) - M_-(alpha - Phi) = O(e^{-|Im alpha|}).    (3)

3. Cauchy representation. S is meromorphic in the strip Pi_eps = {-2Phi - eps < Re alpha < 2Phi - eps}; its poles: the incident wave(s),
   the once-reflected geometrical-optics pole and (only for Phi > pi + Re v, i.e. in mirror problems) face poles. With the 4Phi-periodic
   kernel nu cot(nu(tau - alpha)) (nu = pi/4Phi)
        S(alpha) = (1/8Phi) int_{-inf}^{inf} [tan(nu(alpha + eps - jt)) I + cos(beta) J] H(t) dt + sum_p [nu cot(nu(alpha - alpha_p)) I - nu cos(beta) J] r_p,   (4)
        H(t) = dM(-eps + jt) S(eps - jt).
   The constant term (terms with cos(beta) J) follows from S(+j inf) = M_inf S(-j inf) (limit of the face condition at infinity;
   edge condition S = O(1)). Written on the line alpha = eps - j tau, (4) becomes a SECOND-KIND Fredholm equation for
   phi(tau) = S(eps - j tau) with a smooth, exponentially decaying kernel. NO special function (Maliuzhinets psi_Phi, chi_Phi) is needed.
   Discretization: trapezoidal rule (analytic integrand -> exponential convergence).

4. Poles and residues. Incident: alpha_0 (residue r_0 = (e0, h0)). Reflected: if Re alpha_0 > eps then 2Phi - alpha_0, r = -M_+(Phi - alpha_0) r_0;
   otherwise -2Phi - alpha_0, r = -M_-(-Phi - alpha_0) r_0. Face poles: D_+(a_p) = 0, 0 < Re a_p < Phi - eps -> alpha_p = Phi + a_p,
   r_p = Res M_+(a_p) S(Phi - a_p) (unknown; S(Phi - a_p) from (4)), and similarly for the lower face. For a real wedge (Phi <= pi,
   Re v > 0) no face pole falls inside Pi_eps.

5. PEC face. If the lower face is PEC, s_e is even and s_h is odd about -Phi; the problem is equivalent to the two-source problem
   (alpha_0 and its mirror image; residues (e0, h0) and (-e0, h0)) of the symmetric wedge of half angle 2Phi with both faces Z_+
   (sigma_z A_+(-a) sigma_z = -A_-(a) at theta_- = theta_+).

6. Outside the strip. Analytic continuation with (1) outside |Re alpha| <= Phi.

Numerical settings: eps (shift) and h (step) are chosen from the distance d of the singularity of the kernel and of the solution
nearest to the real t axis (h = min(h_upper, d/6) -> trapezoidal error ~ exp(-2 pi d/h) <= 4e-17); truncation |t| <= T (dM ~ e^{-|t|}).
"""
import numpy as np

J2 = np.array([[0, 1], [-1, 0]], dtype=complex)
I2 = np.eye(2, dtype=complex)
SIGZ = np.array([[1, 0], [0, -1]], dtype=complex)


def ctan(z):
    """tan(z), without overflow for large |Im z|."""
    z = np.asarray(z, dtype=complex)
    out = np.empty(z.shape, dtype=complex)
    up = z.imag >= 0
    e = np.exp(2j*z[up])
    out[up] = 1j*(1 - e)/(1 + e)
    e = np.exp(-2j*z[~up])
    out[~up] = -1j*(1 - e)/(1 + e)
    return out


def ccot(z):
    return -ctan(np.asarray(z, dtype=complex) + np.pi/2)


def A_matrix(a, sb, cb, st):
    """A(a) = [[sin(a) + sb*st, -cb cos(a)], [cb cos(a), sin(a) + sb/st]] (upper face: st = sin(theta_+); lower face: st = -sin(theta_-))."""
    a = np.asarray(a, dtype=complex)
    s, c = np.sin(a), np.cos(a)
    A = np.empty(a.shape + (2, 2), dtype=complex)
    A[..., 0, 0] = s + sb*st
    A[..., 0, 1] = -cb*c
    A[..., 1, 0] = cb*c
    A[..., 1, 1] = s + sb/st
    return A


def M_num_den(a, sb, cb, st):
    """M(a) = N(a)/D(a): numerator matrix N, denominator D and D'(a)."""
    a = np.asarray(a, dtype=complex)
    s, c = np.sin(a), np.cos(a)
    D = (sb*s + st)*(sb*s + 1/st)
    dD = sb*c*((sb*s + 1/st) + (sb*s + st))
    d = 1 - (1 + cb**2)*s*s
    b = sb*(st - 1/st)*s
    o = 2*cb*s*c
    N = np.empty(a.shape + (2, 2), dtype=complex)
    N[..., 0, 0] = d + b
    N[..., 0, 1] = -o
    N[..., 1, 0] = o
    N[..., 1, 1] = d - b
    return N, D, dD


def M_matrix(a, sb, cb, st):
    """Reflection matrix M(a) = A(a)^-1 A(-a) (closed form). diag(1, -1) if st = 'PEC'."""
    if isinstance(st, str):
        a = np.asarray(a, dtype=complex)
        return np.broadcast_to(SIGZ, a.shape + (2, 2)).copy()
    N, D, _ = M_num_den(a, sb, cb, st)
    return N/D[..., None, None]


def den_zeros(sb, st, lo, hi):
    """Zeros of D(a) = (sb sin(a) + st)(sb sin(a) + 1/st), lo < Re a < hi."""
    out = []
    for y in (-st/sb, -1/(st*sb)):
        a0 = np.arcsin(complex(y))
        for m in range(-3, 4):
            for a in (a0 + 2*np.pi*m, np.pi - a0 + 2*np.pi*m):
                if lo < a.real < hi and not any(abs(a - b) < 1e-9 for b in out):
                    out.append(complex(a))
    return out


class ZZ:
    """Core problem: wedge of half angle Phi with two impedance faces (st_+ = sin(theta_+), st_- = sin(theta_-)); sources = [(alpha_0, r_0), ...]
    (poles in the basic strip and residue vectors; for the actual incident wave alpha_0 = phi0, r_0 = (e0, h0)). Phi <= 2 pi."""

    def __init__(self, Phi, sb, cb, stp, stm, sources, eps=None, h=None, T=40.0, h_upper=0.1, corrupt=None):
        self.Phi, self.sb, self.cb = float(Phi), float(sb), float(cb)
        self.stp, self.stm = complex(stp), complex(stm)
        self.sources = [(complex(a), np.asarray(r, dtype=complex)) for a, r in sources]
        self.corrupt = corrupt or {}
        self.nu = np.pi/(4*self.Phi)
        self.T = float(T)
        if eps is None:
            eps = self._choose_eps()
        self.eps = float(eps)
        self.d = self._distance(self.eps)
        self.h = float(h) if h is not None else min(h_upper, self.d/6)
        n = int(np.ceil(self.T/self.h))
        self.t = self.h*np.arange(-n, n + 1)
        self._set_poles()
        self._solve()

    # ---- reflection matrices (of this core problem)
    def Mp(self, a):
        return M_matrix(a, self.sb, self.cb, self.stp)

    def Mm(self, a):
        return M_matrix(a, self.sb, self.cb, -self.stm)

    # ---- choice of eps and h
    def _distance(self, eps):
        """Distance of the singularity nearest to the real t axis: source poles (|Re alpha_0 - eps|), poles of dM, strip edge margin."""
        d = self.Phi - abs(eps)
        for a0, _ in self.sources:
            d = min(d, abs(a0.real - eps))
        for ap in den_zeros(self.sb, self.stp, -4*np.pi, 4*np.pi):
            d = min(d, abs(ap.real - (self.Phi - eps)))
        for ap in den_zeros(self.sb, -self.stm, -4*np.pi, 4*np.pi):
            d = min(d, abs(ap.real + self.Phi + eps))
        return d

    def _choose_eps(self):
        if self._distance(0.0) >= 0.45:
            return 0.0
        candidate = np.linspace(-0.6*self.Phi, 0.6*self.Phi, 121)
        dd = np.array([self._distance(e) for e in candidate])
        mx = dd.max()
        good = [e for e, v in zip(candidate, dd) if v >= 0.98*mx]
        return float(min(good, key=abs))

    # ---- poles inside Pi_eps
    def _set_poles(self):
        Phi, eps = self.Phi, self.eps
        self.known = []                                   # (alpha_p, r_p)
        for a0, r0 in self.sources:
            self.known.append((a0, r0))
            if self.corrupt.get('no_reflected'):
                continue
            upper_face = a0.real > eps
            if self.corrupt.get('reflected_wrong_face'):
                # NEGATIVE CONTROL (pole bookkeeping error): residue of the reflected pole with the matrix of the other face; same position modulo 4Phi
                if upper_face:
                    self.known.append((2*Phi - a0, -self.Mm(-Phi - a0) @ r0))
                else:
                    self.known.append((-2*Phi - a0, -self.Mp(Phi - a0) @ r0))
            elif upper_face:
                self.known.append((2*Phi - a0, -self.Mp(Phi - a0) @ r0))
            else:
                self.known.append((-2*Phi - a0, -self.Mm(-Phi - a0) @ r0))
        self.face = []                                       # (alpha_p, beta_p, R_p): r_p = R_p S(beta_p)
        for ap in den_zeros(self.sb, self.stp, 0.0, Phi - eps):
            N, _, dD = M_num_den(ap, self.sb, self.cb, self.stp)
            self.face.append((Phi + ap, Phi - ap, N/dD))
        for ap in den_zeros(self.sb, -self.stm, -(Phi + eps), 0.0):
            N, _, dD = M_num_den(ap, self.sb, self.cb, -self.stm)
            self.face.append((-Phi + ap, -Phi - ap, N/dD))

    # ---- parts of (4)
    def _P_known(self, al):
        al = np.asarray(al, dtype=complex)
        out = np.zeros(al.shape + (2,), dtype=complex)
        const = 0.0 if self.corrupt.get('no_constants') else self.cb*self.nu
        for ap, r in self.known:
            out += (self.nu*ccot(self.nu*(al - ap)))[..., None]*r - const*(J2 @ r)
        return out

    def _E_r(self, al):
        """Coefficient matrix of the face-pole residues: (m, 2, n_face, 2)."""
        al = np.asarray(al, dtype=complex)
        E = np.zeros((al.size, 2, len(self.face), 2), dtype=complex)
        const = 0.0 if self.corrupt.get('no_constants') else self.cb*self.nu
        for q, (aq, _, _) in enumerate(self.face):
            c = self.nu*ccot(self.nu*(al.ravel() - aq))
            E[:, :, q, :] = c[:, None, None]*I2[None] - const*J2[None]
        return E

    def _kernel(self, al):
        """tan(nu(alpha + eps - j t_j)): (m, N)."""
        al = np.asarray(al, dtype=complex).ravel()
        return ctan(self.nu*(al[:, None] + self.eps - 1j*self.t[None, :]))

    def _solve(self):
        t, h, Phi, eps, cb = self.t, self.h, self.Phi, self.eps, self.cb
        N, ny = len(t), len(self.face)
        self.dM = self.Mp(Phi - eps + 1j*t) - self.Mm(-Phi - eps + 1j*t)            # (N, 2, 2)
        cbJ = 0.0 if self.corrupt.get('no_constants') else cb
        JdM = np.einsum('ab,jbc->jac', J2, self.dM)
        al = eps - 1j*t
        K = self._kernel(al)                                                       # (N, N)
        A = -(h/(8*Phi))*(np.einsum('ij,jac->iajc', K, self.dM) + cbJ*JdM.transpose(1, 0, 2)[None])
        idx = np.arange(N)
        for a in range(2):
            A[idx, a, idx, a] += 1
        n = 2*N + 2*ny
        Ab = np.zeros((n, n), dtype=complex)
        rhs = np.zeros(n, dtype=complex)
        Ab[:2*N, :2*N] = A.reshape(2*N, 2*N)
        rhs[:2*N] = self._P_known(al).reshape(2*N)
        if ny:
            Ab[:2*N, 2*N:] = -self._E_r(al).reshape(2*N, 2*ny)
            beta = np.array([b for _, b, _ in self.face])
            Kb = self._kernel(beta)                                                # (ny, N)
            Eb = (h/(8*Phi))*(np.einsum('pj,jac->pajc', Kb, self.dM) + cbJ*JdM.transpose(1, 0, 2)[None])
            Erb = self._E_r(beta)
            Pb = self._P_known(beta)
            for p, (_, _, R) in enumerate(self.face):
                Ab[2*N + 2*p:2*N + 2*p + 2, :2*N] = -(np.einsum('ab,bjc->ajc', R, Eb[p])).reshape(2, 2*N)
                Ab[2*N + 2*p:2*N + 2*p + 2, 2*N:] = -(np.einsum('ab,bqc->aqc', R, Erb[p])).reshape(2, 2*ny)
                Ab[2*N + 2*p:2*N + 2*p + 2, 2*N + 2*p:2*N + 2*p + 2] += I2
                rhs[2*N + 2*p:2*N + 2*p + 2] = R @ Pb[p]
        x = np.linalg.solve(Ab, rhs)
        self.condition = None
        self.phi = x[:2*N].reshape(N, 2)
        self.r_face = x[2*N:].reshape(ny, 2)
        self.H = np.einsum('jab,jb->ja', self.dM, self.phi)
        self.Hsum = self.H.sum(axis=0)
        self.n_unknowns = n
        # truncation indicator: size of the integrand at the ends / its maximum
        g = np.abs(self.H).max(axis=1)
        self.tail_ratio = float(max(g[0], g[-1])/g.max())
        self._Ab = Ab if self.corrupt.get('keep_matrix') else None

    def condition_number(self):
        """2-norm condition number of the system matrix (on request; rebuilds the system)."""
        extra = dict(self.corrupt)
        extra['keep_matrix'] = True
        c = ZZ(self.Phi, self.sb, self.cb, self.stp, self.stm, self.sources, eps=self.eps, h=self.h, T=self.T, corrupt=extra)
        sv = np.linalg.svd(c._Ab, compute_uv=False)
        return float(sv.max()/sv.min()), float(sv.min()), float(sv.max())

    # ---- spectrum
    def S_strip(self, al):
        """Representation formula (4): |Re alpha + eps| < 2Phi (away from the edges). Returns (..., 2)."""
        al = np.asarray(al, dtype=complex)
        K = self._kernel(al)
        cbJ = 0.0 if self.corrupt.get('no_constants') else self.cb
        out = (self.h/(8*self.Phi))*(K @ self.H + cbJ*(J2 @ self.Hsum)[None, :])
        if len(self.face):
            out = out + np.einsum('iaqc,qc->ia', self._E_r(al), self.r_face)
        return out.reshape(al.shape + (2,)) + self._P_known(al)

    def S(self, al, _depth=0):
        """Spectrum for any alpha: (4) in the basic strip, analytic continuation with (1) outside."""
        al = np.asarray(al, dtype=complex)
        flat = al.ravel()
        out = np.empty((flat.size, 2), dtype=complex)
        x = flat.real
        inside = np.abs(x) <= self.Phi
        if inside.any():
            out[inside] = self.S_strip(flat[inside])
        if _depth > 12:
            raise RuntimeError("analytic continuation depth exceeded")
        right = x > self.Phi
        if right.any():
            a = flat[right]
            out[right] = np.einsum('iab,ib->ia', self.Mp(a - self.Phi), self.S(2*self.Phi - a, _depth + 1))
        left = x < -self.Phi
        if left.any():
            a = flat[left]
            out[left] = np.einsum('iab,ib->ia', self.Mm(a + self.Phi), self.S(-2*self.Phi - a, _depth + 1))
        return out.reshape(al.shape + (2,))


class Wedge:
    """General wedge (user interface). Face input: complex theta (sin(theta) = Z0/Z) or 'PEC'.

        c = Wedge(Phi=3*np.pi/4, beta=np.radians(50), phi0=0.7, upper=0.9+0.3j, lower=0.5-0.2j, e0=1, h0=0.3-0.6j)
        c.S(alpha) -> (..., 2): (s_e, s_h)

    Two impedance faces: the core problem directly. One PEC face: mirror reduction (half angle 2Phi, two sources)."""

    def __init__(self, Phi, beta, phi0, upper, lower, e0=1.0, h0=0.0, extra_sources=None, **settings):
        self.Phi, self.beta, self.phi0 = float(Phi), float(beta), float(phi0)
        self.sb, self.cb = float(np.sin(beta)), float(np.cos(beta))
        if abs(self.cb) < 1e-15:
            self.cb = 0.0
        self.e0, self.h0 = complex(e0), complex(h0)
        self.upper, self.lower = upper, lower
        self.upper_pec, self.lower_pec = isinstance(upper, str), isinstance(lower, str)
        self.stp = None if self.upper_pec else complex(np.sin(complex(upper)))
        self.stm = None if self.lower_pec else complex(np.sin(complex(lower)))
        self.kappa_beta = float(np.arccosh(1/self.sb))
        r0 = np.array([self.e0, self.h0])
        rg = np.array([-self.e0, self.h0])
        if self.upper_pec and self.lower_pec:
            raise ValueError("two PEC faces: outside the scope of this solver (a closed form exists)")
        if self.lower_pec:
            self.shift = self.Phi
            a0 = self.phi0 + self.Phi
            self.core = ZZ(2*self.Phi, self.sb, self.cb, self.stp, self.stp, [(a0, r0), (-a0, rg)], **settings)
        elif self.upper_pec:
            self.shift = -self.Phi
            a0 = self.phi0 - self.Phi
            self.core = ZZ(2*self.Phi, self.sb, self.cb, self.stm, self.stm, [(a0, r0), (-a0, rg)], **settings)
        else:
            self.shift = 0.0
            # extra_sources: only for NEGATIVE CONTROLS (a spurious pole added to the basic strip; another solution satisfying the equations)
            self.core = ZZ(self.Phi, self.sb, self.cb, self.stp, self.stm, [(self.phi0, r0)] + list(extra_sources or []), **settings)
        # face-pole angles (generalized Brewster angles): sin(v_H) = sin(theta)/sin(beta), sin(v_E) = 1/(sin(theta) sin(beta))
        self.vartheta = {}
        for name, st in (("upper", self.stp), ("lower", self.stm)):
            if st is not None:
                self.vartheta[name] = (complex(np.arcsin(st/self.sb)), complex(np.arcsin(1/(st*self.sb))))
        im = [abs(v.imag) for vv in self.vartheta.values() for v in vv]
        self.singularity_height = max(im + [self.kappa_beta])
        # For the upper height of the Sommerfeld contour (field.py): largest Im of the face poles that can enter the band -pi/2 <= Re alpha <= 3pi/2.
        # Poles: (Phi -+ phi) + pi + v (Im v) and (Phi -+ phi) + 2pi - v (-Im v; reaches the band edge only for Re v -> pi/2, on the face:
        # the case of real sin(theta)/sin(beta) > 1). Safe margin: -Im v is also counted if Re v > pi/2 - 0.6.
        ym = [0.0]
        for vv in self.vartheta.values():
            for v in vv:
                ym.append(v.imag)
                if v.real > np.pi/2 - 0.6:
                    ym.append(-v.imag)
        self.face_pole_im = max(ym)

    def S(self, al):
        return self.core.S(np.asarray(al, dtype=complex) + self.shift)

    def S_strip(self, al):
        """Representation formula only (no analytic continuation); valid in the strip Pi_eps of the core problem."""
        return self.core.S_strip(np.asarray(al, dtype=complex) + self.shift)

    # ---- face matrices of this (original) problem
    def A_upper(self, a):
        return A_matrix(a, self.sb, self.cb, self.stp)

    def A_lower(self, a):
        return A_matrix(a, self.sb, self.cb, -self.stm)

    def incident_residues(self):
        return [(self.phi0, (self.e0, self.h0))]

    def edge_exponent(self):
        """Expected edge exponent mu per component (mu_e, mu_h): spectrum S(alpha) = S(+-j inf) + O(e^{-mu |Im alpha|}), field = constant + O(rho^mu).
        Two impedance faces: min(1, pi/2Phi). One PEC face, skew incidence (coupled): pi/4Phi. One PEC face, normal incidence: E (Dirichlet
        on the PEC face) pi/4Phi, H (Neumann on the PEC face) pi/2Phi. (Static Meixner exponents; checked by test (c).)"""
        zz = min(1.0, np.pi/(2*self.Phi))
        if self.upper_pec or self.lower_pec:
            quarter = np.pi/(4*self.Phi)
            return (quarter, quarter if self.cb != 0.0 else zz)
        return (zz, zz)
