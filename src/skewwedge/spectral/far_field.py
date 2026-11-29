"""far_field.py — diffraction coefficient and far field from the spectral solver (skewwedge.spectral.core).

DERIVATION
Field u(rho, phi) = (1/2 pi j) int_gamma e^{j kappa cos(alpha)} S(alpha + phi) d alpha, kappa = k_t rho (same notation as the exact library).
The contour gamma = gamma_+ U gamma_- is deformed to the steepest-descent paths (SDP) through the saddle points alpha = +-pi:
alpha = +-pi + delta(tau),  delta(tau) = 2 asin(e^{j pi/4} tau/sqrt(2)),  e^{j kappa cos(alpha)} = e^{-j kappa} e^{-kappa tau^2},  tau in (-inf, inf)
(SDP(pi): pi/2 - j inf -> 3pi/2 + j inf; SDP(-pi): -3pi/2 - j inf -> -pi/2 + j inf). The closed contour gamma_+ - SDP(-pi) + gamma_- + SDP(pi)
is counter-clockwise:

    u = sum_{poles between the two SDPs} Res[e^{j kappa cos(alpha)} S(alpha + phi)]  +  (e^{-j kappa}/2 pi j) int e^{-kappa tau^2} [S(phi - pi + delta) - S(phi + pi + delta)] delta'(tau) d tau.

  * Residues: the real poles (incident, reflected by the faces) give the geometrical-optics field; the complex face poles
    (alpha' = +-(Phi + pi + v)) give the surface waves.
  * The saddle contribution is the diffracted cylindrical wave; leading term of the integral for kappa -> inf
    (delta'(0) = sqrt(2) e^{j pi/4}, int e^{-kappa tau^2} d tau = sqrt(pi/kappa)):

        u_d ~ D(phi) e^{-j kappa}/sqrt(kappa),      D(phi) = e^{-j pi/4} [S(phi - pi) - S(phi + pi)] / sqrt(2 pi).                    (D)

NUMERICAL FAR FIELD (no approximation; quadrature only). So that poles near the SDP do not spoil the integrand, every pole with
|Re(phi - a_p)| < 2pi is subtracted with a 4pi-periodic kernel:  S_r(alpha') = S(alpha') - sum_p r_p (1/4) cot((alpha' - a_p)/4).
The Sommerfeld integral of the kernel (1/4) cot((alpha + psi)/4) is the Fresnel building block (Sommerfeld's half-plane solution):

    G(kappa, psi) = e^{j kappa cos(psi)} F[-sqrt(2 kappa) cos(psi/2)] = (1/2) e^{-j kappa} w(z),   z = e^{-j pi/4} sqrt(2 kappa) cos(psi/2),
    F[x] = (1/2) erfc(e^{j pi/4} x),  w: Faddeeva function.

Im z = 0 is where the pole lies on the SDP; for Im z < 0, w(z) = 2e^{-z^2} - w(-z) and e^{-j kappa} e^{-z^2} = e^{j kappa cos(psi)} is the
captured plane / surface wave. Hence (sigma = +1 for Im z >= 0; sigma = -1 for Im z < 0):

    u   = sum_p r_p [sigma_p = -1] e^{j kappa cos(phi - a_p)}  +  u_d,
    y = u_d e^{j kappa} sqrt(kappa) = sum_p r_p (1/2) sqrt(kappa) sigma_p w(sigma_p z_p)
        + (sqrt(kappa)/2 pi j) int e^{-kappa tau^2} [S_r(phi - pi + delta) - S_r(phi + pi + delta)] delta'(tau) d tau   ->  D   (kappa -> inf).

Poles with |Re(phi - a_p)| >= 2pi are neither near the SDP (distance >= pi/2) nor captured (|Re alpha| < 3pi/2 between the SDPs); they
are not subtracted. Pole list (all poles in |Re alpha'| <= Phi + 3pi/2 + margin; from the face equation): phi0; +-2Phi - phi0; phi0 +- 4Phi;
+-(Phi + pi + v); +-(Phi + 2pi - v); v in {v_H, v_E} (sin(v_H) = sin(theta)/sin(beta), sin(v_E) = 1/(sin(theta) sin(beta))). The residues
r_p are taken from S itself by a small-circle integral.
Scope: wedge with two impedance faces (Wedge.shift = 0)."""
import numpy as np
from scipy.special import wofz

PI = np.pi
CD = np.exp(-1j*PI/4)/np.sqrt(2*PI)


def S_chunked(k, al, segment=3000):
    """k.S called in chunks (memory limit): al (m,) -> (m, 2)."""
    al = np.asarray(al, complex).ravel()
    out = np.empty((al.size, 2), complex)
    for i in range(0, al.size, segment):
        out[i:i + segment] = k.S(al[i:i + segment])
    return out


def D_direct(k, phi):
    """Formula (D): diffraction coefficient (n, 2) = (D_e, D_h); phi array in radians."""
    phi = np.asarray(phi, float)
    return CD*(S_chunked(k, phi - PI) - S_chunked(k, phi + PI))


def D_wrong_sign(k, phi):
    """NEGATIVE CONTROL: wrong sign of the saddle contributions (sum)."""
    phi = np.asarray(phi, float)
    return CD*(S_chunked(k, phi - PI) + S_chunked(k, phi + PI))


# ------------------------------------------------------------------------------------------------- poles
def pole_locations(k, margin=0.6):
    """Poles of S in |Re alpha'| <= Phi + 3pi/2 + margin: [(name, a)]. From the structure of the face equation only (the solution is not used)."""
    Phi, f0 = k.Phi, k.phi0
    limit = Phi + 1.5*PI + margin
    candidate = [("incident", f0), ("refl_upper", 2*Phi - f0), ("refl_lower", -2*Phi - f0), ("incident+4Phi", f0 + 4*Phi), ("incident-4Phi", f0 - 4*Phi)]
    for name, sgn in (("upper", +1), ("lower", -1)):
        vH, vE = k.vartheta[name]
        for kind, v in (("H", vH), ("E", vE)):
            candidate.append(("face_%s_%s" % (name, kind), sgn*(Phi + PI + v)))
            candidate.append(("face2_%s_%s" % (name, kind), sgn*(Phi + 2*PI - v)))
    return [(name, complex(a)) for name, a in candidate if abs(complex(a).real) <= limit]


def residue_circle(k, a, radius, n=48):
    """r = (1/2 pi j) oint S d alpha' (trapezoidal rule; no other singularity may lie inside the circle)."""
    th = 2*PI*(np.arange(n) + 0.5)/n
    z = radius*np.exp(1j*th)
    return (S_chunked(k, a + z)*z[:, None]).mean(axis=0)


def poles(k, margin=0.6):
    """[(name, a_p, r_p)] — residues by circle integrals; the radius is chosen from the nearest other pole. Also returns the smallest pole spacing."""
    loc = pole_locations(k, margin)
    out, nearest = [], np.inf
    for i, (name, a) in enumerate(loc):
        d = min([abs(a - b) for j, (_, b) in enumerate(loc) if j != i] + [1.0])
        nearest = min(nearest, d)
        r = residue_circle(k, a, min(0.05, 0.35*d))
        out.append((name, a, r))
    return out, float(nearest)


def residues_GO(k):
    """Residues of the geometrical-optics poles in closed form from the face equation (to check the circle integral)."""
    r0 = np.array([k.e0, k.h0])
    c = k.core
    return dict(incident=r0, refl_upper=-(c.Mp(np.array(k.Phi - k.phi0)) @ r0), refl_lower=-(c.Mm(np.array(-k.Phi - k.phi0)) @ r0))


# ------------------------------------------------------------------------------------------------- SDP quadrature
def tau_nodes(kappa_min, kappa_max, ngl=20, growth=1.25, X=6.6):
    """Composite Gauss-Legendre on tau in [-X/sqrt(kappa_min), X/sqrt(kappa_min)]; first panel 1/sqrt(kappa_max), panels widen by the ratio 'growth'."""
    t_first, t_end = 1/np.sqrt(kappa_max), X/np.sqrt(kappa_min)
    ends_ = [0.0, t_first]
    while ends_[-1] < t_end:
        ends_.append(ends_[-1] + (ends_[-1] - ends_[-2])*growth)
    ends_ = np.array(ends_)
    x, w = np.polynomial.legendre.leggauss(ngl)
    a, b = ends_[:-1], ends_[1:]
    t = (((a + b)/2)[:, None] + ((b - a)/2)[:, None]*x[None, :]).ravel()
    wt = (((b - a)/2)[:, None]*w[None, :]).ravel()
    return np.concatenate([-t[::-1], t]), np.concatenate([wt[::-1], wt])


def delta(tau):
    return 2*np.arcsin(np.exp(1j*PI/4)*tau/np.sqrt(2)), np.sqrt(2)*np.exp(1j*PI/4)/np.sqrt(1 - 0.5j*tau**2)


def c4(z):
    return 0.25/np.tan(z/4)


class FarField:
    """Spectral far field of a wedge with two impedance faces (SDP integral + pole terms). k: skewwedge.spectral.core.Wedge.

        ff = FarField(k, kappa_min, kappa_max)
        y  = ff.y(kappa, phi)        # (n_phi, n_kappa, 2): u_d e^{j kappa} sqrt(kappa)  (u_d: diffracted field, geometrical optics and surface waves removed)
        u  = ff.u(kappa, phi)        # (n_phi, n_kappa, 2): total field
    """

    def __init__(self, k, kappa_min, kappa_max, ngl=20, growth=1.25, X=6.6, margin=0.6):
        assert k.shift == 0.0, "only a wedge with two impedance faces"
        self.k = k
        self.pole_list, self.nearest_pole = poles(k, margin)
        self.tau, self.wt = tau_nodes(kappa_min, kappa_max, ngl, growth, X)
        self.dl, self.dlp = delta(self.tau)
        self._S = {}

    def _Sr(self, phi):
        """S_r(phi - pi + delta_i) - S_r(phi + pi + delta_i): (n_tau, 2); nearby poles and their psi_p."""
        key = float(phi)
        if key not in self._S:
            a1, a2 = phi - PI + self.dl, phi + PI + self.dl
            S = S_chunked(self.k, np.concatenate([a1, a2]))
            f = S[:len(a1)] - S[len(a1):]
            near = []
            for name, a, r in self.pole_list:
                if abs((phi - a).real) < 2*PI:
                    f = f - (c4(a1 - a) - c4(a2 - a))[:, None]*r[None, :]
                    near.append((name, phi - a, r))
            self._S[key] = (f, near)
        return self._S[key]

    def y(self, kappa, phi, detail=False):
        kappa = np.atleast_1d(np.asarray(kappa, float))
        phi = np.atleast_1d(np.asarray(phi, float))
        Y = np.zeros((len(phi), len(kappa), 2), complex)
        YA = np.zeros((len(phi), len(kappa), 2), complex)       # captured (GO + surface wave) terms x e^{j kappa} sqrt(kappa)
        sq = np.sqrt(kappa)
        for i, ph in enumerate(phi):
            f, near = self._Sr(ph)
            g = (self.wt*self.dlp)[None, :]*np.exp(-kappa[:, None]*self.tau[None, :]**2)          # (n_kappa, n_tau)
            Y[i] = (sq/(2j*PI))[:, None]*(g @ f)
            for name, psi, r in near:
                z = np.exp(-1j*PI/4)*np.sqrt(2*kappa)*np.cos(psi/2)
                sig = np.where(z.imag >= 0, 1.0, -1.0)
                Y[i] += (0.5*sq*sig*wofz(sig*z))[:, None]*r[None, :]
                captured = sig < 0
                if captured.any():
                    YA[i, captured] += (sq[captured]*np.exp(1j*kappa[captured]*(1 + np.cos(psi))))[:, None]*r[None, :]
        return (Y, YA) if detail else Y

    def u(self, kappa, phi):
        kappa = np.atleast_1d(np.asarray(kappa, float))
        Y, YA = self.y(kappa, phi, detail=True)
        return (Y + YA)*(np.exp(-1j*kappa)/np.sqrt(kappa))[None, :, None]
