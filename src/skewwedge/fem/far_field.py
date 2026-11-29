"""far_field.py — extraction of the diffraction coefficient from the FEM field (no exact solution is used).

Definition:  u_d = u - u_GO ~ D(phi) e^{-j kappa}/sqrt(kappa),  kappa = k_t rho   (away from the transition boundaries; non-uniform coefficient).
Method: the contribution of the geometrical-optics poles is removed EXACTLY with the Fresnel building block,
    G(kappa, psi) = e^{j kappa cos(psi)} F[-sqrt(2 kappa) cos(psi/2)],   F[x] = (1/2) erfc(e^{j pi/4} x)   (Umul's notation; psi = phi - phi_p),
    G carries the plane wave for |psi| < pi, is continuous at psi = +-pi and satisfies the Helmholtz equation; its far field is
    D_G(psi) = -e^{-j pi/4}/(2 sqrt(2 pi) cos(psi/2)).
    u_reg = u - sum_p a_p G(kappa, phi - phi_p) is regular (no transition behaviour) and an outgoing cylindrical wave:
    u_reg e^{j kappa} sqrt(kappa) = sum_{n<N} c_n kappa^{-n}   -> least squares (rho in [rho_a, rho_b]) -> D_reg = c_0;   D = D_reg + sum_p a_p D_G(phi - phi_p).
"""
import numpy as np
from scipy.special import erfc


def F(x):
    return 0.5*erfc(np.exp(1j*np.pi/4)*x)


def G(kappa, psi):
    return np.exp(1j*kappa*np.cos(psi))*F(-np.sqrt(2*kappa)*np.cos(psi/2))


def D_G(psi):
    return -np.exp(-1j*np.pi/4)/(2*np.sqrt(2*np.pi)*np.cos(psi/2))


def coefficient(waves, kt, rho, phi, U, component, N=4):
    """waves: Problem.waves; U: (n_phi, n_rho) total field; component: 0 (e) | 1 (h).
    Returns dict(D, D_reg, fit_residual (largest fit residual per angle), c (coefficients))."""
    rho, phi = np.asarray(rho, float), np.asarray(phi, float)
    kap = kt*rho
    Ureg = np.array(U, complex)
    Dg = np.zeros(len(phi), complex)
    for d in waves:
        a = d["amp"][component]
        if a == 0:
            continue
        psi = phi[:, None] - d["phi_p"]
        Ureg -= a*G(kap[None, :], psi)
        Dg += a*D_G(phi - d["phi_p"])
    y = Ureg*np.exp(1j*kap)[None, :]*np.sqrt(kap)[None, :]
    k0 = kap.mean()
    Bm = np.stack([(kap/k0)**(-n) for n in range(N)], axis=1)
    c, *_ = np.linalg.lstsq(Bm, y.T, rcond=None)
    art = np.abs(Bm @ c - y.T).max(axis=0)
    return dict(D=c[0] + Dg, D_reg=c[0], fit_residual=art, c=c.T/np.array([k0**(-n) for n in range(N)])[None, :])


# =================================================================================================================
# Extended extraction: non-periodic pole function T and face poles (surface-wave / generalized Brewster poles)
# =================================================================================================================
# The spectrum of G is (1/4) cot((alpha' - a)/4) (4pi-periodic): it also has poles at a +- 4pi. The wedge spectrum is not periodic; the
# poles are therefore removed with a non-periodic kernel:  s_a(alpha') = 1/(alpha' - a),
#   T(kappa, psi) = (1/2 pi j) int_gamma e^{j kappa cos(alpha)} d alpha / (alpha + psi),   psi = phi - a   (Helmholtz solution; carries the plane wave for |Re psi| < pi)
#   |Re psi| < 2pi:  T = G(kappa, psi) + R4(kappa, psi),  R4: steepest-descent integral of the kernel r4(z) = 1/z - (1/4) cot(z/4) (regular; numerical)
#   |Re psi| >= 2pi: T = steepest-descent integral of the kernel 1/z (pole far from the saddle points)
# Steepest-descent path: alpha = +-pi + delta(tau), delta = 2 asin(e^{j pi/4} tau/sqrt(2)), e^{j kappa cos(alpha)} = e^{-j kappa} e^{-kappa tau^2};
#   u_d = (e^{-j kappa}/2 pi j) int e^{-kappa tau^2} [s(phi - pi + delta) - s(phi + pi + delta)] delta'(tau) d tau.
# Far field: D_T(psi) = e^{-j pi/4} [1/(psi - pi) - 1/(psi + pi)] / sqrt(2 pi).
from scipy.special import wofz  # noqa: E402

_GH_X, _GH_W = np.polynomial.hermite.hermgauss(96)        # int e^{-t^2} f(t) dt


def Gs(kappa, psi):
    """G(kappa, psi) e^{j kappa} sqrt(kappa), stable form for complex psi: (1/2) sqrt(kappa) w(e^{-j pi/4} sqrt(2 kappa) cos(psi/2)) (w: Faddeeva)."""
    return 0.5*np.sqrt(kappa)*wofz(np.exp(-1j*np.pi/4)*np.sqrt(2*kappa)*np.cos(psi/2))


def _r4(z):
    z = np.asarray(z, complex)
    x = z/4
    small = np.abs(x) < 0.05
    xs = np.where(small, 0.1, x)
    full = 1/(4*xs) - 0.25*np.cos(xs)/np.sin(xs)
    series = 0.25*(x/3 + x**3/45 + 2*x**5/945 + x**7/4725)
    return np.where(small, series, full)


def Ts(kappa, psi):
    """T(kappa, psi) e^{j kappa} sqrt(kappa) (broadcastable arrays)."""
    kappa, psi = np.broadcast_arrays(np.asarray(kappa, float), np.asarray(psi, complex))
    tau = _GH_X[(None,)*kappa.ndim + (slice(None),)]/np.sqrt(kappa[..., None])
    wq = _GH_W[(None,)*kappa.ndim + (slice(None),)]/np.sqrt(kappa[..., None])
    dl = 2*np.arcsin(np.exp(1j*np.pi/4)*tau/np.sqrt(2))
    dlp = np.sqrt(2)*np.exp(1j*np.pi/4)/np.sqrt(1 - 0.5j*tau**2)
    ps = psi[..., None]
    near = np.abs(psi.real) < 2*np.pi
    yk = near[..., None]
    z1, z2 = ps - np.pi + dl, ps + np.pi + dl
    kern = np.where(yk, _r4(z1) - _r4(z2), 1/np.where(yk, 1.0, z1) - 1/np.where(yk, 1.0, z2))
    I = (wq*kern*dlp).sum(-1)/(2j*np.pi)*np.sqrt(kappa)
    return I + np.where(near, Gs(kappa, np.where(near, psi, 0.0)), 0.0)


def D_T(psi):
    return np.exp(-1j*np.pi/4)*(1/(psi - np.pi) - 1/(psi + np.pi))/np.sqrt(2*np.pi)


def face_poles(prob):
    """Surface-wave / generalized Brewster poles of the faces (from a local plane-wave analysis; the wedge solution is not used):
    determinant of the reflection algebra (s_b sin(psi) + sin(theta))(s_b sin(psi) + 1/sin(theta)) = 0 -> sin(v) in {sin(theta)/s_b, 1/(sin(theta) s_b)} (sin(v) in the scalar case);
    spectrum pole alpha' = +-(Phi + pi + v) (upper face +, lower face -). Returns [(name, a)]."""
    out = []
    for s in (+1, -1):
        face = prob.face[s]
        if prob.mode == "scalar":
            if face[0] != "Z":
                continue
            sv = [("Z", complex(face[1]))]
        else:
            if isinstance(face, str):
                continue
            st = complex(face)
            sv = [("H", st/prob.sb), ("E", 1/(st*prob.sb))]
        for name, v in sv:
            th = np.arcsin(v + 0j)
            out.append(("%s_%s" % ("upper" if s == 1 else "lower", name), s*(prob.Phi + np.pi + th)))
    return out


def virtual_waves(prob):
    """'Virtual' reflection poles alpha' = +-2Phi - phi0 of the faces in shadow (residue: analytic continuation of the reflection algebra to psi > pi).
    Returns [dict(name, phi_p, amp)]."""
    out = []
    for s in (+1, -1):
        if prob.lit[s]:
            continue
        face = prob.face[s]
        if prob.mode == "scalar" and face[0] != "Z":
            er, hr = (-prob.e0 if face[0] == "D" else prob.e0), 0j
        else:
            er, hr = prob._reflect(s)
        out.append(dict(name="virtual_upper" if s == 1 else "virtual_lower", phi_p=s*2*prob.Phi - prob.phi0, amp=(er, hr)))
    return out


def coefficient_poles(prob, rho, phi, U, component, N=4, face_pole=True, virtual=True):
    """Extended extraction. Model (y = u e^{j kappa} sqrt(kappa)):
        y(phi_i, kappa_j) = sum_p a_p Ts(kappa_j, phi_i - phi_p) [GO: known] + sum_v a_v Ts(kappa_j, phi_i - phi_v) [virtual: known]
                            + sum_q b_q Ts(kappa_j, phi_i - a_q) [face poles: b_q UNKNOWN] + sum_{n<N} c_n(phi_i) kappa_j^{-n}.
    b_q is common to all angles; solved by variable projection. D = c_0 + sum a D_T + sum b D_T."""
    rho, phi = np.asarray(rho, float), np.asarray(phi, float)
    kap = prob.kt*rho
    y = np.array(U, complex)*np.exp(1j*kap)[None, :]*np.sqrt(kap)[None, :]
    Dk = np.zeros(len(phi), complex)
    known = list(prob.waves) + (virtual_waves(prob) if virtual else [])
    for d in known:
        a = d["amp"][component]
        if a == 0:
            continue
        y -= a*Ts(kap[None, :], phi[:, None] - d["phi_p"])
        Dk += a*D_T(phi - d["phi_p"])
    k0 = kap.mean()
    Bm = np.stack([(kap/k0)**(-n) for n in range(N)], axis=1)
    Q, _ = np.linalg.qr(Bm)
    Pd = np.eye(len(kap)) - Q @ Q.conj().T
    pole_list = face_poles(prob) if face_pole else []
    b = np.zeros(len(pole_list), complex)
    if pole_list:
        g = [Ts(kap[None, :], phi[:, None] - a) for _, a in pole_list]
        Am = np.stack([(gq @ Pd.T).ravel() for gq in g], axis=1)
        b, *_ = np.linalg.lstsq(Am, (y @ Pd.T).ravel(), rcond=None)
        for bq, gq, (_, a) in zip(b, g, pole_list):
            y -= bq*gq
            Dk += bq*D_T(phi - a)
    c, *_ = np.linalg.lstsq(Bm, y.T, rcond=None)
    art = np.abs(Bm @ c - y.T).max(axis=0)
    return dict(D=c[0] + Dk, D_reg=c[0], fit_residual=art, b={name: complex(v) for (name, _), v in zip(pole_list, b)}, poles={name: complex(a) for name, a in pole_list})
