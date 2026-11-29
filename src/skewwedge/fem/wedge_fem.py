"""wedge_fem.py — FEM-PML second solver for the impedance wedge (NGSolve, high-order H1), INDEPENDENT of the exact solution.

Scope
  mode = 'scalar' : incidence normal to the edge; one scalar field u (E_z for E polarization, Z0 H_z for H polarization).
                    Face condition du/dnu + jk sin(v) u = 0 (nu: outward normal of the FEM domain, i.e. into the surface), or Dirichlet / Neumann.
  mode = 'skew'   : incidence skew to the edge (2.5-D); two scalar fields e = E_z, h = Z0 H_z, both satisfy (nabla_t^2 + k_t^2) = 0, k_t = k sin(beta).
                    On an impedance face (sin(theta) = Z0/Z; t = nu x z_hat, tangent along the face):
                        de/dnu + j k_t sin(beta) sin(theta) e - cos(beta) dh/dt = 0
                        dh/dnu + j k_t (sin(beta)/sin(theta)) h + cos(beta) de/dt = 0
                    (upper face nu = phi_hat, t = rho_hat; lower face nu = -phi_hat, t = -rho_hat; Nepa et al. 2007, Eqs. 3a-3b).
                    PEC face: e = 0, dh/dnu = 0.
Notation: time exp(+jwt), lambda = 1 (k = 2 pi), edge at the origin, faces phi = +-Phi, field region |phi| < Phi <= pi (Phi = pi: half-plane, slit).
Incident wave from the direction phi0: exp[j k_t rho cos(phi - phi0)].

FORMULATION (independence: only the incident wave and the plane waves geometrically reflected by the faces enter the FEM)
  u = u_s + w,   w = sum_p chi_p u_p,   chi_p = V(rho) W(t_p),
  u_p: geometrical-optics plane waves (incident; reflected by the lit faces; reflection amplitudes from the face condition by algebra, in this file),
  t_p: (unwrapped) angular distance measured from the direction of the wave;  W(t) = (1/2) erfc((t - t_c)/sigma_t), t_c = pi (transition on both
  sides of the shadow/reflection boundary and only in the angular range where the wave is radially OUTGOING);  V(rho) = (1/2) erfc(-(rho - rho_c)/sigma_rho)
  (w = 0 near the edge: the total field is solved there; chi_p(phi) u_p is not H^1 at the edge).
  u_s is radially outgoing: diffracted cylindrical wave + surface waves + the parts of plane waves with cos(phi - phi_p) < 0 that are not subtracted.
  Radial PML (complex rho_tilde(rho), by hand; in the PML rho_tilde = rho - jA xi^{m+1}, xi = (rho - Ri)/d, m odd): the analytic continuation of u_s in
  rho decays; the sources (Delta + k^2) w and the face data are evaluated in closed form at rho_tilde (STRONG, not weak form: no growing term in the PML).
  Weak form (for u_s):
     int [a_r d_rho u d_rho v + a_phi (1/rho^2) d_phi u d_phi v - k^2 c u v] dx + jk sin(v) int_Gamma rho_tilde' u v ds = int S v c dx + int_Gamma g v rho_tilde' ds
     a_r = rho_tilde/(rho_tilde' rho), a_phi = rho_tilde' rho/rho_tilde, c = rho_tilde rho_tilde'/rho;   S = (Delta_tilde + k^2) w_tilde;   g = -(d_nu w_tilde + jk sin(v) w_tilde).
  In 2.5-D the coupling term cos(beta) int_Gamma (d_t e v_h - d_t h v_e) ds is not affected by the PML stretching (rho_tilde' cancels).
Mesh: hand-built polar triangular mesh (straight-sided; the faces are straight, so the geometry is EXACT), geometric rings towards the edge,
angular refinement; at Phi = pi the slit comes by itself (separate nodes on the upper and lower face). The PML interface is a polygon; thanks
to the even power of xi the effect of the circle-polygon mismatch is of order A xi_s^{m+1} (xi_s ~ 3e-3 -> ~ 2e-10).
"""
import resource
import sys
import time

import numpy as np
from scipy.special import erfc as _erfc

K = 2*np.pi
SQPI = np.sqrt(np.pi)


# ------------------------------------------------------------------------------------------------ problem definition
class Problem:
    """Wedge problem + geometrical-optics waves (closed form; no exact diffraction solution is used)."""

    def __init__(self, Phi, phi0, upper, lower, mode="scalar", beta=np.pi/2, e0=1.0, h0=0.0):
        self.Phi, self.phi0, self.mode = float(Phi), float(phi0), mode
        assert 0 < self.Phi <= np.pi + 1e-14 and abs(self.phi0) < self.Phi
        # Scope: opening of the field region 2Phi >= pi. For Phi < pi/2 a wave reflected by one face also illuminates the other face (multiple reflection);
        # those geometrical-optics waves are not built here. (Check added after the benchmark runs; it does not affect any number.)
        assert self.Phi >= np.pi/2 - 1e-12, "Phi < pi/2 (multiple reflections) is not supported"
        self.beta = float(beta)
        self.sb, self.cb = np.sin(self.beta), np.cos(self.beta)
        if mode == "scalar":
            self.sb, self.cb = 1.0, 0.0
        self.kt = K*self.sb
        self.upper, self.lower = upper, lower
        self.e0, self.h0 = complex(e0), complex(h0)
        self.amplitude = abs(self.e0) if mode == "scalar" else max(abs(self.e0), abs(self.h0))
        # is the face lit (does the incident wave see the face)
        self.psi = {+1: self.Phi - self.phi0, -1: self.Phi + self.phi0}       # angular distance of the face from the direction phi0
        self.lit = {s: self.psi[s] < np.pi for s in (+1, -1)}
        self.face = {+1: upper, -1: lower}
        # waves: (name, direction angle phi_p, amplitude (e, h), sign of dt/dphi or 'absolute')
        self.waves = [dict(name="incident", phi_p=self.phi0, amp=(self.e0, self.h0), s="absolute")]
        self.reflection = {}
        for s in (+1, -1):
            if not self.lit[s]:
                continue
            er, hr = self._reflect(s)
            self.reflection[s] = (er, hr)
            self.waves.append(dict(name="reflected_upper" if s == 1 else "reflected_lower", phi_p=s*2*self.Phi - self.phi0,
                                      amp=(er, hr), s=-s))

    def _reflect(self, s):
        """Amplitudes of the plane wave reflected by face s (+1 upper, -1 lower) (algebra from the face condition)."""
        face = self.face[s]
        sp, cp = np.sin(self.psi[s]), np.cos(self.psi[s])
        if self.mode == "scalar":
            if face[0] == "D":
                return -self.e0, 0j
            if face[0] == "N":
                return self.e0, 0j
            sv = complex(face[1])
            return self.e0*(sp - sv)/(sp + sv), 0j
        if isinstance(face, str):                       # PEC
            return -self.e0, self.h0
        st = complex(face)
        sb, cb = self.sb, self.cb
        # (-sin(psi) + sb sin(theta)) e0 + (sin(psi) + sb sin(theta)) e_r - cb s cos(psi) (h0 + h_r) = 0
        # (-sin(psi) + sb/sin(theta)) h0 + (sin(psi) + sb/sin(theta)) h_r + cb s cos(psi) (e0 + e_r) = 0
        M = np.array([[sp + sb*st, -cb*s*cp], [cb*s*cp, sp + sb/st]], complex)
        r = -np.array([(-sp + sb*st)*self.e0 - cb*s*cp*self.h0, (-sp + sb/st)*self.h0 + cb*s*cp*self.e0], complex)
        er, hr = np.linalg.solve(M, r)
        return er, hr

    # ---- cut-off functions (numpy)
    @staticmethod
    def V(rho, cutoff):
        return 0.5*_erfc(-(rho - cutoff["rho_c"])/cutoff["sig_rho"])

    @staticmethod
    def W(t, cutoff):
        return 0.5*_erfc((t - cutoff["t_c"])/cutoff["sig_t"])

    def t_p(self, d, phi):
        if d["s"] == "absolute":
            return np.abs(phi - d["phi_p"])
        return d["s"]*(phi - d["phi_p"])

    def w(self, rho, phi, cutoff):
        """Subtracted field w = sum chi_p u_p (real rho; air region). Returns (w_e, w_h)."""
        rho, phi = np.asarray(rho, float), np.asarray(phi, float)
        we = np.zeros(rho.shape, complex)
        wh = np.zeros(rho.shape, complex)
        Vv = self.V(rho, cutoff)
        for d in self.waves:
            f = Vv*self.W(self.t_p(d, phi), cutoff)*np.exp(1j*self.kt*rho*np.cos(phi - d["phi_p"]))
            we += d["amp"][0]*f
            wh += d["amp"][1]*f
        return we, wh

    def go(self, rho, phi):
        """Geometrical-optics field (discontinuous; only for comparison and for extracting the diffraction coefficient). Returns (e_go, h_go)."""
        rho, phi = np.asarray(rho, float), np.asarray(phi, float)
        ee = np.zeros(rho.shape, complex)
        hh = np.zeros(rho.shape, complex)
        for d in self.waves:
            f = (self.t_p(d, phi) < np.pi)*np.exp(1j*self.kt*rho*np.cos(phi - d["phi_p"]))
            ee += d["amp"][0]*f
            hh += d["amp"][1]*f
        return ee, hh

    def transition_boundaries(self):
        """Angles of the shadow / reflection boundaries inside the field region."""
        out = []
        for d in self.waves:
            for a in (d["phi_p"] - np.pi, d["phi_p"] + np.pi):
                if -self.Phi < a < self.Phi:
                    out.append(a)
        return out


# ------------------------------------------------------------------------------------------------ mesh
def ring_radii(Ri, d_pml, h, h_pml, L, ratio):
    ru = h
    nu = max(1, int(np.ceil((Ri - ru)/h - 1e-9)))
    r_air = list(ru*ratio**np.arange(L, 0, -1.0)) + list(ru + (Ri - ru)*np.arange(nu + 1)/nu)
    npml = max(1, int(np.ceil(d_pml/h_pml - 1e-9)))
    r_pml = list(Ri + d_pml*np.arange(1, npml + 1)/npml)
    return np.array(r_air + r_pml), len(r_air) - 1


def build_mesh(Phi, Ri, d_pml, h=0.3, h_pml=None, L=36, ratio=0.5, dphi0=np.pi/4, h_angle=None):
    """Polar triangular mesh. Regions 'air' (rho <= Ri), 'pml'; boundaries 'upper' (phi = +Phi), 'lower' (phi = -Phi), 'outer'."""
    import ngsolve as ng
    from netgen.meshing import Element1D, Element2D, MeshPoint, Pnt
    from netgen.meshing import Mesh as NgMesh
    h_pml = h/2 if h_pml is None else h_pml
    h_angle = h if h_angle is None else h_angle
    r, i_interface = ring_radii(Ri, d_pml, h, h_pml, L, ratio)
    N0 = int(np.ceil(2*Phi/dphi0 - 1e-9))
    N = []
    for ri in r:
        n = N0
        while 2*Phi*ri/n > h_angle*(1 + 1e-9):
            n *= 2
        if N:
            n = min(max(n, N[-1]), 2*N[-1])
        N.append(n)
    slit = abs(Phi - np.pi) < 1e-13
    m = NgMesh(dim=2)
    o = m.Add(MeshPoint(Pnt(0.0, 0.0, 0.0)))
    ring_nodes = []
    for ri, n in zip(r, N):
        ph = -Phi + 2*Phi*np.arange(n + 1)/n
        c, s = np.cos(ph), np.sin(ph)
        c[0], s[0] = np.cos(Phi), -np.sin(Phi)
        c[-1], s[-1] = np.cos(Phi), np.sin(Phi)
        if slit:
            c[0] = c[-1] = -1.0
            s[0] = s[-1] = 0.0
        ring_nodes.append([m.Add(MeshPoint(Pnt(float(ri*c[j]), float(ri*s[j]), 0.0))) for j in range(n + 1)])
    d_air = m.AddRegion("air", dim=2)
    d_pml_region = m.AddRegion("pml", dim=2)
    b_u = m.AddRegion("upper", dim=1)
    b_l = m.AddRegion("lower", dim=1)
    b_outer = m.AddRegion("outer", dim=1)
    for j in range(N[0]):
        m.Add(Element2D(d_air, [o, ring_nodes[0][j], ring_nodes[0][j + 1]]))
    for i in range(len(r) - 1):
        dom = d_air if i + 1 <= i_interface else d_pml_region
        a, b = ring_nodes[i], ring_nodes[i + 1]
        if N[i + 1] == N[i]:
            for j in range(N[i]):
                if (i + j) % 2 == 0:
                    m.Add(Element2D(dom, [a[j], b[j], b[j + 1]]))
                    m.Add(Element2D(dom, [a[j], b[j + 1], a[j + 1]]))
                else:
                    m.Add(Element2D(dom, [a[j], b[j], a[j + 1]]))
                    m.Add(Element2D(dom, [a[j + 1], b[j], b[j + 1]]))
        else:
            for j in range(N[i]):
                m.Add(Element2D(dom, [a[j], b[2*j], b[2*j + 1]]))
                m.Add(Element2D(dom, [a[j], b[2*j + 1], a[j + 1]]))
                m.Add(Element2D(dom, [a[j + 1], b[2*j + 1], b[2*j + 2]]))
    m.Add(Element1D([ring_nodes[0][0], o], index=b_l))
    m.Add(Element1D([o, ring_nodes[0][-1]], index=b_u))
    for i in range(len(r) - 1):
        m.Add(Element1D([ring_nodes[i + 1][0], ring_nodes[i][0]], index=b_l))
        m.Add(Element1D([ring_nodes[i][-1], ring_nodes[i + 1][-1]], index=b_u))
    for j in range(N[-1]):
        m.Add(Element1D([ring_nodes[-1][j], ring_nodes[-1][j + 1]], index=b_outer))
    mesh = ng.Mesh(m)
    info = dict(rings=len(r), N_inner=N0, N_outer=N[-1], r_min=float(r[0]), ne=int(mesh.ne), Ro=float(r[-1]),
                 sagitta_interface=float(Ri*(1 - np.cos(Phi/N[i_interface]))))
    return mesh, info


# ------------------------------------------------------------------------------------------------ solver
# FROZEN base settings (fixed before the benchmark runs)
BASE = dict(Ri=2.25, d_pml=1.5, A=3.0, m_pml=3, h=0.3, h_pml=None, L=60, ratio=0.5, p=12, bonus=8,
             rho_c=1.1, sig_rho=0.17, t_c=np.pi, sig_t=0.27)


class Solution:
    pass


def solve(prob, settings=None, nthreads=4, solver="umfpack", quiet=True):
    """FEM-PML solution. Returns a Solution object (total(rho, phi), total_deriv(), diagnostics)."""
    import ngsolve as ng
    from ngsolve import x, y
    A_ = dict(BASE)
    if settings:
        A_.update(settings)
    ng.SetNumThreads(int(nthreads))
    t_start = time.time()
    Phi, Ri, d = prob.Phi, A_["Ri"], A_["d_pml"]
    assert A_["m_pml"] % 2 == 1, "m_pml must be odd (even power of xi)"
    assert Ri >= A_["rho_c"] + 5.8*A_["sig_rho"], "V(rho) must be 1 at the PML entrance"
    assert A_["rho_c"] >= 5.4*A_["sig_rho"], "V(0) ~ 0 is required"
    mesh, mesh_info = build_mesh(Phi, Ri, d, A_["h"], A_["h_pml"], A_["L"], A_["ratio"])
    cutoff = dict(rho_c=A_["rho_c"], sig_rho=A_["sig_rho"], t_c=A_["t_c"], sig_t=A_["sig_t"])
    kt, sb, cb = prob.kt, prob.sb, prob.cb
    p, bonus = A_["p"], A_["bonus"]
    Ag, mp_ = A_["A"], A_["m_pml"]

    # ---- geometry and PML coefficients
    rho = ng.sqrt(x*x + y*y)
    xi = (rho - Ri)/d
    rt_pml = rho - 1j*Ag*xi**(mp_ + 1)                    # rho_tilde
    rtp_pml = 1 - 1j*Ag*(mp_ + 1)*xi**mp_/d               # rho_tilde'
    rt = mesh.MaterialCF({"air": rho, "pml": rt_pml})
    rtp = mesh.MaterialCF({"air": 1.0, "pml": rtp_pml})
    a_r = mesh.MaterialCF({"air": 1.0, "pml": rt_pml/(rtp_pml*rho)})
    a_f = mesh.MaterialCF({"air": 1.0, "pml": rtp_pml*rho/rt_pml})
    c_h = mesh.MaterialCF({"air": 1.0, "pml": rt_pml*rtp_pml/rho})
    # on the boundary (the faces are radial lines; ring nodes lie exactly on them) rho_tilde, rho_tilde'
    rt_b = ng.IfPos(rho - Ri, rt_pml, rho)
    rtp_b = ng.IfPos(rho - Ri, rtp_pml, 1.0)
    in_air_b = ng.IfPos(rho - Ri, 0.0, 1.0)
    phi_cf = ng.atan2(y, x)

    def Vcf():
        z = (rho - cutoff["rho_c"])/cutoff["sig_rho"]
        g = ng.exp(-z*z)/(cutoff["sig_rho"]*SQPI)
        return 0.5*(1 + ng.erf(z)), g, -2*z*g/cutoff["sig_rho"]

    def Wcf(t):
        z = (t - cutoff["t_c"])/cutoff["sig_t"]
        g = ng.exp(-z*z)/(cutoff["sig_t"]*SQPI)
        return 0.5*(1 - ng.erf(z)), -g, 2*z*g/cutoff["sig_t"]

    def Wnp(t):
        z = (t - cutoff["t_c"])/cutoff["sig_t"]
        g = np.exp(-z*z)/(cutoff["sig_t"]*SQPI)
        return 0.5*_erfc(z), -g

    V0, V1, V2 = Vcf()

    # ---- volume source S = (Delta_tilde + k^2)(chi u_p), common factor per wave (without amplitude)
    def source(d):
        cpp, spp = np.cos(d["phi_p"]), np.sin(d["phi_p"])
        cosd = (x*cpp + y*spp)/rho                       # cos(phi - phi_p)
        sind = (y*cpp - x*spp)/rho                       # sin(phi - phi_p)
        if d["s"] == "absolute":
            dlt = phi_cf - d["phi_p"]
            t = ng.IfPos(dlt, dlt, -dlt)
            sg = ng.IfPos(dlt, 1.0, -1.0)
        else:
            t = d["s"]*(phi_cf - d["phi_p"])
            sg = float(d["s"])
        W0, W1, W2 = Wcf(t)
        up_h = ng.exp(1j*kt*rho*cosd)
        S_h = up_h*((V2 + V1/rho)*W0 + V0*W2/(rho*rho) + 2j*kt*(V1*W0*cosd - V0*W1*sg*sind/rho))
        up_p = ng.exp(1j*kt*rt_pml*cosd)
        S_p = up_p*(W2/(rt_pml*rt_pml) - 2j*kt*W1*sg*sind/rt_pml)
        return S_h, S_p

    # ---- uzaylar
    skew = prob.mode == "skew"
    pec = {s: (skew and isinstance(prob.face[s], str)) for s in (+1, -1)}
    name = {+1: "upper", -1: "lower"}
    if skew:
        dir_e = "|".join(["outer"] + [name[s] for s in (+1, -1) if pec[s]])
        fes = ng.H1(mesh, order=p, complex=True, dirichlet=dir_e)*ng.H1(mesh, order=p, complex=True, dirichlet="outer")
        (ue, uh), (ve, vh) = fes.TnT()
    else:
        dir_u = "|".join(["outer"] + [name[s] for s in (+1, -1) if prob.face[s][0] == "D"])
        fes = ng.H1(mesh, order=p, complex=True, dirichlet=dir_u)
        ue, ve = fes.TnT()
    if A_.get("dry"):                                    # size only: mesh + space
        C = Solution()
        C.ndof, C.nfree, C.mesh_info = int(fes.ndof), int(sum(fes.FreeDofs(True))), mesh_info
        return C
    dxh = ng.dx("air", bonus_intorder=bonus)
    dxp = ng.dx("pml", bonus_intorder=bonus)

    def helm(u, v):
        gu, gv = ng.grad(u), ng.grad(v)
        ur, vr = (x*gu[0] + y*gu[1])/rho, (x*gv[0] + y*gv[1])/rho
        uf, vf = (-y*gu[0] + x*gu[1])/rho, (-y*gv[0] + x*gv[1])/rho
        return (gu[0]*gv[0] + gu[1]*gv[1] - kt**2*u*v)*dxh + (a_r*ur*vr + a_f*uf*vf - kt**2*c_h*u*v)*dxp

    sim = bool(A_.get("symmetric", False))             # True: symmetric storage + sparsecholesky (the coupling term is symmetrized at element level)
    a = ng.BilinearForm(fes, symmetric=sim, condense=True)
    f = ng.LinearForm(fes)
    a += helm(ue, ve)
    if skew:
        a += helm(uh, vh)
    # volume sources
    for d in prob.waves:
        S_h, S_p = source(d)
        ge, gh = d["amp"]
        if abs(ge) > 0:
            f += ge*S_h*ve*dxh + ge*S_p*c_h*ve*dxp
        if skew and abs(gh) > 0:
            f += gh*S_h*vh*dxh + gh*S_p*c_h*vh*dxp
    # face terms
    # Contribution chi_p u_p of wave p on face s (phi_f = s Phi, nu = s phi_hat, t = s rho_hat), for unit amplitude (delta = phi_f - phi_p):
    #   value  = V W(t) E,   d_nu = [s V W' sg/rho_tilde - s V W jk_t sin(delta)] E,   d_t = s [V' W + V W jk_t cos(delta)] E,   E = exp(jk_t rho_tilde cos(delta))
    # On a lit face the pair (incident, reflected by that face) is simplified analytically (equal chi; the pair satisfies the face condition): only
    # the terms from the derivatives of chi remain. Thus no numerical difference of terms growing in the PML is taken.
    Vb = in_air_b*V0 + (1 - in_air_b)
    V1b = in_air_b*V1

    def face_general(d, s):
        phi_f = s*Phi
        dl = phi_f - d["phi_p"]
        t = abs(dl) if d["s"] == "absolute" else d["s"]*dl
        sg = (1.0 if dl > 0 else -1.0) if d["s"] == "absolute" else float(d["s"])
        Wv, W1v = Wnp(t)
        if abs(Wv) < 1e-40 and abs(W1v) < 1e-40:
            return None
        E = ng.exp(1j*kt*rt_b*np.cos(dl))
        value = Vb*float(Wv)*E
        dn = (s*Vb*float(W1v)*sg/rt_b - s*Vb*float(Wv)*1j*kt*np.sin(dl))*E
        dt = s*(V1b*float(Wv) + Vb*float(Wv)*1j*kt*np.cos(dl))*E
        return value, dn, dt, float(Wv), float(W1v)

    face_data = {}
    dirichlet_data = []                                   # (component, boundary name, CF)
    for s in (+1, -1):
        dsf = ng.ds(name[s], bonus_intorder=bonus)
        face = prob.face[s]
        psi = prob.psi[s]
        Wpsi, W1psi = Wnp(psi)
        Ef = ng.exp(1j*kt*rt_b*np.cos(psi))               # phase of the incident wave on the face (without amplitude)
        tx, ty = s*np.cos(s*Phi), s*np.sin(s*Phi)         # t = nu x z_hat = s rho_hat
        e0, h0 = prob.e0, prob.h0
        # waves outside the pair (general): the incident wave if the face is in shadow; the wave reflected by the other face
        general = []
        for d in prob.waves:
            if prob.lit[s] and d["name"] in ("incident", "reflected_upper" if s == 1 else "reflected_lower"):
                continue
            yg = face_general(d, s)
            if yg is not None:
                general.append((d, yg))
        face_data[s] = dict(W_psi=float(Wpsi), W1_psi=float(W1psi), general=[(d["name"], yg[3], yg[4]) for d, yg in general])
        if not skew:
            if face[0] == "Z":
                sv = complex(face[1])
                a += 1j*kt*sv*rtp_b*ue*ve*dsf
                g = 0.0*Ef
                if prob.lit[s]:
                    R = prob.reflection[s][0]/e0
                    g = g - Vb*float(W1psi)*(1 - R)*e0*Ef/rt_b
                for d, (value, dn, dt, _, _) in general:
                    g = g - d["amp"][0]*(dn + 1j*kt*sv*value)
                f += g*rtp_b*ve*dsf
            elif face[0] == "N":
                for d, (value, dn, dt, _, _) in general:
                    f += -d["amp"][0]*dn*rtp_b*ve*dsf
            else:                                         # Dirichlet: u_s = -w
                if general:
                    dirichlet_data.append((0, name[s], sum(-d["amp"][0]*yg[0] for d, yg in general)))
        else:
            if pec[s]:
                # e_s = -w_e (Dirichlet), d_nu h_s = -d_nu w_h (Neumann)
                if general:
                    dirichlet_data.append((0, name[s], sum(-d["amp"][0]*yg[0] for d, yg in general)))
                    for d, (value, dn, dt, _, _) in general:
                        if abs(d["amp"][1]) > 0:
                            f += -d["amp"][1]*dn*rtp_b*vh*dsf
                continue
            st = complex(face)
            a += 1j*kt*sb*st*rtp_b*ue*ve*dsf + 1j*kt*(sb/st)*rtp_b*uh*vh*dsf
            dte = ng.grad(ue).Trace()[0]*tx + ng.grad(ue).Trace()[1]*ty
            dth = ng.grad(uh).Trace()[0]*tx + ng.grad(uh).Trace()[1]*ty
            if sim:
                # int(d_t e v_h - d_t h v_e) = (1/2) int(d_t e v_h - d_t h v_e + e... ) form: the difference is the end terms (1/2)[e v_h - h v_e]; they vanish at the ends
                # (outer arc Dirichlet; at the edge the two faces join with the same orientation, or e = v_e = 0 on a PEC face).
                dtve = ng.grad(ve).Trace()[0]*tx + ng.grad(ve).Trace()[1]*ty
                dtvh = ng.grad(vh).Trace()[0]*tx + ng.grad(vh).Trace()[1]*ty
                a += 0.5*cb*(dte*vh - dth*ve + dtve*uh - dtvh*ue)*dsf
            else:
                a += cb*(dte*vh - dth*ve)*dsf             # independent of the PML stretching (rho_tilde' cancels)
            g_e = 0.0*Ef
            g_h = 0.0*Ef
            if prob.lit[s]:
                er, hr = prob.reflection[s]
                g_e = g_e - (Vb*float(W1psi)*(e0 - er)/rt_b - cb*s*V1b*float(Wpsi)*(h0 + hr))*Ef
                g_h = g_h - (Vb*float(W1psi)*(h0 - hr)/rt_b + cb*s*V1b*float(Wpsi)*(e0 + er))*Ef
            for d, (value, dn, dt, _, _) in general:
                ep, hp = d["amp"]
                g_e = g_e - (dn*ep + 1j*kt*sb*st*value*ep - cb*dt*hp)
                g_h = g_h - (dn*hp + 1j*kt*(sb/st)*value*hp + cb*dt*ep)
            f += g_e*rtp_b*ve*dsf + g_h*rtp_b*vh*dsf
    gfu = ng.GridFunction(fes)
    t1 = time.time()
    with ng.TaskManager():
        a.Assemble()
        f.Assemble()
        t2 = time.time()
        for ib, bound, cf in dirichlet_data:
            target = gfu.components[ib] if skew else gfu
            target.Set(cf, ng.BND, definedon=mesh.Boundaries(bound))
        r = f.vec.CreateVector()
        r.data = f.vec - a.mat*gfu.vec
        r.data += a.harmonic_extension_trans*r
        inv = a.mat.Inverse(fes.FreeDofs(True), inverse="sparsecholesky" if sim else solver)
        t3 = time.time()
        gfu.vec.data += inv*r
        gfu.vec.data += a.harmonic_extension*gfu.vec
        gfu.vec.data += a.inner_solve*r
        t4 = time.time()

    C = Solution()
    C.prob, C.settings, C.cutoff, C.mesh, C.gfu, C.fes = prob, A_, cutoff, mesh, gfu, fes
    C.mesh_info = mesh_info
    C.ndof = int(fes.ndof)
    C.nfree = int(sum(fes.FreeDofs(True)))
    C.timing = dict(build_mesh=t1 - t_start, build=t2 - t1, factor=t3 - t2, sol=t4 - t3)
    C.peak_GB = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(2**30 if sys.platform == "darwin" else 2**20)
    C.face_data = face_data
    comp = (gfu.components[0], gfu.components[1]) if skew else (gfu, None)
    C.comp = comp

    def _fem(X, Y, deriv=False):
        pts = mesh(np.asarray(X, float).ravel(), np.asarray(Y, float).ravel())
        out = []
        for g_ in comp:
            if g_ is None:
                out.append(None)
                continue
            v = np.asarray(g_(pts)).ravel()
            if deriv:
                gr = np.asarray(ng.grad(g_)(pts)).reshape(-1, 2)
                out.append((v, gr[:, 0], gr[:, 1]))
            else:
                out.append(v)
        return out

    # Points on a face: in the slit (Phi = pi) the two faces coincide geometrically and the point search may return the wrong side.
    # Face values are therefore taken from inside, by cubic extrapolation from phi_f -+ j delta (j = 1..4) (error ~ delta^4 (k_t rho)^4 ~ 1e-11).
    EXTRAP_WEIGHTS = np.array([4.0, -6.0, 4.0, -1.0])

    def _on_face(phi_, face_tol):
        return np.abs(phi_) >= Phi - face_tol

    def scattered(rho_, phi_, face_tol=1e-9, delta=2e-4, deriv=False):
        """u_s (FEM) at points; deriv=True: (u, du/drho, (1/rho) du/dphi). Face points (|phi| >= Phi - face_tol) are extrapolated from inside."""
        rho_, phi_ = np.asarray(rho_, float).ravel(), np.asarray(phi_, float).ravel()
        on_face = _on_face(phi_, face_tol)
        n = len(rho_)
        R_, P_, weight, target = [], [], [], []
        for i in range(n):
            if on_face[i]:
                for j in range(4):
                    R_.append(rho_[i]); P_.append(np.sign(phi_[i])*(Phi - (j + 1)*delta)); weight.append(EXTRAP_WEIGHTS[j]); target.append(i)
            else:
                R_.append(rho_[i]); P_.append(phi_[i]); weight.append(1.0); target.append(i)
        R_, P_, weight, target = np.array(R_), np.array(P_), np.array(weight), np.array(target)
        res = _fem(R_*np.cos(P_), R_*np.sin(P_), deriv=True)
        out = []
        for r_ in res:
            if r_ is None:
                out.append(None)
                continue
            v, gx, gy = r_
            ur = np.cos(P_)*gx + np.sin(P_)*gy
            uf = -np.sin(P_)*gx + np.cos(P_)*gy
            top = [np.zeros(n, complex) for _ in range(3)]
            for k_, arr in enumerate((v, ur, uf)):
                np.add.at(top[k_], target, weight*arr)
            out.append(tuple(top) if deriv else top[0])
        return out

    def total(rho_, phi_):
        """Total field u = u_s + w (air region, rho <= Ri). Returns u for the scalar mode; (e, h) for the skew mode."""
        rho_, phi_ = np.asarray(rho_, float).ravel(), np.asarray(phi_, float).ravel()
        assert np.all(rho_ <= Ri + 1e-12)
        us = scattered(rho_, phi_)
        we, wh = prob.w(rho_, phi_, cutoff)
        if skew:
            return us[0] + we, us[1] + wh
        return us[0] + we

    def total_deriv(rho_, phi_):
        """Total field and its derivatives (d/drho, (1/rho) d/dphi); extrapolation from inside at face points. Returns (u, u_rho, u_phi/rho) per component."""
        rho_, phi_ = np.asarray(rho_, float).ravel(), np.asarray(phi_, float).ravel()
        res = scattered(rho_, phi_, deriv=True)
        Vv = prob.V(rho_, cutoff)
        zr = (rho_ - cutoff["rho_c"])/cutoff["sig_rho"]
        V1v = np.exp(-zr*zr)/(cutoff["sig_rho"]*SQPI)
        out = []
        for ib, r_ in enumerate(res):
            if r_ is None:
                out.append(None)
                continue
            v, ur, uf = r_
            w0 = np.zeros(rho_.shape, complex)
            wr = np.zeros(rho_.shape, complex)
            wf = np.zeros(rho_.shape, complex)
            for d_ in prob.waves:
                g_ = d_["amp"][ib]
                if g_ == 0:
                    continue
                t = prob.t_p(d_, phi_)
                dl = phi_ - d_["phi_p"]
                sg = np.where(dl >= 0, 1.0, -1.0) if d_["s"] == "absolute" else d_["s"]
                Wv, W1v = Wnp(t)
                up = g_*np.exp(1j*kt*rho_*np.cos(dl))
                w0 += Vv*Wv*up
                wr += (V1v*Wv + Vv*Wv*1j*kt*np.cos(dl))*up
                wf += (Vv*W1v*sg/rho_ - Vv*Wv*1j*kt*np.sin(dl))*up
            out.append((v + w0, ur + wr, uf + wf))
        return out

    C.scattered, C.total, C.total_deriv = scattered, total, total_deriv
    C._fem = _fem
    return C


# ------------------------------------------------------------------------------------------------ Leontovich residual (own residual of the FEM solution)
def leontovich_residual(C, rho_list):
    """Boundary-condition residual of the FEM total field on the faces (point values; face values extrapolated from inside).
    scalar: |(1/rho) du/dphi s + jk sin(v) u| / max(terms);  skew: the two tangential conditions (form of 3a-3b), relative to the largest term."""
    prob = C.prob
    out = []
    for s in (+1, -1):
        face = prob.face[s]
        rho_ = np.asarray(rho_list, float)
        phi_ = np.full(rho_.shape, s*prob.Phi)
        res = C.total_deriv(rho_, phi_)
        kt, sb, cb = prob.kt, prob.sb, prob.cb
        if prob.mode == "scalar":
            u, ur, uf = res[0]
            dn = s*uf
            if face[0] == "Z":
                sv = complex(face[1])
                resid = np.abs(dn + 1j*kt*sv*u)/np.maximum(np.abs(dn), np.abs(kt*sv*u))
            elif face[0] == "D":
                resid = np.abs(u)/prob.amplitude
            else:
                resid = np.abs(dn)/(kt*prob.amplitude)
            out.append(dict(face="upper" if s == 1 else "lower", rho=rho_.tolist(), residual=resid.tolist()))
        else:
            (e, er, ef), (h, hr, hf) = res
            dne, dnh = s*ef, s*hf
            dte, dth = s*er, s*hr
            if isinstance(face, str):
                k1 = np.abs(e)/prob.amplitude
                k2 = np.abs(dnh)/(kt*prob.amplitude)
            else:
                st = complex(face)
                T1 = [dne, 1j*kt*sb*st*e, -cb*dth]
                T2 = [dnh, 1j*kt*(sb/st)*h, cb*dte]
                k1 = np.abs(sum(T1))/np.maximum.reduce([np.abs(v) for v in T1])
                k2 = np.abs(sum(T2))/np.maximum.reduce([np.abs(v) for v in T2])
            out.append(dict(face="upper" if s == 1 else "lower", rho=rho_.tolist(), residual_e=k1.tolist(), residual_h=k2.tolist()))
    return out
