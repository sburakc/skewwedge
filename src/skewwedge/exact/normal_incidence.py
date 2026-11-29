"""normal_incidence.py — CLASS 1: impedance wedge at incidence normal to the edge (Maliuzhinets solution).

Problem: exterior angle 2Phi (faces phi = +-Phi), face impedances Z_+ (upper) and Z_- (lower), incident plane wave
u_i = exp[jk rho cos(phi - phi0)], time exp(+jwt), sin(theta_pm) = Z0/Z_pm.
  E polarization (u = E_z):      (1/rho) du/dphi +- jk sin(theta_pm) u = 0   (phi = +-Phi)  -> scalar parameter sin(v_pm) = sin(theta_pm)
  H polarization (u = Z0 H_z):   (1/rho) du/dphi +- jk (1/sin(theta_pm)) u = 0                -> scalar parameter sin(v_pm) = 1/sin(theta_pm)
  (From E_tan = Z n x H; for E polarization E_z = +-Z H_rho with H_rho = -(1/j w mu rho) dE_z/dphi.)
  PEC face: Dirichlet (D) for E, Neumann (N) for H. PMC face: N for E, D for H.

Solution (Maliuzhinets 1958):
    s(alpha') = (pi/2Phi) cos(pi phi0/2Phi) / [sin(pi alpha'/2Phi) - sin(pi phi0/2Phi)] * Psi(alpha')/Psi(phi0)
Psi: scalar.kernel. In the basic strip the only pole is alpha' = phi0 (residue 1); s is bounded for |Im alpha'| -> inf.

Usage:
    c = NormalIncidence(Phi=(3, 4), phi0=0.4, upper=theta_plus, lower=theta_minus, polarization='E')
    c.spectrum(a) -> (s(a),)      c.residuals(a) -> {'upper': ..., 'lower': ...}
Face input: complex theta (sin(theta) = Z0/Z) or 'PEC' / 'PMC'. Phi as (numerator, denominator) means numerator*pi/denominator.
"""
import mpmath as mp

from . import scalar


def phi_value(Phi):
    """Phi input: (num, den) -> num*pi/den (exact at every precision), or a number."""
    if isinstance(Phi, tuple):
        return mp.pi*Phi[0]/Phi[1]
    return mp.mpf(Phi)


def _face(inp, polarization):
    if isinstance(inp, str):
        g = inp.upper()
        if g not in ('PEC', 'PMC'):
            raise ValueError("face: theta or 'PEC'/'PMC'")
        dirichlet = (g == 'PEC') == (polarization == 'E')
        return ('D',) if dirichlet else ('N',)
    sth = mp.sin(mp.mpc(inp))
    return ('Z', scalar.solve_angle(sth if polarization == 'E' else 1/sth))


class NormalIncidence:
    class_name = "Class 1: normal incidence, wedge with two impedance faces (Maliuzhinets)"

    def __init__(self, Phi, phi0, upper, lower, polarization='E', amplitude=1, corrupt=None):
        self.params = dict(Phi=Phi, phi0=phi0, upper=upper, lower=lower, polarization=polarization, amplitude=amplitude, corrupt=corrupt)
        self.Phi = phi_value(Phi)
        self.phi0 = mp.mpf(phi0)
        self.polarization = polarization
        self.amplitude = mp.mpc(amplitude)
        self.corrupt = corrupt or {}
        self.face_upper = _face(upper, polarization)
        self.face_lower = _face(lower, polarization)
        if self.corrupt.get('swap_faces'):                     # negative control: Z_+ <-> Z_-
            self.face_upper, self.face_lower = self.face_lower, self.face_upper
        self.kt_over_k = mp.mpf(1)                              # normal incidence: k_t = k
        self.w0 = scalar.w_value(self.phi0, self.Phi)
        self._Psi0 = self._Psi(self.phi0)
        self._A = self.amplitude*(mp.pi/(2*self.Phi))*mp.cos(mp.pi*self.phi0/(2*self.Phi))/self._Psi0
        im = [abs(mp.im(y[1])) for y in (self.face_upper, self.face_lower) if y[0] == 'Z']
        self.singularity_height = max(im) if im else mp.mpf(0)

    def rebuild(self):
        """New object with the same parameters, at the current precision."""
        return type(self)(**self.params)

    def _Psi(self, ap):
        return scalar.kernel(ap, self.Phi, self.face_upper, self.face_lower,
                             self.corrupt.get('upper'), self.corrupt.get('lower'))

    def s(self, ap):
        ap = mp.mpc(ap)
        return self._A*self._Psi(ap)/(scalar.w_value(ap, self.Phi) - self.w0)

    def spectrum(self, ap):
        return (self.s(ap),)

    component_names = ("s",)

    def incident_residues(self):
        """Expected pole in the basic strip: alpha' = phi0, residue = amplitude."""
        return [(self.phi0, (self.amplitude,))]

    # ---- (a) residuals of the functional equations
    def residuals(self, a, spectrum=None):
        """Relative residuals of the functional equations of this problem. When `spectrum` is given (negative control),
        the equations are those of this object and the spectral function comes from outside."""
        a = mp.mpc(a)
        sf = (lambda x: spectrum(x)[0]) if spectrum is not None else self.s
        out = {}
        for name, sgn, face in (("upper", 1, self.face_upper), ("lower", -1, self.face_lower)):
            sp = sf(a + sgn*self.Phi)
            sm = sf(-a + sgn*self.Phi)
            if face[0] == 'Z':
                sth = mp.sin(face[1])
                t1 = (mp.sin(a) + sgn*sth)*sp
                t2 = (-mp.sin(a) + sgn*sth)*sm
            elif face[0] == 'D':
                t1, t2 = sp, sm
            else:
                t1, t2 = sp, -sm
            out[name] = abs(t1 - t2)/max(abs(t1), abs(t2))
        return out

    # ---- boundary condition at field level: (1/rho) du/dphi +- jk sin(v_pm) u
    def boundary_residual(self, face_name, I):
        """I: output of sommerfeld.integrals on the face (phi = +-Phi). Relative Leontovich residual."""
        sgn = 1 if face_name == 'upper' else -1
        face = self.face_upper if sgn == 1 else self.face_lower
        u = I['1'][0]
        dphi = 1j*I['sin'][0]                                   # (1/k rho) du/dphi
        if face[0] == 'Z':
            sth = mp.sin(face[1])
            return abs(dphi + sgn*1j*sth*u)/max(abs(dphi), abs(sth*u))
        if face[0] == 'D':
            return abs(u)/abs(self.amplitude)
        return abs(dphi)/abs(self.amplitude)
