"""far_field_image.py — image poles added to the pole model of the diffraction coefficient (far_field.coefficient_poles).

The images of the incident and reflected poles of the spectrum shifted by +-4Phi (a = phi0 +- 4Phi, +-2Phi - phi0 +- 4Phi) are not in the pole
model of far_field.py. For Phi -> pi/2 (4Phi -> 2pi) the virtual transition boundary phi = a -+ pi of an image pole comes just outside the
field region (by 3Phi - pi - |phi0|); the kappa^{-n} series of the remainder then does not converge.
Addition: image poles at most pi/2 outside the saddle band (|Re alpha'| <= Phi + pi) enter the model as extra poles whose residues are FITTED,
like the face poles. The exact solution does not enter the model (the positions come from the geometry only: Phi, phi0).
"""
import numpy as np

import skewwedge.fem.far_field as UA


def image_poles(prob, margin=np.pi/2):
    Phi, f0 = prob.Phi, prob.phi0
    var = [d["phi_p"] for d in prob.waves] + [d["phi_p"] for d in UA.virtual_waves(prob)]
    candidate = [("incident+4Phi", f0 + 4*Phi), ("incident-4Phi", f0 - 4*Phi), ("refl_upper+4Phi", 2*Phi - f0 + 4*Phi), ("refl_lower-4Phi", -2*Phi - f0 - 4*Phi),
            ("refl_upper-4Phi", 2*Phi - f0 - 4*Phi), ("refl_lower+4Phi", -2*Phi - f0 + 4*Phi)]
    out = []
    for name, a in candidate:
        if min(abs(a - v) for v in var) < 1e-9:
            continue
        if abs(a) - (Phi + np.pi) > margin:
            continue
        out.append((name, complex(a)))
    return out


def coefficient_poles_images(prob, rho, phi, U, component, N=4, extra=None):
    """Same model as far_field.coefficient_poles + image poles (residues fitted). extra=None -> image_poles(prob)."""
    extra = image_poles(prob) if extra is None else extra
    rho, phi = np.asarray(rho, float), np.asarray(phi, float)
    kap = prob.kt*rho
    y = np.array(U, complex)*np.exp(1j*kap)[None, :]*np.sqrt(kap)[None, :]
    Dk = np.zeros(len(phi), complex)
    for d in list(prob.waves) + UA.virtual_waves(prob):
        a = d["amp"][component]
        if a == 0:
            continue
        y -= a*UA.Ts(kap[None, :], phi[:, None] - d["phi_p"])
        Dk += a*UA.D_T(phi - d["phi_p"])
    k0 = kap.mean()
    Bm = np.stack([(kap/k0)**(-n) for n in range(N)], axis=1)
    Q, _ = np.linalg.qr(Bm)
    Pd = np.eye(len(kap)) - Q @ Q.conj().T
    pole_list = UA.face_poles(prob) + list(extra)
    b = np.zeros(len(pole_list), complex)
    if pole_list:
        g = [UA.Ts(kap[None, :], phi[:, None] - a) for _, a in pole_list]
        Am = np.stack([(gq @ Pd.T).ravel() for gq in g], axis=1)
        b, *_ = np.linalg.lstsq(Am, (y @ Pd.T).ravel(), rcond=None)
        for bq, gq, (_, a) in zip(b, g, pole_list):
            y -= bq*gq
            Dk += bq*UA.D_T(phi - a)
    c, *_ = np.linalg.lstsq(Bm, y.T, rcond=None)
    art = np.abs(Bm @ c - y.T).max(axis=0)
    return dict(D=c[0] + Dk, D_reg=c[0], fit_residual=art, b={name: complex(v) for (name, _), v in zip(pole_list, b)}, poles={name: complex(a) for name, a in pole_list})
