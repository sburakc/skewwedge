"""mirror.py — field of a wedge with one PEC face on the adaptive contour (wrapper used for the error survey).

A Wedge with one PEC face is solved by the mirror reduction (core.py, item 5): the core problem is a symmetric wedge of half angle 2Phi
with both faces equal to the impedance face. adaptive_field.py works only for two impedance faces, so the PEC case is handed to it
through the mirror problem (class Mirror). adaptive_fields(k, points) returns the total field (e, h) at points [(rho, phi), ...] for
either case.
"""
import numpy as np

from . import adaptive_field as AU


class Mirror:
    """Object handed to the adaptive contour for a Wedge with one PEC face: the mirror problem (half angle 2Phi, both faces the same impedance).
    Since Wedge.S(alpha) = core.S(alpha + shift), the field at the original point (rho, phi) is the field of the mirror problem at (rho, phi + shift)."""

    def __init__(self, k):
        assert k.lower_pec != k.upper_pec
        self.Phi = k.core.Phi
        v = k.vartheta['upper'] if k.lower_pec else k.vartheta['lower']
        self.vartheta = {'upper': v, 'lower': v}
        self.upper_pec = self.lower_pec = False
        self.sb = k.sb
        self.face_pole_im = k.face_pole_im
        self.S = k.core.S
        self.shift = k.shift


# total field (e, h) of the Wedge k at the points nk = [(rho, phi), ...] on the adaptive contour; (n, 2) complex array
def adaptive_fields(k, nk):
    if k.lower_pec or k.upper_pec:
        a = Mirror(k)
        return np.array([AU.field(a, r, f + a.shift) for r, f in nk])
    return AU.fields(k, nk)
