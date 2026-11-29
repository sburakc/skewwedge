"""Quick self-tests (about 30 s): python -m pytest tests -q   or   python tests/test_quick.py"""
import json

import mpmath as mp
import numpy as np

from skewwedge.exact.skew_incidence import SkewIncidence
from skewwedge.exact import aposteriori as exact_aposteriori
from skewwedge.spectral.core import Wedge
from skewwedge.spectral import aposteriori, field, mirror
from skewwedge.survey import plan


def test_spectral_against_class2():
    mp.mp.dps = 25
    c = SkewIncidence(Phi=(1, 1), beta=mp.pi*50/180, phi0=mp.mpf("0.7"), upper=mp.mpc("0.9", "0.3"), lower=mp.mpc("0.5", "-0.2"),
                      e0=mp.mpc(1), h0=mp.mpc("0.3", "-0.6"))
    k = Wedge(Phi=np.pi, beta=np.radians(50), phi0=0.7, upper=0.9 + 0.3j, lower=0.5 - 0.2j, e0=1.0, h0=0.3 - 0.6j)
    pts = np.array([0.3 + 0.5j, -2.0 - 1.0j, 3.5 + 0.2j, 1.0 - 2.0j])
    ref = np.array([[complex(v) for v in c.spectrum(mp.mpc(p))] for p in pts])
    assert np.abs(k.S(pts) - ref).max() < 1e-8


def test_exact_class_residuals():
    mp.mp.dps = 20
    c = SkewIncidence(Phi=(3, 4), beta=mp.pi/3, phi0=mp.mpf("0.4"), upper=mp.mpc("1.1", "0.2"), lower="PEC", e0=1, h0=mp.mpc("0.5", "0.5"))
    r = exact_aposteriori.residual(c, [mp.mpc("0.3", "0.7"), mp.mpc("-0.4", "1.1")])
    assert r["max"] < mp.mpf(10)**(-15)


def test_aposteriori_and_contours():
    k = Wedge(Phi=3*np.pi/4, beta=np.radians(50), phi0=0.7, upper=0.9 + 0.3j, lower=0.5 - 0.2j, e0=1.0, h0=0.3 - 0.6j)
    c = aposteriori.aposteriori(k, k.S_strip)
    assert c["passed"], c["summary"]
    u = field.field(k, 1.0, 0.0)
    uu = mirror.adaptive_fields(k, [(1.0, 0.0)])[0]
    assert np.abs(u - uu).max() < 1e-10


def test_mirror_pec_face():
    k = Wedge(Phi=3*np.pi/4, beta=np.radians(50), phi0=0.7, upper=0.9 + 0.3j, lower="PEC", e0=1.0, h0=0.3 - 0.6j)
    u = field.field(k, 1.0, 0.0)
    uu = mirror.adaptive_fields(k, [(1.0, 0.0)])[0]
    assert np.abs(u - uu).max() < 1e-10


def test_plan_is_deterministic():
    P = plan.generate()
    assert len(P) == 1000 and P[866]["geometry"] == "side_half_plane_lowerPEC" and P[0]["case_class"] == "class1"
    assert json.loads(json.dumps(P)) == json.loads(json.dumps(plan.generate()))


if __name__ == "__main__":      # runs without pytest as well
    import time
    for name, f in list(globals().items()):
        if name.startswith("test_") and callable(f):
            t0 = time.time()
            f()
            print("%-32s ok  %.1f s" % (name, time.time() - t0))


def test_cauchy_test_d():
    """Test (d) on case C1: passes, at rounding level (the value stored with the article is 2.4e-15)."""
    from skewwedge.spectral.cauchy_test import cauchy_test
    k = Wedge(Phi=3*np.pi/4, beta=np.radians(50), phi0=0.7, upper=0.9 + 0.3j, lower=0.5 - 0.2j, e0=1.0, h0=0.3 - 0.6j)
    r = cauchy_test(k, k.S)
    assert r["passed"] and r["E_d"] < 1e-13
