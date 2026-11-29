"""maliuzhinets.py — Maliuzhinets function psi_Phi(z), arbitrary precision (mpmath).

DEFINITION (integral representation used throughout the library):

    psi_Phi(z) = exp{ -(1/2) int_0^inf [cosh(z t) - 1] / [t cosh(pi t/2) sinh(2 Phi t)] dt },      |Re z| < pi/2 + 2 Phi.

The implementation is checked against the identities
  (i)   psi_Phi(z + 2Phi)/psi_Phi(z - 2Phi) = cot(z/2 + pi/4)                (basic difference relation),
  (ii)  psi_Phi(z + pi/2) psi_Phi(z - pi/2) = psi_Phi(pi/2)^2 cos(pi z/4Phi),
  (iii) psi_Phi(z + Phi) psi_Phi(z - Phi) = psi_Phi(Phi)^2 psi_{Phi/2}(z)        (angle halving),
  (iv)  closed forms psi_{pi/4}(z) = cos(z/2);  psi_{3pi/4}(z) = (4/3) cos((z - pi)/6) cos((z + pi)/6) / cos(z/6),
  (v)   for Phi = pi the single finite integral of Volakis and Senior (1985),
  (vi)  for Phi = pi/2 the single finite integral psi_{pi/2}(z) = exp{(1/4 pi) int_0^z (2u - pi sin u)/cos u du}.

METHOD (psi): expanding the denominator of the integral representation in a geometric series gives
    ln psi_Phi(z) = sum_{p,q >= 0} (-1)^p ln(1 - z^2/lambda_pq^2),   lambda_pq = (pi/2)(2p + 1) + 2 Phi (2q + 1)
(infinite-product form; zeros for even p, poles for odd p, all on the real axis). The library uses
    psi_Phi(z) = prod_{lambda_pq < Lambda} (1 - z^2/lambda_pq^2)^{(-1)^p} * exp( sum_{n=1}^{N} a'_n z^{2n} ):
near zeros and poles as explicit factors, the remaining regular part as a Taylor series in z^2 (radius of convergence
R2 = min{lambda_pq >= Lambda}; Lambda = R + 14 pi, R = pi/2 + 2 Phi; the Taylor path is used for |z| <= min(3R, 0.6 R2)).
Coefficients a'_n = a_n + (1/n) sum_{lambda < Lambda} (-1)^p lambda^{-2n};  a_n = -(1/2) c_n/(2n)!,
c_n = int_0^inf t^{2n-1} / [cosh(pi t/2) sinh(2 Phi t)] dt (moments; composite Gauss-Legendre at raised precision, computed once).
For large |z| the real part is first reduced with (i); for very large |Im z| the integral representation is evaluated directly.
Independent reference: psi_integral (mp.quad, tanh-sinh).

psi_Phi is even, psi_Phi(0) = 1. For |Im z| -> inf, |psi_Phi(z)| ~ C exp(pi |Im z| / 8 Phi).
"""
import functools
import mpmath as mp

from .basics import gl

LAMBDA_EXTRA = 14       # Lambda = R + LAMBDA_EXTRA*pi  (window of zeros/poles kept as explicit factors)
ZMAX_RATIO = 3          # Taylor path for |z| <= min(ZMAX_RATIO*R, 0.6*R2) (R = pi/2 + 2 Phi); coefficient precision raised accordingly
BUCKET = 30             # precision bucket of the coefficient cache (digits)


def _key(Phi):
    """Cache key: the EXACT binary representation of Phi (not a decimal string; rounding would give a systematic error)."""
    return mp.mpf(Phi)._mpf_


def _dps_bucket():
    """Precision bucket of the coefficient cache (rounded up to a multiple of BUCKET)."""
    d = mp.mp.dps
    return int(-(-d // BUCKET)*BUCKET)


# --------------------------------------------------------------------------------------------------------------
# Reference: integral representation (mp.quad). Slow, independent path.
# --------------------------------------------------------------------------------------------------------------
def psi_integral_strip(z, Phi):
    """Integral representation, evaluated directly (mp.quad). Only for |Re z| < pi/2 + 2 Phi."""
    z = mp.mpc(z)
    Phi = mp.mpf(Phi)
    R = mp.pi/2 + 2*Phi
    if abs(z.real) >= R:
        raise ValueError("psi_integral_strip: |Re z| < pi/2 + 2 Phi is required")

    def f(t):
        sh = mp.sinh(z*t/2)
        return 2*sh*sh/(t*mp.cosh(mp.pi*t/2)*mp.sinh(2*Phi*t))
    ratio = (mp.mp.dps + 8)*mp.log(10)/(R - abs(z.real))      # cut-off: tail < 10^-(dps+8)
    step = min(mp.mpf(1)/2, 2/(1 + abs(z.imag)))             # short subintervals (tanh-sinh reaches full precision on each)
    point = [mp.mpf(0)]
    while point[-1] < ratio:
        point.append(point[-1] + step)
    return mp.exp(-mp.quad(f, point, maxdegree=10)/2)


def _reduce(z, Phi):
    """Reduce to Re z in [0, 2 Phi] by evenness and the basic difference relation. Returns (z', factor), psi(z) = factor*psi(z')."""
    z = mp.mpc(z)
    Phi = mp.mpf(Phi)
    factor = mp.mpc(1)
    if z.real < 0:
        z = -z
    while z.real > 2*Phi:
        factor *= mp.cot((z - 2*Phi)/2 + mp.pi/4)        # psi(w + 2Phi) = psi(w - 2Phi) cot(w/2 + pi/4), w = z - 2Phi
        z = z - 4*Phi
        if z.real < 0:
            z = -z
    return z, factor


def psi_integral(z, Phi):
    """Reference value: reduce with the difference relation if needed, then the integral representation (mp.quad)."""
    z2, c = _reduce(z, Phi)
    return c*psi_integral_strip(z2, Phi)


# --------------------------------------------------------------------------------------------------------------
# Fast path: explicit factors + Taylor series
# --------------------------------------------------------------------------------------------------------------
@functools.lru_cache(maxsize=None)
def _coefficients(key, dps):
    """(S list [(1/lambda^2, sign)], list a'_n, R, R2, zmax). key = raw mpf tuple of Phi."""
    with mp.workdps(dps + 10):
        Phi = mp.make_mpf(key)
        R = mp.pi/2 + 2*Phi
        Lam = R + LAMBDA_EXTRA*mp.pi
        S = []
        R2 = None
        q = 0
        while True:
            base = 2*Phi*(2*q + 1)
            if base + mp.pi/2 >= Lam + 4*Phi + 2*mp.pi:
                break
            p = 0
            while True:
                lam = base + (mp.pi/2)*(2*p + 1)
                if lam < Lam:
                    S.append((p, q))
                else:
                    if R2 is None or lam < R2:
                        R2 = lam
                    break
                p += 1
            q += 1
        zmax = min(mp.mpf(6)/10*R2, ZMAX_RATIO*R)
        N = int(mp.ceil((dps + 10)*mp.log(10)/(2*mp.log(R2/zmax)))) + 2
        enlarge = int(mp.ceil(2*N*mp.log10(zmax/R))) if zmax > R else 0
    dps_c = dps + enlarge + 14
    with mp.workdps(dps_c + 10):
        Phi = mp.make_mpf(key)
        R = mp.pi/2 + 2*Phi
        delta = min(mp.mpf(1), mp.pi/(2*Phi))            # nearest singularity of the denominator to the real axis
        h = delta/2
        ngl = int(mp.ceil((dps_c + 6)*mp.log(10)/(2*mp.log(4 + mp.sqrt(17))))) + 2
        T = (4*N + mp.mpf('4.7')*(dps_c + 6))/R
        x, w = gl(ngl, dps_c + 10)
        mom = [mp.mpf(0)]*(N + 1)
        npan = int(mp.ceil(T/h))
        for ip in range(npan):
            a = ip*h
            for xi, wi in zip(x, w):
                t = a + (xi + 1)*h/2
                D = wi*(h/2)/(mp.cosh(mp.pi*t/2)*mp.sinh(2*Phi*t))
                t2 = t*t
                qn = t/2*D                               # t^{2n-1}/(2n)! * D,  n = 1
                for n in range(1, N + 1):
                    mom[n] += qn
                    qn = qn*t2/((2*n + 1)*(2*n + 2))
        ap = [mp.mpf(0)]*(N + 1)
        # lambda_pq is recomputed here at the coefficient precision: a low-precision lambda leaves a relative error of
        # 10^-(dps+10) in a'_n, and that error grows as (zmax/R)^{2N}
        il2 = [(1/((mp.pi/2)*(2*pp + 1) + 2*Phi*(2*qq + 1))**2, 1 if pp % 2 == 0 else -1) for pp, qq in S]
        power = [mp.mpf(1)]*len(il2)
        for n in range(1, N + 1):
            top = mp.mpf(0)
            for i, (v, sgn) in enumerate(il2):
                power[i] = power[i]*v
                top += sgn*power[i]
            ap[n] = -mom[n]/2 + top/n
    with mp.workdps(dps + 10):
        il2 = tuple((+v, sgn) for v, sgn in il2)
        ap = tuple(+a for a in ap)
        return il2, ap, +R, +R2, +zmax


def _psi_taylor(z, K):
    il2, ap, R, R2, zmax = K
    z2 = z*z
    num = mp.mpc(1)
    den = mp.mpc(1)
    for v, sgn in il2:
        c = 1 - z2*v
        if sgn > 0:
            num *= c
        else:
            den *= c
    az = abs(z)
    if az == 0:
        return mp.mpc(1)
    N = len(ap) - 1
    if az < zmax:
        N_need = int((mp.mp.dps + 10)*2.302585093/(2*float(mp.log(R2/az)))) + 2
        N = min(N, N_need)
    top = mp.mpc(0)
    for n in range(N, 0, -1):
        top = (top + ap[n])*z2
    return num/den*mp.exp(top)


def _psi_gl(z, Phi):
    """Integral representation by composite Gauss-Legendre (fallback for large |Im z|). Assumes |Re z| <= 2 Phi."""
    dps = mp.mp.dps
    R = mp.pi/2 + 2*Phi
    delta = min(mp.mpf(1), mp.pi/(2*Phi))
    h = min(delta/2, 6/(1 + abs(z.imag)))
    ngl = int(mp.ceil((dps + 12)*mp.log(10)/(2*mp.log(4 + mp.sqrt(17))))) + 6
    T = (dps + 10)*mp.log(10)/(R - abs(z.real))
    x, w = gl(ngl, dps + 10)
    top = mp.mpc(0)
    for ip in range(int(mp.ceil(T/h))):
        a = ip*h
        for xi, wi in zip(x, w):
            t = a + (xi + 1)*h/2
            sh = mp.sinh(z*t/2)
            top += wi*(h/2)*2*sh*sh/(t*mp.cosh(mp.pi*t/2)*mp.sinh(2*Phi*t))
    return mp.exp(-top/2)


def psi(z, Phi):
    """psi_Phi(z) for every complex z (meromorphic). Fast path, at the current mp.dps precision."""
    K = _coefficients(_key(Phi), _dps_bucket())
    z = mp.mpc(z)
    if abs(z) <= K[4]:
        return _psi_taylor(z, K)
    Phi = mp.mpf(Phi)
    z2, c = _reduce(z, Phi)
    if abs(z2) <= K[4]:
        return c*_psi_taylor(z2, K)
    return c*_psi_gl(z2, Phi)


def warm_up(Phi, dps=None):
    """Fill the coefficient cache for (Phi, precision bucket) in advance (so that forked workers inherit it)."""
    with mp.workdps(dps or mp.mp.dps):
        _coefficients(_key(Phi), _dps_bucket())


def psi_info(Phi):
    """Diagnostics: number of explicit factors, number of Taylor terms, R, R2, zmax."""
    il2, ap, R, R2, zmax = _coefficients(_key(Phi), _dps_bucket())
    return dict(factor_count=len(il2), taylor_terms=len(ap) - 1, R=R, R2=R2, zmax=zmax, dps_bucket=_dps_bucket())


# --------------------------------------------------------------------------------------------------------------
# Closed forms and single integrals (for checks only)
# --------------------------------------------------------------------------------------------------------------
def psi_closed_pi4(z):
    """psi_{pi/4}(z) = cos(z/2)."""
    return mp.cos(mp.mpc(z)/2)


def psi_closed_3pi4(z):
    """psi_{3pi/4}(z) = (4/3) cos((z - pi)/6) cos((z + pi)/6) / cos(z/6)."""
    z = mp.mpc(z)
    return mp.mpf(4)/3*mp.cos((z - mp.pi)/6)*mp.cos((z + mp.pi)/6)/mp.cos(z/6)


def psi_single_integral_pi(z):
    """psi_pi(z), Volakis and Senior (1985), Eq. (1): exp[-(1/8 pi) int_0^z (pi sin u - 2 sqrt(2) pi sin(u/2) + 2u)/cos u du].
    Straight path; outside |Re z| < 5 pi/2 the path may cross a pole (do not use there)."""
    z = mp.mpc(z)

    def g(s):
        u = s*z
        return (mp.pi*mp.sin(u) - 2*mp.sqrt(2)*mp.pi*mp.sin(u/2) + 2*u)/mp.cos(u)*z
    return mp.exp(-mp.quad(g, mp.linspace(0, 1, 9))/(8*mp.pi))


def psi_single_integral_pi2(z):
    """psi_{pi/2}(z) = exp[(1/4 pi) int_0^z (2u - pi sin u)/cos u du]. Straight path; |Re z| < 3 pi/2."""
    z = mp.mpc(z)

    def g(s):
        u = s*z
        return (2*u - mp.pi*mp.sin(u))/mp.cos(u)*z
    return mp.exp(mp.quad(g, mp.linspace(0, 1, 9))/(4*mp.pi))
