"""basics.py — common helpers: Gauss-Legendre nodes (mpmath, arbitrary precision), relative difference, JSON conversion.

The nodes are the roots of the Legendre polynomial found by Newton iteration; they integrate x^(2m) on [-1, 1] exactly
to the working precision.
"""
import functools
import mpmath as mp


@functools.lru_cache(maxsize=None)
def _gl_cache(n, dps):
    with mp.workdps(dps + 10):
        x = []
        w = []
        for i in range(1, n + 1):
            t = mp.cos(mp.pi*(i - mp.mpf(1)/4)/(n + mp.mpf(1)/2))
            for _ in range(200):
                p0, p1 = mp.mpf(1), t
                for kk in range(2, n + 1):
                    p0, p1 = p1, ((2*kk - 1)*t*p1 - (kk - 1)*p0)/kk
                dp = n*(t*p1 - p0)/(t*t - 1)
                dt = p1/dp
                t = t - dt
                if abs(dt) < mp.mpf(10)**(-(dps + 8)):
                    break
            p0, p1 = mp.mpf(1), t
            for kk in range(2, n + 1):
                p0, p1 = p1, ((2*kk - 1)*t*p1 - (kk - 1)*p0)/kk
            dp = n*(t*p1 - p0)/(t*t - 1)
            x.append(t)
            w.append(2/((1 - t*t)*dp*dp))
        return tuple(x), tuple(w)


def gl(n, dps=None):
    """n-point Gauss-Legendre nodes and weights on [-1, 1] (at the current precision)."""
    if dps is None:
        dps = mp.mp.dps
    return _gl_cache(int(n), int(dps))


def gl_segment(a, b, n, dps=None):
    """Nodes and weights on the segment [a, b] (a, b may be complex): int_a^b f ~ sum w_i f(x_i)."""
    x, w = gl(n, dps)
    half = (b - a)/2
    mid = (b + a)/2
    return [mid + half*t for t in x], [half*ww for ww in w]


def relative(a, b):
    """|a - b| / max(|a|, |b|) (0 when both are zero)."""
    m = max(abs(a), abs(b))
    return mp.mpf(0) if m == 0 else abs(a - b)/m


def js(x, n=18):
    """Convert an mpmath number to a JSON-writable form (complex -> [re, im] strings)."""
    if isinstance(x, (list, tuple)):
        return [js(v, n) for v in x]
    if isinstance(x, dict):
        return {k: js(v, n) for k, v in x.items()}
    if isinstance(x, mp.mpc):
        return [mp.nstr(x.real, n), mp.nstr(x.imag, n)]
    if isinstance(x, mp.mpf):
        return float(x) if n <= 17 else mp.nstr(x, n)
    if isinstance(x, complex):
        return [x.real, x.imag]
    return x


def fl(x):
    """mpf -> float (for summary tables)."""
    return float(x)
