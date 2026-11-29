"""run.py — runs one FEM solution in a SEPARATE process (peak memory and time are measured per solution; nothing accumulates between processes).

Job definition (JSON):
  {"prob": {"mode": "scalar"|"skew", "Phi": .., "phi0": .., "upper": .., "lower": .., "beta": .., "e0": [re, im], "h0": [re, im]},
   "settings": {...},  "nthreads": 4,
   "sets": {"name": {"rho": [...], "phi": [...], "deriv": false}, ...},
   "leontovich": [rho, ...]            (optional)}
  scalar face: ["Z", [re, im]] | ["D"] | ["N"];  skew face: [re, im] (sin(theta) = Z0/Z) | "PEC".
Result (JSON): total field (and derivatives) on the sets, diagnostics (degrees of freedom, time, peak memory).
Usage: python -m skewwedge.fem.run job.json result.json      |  import: from skewwedge.fem.run import run
"""
import json
import os
import subprocess
import sys
import tempfile
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


PY = sys.executable


def _c(v):
    return complex(v[0], v[1]) if isinstance(v, (list, tuple)) else complex(v)


def _cz(a):
    a = np.asarray(a)
    return [[float(z.real), float(z.imag)] for z in a.ravel()]


def build_problem(pd):
    import skewwedge.fem.wedge_fem as KF
    if pd["mode"] == "scalar":
        face = lambda v: (v[0], _c(v[1])) if v[0] == "Z" else (v[0],)       # noqa: E731
        return KF.Problem(pd["Phi"], pd["phi0"], face(pd["upper"]), face(pd["lower"]), mode="scalar", e0=_c(pd.get("e0", 1.0)))
    face = lambda v: v if isinstance(v, str) else _c(v)                     # noqa: E731
    return KF.Problem(pd["Phi"], pd["phi0"], face(pd["upper"]), face(pd["lower"]), mode="skew", beta=pd["beta"], e0=_c(pd["e0"]), h0=_c(pd["h0"]))


def _do_job(job_):
    sys.path.insert(0, HERE)
    import skewwedge.fem.wedge_fem as KF
    prob = build_problem(job_["prob"])
    t0 = time.time()
    C = KF.solve(prob, job_.get("settings") or {}, nthreads=job_.get("nthreads", 4))
    out = dict(ndof=C.ndof, nfree=C.nfree, mesh_info=C.mesh_info, time_s=C.timing, settings={k: v for k, v in C.settings.items()},
               reflection={str(k): _cz(v) for k, v in prob.reflection.items()}, lit={str(k): bool(v) for k, v in prob.lit.items()},
               transition_boundaries=[float(a) for a in prob.transition_boundaries()], face_data={str(k): v for k, v in C.face_data.items()}, sets={})
    skew = prob.mode == "skew"
    for name, km in (job_.get("sets") or {}).items():
        rho, phi = np.asarray(km["rho"], float), np.asarray(km["phi"], float)
        if km.get("deriv"):
            res = C.total_deriv(rho, phi)
            d = dict(e=_cz(res[0][0]), e_r=_cz(res[0][1]), e_f=_cz(res[0][2]))
            if skew:
                d.update(h=_cz(res[1][0]), h_r=_cz(res[1][1]), h_f=_cz(res[1][2]))
        else:
            res = C.total(rho, phi)
            d = dict(e=_cz(res[0]), h=_cz(res[1])) if skew else dict(e=_cz(res))
        out["sets"][name] = d
    if job_.get("leontovich"):
        out["leontovich"] = KF.leontovich_residual(C, job_["leontovich"])
    out["time_total"] = time.time() - t0
    import resource
    out["peak_GB"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(2**30 if sys.platform == "darwin" else 2**20)
    return out


def run(job_, timeout=3600):
    """Run the job in a separate process; return the result as a dictionary (complex arrays converted to numpy)."""
    with tempfile.TemporaryDirectory() as td:
        gi, co = os.path.join(td, "job.json"), os.path.join(td, "result.json")
        json.dump(job_, open(gi, "w"))
        r = subprocess.run([PY, os.path.abspath(__file__), gi, co], capture_output=True, text=True, timeout=timeout)
        if r.returncode != 0 or not os.path.exists(co):
            raise RuntimeError("FEM process failed:\n" + r.stdout[-2000:] + "\n" + r.stderr[-4000:])
        out = json.load(open(co))
    for km in out["sets"].values():
        for k in list(km):
            km[k] = np.array([complex(a, b) for a, b in km[k]])
    return out


def cz(z):
    """Complex -> [re, im] for JSON."""
    return _cz(z)


if __name__ == "__main__":
    job_ = json.load(open(sys.argv[1]))
    json.dump(_do_job(job_), open(sys.argv[2], "w"))
