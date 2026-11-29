"""Recompute the spectral solution of one general case of the error survey and compare it with the stored record.

Run: python examples/map_case.py PATH_TO_ARCHIVE [case number]      (a general case: 1, 5, 6, 9, ...; default 1; about 1 s)

The record survey/spectral_reference.jsonl.gz holds, for each of the 400 general cases, the input of the case, the a posteriori tests, the
spectral field u_e, u_h at the 41 points and the comparison with the stored FEM-PML field (eps41, ratio41 = eps41/delta_F).
"""
import gzip
import json
import os
import sys

import numpy as np

from skewwedge.spectral import adaptive_field, aposteriori, field
from skewwedge.spectral.core import Wedge

root = sys.argv[1]
no = int(sys.argv[2]) if len(sys.argv) > 2 else 1
with gzip.open(os.path.join(root, "survey", "spectral_reference.jsonl.gz"), "rt") as f:
    recs = {r["data"]["no"]: r["data"] for r in map(json.loads, f)}
if no not in recs:
    sys.exit("case %d is not a general case; general cases: %s ..." % (no, sorted(recs)[:8]))
rec = recs[no]
plan = json.load(open(os.path.join(root, "survey", "plan.json")))["cases"][no]
c = lambda v: complex(v[0], v[1])       # noqa: E731

k = Wedge(Phi=plan["Phi"], beta=plan["beta"], phi0=plan["phi0"], upper=c(rec["theta_upper"]), lower=c(rec["theta_lower"]),
          e0=c(rec["e0"]), h0=c(rec["h0"]))
cert = aposteriori.aposteriori(k, k.S_strip)
print("case %d: Phi/pi = %.4f, beta = %.2f deg" % (no, plan["Phi_over_pi"], plan["beta_deg"]))
print("tests (recomputed):", cert["summary"])
print("tests (stored)       :", rec["aposteriori"]["summary"])

pts = [tuple(p) for p in rec["point"]]
# the survey used the frozen contour, and the adaptive contour for a purely reactive face (rec["primary_contour"])
u = adaptive_field.fields(k, pts) if rec["primary_contour"] == "adaptive" else field.fields(k, pts)
print("contour:", rec["primary_contour"])
stored = np.array([[c(a) for a in rec["u_e"]], [c(b) for b in rec["u_h"]]]).T
print("41 points: max |u - u_stored| / amplitude = %.1e" % (np.abs(u - stored).max()/rec["amplitude"]))
print("stored comparison with FEM-PML: eps41 = %.1e, eps41/delta_F = %.2f, passed: %s" % (rec["eps41"], rec["ratio41"], rec["passed"]))
