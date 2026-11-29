"""plan.py — sampling plan of the error survey (frozen before the survey runs). Deterministic; fixed seed.

Scrambled Sobol sequence (d = 12, seed = 20261127), 1024 points; case no. i = 0 ... 999 uses the i-th point.
Every case: case_class, geometry, Phi (float), Phi_library ((num, den) | float), beta (rad), phi0, face_upper / face_lower
(theta = [re, im] | "PEC"), polarization (Class 1) or e0, h0 (skew), edge (none | grazing | low_beta | reactive), points (7 field points).
Usage: python -m skewwedge.survey.plan [plan.json]   (writes the plan; if the file exists, checks that the same content is generated)
"""
import json
import os
import sys

import numpy as np
from scipy.stats import qmc

SEED = 20261127


N_GENERATE = 1024


N_CASES = 1000


RHO7 = (0.1, 0.3, 0.6, 1.0, 1.2, 1.6, 2.0)


GOLDEN = 0.6180339887


D5 = np.radians(5.0)


def theta_main(ur, ui):
    return complex(0.15 + (np.pi/2 - 0.15)*ur, -0.5 + ui)


def theta_reactive(u, sign_u):
    b = 0.15 + 0.85*u
    return complex(0.0, b if sign_u < 0.5 else -b)


def case(i, u):
    u0, u1, u2, u3, u4, u5, u6, u7, u8, u9, u10, u11 = u
    # class
    if u0 < 0.20:
        cls = "class1"
    elif u0 < 0.40:
        cls = "class2"
    elif u0 < 0.52:
        cls = "class3"
    elif u0 < 0.60:
        cls = "side"
    else:
        cls = "general"
    # edge type
    r = i % 10
    edge = {3: "grazing", 6: "low_beta", 9: "reactive"}.get(r, "none")
    if edge == "low_beta" and cls == "class1":
        edge = "reactive" if (i//10) % 2 == 0 else "grazing"
    # geometry
    lower_pec = False
    if cls == "class1":
        Phi = np.pi*(0.5 + 0.5*u1)
        Phi_k = float(Phi)
        geo = "class1_normal"
    elif cls == "class2":
        Phi, Phi_k, geo = np.pi, (1, 1), "class2_half_plane_ZZ"
    elif cls == "class3":
        Phi, Phi_k, geo, lower_pec = 3*np.pi/4, (3, 4), "class3_right_wedge_lowerPEC", True
    elif cls == "side":
        if u1 < 1/3:
            Phi, Phi_k, geo = np.pi/2, (1, 2), "side_two_part_plane_ZZ"
        elif u1 < 2/3:
            Phi, Phi_k, geo, lower_pec = np.pi, (1, 1), "side_half_plane_lowerPEC", True
        else:
            Phi, Phi_k, geo, lower_pec = np.pi/2, (1, 2), "side_plane_lowerPEC", True
    else:
        Phi = np.pi*(0.5 + 0.5*u1)
        Phi_k = float(Phi)
        geo = "general_ZZ"
    skew = cls != "class1"
    # beta
    if not skew:
        beta = np.pi/2
    elif edge == "low_beta":
        beta = np.radians(15.0 + 25.0*u2)
    else:
        beta = np.radians(40.0 + 50.0*u2)
    # phi0
    if edge == "grazing":
        d = np.radians(1.0 + 4.0*u3)
        phi0 = (Phi - d) if u11 < 0.5 else (-Phi + d)
        grazing_face = "upper" if u11 < 0.5 else "lower"
    else:
        phi0 = -Phi + D5 + (2*Phi - 2*D5)*u3
        grazing_face = None
    # faces
    th_u = theta_main(u4, u5)
    th_l = "PEC" if lower_pec else theta_main(u6, u7)
    reactive_face = None
    if edge == "reactive":
        target = "upper" if (u11 < 0.5 or lower_pec) else "lower"
        reactive_face = target
        if target == "upper":
            th_u = theta_reactive(u4, u7)
        else:
            th_l = theta_reactive(u6, u7)
    # polarization
    if skew:
        g, dl = 0.5*np.pi*u8, 2*np.pi*u9
        e0 = complex(np.cos(g), 0.0)
        h0 = complex(np.sin(g)*np.cos(dl), np.sin(g)*np.sin(dl))
        pol = None
    else:
        e0, h0 = 1.0 + 0j, 0j
        pol = "E" if u8 < 0.5 else "H"
    # points
    pts = []
    for j, rho in enumerate(RHO7):
        if j == 2:
            ph = Phi if (7*u10) % 1.0 < 0.5 else -Phi
        else:
            ph = -Phi + 2*Phi*((u10 + GOLDEN*j) % 1.0)
        pts.append([rho, float(ph)])
    cz = lambda z: z if isinstance(z, str) else [float(z.real), float(z.imag)]   # noqa: E731
    return dict(no=i, case_class=cls, geometry=geo, exact=(cls != "general"), skew=skew, edge=edge, grazing_face=grazing_face, reactive_face=reactive_face,
                Phi=float(Phi), Phi_over_pi=float(Phi/np.pi), Phi_library=Phi_k, beta=float(beta), beta_deg=float(np.degrees(beta)),
                phi0=float(phi0), face_upper=cz(th_u), face_lower=cz(th_l), polarization=pol, e0=cz(e0), h0=cz(h0),
                amplitude=float(max(abs(e0), abs(h0))), points=pts, u=[float(v) for v in u])


def generate():
    S = qmc.Sobol(d=12, scramble=True, seed=SEED)
    U = S.random(N_GENERATE)
    return [case(i, U[i]) for i in range(N_CASES)]


if __name__ == "__main__":
    P = generate()
    path = sys.argv[1] if len(sys.argv) > 1 else "plan.json"
    content = dict(definition="error-survey plan, frozen before the runs", seed=SEED, sobol_d=12, n_generate=N_GENERATE, cases=P)
    if os.path.exists(path):
        old = json.load(open(path))
        assert old["cases"] == json.loads(json.dumps(P)), "the plan changed!"
        print("plan unchanged (checked)")
    else:
        json.dump(content, open(path, "w"), indent=0)
        print("plan written", path)
    from collections import Counter
    for n in (100, 1000):
        Q = P[:n]
        print(n, "cases | class", dict(Counter(d["case_class"] for d in Q)), "| edge", dict(Counter(d["edge"] for d in Q)),
              "| geometry", dict(Counter(d["geometry"] for d in Q)))
