"""Read the data archive of the error survey (see DATA_CARD.md) and print the main statistics of the map.

Run: python examples/read_dataset.py PATH_TO_ARCHIVE     (the folder that holds survey/, benchmarks/, figures/, ...)

Expected output (version 1): 1000 cases, status valid 994 / weak 4 / out of scope 2; in the 599 exact cases of the statistics the
error eps41 has the median 6.6e-09, the 95th percentile 1.2e-08 and the largest value 6.5e-06 (the article rounds the largest value
up to 6.6e-06); in the 399 general cases of the statistics the budget delta_F has the median 2.6e-08 and the largest value 3.5e-05.
"""
import collections
import gzip
import json
import os
import sys

import numpy as np


def records(root, member):
    """The records of a .jsonl.gz member: one {"file": ..., "data": ...} object per line."""
    with gzip.open(os.path.join(root, member + ".jsonl.gz"), "rt") as f:
        return [json.loads(line)["data"] for line in f]


root = sys.argv[1]
plan = json.load(open(os.path.join(root, "survey", "plan.json")))
print("plan:", len(plan["cases"]), "cases, seed", plan["seed"])

status = records(root, "survey/status")
print("status:", dict(collections.Counter(r["status"] for r in status)))

eps = records(root, "survey/eps41")
e41 = np.array([r["eps41"] for r in eps if r["fem_case"] != "out_of_scope_solver"])
print("exact cases of the statistics: %d | eps41 median %.1e, 95th percentile %.1e, largest %.1e"
      % (len(e41), np.median(e41), np.percentile(e41, 95), e41.max()))

dF = np.array([r["delta_F_dense"] for r in status if not r["exact"] and r["status"] != "out_of_scope_solver"])
print("general cases of the statistics: %d | delta_F median %.1e, largest %.1e" % (len(dF), np.median(dF), dF.max()))

z = np.load(os.path.join(root, "survey", "fem_far_fields.npz"))
first = sorted({k.split("/")[0] for k in z.files})[0]
print("far-field arrays of", first, ":", [k.split("/")[1] for k in z.files if k.startswith(first + "/")])
