"""
Summary table of docs/util/kernel_backflow.py runs.

    python docs/util/kernel_summary.py states.npz run.npz [run.npz ...]

states.npz is any of the forward-flow states files of the case (only state 0 is used).
Per run: vertex error at state 0 (mm), s-rep surface samples against scheme D (mm), stages
with a non-positive Jacobian determinant, and per interior depth tau the median relative
position s along the straight D chord (0 = white, 1 = pial; drift = s - tau) and the fraction
more than 0.5 mm inside the white or outside the pial surface (by winding number and
distance; closer than that is within the decimated mesh's own flat-triangle error).
"""
import sys
from pathlib import Path

import common  # noqa: F401
import igl
import numpy as np

z = np.load(sys.argv[1])
F, S0 = z["faces"].astype(np.int64), z["states"][0]
white, pial = np.ascontiguousarray(S0[:, :3]), np.ascontiguousarray(S0[:, 3:])
TAUS = (0.25, 0.5, 0.75)


def outside(q):
    q = np.ascontiguousarray(q)
    dw = np.sqrt(igl.point_mesh_squared_distance(q, white, F)[0])
    dp = np.sqrt(igl.point_mesh_squared_distance(q, pial, F)[0])
    in_white = (np.abs(igl.winding_number(white, F, q)) > 0.5) & (dw > 0.5)
    out_pial = (np.abs(igl.winding_number(pial, F, q)) < 0.5) & (dp > 0.5)
    return np.mean(in_white | out_pial)


print("run                         stages  vertex p50/p95  D p50/p95   folds | "
      "s at tau .25/.5/.75     | >0.5 mm out .25/.5/.75")
straight = None
for path in sys.argv[2:]:
    r = np.load(path)
    D, dep, V = r["D"], r["depth"], r["vertices"]
    if straight is None:
        straight = [outside((1 - t) * D[:, :3] + t * D[:, 3:]) for t in TAUS]
        print(f"{'straight D chords':28s} {'':33s} | {'':23s} | "
              + " / ".join(f"{x:5.1%}" for x in straight))
    ev = np.concatenate([np.linalg.norm(V[:, :3] - white, axis=1),
                         np.linalg.norm(V[:, 3:] - pial, axis=1)])
    es = np.concatenate([np.linalg.norm(dep[0] - D[:, :3], axis=1),
                         np.linalg.norm(dep[-1] - D[:, 3:], axis=1)])
    d = D[:, 3:] - D[:, :3]
    s = [np.median(np.sum((dep[i] - D[:, :3]) * d, 1) / np.sum(d * d, 1)) for i in (1, 2, 3)]
    out = [outside(dep[i]) for i in (1, 2, 3)]
    print(f"{Path(path).stem:28s} {len(r['min_det']):5d}  "
          f"{np.median(ev):6.2f}/{np.percentile(ev, 95):5.2f}  "
          f"{np.median(es):5.2f}/{np.percentile(es, 95):5.2f}  {int(np.sum(r['n_bad'] > 0)):4d} | "
          + " / ".join(f"{x:.2f}" for x in s) + "        | "
          + " / ".join(f"{x:5.1%}" for x in out))
