import logging
from pathlib import Path

import numpy as np

from srep import (
    depth_points,
    equal_area_latitudes,
    latitude_cdf,
    load_sampling,
    sampling,
    save_sampling,
    surface_srep,
)
from vtkio import write_vtk

logging.basicConfig(level=logging.INFO)

# forward-flow states written by flow() in main-6d-flow.py, one per case
cases = [Path("data/oasis4-inner-decimated-flow-states.npz")]
print("inputs:\n  " + "\n  ".join(map(str, cases)))

# s-rep sampling: frozen once for the dataset and reused for cases added later. Ring
# latitudes split the population's cortical area equally; theta1 = 0 at L and longitude 0
# at S (for the LSA frame of the OASIS-4 data).
sampling_path = Path("data/srep-sampling.npz")
if sampling_path.exists():
    srep = load_sampling(sampling_path)
else:
    cdfs = []
    for path in cases:
        z = np.load(path)
        F, S = z["faces"].astype(np.int64), z["states"]
        cdfs.append(latitude_cdf(S[-2], F, S[0]))  # last CMCF iterate, before Q
    # 20% of the rings uniform: keeps 5 rings (not 3) in the belt around the callosal sulcus
    latitudes = equal_area_latitudes(cdfs, n_theta=32, uniform_fraction=0.2)
    pole, meridian = (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)  # L, S in LSA
    srep = sampling(latitudes, n_phi=64, pole=pole, meridian=meridian)
    save_sampling(sampling_path, srep)
print(f"s-rep sampling:\n  {sampling_path}")

# The s-rep resamples each case's original chords at the frozen (theta1, theta2) samples: the
# samples are located on the last CMCF iterate, where the ellipsoid gives theta, as a face and
# barycentric weights, and the same face and weights give the chord at state 0 (the forward
# flow keeps the triangulation). No backward flow: the chords were fixed by the registration
# before any simplification, so only theta is left to determine (docs/backward-flow-ablation.md,
# "Decision: resampling, no backward flow"). Points inside the gray matter are at depth tau
# along each resampled chord: (1 - tau) white + tau pial.
depths = (0.0, 0.25, 0.5, 0.75, 1.0)
for path in cases:
    z = np.load(path)
    F, S = z["faces"].astype(np.int64), z["states"]
    fit, chords = surface_srep(S, F, srep)
    out = path.with_name(f"{path.stem}-srep.npz")
    np.savez(out, chords=chords, theta=fit.theta, faces=fit.grid_faces,
             face=fit.face, bary=fit.bary, ellipsoid_mu=fit.mu, ellipsoid_axes=fit.axes)
    arrays = {"theta1": fit.theta[:, 0], "theta2": fit.theta[:, 1]}
    parts = {"white": chords[:, :3], "pial": chords[:, 3:],
             "skeleton": (chords[:, :3] + chords[:, 3:]) / 2}
    for name, V in parts.items():
        write_vtk(out.with_name(f"{out.stem}-{name}.vtk"), V, fit.grid_faces, arrays)
    columns = path.with_name(f"{path.stem}-srep-columns.npz")
    np.savez(columns, depths=depths, points=depth_points(chords, depths), theta=fit.theta,
             faces=fit.grid_faces)
    print(f"s-rep:\n  {out}\n  {columns}")
