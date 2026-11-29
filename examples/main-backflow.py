import logging
from pathlib import Path

import numpy as np

from backflow import _write, kernel_backflow
from srep import (
    depth_points,
    equal_area_latitudes,
    latitude_cdf,
    load_sampling,
    sampling,
    save_sampling,
    surface_srep,
)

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

# surface s-rep: the grid on the original chords; no backward flow needed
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
        _write(out.with_name(f"{out.stem}-{name}.vtk"), V, fit.grid_faces, arrays)
    print(f"surface s-rep:\n  {out}")

# backward flow (kernel interpolation of the forward flow's own displacements, no fitting):
# carries the s-rep's columns, the chords at depths 0 (white) to 1 (pial), from the last CMCF
# iterate back to the original surfaces, by the same maps as the mesh
depths = (0.0, 0.25, 0.5, 0.75, 1.0)
for path in cases:
    z = np.load(path)
    F, S = z["faces"].astype(np.int64), z["states"]
    fit, _ = surface_srep(S, F, srep)  # fit.points: the s-rep's chords at the last iterate
    columns = depth_points(fit.points, depths)
    outputs = kernel_backflow(path, carry=columns.reshape(-1, 3))
    carried = np.load(outputs[0])["carried"][0].reshape(columns.shape)
    out = path.with_name(f"{path.stem}-srep-columns.npz")
    np.savez(out, depths=depths, points=carried, theta=fit.theta, faces=fit.grid_faces)
    print("kernel backflow outputs:\n  " + "\n  ".join(map(str, (*outputs, out))))

# The fitted LDDMM backward flow (R6 baseline, R3 ablation) stays available for comparison;
# with flow()'s 4 substeps it takes several hours per case:
#   backflow(path, space="R6"), backflow(path, space="R3")
