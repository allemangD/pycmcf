"""Checks the geometry in src/chordal/differentiable_geometry.py against igl, in R^3.

  python docs/util/check_geometry.py data/oasis4-inner-decimated.vtk

- vertex normals equal igl.per_vertex_normals (area-weighted);
- Voronoi areas equal igl.massmatrix;
- torch.autograd.gradcheck of normals and areas on a small patch.

(The R^6 checks of the tangent 2-vectors, removed with them, are recorded in
docs/extended-varifold-fixes.md, fix 6.)
"""

import sys

import igl
import numpy as np
import torch
from common import read_vtk

from chordal.differentiable_geometry import vertex_normals, voronoi_areas

V, F = read_vtk(sys.argv[1])
x, F = torch.from_numpy(V), torch.from_numpy(F)

ref = igl.per_vertex_normals(V, F.numpy(), igl.PER_VERTEX_NORMALS_WEIGHTING_TYPE_AREA)
d = np.abs(vertex_normals(x, F).numpy() - ref).max()
print(f"normals vs igl.per_vertex_normals, max difference: {d:.1e}")
d = np.abs(voronoi_areas(x, F).numpy() - igl.massmatrix(V, F.numpy()).diagonal()).max()
print(f"Voronoi areas vs igl.massmatrix, max difference: {d:.1e}")

Fs = F[:30]
idx = torch.unique(Fs)
remap = torch.full((len(x),), -1)
remap[idx] = torch.arange(len(idx))
Fs = remap[Fs]
torch.manual_seed(0)
xs = (x[idx] + 0.1 * torch.randn(len(idx), 3, dtype=torch.float64)).requires_grad_()
ok = torch.autograd.gradcheck(
    lambda y: (vertex_normals(y, Fs).sum(), voronoi_areas(y, Fs).sum()), (xs,)
)
print(f"gradcheck: {ok}")
