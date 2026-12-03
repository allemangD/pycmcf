"""
Differentiable surface geometry for the extended varifold attachment (deformetrica fork,
MultiObjectAttachment.extended_varifold_distance).

Torch versions of igl.per_vertex_normals, igl.massmatrix (Voronoi) and igl.cotmatrix, plus the
mean curvature H = <(L x) / a, n>, that keep the autograd graph. The attachment's gradient
must flow through normals and areas, not only point positions; without those terms the source
self-term becomes a plain repulsion that pushes sulcal fundi into the white matter (see
docs/extended-varifold-fixes.md, fix 1). Checked on oasis4-inner-decimated: normals, areas,
cotangent Laplacian and H match igl to round-off.

R^3 only. (Tangent 2-vectors for an attachment in R^d, used by an R^6 backward flow, were
removed with it: docs/extended-varifold-fixes.md, fix 6.) Degenerate triangles are handled by
clamping inside the square root (see _double_area and docs/extended-varifold-fixes.md, fix 7).
"""
import torch


def vertex_normals(x, F):
    """Area-weighted unit vertex normals (igl.per_vertex_normals default weighting)."""
    v0, v1, v2 = x[F[:, 0]], x[F[:, 1]], x[F[:, 2]]
    fn = torch.cross(v1 - v0, v2 - v0, dim=1)            # 2 * face area * unit normal
    vn = torch.zeros_like(x)
    for k in range(3):
        vn = vn.index_add(0, F[:, k], fn)
    return vn / vn.norm(dim=1, keepdim=True).clamp_min(1e-12)


def _double_area(a, b):
    """|a x b| = 2 * triangle area (Lagrange identity, so no cross product)."""
    aa, bb, ab = (a * a).sum(1), (b * b).sum(1), (a * b).sum(1)
    return (aa * bb - ab * ab).clamp_min(1e-30).sqrt()  # finite gradient at 0


def voronoi_areas(x, F):
    """Mixed Voronoi vertex areas, as igl.massmatrix(V, F) (MASSMATRIX_TYPE_DEFAULT = Voronoi):
    Voronoi region for non-obtuse triangles, area/2 to the obtuse corner and area/4 to the others."""
    v = [x[F[:, k]] for k in range(3)]
    e = [v[2] - v[1], v[0] - v[2], v[1] - v[0]]          # edge opposite corner k
    l2 = [(ek ** 2).sum(1) for ek in e]
    dbl = _double_area(e[2], -e[1])
    area = 0.5 * dbl
    cot = [((-e[(k + 2) % 3]) * e[(k + 1) % 3]).sum(1) / dbl.clamp_min(1e-30) for k in range(3)]
    # Voronoi share of corner k: (l2 of the two edges at k, weighted by cot of the opposite corners) / 8
    vor = [(l2[(k + 1) % 3] * cot[(k + 1) % 3] + l2[(k + 2) % 3] * cot[(k + 2) % 3]) / 8 for k in range(3)]
    obtuse = [cot[k] < 0 for k in range(3)]
    any_obt = obtuse[0] | obtuse[1] | obtuse[2]
    out = torch.zeros(len(x), dtype=x.dtype, device=x.device)
    for k in range(3):
        share = torch.where(any_obt, torch.where(obtuse[k], area / 2, area / 4), vor[k])
        out = out.index_add(0, F[:, k], share)
    return out


def cotan_laplacian_apply(x, F, y=None):
    """(L y)_i = sum_j 0.5 (cot a_ij + cot b_ij) (y_j - y_i), i.e. igl.cotmatrix(x, F) @ y,
    with cotangent weights computed from x (differentiable). y defaults to x."""
    y = x if y is None else y
    out = torch.zeros_like(y)
    v = [x[F[:, k]] for k in range(3)]
    for k in range(3):                                   # corner k, opposite edge (i, j)
        i, j = F[:, (k + 1) % 3], F[:, (k + 2) % 3]
        a, b = v[(k + 1) % 3] - v[k], v[(k + 2) % 3] - v[k]
        cot = (a * b).sum(1) / torch.cross(a, b, dim=1).norm(dim=1).clamp_min(1e-30)
        w = (0.5 * cot)[:, None]
        out = out.index_add(0, i, w * (y[j] - y[i]))
        out = out.index_add(0, j, w * (y[i] - y[j]))
    return out


def normals_areas_curvature(x, F, curvature=True):
    """Returns (unit vertex normals, Voronoi areas, H) with H = <(L x)/a, n>, as in the fork."""
    n = vertex_normals(x, F)
    a = voronoi_areas(x, F)
    if not curvature:
        return n, a, None
    h = (cotan_laplacian_apply(x, F) / a[:, None] * n).sum(1)
    return n, a, h
