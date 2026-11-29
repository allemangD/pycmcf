import logging
from pathlib import Path

import igl
import numpy as np
import scipy as sp
from sksparse.cholmod import cho_factor
from vtkmodules.vtkCommonDataModel import vtkPolyData
from vtkmodules.vtkIOLegacy import vtkPolyDataReader, vtkPolyDataWriter

logger = logging.getLogger(__name__)


def chord_length_projection(c, length):
    """Q: moves both ends of each chord c = (u, v) along the chord, keeping its midpoint,
    so that |u - v| = length (n, 1)."""
    diff = c[:, :3] - c[:, 3:]
    dist = np.linalg.norm(diff, axis=1, keepdims=True)
    fixup = -diff / dist * (dist - length) / 2
    return np.hstack([c[:, :3] + fixup, c[:, 3:] - fixup])


def flow(
        u_path: Path,
        v_path: Path,
        *,
        rate_0=0.05,
        growth=1.4,
        rate_max=500,
        max_iters=100,
        stop_speed=1e-3,
        epsilon=1e-4,
        substeps=4,
):
    """Chordal CMCF of the chord surface (u, v) in R^6, then the chord-length projection Q.

    rate_0, growth, rate_max and max_iters describe the base schedule; substeps splits each of
    its steps into that many whose rates sum to the base step's rate (growth ** (1 / substeps)
    per step, rate_max / substeps). The default 4 keeps every backward stage of
    backflow.kernel_backflow small; the forward result changes only slightly (about 130
    iterates instead of 35 on oasis4; docs/backward-flow-ablation.md, experiment 7).

    stop_speed: the default stops while the surface is still an ellipsoid (about 35 base
        steps on oasis4); by 1e-4 it is a sphere and the s-rep's long axis is lost
        (docs/backward-flow-ablation.md, experiment 5).
    Writes <stem>-flow.vtk for both surfaces and <u stem>-flow-states.npz with faces (m, 3),
    states (K+2, n, 6) (the input, the K iterates, and Q of the last one) and rates (K).
    Returns the three paths.
    """
    pipe = vtkPolyDataReader()
    pipe.file_name = u_path
    pipe.Update()
    u: vtkPolyData = pipe.output

    pipe = vtkPolyDataReader()
    pipe.file_name = v_path
    pipe.Update()
    v: vtkPolyData = pipe.output

    assert len(u.points) == len(v.points)
    f_u = np.asarray(u.polys.connectivity_array).reshape((-1, 3))
    f_v = np.asarray(v.polys.connectivity_array).reshape((-1, 3))
    assert np.array_equal(f_u, f_v)
    ff = f_u

    cc = np.concatenate(
        [
            u.points,
            v.points,
        ],
        axis=1,
    )
    uu = cc[..., :3]
    vv = cc[..., 3:]

    cc_cent = np.mean(cc, axis=0, keepdims=True)
    cc[...] -= cc_cent
    cc_norm = np.sqrt(np.mean(np.square(cc)))

    ll = igl.cotmatrix(cc, ff)

    ii = epsilon * sp.sparse.eye(len(cc))

    true_dist = np.linalg.norm(uu - vv, axis=1, keepdims=True)

    growth = growth ** (1 / substeps)
    rate = rate_0 * (growth - 1) / (growth ** substeps - 1)
    rate_max = rate_max / substeps
    max_iters = max_iters * substeps

    # every iterate in the input frame, for the staged backward flow
    states = [cc + cc_cent]
    rates = []

    prev = np.empty_like(cc)
    for it in range(max_iters):
        mm = igl.massmatrix(cc, ff)

        np.copyto(prev, cc)

        cc[...] = cho_factor(
            mm + ii - rate * ll,
        ).solve(
            (mm + ii) @ cc,
        )

        cc[...] -= np.mean(cc, axis=0, keepdims=True)
        cc[...] *= cc_norm / np.sqrt(np.mean(np.square(cc)))

        states.append(cc + cc_cent)
        rates.append(rate)

        step = np.linalg.norm(cc - prev, axis=1)
        mean_speed = np.sqrt(np.mean(np.square(cc - prev))) / rate
        logger.info(
            f"{it=}: {rate=:.3e}{' (clipped)' if rate == rate_max else ''}  "
            f"step p50 {np.median(step):.3f} p95 {np.percentile(step, 95):.3f} "
            f"max {step.max():.3f}  {mean_speed=:.3e}"
        )
        if mean_speed < stop_speed:
            logger.info("reached stop condition.")
            break
        rate = np.clip(rate * growth, 0, rate_max)
    else:
        logger.info("maximum iterations exceeded.")

    cc[...] += cc_cent

    cc[...] = chord_length_projection(cc, true_dist)
    states.append(cc.copy())  # the chord-length projection Q is the last stage

    states_path = u_path.with_name(f"{u_path.stem}-flow-states.npz")
    np.savez(states_path, faces=ff, states=np.stack(states), rates=np.array(rates))
    logger.info(f"saved {len(states)} flow states to {states_path}")

    u_path = u_path.with_stem(f"{u_path.stem}-flow")
    u.points = uu
    pipe = vtkPolyDataWriter()
    pipe.file_name = u_path
    pipe.SetFileTypeToBinary()
    pipe.input_data = u
    pipe.Update()

    v_path = v_path.with_stem(f"{v_path.stem}-flow")
    v.points = vv
    pipe = vtkPolyDataWriter()
    pipe.file_name = v_path
    pipe.SetFileTypeToBinary()
    pipe.input_data = v
    pipe.Update()

    return u_path, v_path, states_path


def flow_3d(
        u_path: Path,
        *,
        rate_0=0.05,
        growth=1.4,
        rate_max=500,
        max_iters=100,
        stop_speed=1e-4,
        epsilon=1e-4,
):
    pipe = vtkPolyDataReader()
    pipe.file_name = u_path
    pipe.Update()
    u: vtkPolyData = pipe.output

    f_u = np.asarray(u.polys.connectivity_array).reshape((-1, 3))
    ff = f_u

    cc = np.asarray(u.points)
    uu = cc[..., :3]

    cc_cent = np.mean(cc, axis=0, keepdims=True)
    cc[...] -= cc_cent
    cc_norm = np.sqrt(np.mean(np.square(cc)))

    ll = igl.cotmatrix(cc, ff)

    ii = epsilon * sp.sparse.eye(len(cc))

    rate = rate_0

    prev = np.empty_like(cc)
    for it in range(max_iters):
        logger.debug(f"{it=}: {rate=:.3e}")
        mm = igl.massmatrix(cc, ff)

        np.copyto(prev, cc)

        cc[...] = cho_factor(
            mm + ii - rate * ll,
        ).solve(
            (mm + ii) @ cc,
        )

        cc[...] -= np.mean(cc, axis=0, keepdims=True)
        cc[...] *= cc_norm / np.sqrt(np.mean(np.square(cc)))

        mean_speed = np.sqrt(np.mean(np.square(cc - prev))) / rate
        logger.debug(f"{mean_speed=:.3e}")
        if mean_speed < stop_speed:
            logger.info("reached stop condition.")
            break
        rate = np.clip(rate * growth, 0, rate_max)
    else:
        logger.info("maximum iterations exceeded.")

    cc[...] += cc_cent

    u_path = u_path.with_stem(f"{u_path.stem}-flow")
    u.points = uu
    pipe = vtkPolyDataWriter()
    pipe.file_name = u_path
    pipe.SetFileTypeToBinary()
    pipe.input_data = u
    pipe.Update()

    return u_path
