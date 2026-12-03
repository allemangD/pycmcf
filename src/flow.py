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
        max_step=1.0,
        rate_max=500,
        max_iters=1000,
        stop_speed=1e-3,
        epsilon=1e-4,
):
    """Chordal CMCF of the chord surface (u, v) in R^6, then the chord-length projection Q.

    max_step: the distance (mm) that 95% of the white and pial vertices stay within in one
        iterate, so the saved states are spaced evenly in mm rather than by a tuned rate
        schedule (it was chosen to bound the stages of a backward flow, since removed;
        docs/backward-flow-ablation.md, experiment 8). Each rate is max_step over the previous iterate's
        speed (that 95th percentile / rate; the first from the explicit estimate M^-1 L c,
        which overestimates). CMCF slows down and implicit Euler moves less than linearly in
        the rate, so this rarely overshoots; an iterate that does is redone at a
        proportionally smaller rate. The 95th percentile, not the maximum: a few vertices of
        the decimated mesh speed up early and would hold the whole flow back
        (docs/backward-flow-ablation.md, experiment 8).
    rate_max: caps the rate once the surface barely moves.

    stop_speed: the default stops while the surface is still an ellipsoid (79 iterates on
        oasis4 at max_step 1); by 1e-4 it is a sphere and the s-rep's long axis is lost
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

    def q95(d):
        """95th percentile over vertices of the larger of the white and pial displacements in
        d (n, 6)."""
        return np.percentile(np.maximum(np.linalg.norm(d[:, :3], axis=1),
                                        np.linalg.norm(d[:, 3:], axis=1)), 95)

    mm = igl.massmatrix(cc, ff)
    rate = min(max_step / q95(ll @ cc / mm.diagonal()[:, None]), rate_max)
    retries = 0

    # every iterate in the input frame (the s-rep uses the first and the last)
    states = [cc + cc_cent]
    rates = []

    prev = np.empty_like(cc)
    for it in range(max_iters):
        mm = igl.massmatrix(cc, ff)

        np.copyto(prev, cc)

        while True:
            cc[...] = cho_factor(
                mm + ii - rate * ll,
            ).solve(
                (mm + ii) @ prev,
            )

            cc[...] -= np.mean(cc, axis=0, keepdims=True)
            cc[...] *= cc_norm / np.sqrt(np.mean(np.square(cc)))

            step_q95 = q95(cc - prev)
            if step_q95 <= max_step:
                break
            retries += 1
            rate *= max_step / step_q95

        states.append(cc + cc_cent)
        rates.append(rate)

        step = np.linalg.norm(cc - prev, axis=1)
        mean_speed = np.sqrt(np.mean(np.square(cc - prev))) / rate
        logger.info(
            f"{it=}: {rate=:.3e}{' (clipped)' if rate == rate_max else ''}  "
            f"step p50 {np.median(step):.3f} p95 {np.percentile(step, 95):.3f} "
            f"q95 (white or pial) {step_q95:.3f}  {mean_speed=:.3e}"
        )
        if mean_speed < stop_speed:
            logger.info(f"reached stop condition ({retries} iterates redone).")
            break
        rate = min(max_step * rate / step_q95, rate_max)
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
