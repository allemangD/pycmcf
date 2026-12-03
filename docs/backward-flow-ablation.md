# Backward flow and the annular s-rep

This document records the decisions made, and the questions answered, while building the annular s-rep
(`devel/allemang-2026.pdf`, §3.1 and §7 "future work") and the backward flows that were tried for it. The attachment
fixes they depended on are in [extended-varifold-fixes.md](extended-varifold-fixes.md).

**Status.**

- The forward flow stops while the chord surface is an ellipsoid (experiment 5), with each iterate's step capped at
  1 mm (experiment 8).
- **The s-rep resamples the original chords; there is no backward flow** (see
  [Decision: resampling, no backward flow](#decision-resampling-no-backward-flow)). The chords are fixed by the
  registration before the flow simplifies anything, so the only thing left to determine is each chord's (θ1, θ2), and
  the fixed triangulation carries it exactly. Interior points are at depth τ along the resampled chord.
- The backward flows that were tried are removed from `src/`. They were the fitted LDDMM flow in R6 and R3
  (experiments 1–6), the R^d extended varifold that the R6 flow needed, and the kernel-interpolated flow
  (experiments 7–8). [Removed implementations](#removed-implementations) gives their mathematics and pseudocode, and why
  each was dropped. The experiments below are kept as the record.

**Main caveat: chord selection.** The chords slide along the surfaces and are noisy
(see [Chord selection](#chord-selection-caveat)). The s-rep inherits them directly, interior included, so improving
chord selection is the next step.

Code: `src/flow.py` (forward flow, saves its states), `src/srep.py` (s-rep: ellipsoid, sampling, resampling),
`examples/main-6d-flow.py` and `examples/main-srep.py`. Helper scripts are in [`util`](util/);
see [Helper scripts](#helper-scripts). The removed code is at commit `74a92513`.

## Setup

**Ground truth.** `flow.flow()` keeps the triangulation fixed, so chord i of every forward state corresponds to chord i
of the original chords c₀ = (u, v). A backward flow can therefore be scored per chord against the truth. The
registrations themselves never see vertex indices; they only see the attachment, as in `register()`.

**Metrics** (`chord_errors`, per chord; removed with the backward flows):

- `white_error` and `pial_error`: distance from each end to its true position (mm);
- `chord_length_error`: |v − u| − |v₀ − u₀| (mm);
- `chord_angle`: angle between v − u and v₀ − u₀ (degrees).

**Data** for every result below: `oasis4-inner-decimated.vtk` and `oasis4-outer-decimated-recon.vtk`, copied from
`data/` before the NaN registration
of [fix 7](extended-varifold-fixes.md#7-nan-gradient-at-degenerate-triangles-regression-from-6). These chords therefore
come from a registration made before attachment fixes 2, 3 and 7; the exact code version was not recorded. 19,775
chords. The scratch outputs lived in `/tmp/bfcheck/` and are not tracked.

**Forward flow schedule:** `rate_0 = 0.05`, `growth = 1.4`, `rate_max = 500`, `epsilon = 1e-4`. Experiments 1–4 used
`stop_speed = 1e-4`: 59 iterations, giving 61 states (the input, 59 iterates, and the final chord-length projection Q).
Their backward flows started from the Q state, so their first step undid Q. Experiment 5 changed the default to
`stop_speed = 1e-3` (35 iterations, 37 states), and `backflow()` now starts from the last iterate and ignores the Q
state. Up to state 35 the two runs are identical. Experiment 7 added `substeps` (default 4), which splits each step of
this base schedule into 4 with the same total rate (131 iterates on this case); experiments 1–6 used `substeps = 1`.
Experiment 8 replaced the whole schedule (`rate_0`, `growth`, `substeps`) with `max_step = 1` mm: each rate is set from
the previous iterate's speed so that 95% of vertices move at most 1 mm (79 iterates on this case).

**Kernel backward flow (`kernel_backflow()`, removed):** R3, Gaussian kernel of width 5 mm, ridge λ = 0.1, one explicit
step per stage (experiment 7). The fitted `backflow()` below was the baseline of experiments 1–6.

**Fitted backward flow defaults (`backflow()`, removed):**

- dense LDDMM, with the control points at the template vertices;
- deformation and data kernels both 5 mm;
- feature width commensurate (1/5 mm⁻¹), `data_noise_std = 1`;
- 5 time points with RK2;
- L-BFGS-B, at most 100 iterations per step (`ftol = 1e-8`, memory 15).

## Decisions

1. **Features on the chord surface: carried H⁰.** In R^6 a surface has no normal, so a signed H isn't defined. Each
   chord carries `[H⁰_white, H⁰_pial]`, computed once from state 0, on both the template and the target. This follows
   the paper's intent that H⁰ is fixed at the first timestep. It makes the baseline **optimistic**: a backward flow from
   a fitted s-rep would not have identical labels on both sides. (Alternatives considered: recompute H separately on
   each half of the moving surface, or use no H at all; the second becomes case 3 of
   the [plan](#plan-four-case-ablation-not-run).)
2. **Tangent planes in R^6: unit 2-vectors.** These reduce exactly to normals in R^3;
   see [fix 6](extended-varifold-fixes.md#6-generalisation-to-rd).
3. **Driver.** Deformetrica's `Exponential` does the shooting, `MultiObjectAttachment` the attachment, and scipy
   L-BFGS-B optimises the deterministic-atlas objective `attachment / noise_std² + |p|²_K`. `DeterministicAtlas` itself
   is not used, because its file input and output only handle 2D and 3D.
4. **Stage through the forward-flow states** rather than registering the final state to c₀ in one go (experiment 1
   below). `flow()` saves every iterate to `<white stem>-flow-states.npz`, with `faces` (m, 3), `states` (K+2, n, 6)
   (the input, K iterates and Q) and `rates` (K). This is also the intent of the evolutionary s-rep architecture.
5. **Chain the steps.** Step k → k−1 starts from the previous step's *result*, not from the true state k, so errors
   accumulate as they would in a real backward flow. Every result is scored against the true state it targets.
6. **All pairs, for now.** Every consecutive pair is fitted. Whether states can be skipped is open.
7. **R6 over R3 for the surfaces (experiment 4).** Fitting white→white and pial→pial with one deformation of R^3 loses
   the chord coupling. R3 is kept for points inside the gray matter, which R6 cannot represent, though not yet usable
   for them (experiment 6).
8. **Kernel interpolation, not fitting, for the default backward flow (experiment 7).** The forward flow already gives
   exact correspondence at every stage, so the fit is unnecessary: the ridge-regularised kernel interpolant of the
   displacements is the closed-form one-step LDDMM fit with a point-correspondence data term. Euler steps over
   geodesic shooting, W = 5 mm, λ = 0.1, with forward steps of at most 1 mm (experiment 8; experiment 7 used 4
   substeps of the experiment 3 schedule). *Superseded by decision 10.*
9. **Cap the forward step, not the rate (experiment 8).** The backward flow's tolerance is a distance (a fraction of
   the kernel width), so `flow()` takes it as its one schedule parameter, `max_step`, instead of a rate schedule tuned
   per case. Kept after decision 10: it still spaces the saved states evenly in mm.
10. **Resampling, no backward flow.** The registration fixes the chords, so the s-rep resamples them at the (θ1, θ2)
    of the fitted ellipsoid, and interior points lie along them at depth τ. Every backward flow is removed; see
    [Decision: resampling, no backward flow](#decision-resampling-no-backward-flow).
11. **No R6 diffeomorphisms.** They can only carry chords, which the forward mesh already corresponds. The R6 fitted
    flow and the R^d attachment are removed (same section).

## Decision: resampling, no backward flow

This decision followed feedback from S. Pizer. It supersedes decision 8, and with it every backward flow below.

**Degrees of freedom.** The two methods set the same coordinates, in a different order:

| Step | Earlier s-rep methods | This method |
|---|---|---|
| 1 | take a boundary | take a boundary (white and pial surfaces) |
| 2 | simplify the boundary | set the interior structure: chords, from the registration |
| 3 | set the interior structure (skeleton, spokes) | set τ along each chord |
| 4 | set the coordinates (θ1, θ2, τ) | simplify the boundary: chordal CMCF |
| 5 | | set (θ1, θ2) on the fitted ellipsoid |

Here the registration fixes the chords before anything is simplified. Each chord joins corresponding white and pial points, and its skeletal point is its midpoint, collinear with it. A backward flow therefore has no freedom over the chords: their shape, their length and τ along them are already fixed. All it could determine is each chord's (θ1, θ2), and the forward flow already determines that exactly. `flow()` keeps the triangulation, so the face and barycentric weights of a sample at the last iterate name the same material point at state 0. The backward map is exactly the inverse of the forward flow. Nothing needs to be fitted, interpolated or shot, and there is no grid to resample through intermediate states.

**The s-rep is a resampling of the original chords** (`srep.fit_srep`, `srep.surface_srep`, `srep.interpolate`, `srep.depth_points`; `examples/main-srep.py`):

    input: original chords c⁰ᵢ = (uᵢ, vᵢ) ∈ R⁶ on faces F; the last CMCF iterate cᴷ
    fit cᴷᵢ ≈ μ + A dᵢ with |dᵢ| = 1, A ∈ R^{6×3}; orient A by pole and meridian
    for each sample (θ1, θ2) with unit direction d(θ1, θ2):
        (f, β) ← the closest point to d on the sphere mesh (dᵢ, F)    # face, barycentric weights
        (u(θ), v(θ)) = Σₖ βₖ c⁰_{F[f, k]}                              # resampled chord at state 0
    skeletal point  s(θ) = (u(θ) + v(θ)) / 2;  spokes  u(θ) − s(θ),  v(θ) − s(θ)
    interior point  x(θ, τ) = (1 − τ) u(θ) + τ v(θ),  τ ∈ [0, 1]

**Consequences.**

- **The backward flows answer a question the method does not ask.** All of them are removed from `src/`; commit
  `74a92513` is the last that has them. [Removed implementations](#removed-implementations) records what they computed
  and why each was dropped.
- **τ is linear along the straight chord, by definition.** The pial-ward drift of experiments 6 and 7 measured how far
  a flowed interior map strays from it, so it is no longer a defect of the s-rep. Straight chords also leak less:
  0.0 / 0.2 / 0.1% of points more than 0.5 mm outside the gray matter at τ = .25 / .5 / .75, against about 1% for the
  kernel backflow.
- **Interior quality now rests on chord quality alone** (see [Chord selection](#chord-selection-caveat)). The chords
  are still oblique (46° from the white normal) and noisy (29° neighbour spread), so improving the registration is
  what improves the interior.
- **The sampling density is set by CMCF.** Equal-area latitudes even it out from pole to pole only. Within a band,
  grid cells vary 17–26× in area on the original surface, because CMCF crushes some regions and stretches others. A
  template, i.e. a uniform remeshing of an early forward state (about 8 mm of q95 motion on oasis4), would set the
  (θ1, θ2) samples instead of a latitude/longitude grid. Not yet implemented.

**R6 diffeomorphisms are not useful for these correspondences.** A diffeomorphism of R⁶ is generated by momenta on
points of R⁶, and it moves only points of R⁶, i.e. chords. A single point of R³, such as a gray-matter point, a label
location or a landmark, has no image under it. Chords are the only objects it can carry, and the forward mesh already
corresponds them exactly. So the R⁶ machinery is removed as well: the R6 fitted backward flow, and the extended varifold
attachment in R^d with tangent 2-vectors. The 2-vector construction itself is sound: it reduces exactly to normals in
R³ and gives a valid kernel in any dimension. Its derivation and checks stay in
[fix 6](extended-varifold-fixes.md#6-generalisation-to-rd-removed).

## Removed implementations

Code: `src/backflow.py` and the R^d parts of the attachment, at commit `74a92513`; the scripts are listed under
[Helper scripts](#helper-scripts). In all three, the forward states S₀, …, S_K come from `flow()` as chords (n, 6) on
faces F, and the backward flow runs from the last CMCF iterate S_K to S₀. Each was scored per chord against the true
state it targets (`chord_errors`):

- white error |u − u⁰| and pial error |v − v⁰|, in mm;
- chord length error |v − u| − |v⁰ − u⁰|, in mm;
- chord angle ∠(v − u, v⁰ − u⁰), in degrees.

### Fitted staged LDDMM backward flow (`backflow`; experiments 1–6)

Each stage k + 1 → k was a dense LDDMM registration: one control point per point x, initial momenta p, and geodesic
shooting

    ẋ = K(x, x) p,    ṗ = −½ ∂ₓ (pᵀ K(x, x) p),    K(x, y) = exp(−|x − y|² / σ_V²),

integrated over unit time with RK2 and 5 time points. The momenta minimised

    E(p) = Σ_objects A(φ_p(x)[rows], target) / σ_noise² + pᵀ K(x, x) p,

by scipy L-BFGS-B from p = 0 (at most 100 iterations, `ftol` 1e-8, memory 15), with gradients from autograd through
deformetrica's `Exponential` and `MultiObjectAttachment`. The defaults were:

- deformation and data kernel widths σ_V = 5 mm;
- feature kernel width 1/5 mm⁻¹;
- σ_noise = 1.

A is the extended varifold distance. Each chord carried the features H⁰ = [H(u⁰), H(v⁰)], unchanged on both sides
(decision 1).

- **R6 (baseline):** x is the chords (n, 6), with one attachment against S_k. Tangent planes are unit 2-vectors, as in
  the next section.
- **R3 (ablation):** x = [u; v] (2n, 3), one deformation of R³, with two attachments: white → white and pial → pial.
- **Carried points q:** appended as control points with zero momenta. Their momenta stay zero, since ṗ is quadratic in
  p, so they ride the same integrator without changing the field.

```
c ← S_K;  q ← carried points at S_K
for k = K, …, 1:
    x  ← points(c)                                   # R6: c;  R3: [u; v]
    p* ← argmin_p  A(shoot(x, p), S_{k−1}) / σ² + pᵀ K(x, x) p
    (x, q) ← shoot([x; q], [p*; 0]);  c ← chords(x)  # chained: the next stage starts from this result
return c, q
```

Results:
- R6 reproduced state 0 to 0.06 / 0.31 mm (white p50 / p95) in about 30 minutes (experiment 2).
- R3 lost the chord coupling: 37% of chords ended more than 10° off (experiment 4).
- Gray-matter points carried in R3 drifted pial-ward, and up to 27.5% left the gray matter (experiment 6).

**Why removed:**
- Surface samples need no backward flow: scheme D is exact (experiment 5), and the fitted flow only reproduces it with
  error.
- R6 cannot carry points of R³.
- With its 5 mm kernel, R3 cannot resolve the cortical thickness.
- It took 20–50 minutes per case, and it depended on deformetrica internals and the R^d attachment.

### Extended varifold in R^d (tangent 2-vectors)

This was needed only by the R6 fitted flow.

- **Tangent 2-vector of a face** with edges a, b ∈ R^d: t = a ∧ b, stored as its Plücker coordinates
  (aᵢ bⱼ − aⱼ bᵢ) for i < j, which number 3 in R³ and 15 in R⁶. Its norm |t| is twice the face area.
- **Vertex 2-vector:** the area-weighted sum of its faces' 2-vectors, normalised.
- **Kernel:** (t_x · t_y)² in place of (n_x · n_y)². For unit 2-vectors, t_x · t_y = cos θ₁ cos θ₂, where θ₁ and θ₂
  are the principal angles between the two planes. In R³, θ₁ = 0 and this is n_x · n_y.
- **Areas and cotangents** use the Lagrange identity |a × b|² = |a|²|b|² − (a · b)², which holds in any dimension.

The derivation, the checks and the NaN fix it needed are in fixes 6 and 7 of
[extended-varifold-fixes.md](extended-varifold-fixes.md). Removed: `vertex_tangent_planes` and the R^d branch of
`extended_varifold_distance`, which is now R³ only. The KeOps reductions are still compiled per dimension on first
use; that code is not R⁶-specific, and it is shorter than the fixed-dimension version.

### Kernel-interpolated backward flow (`kernel_backflow`; experiments 7, 8)

No fitting. Each stage interpolated the forward flow's own vertex displacements with a Gaussian kernel in R³ and moved
every carried point by one explicit step:

```
p ← [u; v] of S_K, then the carried points          # (2n + m, 3), centred, fp32
for k = K, …, 1:
    x ← [u; v] of S_k                                # centres (2n, 3)
    Δ ← [u; v] of S_{k−1} − x                        # the forward displacements, reversed
    solve (K(x, x) + λ I) a = Δ                      # KeOps conjugate gradient
    v(p)  = Σⱼ K(p, xⱼ) aⱼ
    Dv(p) = −(2 / W²) Σⱼ K(p, xⱼ) aⱼ (p − xⱼ)ᵀ
    count points with det(I + Dv(p)) ≤ 0             # folds
    p ← p + v(p)                                     # Euler
```

The defaults were W = 5 mm and λ = 0.1, with K(x, y) = exp(−|x − y|² / W²). With λ > 0, a minimises
‖v‖²_V + |v(x) − Δ|² / λ, so each stage is the closed-form one-step LDDMM fit with a point-correspondence data term.
Centres land at Δ − λa: exact up to the ridge, with no linearisation error.

The shooting variant instead integrated the geodesic from (x, a) over unit time, with Heun and 5 time points:

    ẋ = K(x, x) a,    ȧᵢ = (2 / W²) Σⱼ (aᵢ · aⱼ) K(xᵢ, xⱼ)(xᵢ − xⱼ),    ṗ = v_t(p).

That is a diffeomorphism, but a solves the linear problem, not the shooting one, so the endpoints miss by the
linearisation error.

Results (experiments 7 and 8): Euler at W 5, λ 0.1 never folded and matched vertices to 0.46 / 1.29 mm. About 1% of
interior points leaked, it took 20 s per case, and interior points ended at s ≈ τ + 0.07–0.1.

**Why removed:** the interior is defined by the chord (see the decision above). The flowed map defines it differently,
and the definition depends on the path:
- **Path:** along the CMCF path the drift is +0.07. A straight-line path in R⁶ with the same endpoints, kernel and
  stage count drifts +0.007, but matches vertices worse (1.41 / 7.82 mm) and leaks more (2.5–5.3%). The CMCF path is
  the shorter of the two in the kernel's metric (1461 against 1546), so the drift does not measure distance from a
  geodesic.
- **Density:** the drift tracks how densely CMCF packs the vertices at the last iterate. The densest fifth of columns
  drifts +0.18, the sparsest −0.05 (r = −0.22).
- **Curvature:** local mean curvature does not predict it (|r| ≤ 0.10).
- **Leakage and dependencies:** it leaks more than the straight chords, and it needed KeOps on a GPU.

The diagnostics are in the untracked `data.sreps/drift/`.


## Experiment 1: single-shot coarse-to-fine (rejected)

The final forward state was registered directly onto c₀, through coarse-to-fine stages, each starting from the previous
result: (deformation, data) widths 40, 20, 10, then 5 mm. Each stage ran 200 L-BFGS iterations, with feature width 0.5
mm⁻¹ (before the commensurate fix), 11 time points and noise std 1. The flowed chords start a median 40 mm (max 90 mm)
from c₀ in R^6, after aligning centroids.

| After stage | White error p50 / p95 (mm) | Pial error p50 / p95 (mm) | Chord length error p50 (mm) | Chord angle p50 / p95 (°) |
|---|---|---|---|---|
| start | 26.7 / 48.0 | 29.6 / 52.4 | 0.16 | 57.4 / 140.4 |
| 40 mm | 45.5 / 82.4 | 48.1 / 86.6 | 1.69 | 79.1 / 150.2 |
| 20 mm | 37.7 / 75.8 | 40.0 / 79.8 | 1.51 | 79.3 / 142.7 |
| 10 mm | 37.1 / 71.8 | 39.6 / 75.9 | 1.47 | 78.6 / 148.7 |
| 5 mm | 36.7 / 71.4 | 39.4 / 75.5 | 1.41 | 80.7 / 149.7 |

The attachment fell from 2e8 to 8e6, while regularity stayed between about 6e4 and 3e5. So the shape is being matched,
but points slide along it and correspondence gets *worse*. Every stage hit its iteration cap, so the fit is also
unconverged and poorly balanced. This motivated decision 4.

## Experiment 2: chained staged backward flow in R6 (baseline)

60 steps, 61 → 0 states. 29 minutes on an RTX 4090; 49 of 60 steps hit the 100-iteration cap; no NaNs.

| State | White error p50 / p95 (mm) | Pial error p50 / p95 (mm) | Chord length error p95 (mm) | Chord angle p50 / p95 (°) |
|---|---|---|---|---|
| 59 (after undoing Q) | 0.15 / 0.41 | 0.15 / 0.40 | 0.76 | 0.68 / 2.15 |
| 50 | 0.09 / 0.20 | 0.09 / 0.21 | 0.37 | 0.44 / 1.72 |
| 40 | 0.12 / 0.32 | 0.13 / 0.33 | 0.34 | 0.59 / 1.77 |
| 30 | 0.26 / 1.12 | 0.27 / 1.21 | 0.31 | 0.61 / 3.04 |
| 28 | 0.26 / 1.16 | 0.27 / 1.24 | 0.28 | 0.75 / 6.75 |
| 25 | 0.12 / 0.48 | 0.13 / 0.53 | 0.20 | 0.68 / 4.78 |
| 20 | 0.05 / 0.14 | 0.05 / 0.15 | 0.12 | 0.37 / 2.64 |
| 10 | 0.07 / 0.21 | 0.07 / 0.21 | 0.12 | 0.51 / 2.09 |
| 5 | 0.08 / 0.30 | 0.07 / 0.26 | 0.14 | 0.45 / 2.35 |
| **0** | **0.06 / 0.31** | **0.05 / 0.25** | **0.14** | **0.35 / 2.26** |

At the final state: max white error 2.53 mm, max pial error 4.42 mm, 0.2% of chords more than 10° off. The median chord
edge length in R^6 is about 4.3 mm.

- **Error does not compound.** Each step fits against the true shape of the next state, so the error stays bounded. It
  peaks around states 28–30 and recovers.
- **The Q step costs the most chord length** (p95 0.76 mm). The later steps recover most of it.
- **The max error grows in the last steps**, from 0.9 mm at state 15 to 2.5 mm at state 0. These outliers have not been
  located yet.

**Single step from the true state** (`backflow_step.py` (removed; at `74a92513`)), for comparison:

| Step | White error p50 / p95 before → after (mm) | Chord angle p50 before → after (°) |
|---|---|---|
| 28 → 27 | 4.43 / 7.13 → 0.18 / 0.69 | 7.05 → 0.30 |
| 26 → 25 | 2.77 / 5.80 → 0.09 / 0.39 | 6.11 → 0.17 |

## Experiment 3: forward-flow rate schedule

**Why the error peaks around state 28.** The rate is 0.05 · 1.4^k, which reaches 500 at k = ln(10⁴) / ln(1.4) ≈ 27.4. So
it is clipped from iteration 28 on. Below the clip the forward steps grow with the rate; above it they shrink as the
surface smooths. `flow()` now logs each iteration's rate, whether it was clipped, and the step sizes.

| Iteration | 20 | 22 | 24 | 26 | 27 | 28 | 30 | 32 | 34 | 36 |
|---|---|---|---|---|---|---|---|---|---|---|
| Forward step p95 (mm, R^6) | 3.0 | 4.9 | 7.4 | 9.6 | **10.4** | 9.4 (clipped) | 6.4 | 3.7 | 2.1 | 1.9 |

**Schedule sweep** ([`util`](util/flow_schedule_sweep.py)). The worst step excludes the final Q step. The last column
compares each schedule's final pre-Q state with the default's.

| Schedule | Iterations | Clipped from | Worst step p95 / max (mm) | Final vs default p50 / p95 (mm) |
|---|---|---|---|---|
| default (0.05, ×1.4, max 500) | 59 | 28 | 10.40 / 11.46 | — |
| growth 1.2 | 79 | 51 | 5.86 / 6.35 | 0.24 / 0.45 |
| growth 1.1 | 118 | 97 | 3.07 / 3.34 | 0.43 / 0.81 |
| base 0.5, growth 1.2 | 66 | 38 | 5.86 / 6.36 | 0.23 / 0.45 |
| base 2.0, growth 1.2 | 59 | 31 | 5.92 / 6.40 | 0.24 / 0.45 |
| max rate 100 | 154 | 23 | 5.69 / 7.59 | 0.47 / 0.82 |
| max rate 50 | 275 | 21 | 3.37 / 6.12 | 0.57 / 0.97 |
| base 0.5, growth 1.2, max 100 | 158 | 30 | 4.46 / 5.34 | 0.49 / 0.84 |

**Backward flow with base 2.0, growth 1.2.** This schedule has the same number of steps as the default, and its worst
step is halved. The result was *worse* (32 minutes; 48 of 60 steps capped):

| Schedule | Final white error p50 / p95 / max (mm) | Final chord angle p50 / p95 (°) | Final chord length error p50 / p95 (mm) | Worst state, p95 (mm) |
|---|---|---|---|---|
| default | **0.06 / 0.31 / 2.53** | **0.35 / 2.26** | **0.02 / 0.14** | 1.26 (state 29) |
| base 2.0, growth 1.2 | 0.14 / 0.48 / 3.16 | 0.85 / 3.83 | 0.05 / 0.24 | 1.11 (state 29) |

| State | 0 | 1 | 2 | 3 | 4 | … | 11 |
|---|---|---|---|---|---|---|---|
| Forward step p95, default (mm) | 0.03 | 0.04 | 0.06 | 0.08 | 0.10 | | 0.62 |
| Error p95, default (mm) | 0.31 | 0.31 | 0.31 | 0.31 | 0.30 | | 0.19 |
| Forward step p95, base 2.0 (mm) | 0.79 | 0.80 | 0.86 | 0.93 | 1.00 | | 1.50 |
| Error p95, base 2.0 (mm) | 0.48 | 0.33 | 0.23 | 0.18 | 0.16 | | 0.12 |

The base-2.0 run is more accurate through most of the flow, then loses it in the last two backward steps. With a
starting rate of 2.0, the first forward steps erase the finest folds, and the 5 mm kernels cannot rebuild sub-millimetre
detail in one step.

**Finding:** what a step removes matters as much as how far it moves. The early forward steps remove fine detail, so
they must stay small. Raising the base rate to stand in for skipping states works against this.

Candidates not yet run:

- growth 1.2 with base 0.05: small early steps, halved peak, 79 states;
- kernel widths that follow the flow: narrow near c₀, wider later.

## Experiment 4: R6 vs R3 (white→white and pial→pial)

`backflow(..., space="R3")` uses one deformation of R^3 acting on both surfaces, with all 2n vertices as control points,
and two extended varifold attachments, white→white and pial→pial. Both carry the same per-chord H⁰ pair. Everything else
matches experiment 2.

**Surface crossings in the forward states**
([`util`](util/surface_crossings.py)):

| State | 0 | 10 | 20 | 30 … 60 |
|---|---|---|---|---|
| Pial vertices inside the white surface | 0.25% | 0.04% | 0 | 0 |
| White vertices outside the pial surface | 0.19% | 0.03% | 0 | 0 |

These crossings come from chord selection; the forward flow untangles them. Both backward flows end with about the same
fraction (R6 0.22%, R3 0.24%). A diffeomorphism keeps the continuous surfaces disjoint, but the meshes are flat
triangles between vertices and can still cross. So this is not a floor on the R3 error, despite an earlier claim that it
was.

**Single step 28 → 27 from the true state:**

| Space | White error p50 / p95 (mm) | Pial error p50 / p95 (mm) | Chord angle p50 / p95 (°) |
|---|---|---|---|
| R6 | 0.18 / 0.69 | 0.19 / 0.75 | 0.30 / 3.04 |
| R3 | **0.12 / 0.38** | 0.27 / 0.83 | 3.57 / 28.1 |

**Full chained run** (about 35 minutes):

| State | R6 white p50 / p95 (mm) | R3 white p50 / p95 (mm) | R6 chord angle p50 / p95 (°) | R3 chord angle p50 / p95 (°) |
|---|---|---|---|---|
| 59 | 0.15 / 0.41 | 0.37 / 0.91 | 0.68 / 2.15 | 4.99 / 18.30 |
| 40 | 0.12 / 0.32 | 0.37 / 0.79 | 0.59 / 1.77 | 4.56 / 19.25 |
| 28 | 0.26 / 1.16 | 0.50 / 1.15 | 0.75 / 6.75 | 9.41 / 45.46 |
| 20 | 0.05 / 0.14 | 0.61 / 2.23 | 0.37 / 2.64 | 8.14 / 77.73 |
| **0** | **0.06 / 0.31** | 0.65 / 2.02 | **0.35 / 2.26** | 7.73 / 44.49 |

| Final state | R6 | R3 |
|---|---|---|
| Max white / pial error (mm) | 2.53 / 4.42 | 11.43 / 10.74 |
| Chord length error p95 (mm) | 0.14 | 1.49 |
| Chords more than 10° off | 0.2% | 37.4% |

At the shape level the two look alike in ParaView (R3's median error is 0.65 mm against ~4 mm edges). The difference is
in correspondence. In R3 the two ends of a chord slide independently along their own surfaces, and the error builds up
through the second half of the backward flow. R6 moves each chord as one point, which keeps its length and direction
together.

## Experiment 5: annular s-rep on the ellipsoid

Code: `src/srep.py` (`surface_srep`); `examples/main-srep.py` (then `examples/main-backflow.py`). Scripts: [
`ellipsoid_states.py`](util/ellipsoid_states.py) (fits per state), `srep_schemes.py` (removed; at `74a92513`) (schemes A
and B, failure analysis), [`plot_latitude_area.py`](util/plot_latitude_area.py) (latitudes).

**Stop the forward flow while the surface is an ellipsoid.** An ellipsoid fit to each forward state (x = μ + A d, unit
d, A of size 6 × 3), on the run of experiment 2. Skeleton semi-axes are those of the chord midpoints, in mm; residuals
are midpoint residuals.

| State | Skeleton semi-axes (mm) | Midpoint residual p50 / p95 (mm) | R^6 residual p50 / p95 (mm) |
|---|---|---|---|
| 30 | 68.8 / 44.6 / 32.2 | 1.18 / 3.76 | 1.68 / 5.33 |
| 35 | 62.2 / 41.2 / 37.4 | 0.09 / 0.31 | 0.13 / 0.43 |
| 40 | 58.9 / 47.7 / 46.4 | 0.04 / 0.12 | 0.06 / 0.17 |
| 59 (last iterate at stop 1e-4) | 56.0 / 55.9 / 55.3, a sphere | 0.01 / 0.06 | 0.02 / 0.08 |

The surface is ellipsoidal around states 34–40, then rounds into a sphere, as the paper expects. The default
`stop_speed = 1e-4` ran 59 iterations, far past this. Mean speed is not monotone (7.8e-4 at state 36, 8.5e-4 at 40), and
`stop_speed = 1e-3` stops at state 35. With the same parameters the states up to 35 are identical bit for bit, so this
is only a change of value. The backward flow from state 35 gives the same mesh result as from state 60 (white error
0.06 / 0.30 mm at state 0) in 35 steps, 17 minutes.

The long axis is L/R (x, in the LSA frame of the data), the middle A/P (z) and the short S/I (y); each lines up with its
coordinate axis to within 0.06. The middle and short axes are only ~10% apart at state 35, so they cannot orient the
s-rep.

**Frame convention.** θ1 is the polar angle from the end of the long axis towards `pole` (default L); θ2 = 0 lies
towards `meridian` (default S). Only the long axis comes from the fit, so only two sign conventions are needed, not a
fine pre-alignment.

**Placing the samples.** Each grid direction is located in the sphere mesh (the triangulation at the fitted d of each
chord): a radial projection, in the ellipsoid's normalised coordinates, onto the chord surface. The face and barycentric
weights then give the sample in every state, since `flow()` keeps the triangulation. Four schemes were compared (R6,
uniform 32 × 64 grid, white error at state 0 against the barycentric point of state 0):

| Scheme | Start (state 35) | Back to state 0 | White error p50 / p95 (mm) | Chord angle p50 / p95 (°) |
|---|---|---|---|---|
| A | the ellipsoid point | shot through each step, Q at the end | 0.61 / 6.9 | 4.4 / 44 |
| B | the barycentric point of the chord surface | shot through each step, Q at the end | 0.26 / 1.25 | 2.7 / 17 |
| C | — | barycentric point of the backward-flowed mesh | 0.03 / 0.14 | — |
| **D** | — | **barycentric point of the original mesh (no backward flow)** | **0 (exact)** | **0** |

- **A.** Ellipsoid points sit off the surface by the fit residual (median 0.22 mm, up to 1.5 mm), and the backward flow,
  fitted only to the surface, amplifies the offset. The final error grows with it (correlation 0.76): p50 0.33 mm below
  0.1 mm offset, 9.2 mm for 1–2 mm.
- **B.** 69 of 1,986 samples (3.5%) still fail by more than 2 mm, up to 20 mm, and leave the surface (median 2.45 mm
  from the original white surface). All lie in the equatorial belt (θ1 between 56° and 124°), on the faces that CMCF
  *dilates* most (original area 1/35 of the median per unit of sphere area), around the midline at the centre of the
  brain. They are not on the compression hot spot (25 mm away) or its tube artefacts. Going back, those triangles shrink
  by up to about 6× linearly, and points inside them follow the smooth velocity field, not the triangle. Elsewhere the
  error p95 is 0.6–0.8 mm.
- **C and D** differ only by the backward flow's vertex error. With the triangulation kept, the forward mesh already
  carries the correspondence, so the backward flow adds nothing to surface samples.

Shot points are carried as extra control points with zero momenta, so they share the mesh's integrator exactly (a
separate non-dense shoot integrates differently: 0.02 mm per step).

**Decision: D for the surface s-rep** (`srep.surface_srep`). Decision 10 later extended this to the whole s-rep;
the rest of this paragraph is the reasoning at the time. Its chords have their true length, so no Q is needed. The
backward flow is kept for what the mesh cannot give: points off the surface. In R6 a point is a whole chord, so depth
along it is linear by construction; gray-matter points need the R3 flow, carried together with the s-rep's surface
points so that both come from one diffeomorphism. Applications that need only surface points use D; those that need both
should use the shared R3 diffeomorphism, once it resolves the thickness (experiment 6: with the 5 mm kernel it does
not).

**Latitude spacing.** CMCF compresses each hemisphere's lateral surface into a cap of about 35° around its L/R pole, at
3.3–3.7 times the uniform density, and stretches the midline into an equatorial belt at 0.12–0.2 times, per unit sphere
area ([plot](srep-latitude-area.png): pdf per degree of θ1, raw and floored cdfs, ring latitudes;
`docs/util/plot_latitude_area.py`). Equal steps in θ1 therefore put most samples where there is least cortex (cortical
area per sample varies 13 times). Rings are placed at quantiles of the cortical area over θ1, averaged over the dataset
and frozen (`equal_area_latitudes`, `save_sampling`). Every case uses the same Cartesian (θ1, θ2) grid; cases added
later reuse the frozen sampling. For this subject, with 32 bands, the rings fall at 11.1, 15.3, 18.8, …, 54.2, 65.4, 90,
114.6, 125.8, … 168.9°.

Smooth forms for the latitudes, symmetric with fixed poles:

| Form | Max deviation from quantiles | Monotone | Cortical area per ring, min / max (equal = 1) |
|---|---|---|---|
| uniform | 25.7° | yes | 0.18 / 2.40 |
| odd cubic / quintic | 18.2° / 13.7° | no | — |
| odd 9th degree | 8.9° | yes | 0.14 / 1.82 |
| π s + 2 sine terms | 10.9° | yes | 0.06 / 1.96 |
| π s + 4 sine terms | 6.0° | yes | 0.36 / 1.58 |

The quantile function is nearly a step across the belt, so no low-order curve is simpler in practice than the table of
latitudes.

**A floor in the belt.** The most compressed 5% of faces lie in the belt, around (1, −22, −52), and straddle the
midline: the sulcus of the corpus callosum. Their extreme compression is a segmentation artefact: the imaging does not
separate the sulcal banks that run parallel to the corpus callosum, so the mesh has long thin tubes there. The sulcus
itself is real, so the belt should be sampled a little more densely than the quantiles give.
`equal_area_latitudes(..., uniform_fraction=α)` mixes the area CDF with a uniform one: a fraction α of the rings is
spaced evenly in θ1. For this subject, with 32 bands:

| α | Rings in 60–120° | Ring spacing at the equator | Cortical area per ring, min / max (equal = 1) |
|---|---|---|---|
| 0 (quantiles) | 3 | 24.6° | 1.00 / 1.00 |
| 0.2 (example default) | 5 | 15.7° | 0.55 / 1.14 |
| 0.3 | 5 | 13.0° | 0.43 / 1.22 |
| 0.5 | 7 | 9.5° | 0.31 / 1.42 |
| 1 (uniform) | 11 | 5.6° | 0.18 / 2.40 |

The floor also smooths the quantile function: with α = 0.2, π s + 2 sine terms fit the latitudes to within 4.3° and 4
terms to within 2.5° (10.9° and 6.0° without it).

**Symmetric about the equator.** The area CDF is symmetrised, so with an even number of bands the middle ring lies at
exactly 90° and separates the hemispheres: θ1 < 90° is L (the pole side), θ1 > 90° is R. The hemispheres do differ, but
little. Without symmetrisation, 49.96% of the cortex lies in the L half, the CDF is within 0.0035 of its symmetrised
form, and no ring moves by more than 0.5° (0.2° with α = 0.2), so the clean hemisphere split is worth more.

## Experiment 6: gray-matter points through the R3 backward flow (negative)

`interior_r3.py` (removed; at `74a92513`). The s-rep grid (32 bands, α = 0.2, 1,986 samples) on the last CMCF iterate,
with points at depths τ = 0, 0.25, 0.5, 0.75 and 1 along each sample chord, all carried by one R3 backward flow
(`backflow(..., space="R3", carry=...)`; 35 steps, all at the iteration cap, ~20 minutes, no NaNs; mesh white error at
state 0 0.55 / 1.43 mm). Compared at state 0 with the straight chords of the surface s-rep (D).

| Depth τ | Carried vs straight, p50 / p95 / max (mm) | Inside white, carried / straight | Outside pial, carried / straight |
|---|---|---|---|
| 0 (white) | 0.52 / 1.28 / 4.64 | — | — |
| 0.25 | 2.92 / 6.95 / 10.94 | 5.4% / 1.4% | 3.5% / 0.15% |
| 0.5 | 3.15 / 6.68 / 10.13 | 1.9% / 0.55% | 12.5% / 0.40% |
| 0.75 | 2.12 / 4.31 / 7.75 | 0.81% / 0.15% | 27.5% / 0.81% |
| 1 (pial) | 0.53 / 1.30 / 3.29 | — | — |

**The interior points do not hold their depth.** Along each carried chord (s = 0 at the white end, 1 at the pial end),
they drift towards the pial side while the cortex thickens back from 2.2 mm (state 35) to 4.8 mm, mostly between states
30 and 10:

| State | Chord p50 | τ = 0.25: s p50 [p5, p95] | τ = 0.5 | τ = 0.75 | Off the chord p50 (τ = 0.5) |
|---|---|---|---|---|---|
| 35 | 2.19 mm | 0.25 | 0.50 | 0.75 | 0 |
| 30 | 2.26 mm | 0.24 [0.20, 0.29] | 0.49 [0.43, 0.56] | 0.74 [0.69, 0.79] | 0.33 mm |
| 20 | 3.58 mm | 0.40 [0.16, 0.78] | 0.68 [0.37, 0.95] | 0.87 [0.64, 1.00] | 1.70 mm |
| 0 | 4.83 mm | 0.37 [−0.16, 1.20] | 0.63 [0.00, 1.34] | 0.84 [0.34, 1.27] | 2.33 mm |

The 5 mm deformation kernel is wider than the cortex is thick (2–5 mm), so the velocity field cannot make the white and
pial surfaces move differently across the gap without large, nearly cancelling momenta. Between the surfaces it is then
a poor interpolation of their motion, not a map of the columns. Points on the surfaces are pinned by the attachment;
points between them are not. The intuition that interior points would be better conditioned holds only if the kernel
resolves the thickness.

The prism test of the script (inverted tetrahedra between depth layers: 0% at state 35, 19.8% carried and 2.7% straight
at state 0) is not a valid fold detector here: the grid triangles are ~8 mm wide, and in folded cortex a diffeomorphism
can invert straight-edged tetrahedra of that size.

**Status.** Superseded by experiment 7 for gray-matter points, then by decision 10: gray-matter points are at depth τ
along the resampled chord. `carry` was removed with the backward flows; `srep.depth_points` remains. Candidates: a deformation kernel narrower than the thickness (1–2 mm), at least for the
steps where the thickness changes (states 30 → 10); more time points per step; or a column construction that does not
rely on the flow (e.g. Laplace streamlines between the surfaces).

## Experiment 7: kernel-interpolated backward flow (adopted, then removed)

`kernel_backflow.py` (removed; at `74a92513`), `kernel_summary.py` (removed; at `74a92513`). Same case and chords as
experiment 5 (35 base steps), with the forward schedule refined 1, 4 and 16 times (35, 131 and 511 stages; the refined
flows stop slightly earlier and rounder: skeleton semi-axes 60.3 / 47.2 / 42.4 mm at m = 4 against 62.2 / 41.2 / 37.4).

Each backward stage k + 1 → k, in R3:

- centres x: the white and pial vertices of state k + 1;
- momenta a: solve (K + λI) a = state k − state k + 1, with K = exp(−|xᵢ − xⱼ|² / W²) (KeOps conjugate gradient, fp32);
- **Euler**: every carried point moves once, p ← p + v(p), with v(p) = Σⱼ K(p, xⱼ) aⱼ. Centres land at Δ − λa: exact
  up to the ridge, with no linearisation error, but invertibility is not guaranteed (det(I + Dv) is checked);
- **shooting**: (x, a) are the initial conditions of an LDDMM geodesic, integrated over unit time with RK2 and 5 time
  points, carrying the points along. A diffeomorphism by construction, but a solves the linear problem, not the
  shooting one, so the endpoints miss by the linearisation error, which the fitted flow would optimise away.

Carried: the mesh vertices, and the 32×64 s-rep grid at depths τ = 0, 0.25, 0.5, 0.75 and 1 along its chords at the
last iterate. "Leaked" counts interior points more than 0.5 mm inside the white or outside the pial surface; points
outside by less than that are mostly about 0.15 mm out, the gap between a smooth map's image of a flat 2.8 mm triangle
and the flat target triangle. Straight D chords leak 0.0 / 0.2 / 0.1%.

| m | Mode | W (mm) | λ | Vertex error at state 0, p50 / p95 (mm) | Stages with det ≤ 0 | s at τ = .25 / .5 / .75 | Leaked |
|---|---|---|---|---|---|---|---|
| 1 | Euler | 5 | 0.1 | 0.46 / 1.28 | 0 | .38 / .63 / .85 | 0.4 / 0.4 / 1.4% |
| 1 | Euler | 2.5 | 1e-3 | 0.02 / 0.29 | 8 | .46 / .69 / .87 | 3.0 / 2.6 / 4.1% |
| 1 | Euler | 1.5 | 1e-3 | 0.01 / 0.68 | 14 | .40 / .60 / .81 | 5.9 / 5.2 / 6.0% |
| 1 | shoot | 5 | 0.1 | 7.05 / 17.5 | 0 | .67 / .92 / 1.08 | 6.4 / 14.9 / 38.6% |
| 4 | Euler | 5 | 0.1 | 0.46 / 1.30 | 0 | .35 / .61 / .83 | 0.3 / 0.3 / 0.7% |
| 4 | shoot | 5 | 0.1 | 2.40 / 6.32 | 0 | .43 / .70 / .93 | 0.7 / 1.0 / 3.4% |
| 16 | Euler | 5 | 0.1 | 0.46 / 1.31 | 0 | .35 / .60 / .83 | 0.3 / 0.3 / 1.1% |
| 16 | Euler | 2.5 | 1e-3 | 0.02 / 0.36 | 0 | .35 / .59 / .82 | 2.3 / 3.3 / 4.4% |
| 16 | shoot | 5 | 0.1 | 0.84 / 2.52 | 0 | .37 / .62 / .85 | 0.4 / 0.4 / 1.1% |

All 36 runs (W 1.5, 2.5, 5; λ 1e-3, 1e-1; both modes; m 1, 4, 16) are in the untracked `data.sreps/kernel/summary.txt`.

- **The fit's regularisation is not needed.** Euler with W = 5 never folds, even at m = 1. Its vertex error is set by the
  ridge (0.17 mm at λ = 1e-3, 0.46 at 0.1, the same at every m), not by the stepping. It leaks about 1%, against up to
  27.5% for the fitted R3 flow of experiment 6 (by a stricter test), in 30 s instead of about 50 minutes.
- **Finer stages are what make narrow kernels invertible.** At m = 1, W = 2.5 folds in 8 stages and W = 1.5 in 14, all
  in the stages that move 4–5 mm (23–31). At m = 4 and 16 nothing folds. Narrow kernels match vertices better but are
  worse between them: W = 1.5 leaks about 6%, and its s-rep samples are up to 17 mm off at p95.
- **Shooting converges with m but trails Euler.** One shot from the linear momenta undershoots large stages by about 20%,
  compounding to 7 mm at m = 1 (a single stage checks out to 0.02 mm, so this is linearisation, not a bug). Its error
  falls about 3× per 4× refinement; at m = 16 it is still 2× Euler's.
- **The pial-ward drift remains.** In every variant, interior points end at s ≈ τ + 0.1 along the straight D chord, with
  ±0.2–0.35 scatter per point: the same drift as experiment 6, now with exact vertex matching and no folds. It is not an
  equivolume effect: s is uncorrelated (|r| ≤ 0.12) with the equivolume depth predicted from the local pial/white area
  ratio. Open; see [Open questions](#open-questions).

**Related: grid resolution and shooting against full resolution** ([`srep_grid.py`](util/srep_grid.py),
`srep_shoot.py` (removed; at `74a92513`); details in the untracked `data.sreps/README.md`). The 32×64 grid's cells are
about 7 mm, 1.3× longer pole to pole than around (median); about 2.5 bands per longitude (e.g. 160×256) balances them,
at about half the mesh's 2.8 mm edge. Finer grids show the decimated mesh's facets: scheme D's normals deviate from the
full-resolution surface's as much as the decimated mesh's own do (white p50 12°), at 0.05 mm distance. Ellipsoid
samples shot through the fitted backward flow (scheme A) are no smoother (R6: 14° and 0.19 mm; R3: 17° and 0.38 mm,
sliding up to 7 mm along the surface from D at p95), since the flow only fits the decimated meshes. Matching the
full-resolution surface needs less decimation or a better registration, not a different transfer.

**Adopted** (decision 8): `kernel_backflow(states, width=5.0, ridge=0.1)` with `flow(..., substeps=4)`. The m = 4 run of
the sweep is reproduced by `kernel_backflow` to 4 µm. The forward schedule was then replaced by experiment 8, and the
kernel backward flow itself was removed by decision 10.

## Experiment 8: forward steps capped by speed (adopted)

The rate schedule (`rate_0`, `growth`, `rate_max`, `substeps`) controls the backward stages only indirectly: m = 4 has
stages from 0.05 to 2 mm (q95), most of them far below what the kernel tolerates. `flow(..., max_step)` instead sets
each rate so that the next iterate's step is `max_step`:

- step size: the 95th percentile over vertices of the larger of the white and pial displacements (mm);
- `rate_{k+1} = min(max_step · rate_k / step_k, rate_max)`, i.e. the previous iterate's speed predicts the next one's.
  CMCF slows down, and implicit Euler moves less than linearly in the rate (τλ / (1 + τλ) per mode), so this rarely
  overshoots. The explicit estimate `rate · M⁻¹ L c` overestimates the step 2–14× at large rates, so it only sets
  the first rate;
- an iterate that overshoots is redone at rate `rate · max_step / step`. This happened for 10 of 79 iterates at 1 mm
  and 12 of 152 at 0.5 mm, mostly the early ones;
- the 95th percentile, not the maximum: with the maximum, two vertices of the decimated mesh that speed up during the
  first iterates held the rate at 0.4–0.6 and 81 of 113 iterates were redone.

On oasis4, with `kernel_backflow` (W 5, λ 0.1, Euler) and the 32×64 columns:

| Forward schedule | Iterates | Step q95, max / p50 (mm) | Largest vertex step (mm) | Vertex error p50/p95 (mm) | Folds | s at τ .25/.5/.75 | Leaked > 0.5 mm |
|---|---|---|---|---|---|---|---|
| m = 4 (experiment 7) | 131 | 1.97 / 0.33 | 2.15 | 0.46 / 1.30 | 0 | .35 / .61 / .83 | 0.3 / 0.3 / 0.7% |
| `max_step = 1` | 79 | 1.00 / 0.96 | 3.19 | 0.46 / 1.29 | 0 | .35 / .60 / .83 | 0.4 / 0.2 / 0.7% |
| `max_step = 0.5` | 152 | 0.50 / 0.49 | 2.19 | 0.46 / 1.30 | 0 | .35 / .60 / .83 | 0.3 / 0.3 / 0.8% |

The backward results are the same, with 40% fewer stages than m = 4, and the stage size is now stated in millimetres
against the kernel width. The forward flow takes 4 s.

The last iterate moves: 0.50 mm p50 (max 1.0) from m = 4 at `max_step = 1`, and 1.21 mm (max 2.2) at 0.5. The stop
test (`mean_speed < stop_speed`, mean step / rate) depends on the rates taken, so where the flow stops depends a
little on the schedule. The rate never reaches `rate_max` before the stop on this case.

## Chord selection (caveat)

[`chord_quality.py`](util/chord_quality.py), on the chords of experiment 2 (from a registration before fixes 2, 3 and
7). Prisms are between the depth layers 0, 0.5 and 1 over each mesh face; "leaves gray matter" means a point at depth
0.25, 0.5 or 0.75 lies inside the white surface or outside the pial surface.

| Chords at state 0 | Length p50 | Angle to white normal p50 / p90 | Neighbour spread p50 / p90 | Leaves gray matter | Faces with an inverted prism |
|---|---|---|---|---|---|
| registration (ours) | 4.67 mm | 46° / 73° | 29° / 52° | 3.9% | 12.0% |
| nearest pial point (geometry only) | 2.90 mm | 27° / 76° | 68° / 140° | 5.6% | 24.1% |
| R6 backward flow | 4.67 mm | 46° / 73° | 29° / 52° | 3.3% | 11.6% |
| R3 backward flow | 4.81 mm | 45° / 74° | 29° / 51° | 3.0% | 13.4% |

- **Mostly chord selection.** The chords are 60% longer than the distance to the nearest pial point and lean 46° from
  the normal: the registration slides correspondence along the surfaces. The chords that leave the gray matter lean most
  (median 76°). The surfaces cross at only 0.25% of vertices, which accounts for 10% of them; for the rest both ends are
  on the right side and the straight segment between them is not.
- **Not entirely.** Nearest-point chords are worse still. A straight segment cannot follow a curved column, so in folds
  tighter than the thickness neighbouring chords fan out or cross whatever the correspondence, and the 90% decimation
  (edges of 2–5 mm, about the thickness) adds to it.
- **The forward flow regularises the chords; the backward flow restores the noise.** Against the midpoint-surface
  normal:

  | State | 0 | 10 | 20 | 30 | 35 |
  |---|---|---|---|---|---|
  | Angle p50 / p90 | 43° / 66° | 37° / 58° | 10° / 21° | 24° / 43° | 21° / 34° |
  | Neighbour spread p50 / p90 | 29° / 52° | 22° / 41° | 6° / 13° | 1.7° / 3.9° | 1.3° / 3.7° |

  Both backward flows end with chords as noisy as the originals, R3 included, although its attachments never see the
  pairing. The composed backward deformation must rebuild millimetre folds, so its derivative varies at that scale and
  turns the smooth state-35 chords back into noisy ones. The staged steps are too small for the attachment and
  regularity to choose another pairing, which is why both reproduce the forward correspondence (0.06 mm in R6, 0.65 mm
  in R3). So the backward flow does not regularise chord selection; that has to happen at the registration.

## Plan: four-case ablation (dropped)

Dropped with the backward flows (decision 10). It was an ablation of the fitted backward flow's attachment.


A progression from the upstream baseline to the final method. Rows 1 and 4 are the endpoints that matter; rows 2 and 3
are intermediate controls.

| # | Space | Attachment | H⁰ | Status / change needed |
|---|---|---|---|---|
| 1 | R3 | `Varifold` (upstream, per face) | no | `backflow` needs a switch that builds `SurfaceMesh` objects and calls `varifold_distance` (~10 lines) |
| 2 | R3 | `ExtendedVarifold` | yes | runs today (`space="R3"`); experiment 4 |
| 3 | R6 | `ExtendedVarifold` | no | constant features (ψ ≡ 1), via a flag in `backflow` (a few lines) |
| 4 | R6 | `ExtendedVarifold` | yes | runs today (`space="R6"`); experiment 2 |

Hold fixed across all four: forward states (default schedule, unless experiment 3 changes it), kernel widths, noise std,
time points, iteration cap, metrics. Upstream `Varifold` is not ported to R6; case 3 isolates the effect of H⁰ in R6
instead. Case 1 against case 2 differs in both per-face vs per-vertex and H⁰.

Before running, re-derive the chords from a registration with fixes 2, 3 and 7 in place, so the ablation does not
inherit the older chords.

## Open questions

- **Chord selection.** Re-register with the current `register()` (fixes 2, 3 and 7), and perhaps a less decimated
  mesh or stronger regularity, then rerun [`chord_quality.py`](util/chord_quality.py). The interior of the s-rep is the
  chords, so this is now the main lever. See [Chord selection](#chord-selection-caveat).
- **Sampling density.** A template sampling (a uniform remeshing of an early forward state) in place of the
  latitude/longitude grid; see decision 10.
- **Faceting.** Resampled points are barycentric on the decimated mesh, so their normals deviate from the
  full-resolution surface's as much as the decimated mesh's do (white p50 12°; experiment 7, "Related"). This needs
  less decimation or a map to the full-resolution surface.
- **Segmentation tubes.** The callosal sulcus has thin tube artefacts (experiment 5). A numerical detector: inward
  thickness (shape diameter) under ~1 mm, convex across with radius about half that, near-zero curvature along, an
  elongated connected component, and a normal outward gap. The 90% decimated mesh smooths them below these thresholds (≤
  2% of hot-spot vertices under 1 mm), so calibrate on the full-resolution surfaces.

These questions closed with decision 10:
- the pial-ward drift of flowed gray-matter points (see "Why removed" under the kernel flow);
- skipping states;
- the fitted flow's outliers, convergence and kernel widths;
- the optimism of fitting against exact forward states.

## Helper scripts

All in [`util`](util/); run from the repository root (they put `src/` on the path themselves).

| Script | Purpose | Used for |
|---|---|---|
| `common.py` | VTK reader, path setup | — |
| `check_geometry.py` | normals and Voronoi areas vs igl, gradcheck (R³; the R⁶ checks were removed with the 2-vectors) | fixes 1, 6 |
| `check_attachment.py` | H range and ψ, attachment value and gradient, directional derivative check, H⁰ fixed | fixes 2, 3, 6 |
| `register_repro.py` | `register()` into a scratch directory | fix 7 |
| `flow_schedule_sweep.py` | forward-flow rate schedules; writes each variant's states (needs `flow()` from before experiment 8) | experiment 3 |
| `surface_crossings.py` | white/pial crossings per forward state | experiment 4 |
| `plot_latitude_area.py` | cortical area density over θ1 and ring latitudes, over one or more cases | experiment 5 |
| `ellipsoid_states.py` | ellipsoid fit and mean speed per forward state | experiment 5 |
| `srep_grid.py` | s-rep at any grid resolution, with grid spacing and cell aspect on the surfaces | experiment 7 |
| `chord_quality.py` | chords as columns: obliquity, neighbour spread, leaving the gray matter, inverted prisms; forward-flow regularisation | chord selection |

Removed with the backward flows; they ran against `src/backflow.py` and are at commit `74a92513`:

| Script | Purpose | Used for |
|---|---|---|
| `backflow_step.py` | one backward step from the true state, R6 or R3 | experiments 2, 4 |
| `compare_backflow.py` | per-state errors of one or more backward runs | experiments 2–4 |
| `srep_schemes.py` | s-rep samples shot through the R6 backward flow (schemes A, B), failure analysis | experiment 5 |
| `interior_r3.py` | s-rep surface and gray-matter points carried by the R3 backward flow, vs straight chords | experiment 6 |
| `srep_shoot.py` | ellipsoid samples shot through the fitted R6 or R3 backward flow, against scheme D and full resolution | experiment 7 |
| `kernel_backflow.py` | kernel-interpolated backward flow, Euler or shooting, any width and ridge (the sweep) | experiment 7 |
| `kernel_summary.py` | summary table of `kernel_backflow.py` runs | experiment 7 |

To run one, check out that commit in a worktree (`git worktree add /tmp/bf 74a92513`) and run it from there.
