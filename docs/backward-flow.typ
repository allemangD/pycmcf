// Draft report: the parameterizing map of the annular s-rep, and refinements to the simplifying map.
//
// Scaffold conventions (for the later port to LaTeX):
// - Tables are markdown in `md` raw blocks, not typst tables.
// - Citations are plain text in the style of the prior report; switch to \cite when porting.
// - Figures are placeholders: the box text says what the figure should show.
// - "TODO" marks text, numbers or decisions still to be written or checked. Numbers come from
//   docs/backward-flow-ablation.md and docs/extended-varifold-fixes.md (one OASIS-4 subject).
// - Terminology: "simplifying map" and "parameterizing map" are the general terms. The slabular s-rep's
//   forward and backward flows are one instance; chordal CMCF and its inverse are ours. "Forward flow" and "backward
//   flow" appear only when referring to the slabular instance.

#set heading(numbering: "1.1")
#set math.equation(numbering: "(1)")

#title[The Annular S-Rep of the Cerebral Cortex: \ Parameterizing by Resampling]
// TODO: working title.

David Allemang, Stephen Pizer

#set par(justify: true)

#let abstract(content) = grid(
  columns: (1fr, 70%, 1fr),
  grid.cell(x: 1, content),
)

#abstract[
  The evolutionary skeletal representation of shape (s-rep) establishes correspondence across a
  population by relating each object to a simple exemplar for its topology. We describe this
  framework in terms of two maps, generalizing the forward and backward flows of prior work: a
  simplifying map, which carries the object to the exemplar, and a parameterizing map, which carries
  the shape representation of the exemplar back to the object. Both maps have been established for
  slabular objects, but only the simplifying map for objects of annular ellipsoidal topology, namely
  the cerebral cortex. We refine the simplifying map and show that, contrary to deformation-based
  backward flows, the parameterizing map reduces to the exact inverse of the simplifying map. This
  follows from the order of construction: a diffeomorphic registration of the white matter and pial
  surfaces establishes chords between them and fixes the interior structure of the s-rep before
  simplification. The simplifying map then only assigns skeletal coordinates, establishing
  correspondence across the population. We evaluate the inverse exactly by resampling, whereas a map
  that deforms ambient space, such as LDDMM, would displace interior points from the chords.

  Keywords: Cerebral cortex shape, Skeletal shape representation, Annular ellipsoidal topology,
  Correspondence
]

= Introduction <sec:intro>

The evolutionary framework of Pizer et al. (2024) relates an object to a simple base shape through
two maps. A _simplifying map_ takes the object to the base shape, where an analytic representation
can be derived. A _parameterizing map_ carries that representation back to the object, and with it
the coordinates that establish correspondence across a population. In the slabular s-rep the
simplifying map is the forward flow, a CMCF, and the parameterizing map is the backward flow, an
augmented LDDMM. We use the general terms throughout this report, because in the chordal s-rep the
two maps are chordal CMCF and its inverse, and the parameterizing map is not a flow in the sense of
the prior work.

In the prior report (Allemang et al., 2026) we extended the evolutionary s-rep to the spherical
annular topology of the cerebral cortex. We obtained chords between the white matter and pial
surfaces by a diffeomorphic registration with an $H^0$-augmented varifold attachment, and we took
the manifold of chords by chordal CMCF to an approximately ellipsoidal annulus. The parameterizing
map, which carries the s-rep from the simplified object back to the original one, was left to future
work. There we expected it to be an augmented LDDMM, as in Pizer et al. (2024).

This report covers that parameterizing map. Our main finding is that the chordal construction leaves
it almost nothing to do. The registration fixes the chords, and with them the interior structure of
the s-rep, before anything is simplified. Chordal CMCF then only needs to supply the skeletal
coordinates $(theta_1, theta_2)$. Since chordal CMCF keeps its triangulation, its inverse is known
exactly, and the s-rep on the original object is a resampling of the original chords. We built and
evaluated several fitted and interpolated parameterizing maps before reaching this conclusion; we
summarize them and explain why they were discarded.

- In @sec:fixes we describe corrections and refinements to the chord selection and to chordal CMCF
  since the prior report.
- In @sec:goals we state the goals and non-goals of the parameterizing map for the cortex.
- In @sec:dof we show from the order of construction and the degrees of freedom of the chordal s-rep
  that only $(theta_1, theta_2)$ remain to be determined after the registration, so that the
  parameterizing map is the exact inverse of chordal CMCF.
- In @sec:theta we construct the $(theta_1, theta_2)$ coordinates on the fitted ellipsoid, which
  carry the correspondence across the population.
- In @sec:evaluation we evaluate the inverse by resampling, and compare it with the deformation-based
  parameterizing maps that we tried and discarded.
- In @sec:next we discuss limitations and the evaluation of correspondence across a population.

// TODO (abstract): the body of the introduction does not mention the refinements of @sec:fixes, which the abstract
// now states first. Add a sentence before "This report covers that parameterizing map".

= Refinements to Chord Selection and the Simplifying Map <sec:fixes>

== Chord selection <sec:fixes-registration>

// TODO (abstract): the abstract claims refinements to the simplifying map only, and @sec:intro defines the
// simplifying map as chordal CMCF. These registration fixes are therefore outside the abstract, although they have the
// largest measured effect in this section (@tab:gradient). Either name chord selection in the abstract, or say in
// @sec:intro that the simplifying map includes the registration.

We found and corrected several faults in our implementation of the $H^0$-augmented varifold
attachment of the prior report (§4.1).

*Gradients through the geometry.* The attachment computed the normals, areas and $H$ of the moving
surface on detached positions, so the optimizer saw their effect on the value but not on the
gradient. Without the normal and area terms, the self-term of the varifold became a repulsion
between nearby points of similar orientation, which pushed sulcal fundi into the white matter. We
replaced these computations with differentiable ones that match the originals to round-off
(@tab:gradient).

#figure(
  kind: table,
  ```md
  | Measure                                          | Before  | After   |
  |--------------------------------------------------|---------|---------|
  | Reconstruction > 0.5 mm inside the white surface | 2.35%   | 0.15%   |
  | Chords heading inward                            | 10.5%   | 1.0%    |
  | Chords leaving the cortical ribbon               | 15.0%   | 5.4%    |
  | Reconstruction to pial, mean distance            | 1.89 mm | 0.92 mm |
  | Median chord length                              | 1.69 mm | 2.42 mm |
  ```,
  caption: [Registration before and after the gradient correction (white-to-pial mean distance 2.84
    mm).],
) <tab:gradient>

*Units of the feature kernel.* Eq. 6 of the prior report used the spatial width $sigma$ for the
curvature term, but $H$ has units of inverse length. At $sigma = 4$ mm the feature kernel was close
to 1 everywhere: a strong gyral crown and a strong sulcal fundus scored 0.86 as the same feature. We
now scale the curvature term the other way,
$ psi(x, y) = exp(-sigma^2 (H^0(x) - H^0(y))^2), $
which is dimensionless like the spatial term, and gives $10^(-17)$ for the same pair.

*Fixed features.* The prior report computes $H^0$ once, on the original surface. Our implementation
had come to recompute $H$ on the deformed surface at every evaluation, matching the current
curvature rather than the original features. $H^0$ is again a constant of each object.

*Degenerate triangles.* The dimension-independent area formula
$sqrt(norm(a)^2 norm(b)^2 - (a dot b)^2)$ has an infinite derivative at zero area, so a line search
that briefly collapsed one triangle made the whole gradient NaN. We clamp the argument of the square
root. A regularizing constant inside the root was tried and rejected: it destabilized the optimizer
for reasons we did not establish.

*Stopping rule.* The registration stopped on a single step's relative improvement, so where it
stopped was partly luck. It now stops when the relative improvement averaged over the last 5
iterations falls below $10^(-4)$ per iteration. Vertices keep sliding along the surface long after
the objective flattens, and the chords are those positions, so stopping early is not acceptable.

*Parameters.* The registration now uses a deformation kernel of 4.0 mm (2.75 mm in the prior
report), a data kernel of 5.0 mm (4.0 mm), noise standard deviation 1.0 (8.5), 11 time points with
RK2 (5), and a frozen template and control points. The surfaces are decimated by 90% (50%).

// TODO: give the reasons for the parameter changes, or drop the ones that are not worth reporting. Also mention the
// restored upstream Varifold, which matters for the baseline comparisons of @sec:next.

== Step size of chordal CMCF <sec:schedule>

The prior report increased the CMCF rate geometrically, $delta^i = delta^0 lambda^i$ (eq. 13). The
rate then grows until it is clipped, and the step taken per iteration peaks just before the clip:
about 10 mm on the test subject. How far each iteration moves depends on $delta^0$ and $lambda$,
which must be tuned per case. We replace the schedule with one parameter, the step $h$ in
millimeters. Let
$ q(Delta c) = op("p95")_i max(norm(Delta u_i), norm(Delta v_i)) $
be the 95th percentile over vertices of the larger of the white and pial displacements. Each rate is
set from the previous iteration's speed,
$ delta^(i+1) = min(h dot delta^i / q(c^(i+1) - c^i), delta_max), $
and the first from the explicit estimate $delta^0 = h \/ q(M^(-1) L c^0)$. CMCF slows down and
implicit Euler moves less than linearly in the rate, so this rarely overshoots; an iterate that does
is redone at the proportionally smaller rate. With $h = 1$ mm the test subject takes 79 iterations,
of which 10 are redone, in about 4 seconds. The 95th percentile rather than the maximum matters: a
few vertices of the decimated mesh speed up early and would otherwise hold the whole simplification
back.

// TODO (abstract): this paragraph now precedes @sec:alternatives, so it refers forward to maps the reader has not
// yet seen.
The schedule was chosen to bound the stages of the fitted and interpolated parameterizing maps of
@sec:alternatives. With those gone, it remains because the iterates are evenly spaced in
millimeters, which is the unit in which the template of @sec:density is chosen.

== Stopping at the ellipsoid

The prior report stopped CMCF at a mean speed of $10^(-4)$. On the test subject that runs well past
the ellipsoidal stage into a sphere (@tab:ellipsoid), and the long axis that orients $theta_1$ is
lost. We stop at $10^(-3)$.

// TODO: the mean speed is not monotone (7.8e-4 at iterate 36, 8.5e-4 at 40). Consider a stop based on the ellipsoid
// fit itself (residual and axis ratio) instead of speed.

== Chord-length projection and normalization

The prior report applied the chord-length projection $Q$ after every iteration (eqs. 18--19 and
21--24). We now apply it once, after the last iteration. Within chordal CMCF the white matter and
pial surfaces share one manifold in $RR^6$, so they cannot separate the way the disjoint surfaces of
the prior report's §5.1 did, and the simplification itself is strictly conformal in the space of
chords. The s-rep takes its chord lengths from the original chords (@eq:resample), so $Q$ no longer
affects the s-rep; it only restores the thickness of the displayed simplified annulus.

The normalizing projection $P$ now centers the chords before scaling them to their original
root-mean-square size, and every iterate is saved in the input frame.

// TODO: confirm the reason for moving Q out of the loop (commit message: "avoid singularities"), and report how far
// chord lengths drift before Q at the last iterate.

= Goals and Non-Goals of the Parameterizing Map <sec:goals>

== The parameterizing map in the evolutionary framework

In Pizer et al. (2024) the s-rep is fitted on the base object, an ellipsoid, where it has an
analytic form. The parameterizing map, there a backward flow, then carries the skeleton, the spokes
and the coordinates $(theta, tau_1, tau_2)$ through each stage of the evolution back to the target
object, with corrections at each stage that keep the skeleton medial and the spokes orthogonal to
the boundary. The interior structure of the s-rep does not exist on the target object until the
parameterizing map puts it there, so that map is essential.

// TODO: check this summary of the slabular backward flow (the per-stage fitted-frame corrections) against Pizer et al.
// (2024) before relying on it.

The chordal construction changes this order. The chords are computed on the original object, and the
skeletal point and the two spokes at each chord are defined by the chord (@sec:dof). The properties
that the slabular parameterizing map must enforce therefore hold by construction:

- the skeletal point of each chord is its midpoint, so the skeleton lies midway between the two
  boundaries along each chord;
- the two spokes of a chord are collinear and of equal length, and they end exactly on the white and
  pial surfaces;
- the chord length is the t-link cortical thickness of the original object.

Spoke orthogonality to the boundary is an exception: chordal CMCF orthogonalizes the chords of the
_simplified_ object (Allemang et al., 2026, §5.3), but the chords of the original object are those
of the registration. We return to this in @sec:chord-quality.

== Goals

The parameterizing map must:

+ give every subject the same skeletal coordinates, so that a sample $(theta_1, theta_2)$ at depth
  $tau$ names the corresponding anatomical location in every subject (locational correspondence);
+ place the s-rep on the original object: skeletal points, spokes, and points inside the gray matter
  at each depth $tau$;
+ keep what the construction guarantees: collinear spokes, the midpoint skeleton, the cortical
  thickness, and depth along the chord.

== Non-goals

The parameterizing map need not:

+ choose or improve the chords. The chords approximate the cortical columns and are the
  registration's responsibility. A parameterizing map that changes them contradicts the construction
  (@sec:dof).
+ be a diffeomorphism of the ambient space. Image data are read at the s-rep's points in the gray
  matter, not carried by a deformation; white matter and cerebrospinal fluid are outside the
  representation.
+ follow a geodesic of a group of diffeomorphisms. The statistics are computed on s-rep features,
  not on momenta.
+ pass through the intermediate iterates of the simplifying map. Chordal CMCF is a means of
  obtaining the coordinates, not a path that the representation must retrace.

// TODO: decide whether to say more about non-goal 2, e.g. whether labels from a volume atlas are read at s-rep points
// (the plan in @sec:next) or ever need to be carried.

= The Parameterizing Map as the Inverse of the Simplifying Map <sec:dof>

== Order of construction

Earlier s-rep methods and the chordal method set the same coordinates, in a different order
(@tab:order). In the earlier methods the boundary is simplified first and the interior structure is
built on the simplified object. In the chordal method the interior structure is built on the
original object, from the registration, and only then is the boundary simplified.

#figure(
  kind: table,
  ```md
  | Step | Earlier s-rep methods                         | Chordal s-rep                                       |
  |------|-----------------------------------------------|-----------------------------------------------------|
  | 1    | take a boundary                               | take a boundary (white matter and pial surfaces)    |
  | 2    | simplify the boundary                         | set the interior structure: chords, by registration |
  | 3    | set the interior structure (skeleton, spokes) | set the depth tau along each chord                  |
  | 4    | set the coordinates (theta, tau_1, tau_2)     | simplify the boundary: chordal CMCF                 |
  | 5    |                                               | set (theta_1, theta_2) on the fitted ellipsoid      |
  ```,
  caption: [The order in which the two methods determine the s-rep. Steps 2 and 3 of the chordal
    method fix everything except the skeletal coordinates.],
) <tab:order>

== The s-rep as a function of the chords

Let $Sigma$ be the triangulated sphere given by the mesh connectivity $F$, which the registration
and chordal CMCF share and never change. The registration gives the original chords as a
piecewise-linear map
$ c^0 : Sigma -> RR^6, quad c^0(p) = (u(p), v(p)), $
where $u$ lies on the white matter surface and $v$ on the corresponding point of the pial surface.
Each iterate $k$ of chordal CMCF is another piecewise-linear map $c^k : Sigma -> RR^6$ on the same
triangulation, so a point $p in Sigma$ names the same material chord in every iterate.

The annular s-rep at skeletal coordinate $theta = (theta_1, theta_2) in S^2$ is built from one
chord. Write $phi : S^2 -> Sigma$ for the parameterization that assigns a chord to each skeletal
coordinate, and $(u(theta), v(theta)) = c^0(phi(theta))$. Then the skeletal point, the two spokes
and the interior points are
$
              s(theta) & = 1/2 (u(theta) + v(theta)), \
  S_plus.minus (theta) & = plus.minus 1/2 (v(theta) - u(theta)), \
         x(theta, tau) & = (1 - tau) u(theta) + tau v(theta), quad tau in [0, 1].
$ <eq:srep>
The fractional depth $tau$ gives the absolute depth $hat(tau) = T(theta) tau$, with
$T(theta) = norm(v(theta) - u(theta))$ the t-link thickness.

@eq:srep separates the s-rep into two independent ingredients: the chord field $c^0$, and the
parameterization $phi$. The interpolation along the chord is fixed by the construction.

== Counting

At each skeletal point, the slabular s-rep has a skeletal position (3 values), two spoke directions
(2 each) and two spoke lengths (1 each): 9 values. The chordal s-rep constrains the two spokes to be
collinear, which removes 2, and of equal length, which removes 1. The remaining 6 values are exactly
the chord $c = (u, v) in RR^6$:
$
  underbrace(s, 3) + underbrace((v - u) / norm(v - u), 2) + underbrace(1/2 norm(v - u), 1) = 6 = dim RR^6.
$

The registration fixes $c^0$ at every point of $Sigma$, so the skeletal positions, spoke directions,
spoke lengths and the depth parameterization are all fixed before anything is simplified. What
remains is $phi$: which chord sits at each skeletal coordinate. That is 2 degrees of freedom per
sample, a position on the two-dimensional $Sigma$.

== Chordal CMCF determines $phi$

The simplifying map supplies $phi$. The last iterate $c^K$ of chordal CMCF is approximately an
ellipsoid in $RR^6$,
$ c^K (p) approx mu + A d(p), quad A in RR^(6 times 3), quad norm(d(p)) = 1, $ <eq:ellipsoid>
and the fit assigns each point of $Sigma$ a direction $d(p) in S^2$. A fixed frame convention $R$
(@sec:frame) turns directions into skeletal coordinates, $theta = "sph"(R d)$. The parameterization
is the inverse,
$ phi = d^(-1) compose R^T compose "sph"^(-1). $ <eq:phi>

Because $c^K$ and $c^0$ share the triangulation, $d^(-1)$ is evaluated exactly: the direction of a
sample lies in some face $f$ of the sphere mesh $(d_i, F)$ with barycentric weights $beta$, and
$ c^0(phi(theta)) = sum_(k=1)^3 beta_k c^0_(F_(f k)). $ <eq:resample>
The parameterizing map is therefore exactly the inverse of chordal CMCF, evaluated by resampling. No
intermediate iterate is needed, and nothing is fitted, interpolated or shot.

== What another parameterizing map could add

Consider any other parameterizing map $Psi$, such as a diffeomorphism fitted from the last iterate
to the original object. It can only reproduce @eq:resample or depart from it.

- *Surface samples.* For $Psi$ to be correct it must carry each vertex $c^K_i$ to $c^0_i$, which the
  triangulation already does. At best $Psi(c^K (phi(theta)))$ equals @eq:resample up to
  interpolation inside a face; in practice it differs by the fitting error of $Psi$
  (@sec:alternatives).
- *Interior points.* A diffeomorphism of $RR^3$ maps the straight chord of the last iterate to a
  curve that is in general not the straight chord of the original object. Any departure contradicts
  @eq:srep: the skeletal point would no longer be collinear with the chord, and depth would no
  longer be measured along the column.
- *Diffeomorphisms of $RR^6$.* A diffeomorphism of $RR^6$ is generated by momenta on points of
  $RR^6$ and moves only points of $RR^6$, that is, chords. A single point of $RR^3$, such as a
  gray-matter point, a landmark or a label location, has no image under it. The only objects it can
  carry are chords, and the triangulation already corresponds those exactly.

So every degree of freedom that such a map has beyond $phi$ is a freedom to violate the
construction.

== Physical meaning <sec:meaning>

Each ingredient of @eq:srep has an anatomical reading, and each is determined by one stage of the
pipeline.

- *The chord* $c^0(p)$ approximates a cortical column: its ends are where the column meets the white
  matter and the pia, and its length is the t-link thickness. It is set by the registration, the
  only stage that sees both surfaces and their curvature features $H^0$ together.
- *The depth* $tau$ is the fractional cortical depth along the column, and $hat(tau) = T tau$ the
  absolute depth. It is linear along the chord by definition. A remapping $gamma(tau)$ for Bok's
  equivolume principle (Younes et al., 2024) would act on $tau$ alone.
- *The skeletal coordinates* $(theta_1, theta_2)$ identify the column: its tangential position over
  the cortical sheet. They are set by chordal CMCF and the ellipsoid frame. They are where the claim
  of correspondence across a population lies.

The two concerns are therefore decoupled. The quality of the columns (orientation, thickness,
staying inside the gray matter) rests on the registration alone. The quality of correspondence
across subjects rests on the conformal parameterization by CMCF and on the frame convention.

= Skeletal Coordinates and Correspondence <sec:theta>

== Ellipsoid fit <sec:fit>

We fit @eq:ellipsoid to the last iterate of chordal CMCF by alternating least squares: $d$ is the
normalized pseudoinverse image of $c^K - mu$, and $(mu, A)$ is the linear least-squares fit given
$d$, starting from principal components. CMCF must be stopped while the chord surface is still an
ellipsoid. Later it rounds into a sphere and the long axis is lost (@tab:ellipsoid).

#figure(
  kind: table,
  ```md
  | Iterate | Skeleton semi-axes (mm) | Midpoint residual p50 / p95 (mm) |
  |---------|-------------------------|----------------------------------|
  | 30      | 68.8 / 44.6 / 32.2      | 1.18 / 3.76                      |
  | 35      | 62.2 / 41.2 / 37.4      | 0.09 / 0.31                      |
  | 40      | 58.9 / 47.7 / 46.4      | 0.04 / 0.12                      |
  | 59      | 56.0 / 55.9 / 55.3      | 0.01 / 0.06                      |
  ```,
  caption: [Ellipsoid fits to iterates of chordal CMCF (semi-axes of the chord midpoints). The
    surface is ellipsoidal around iterates 34--40 and spherical by iterate 59. Under the earlier
    rate schedule; TODO: rerun under the speed-capped schedule of @sec:schedule.],
) <tab:ellipsoid>

== Frame convention <sec:frame>

$theta_1$ is the polar angle from the end of the long axis toward the subject's left, and $theta_2$
is the longitude, with $theta_2 = 0$ toward superior. On the OASIS-4 data the long axis runs left to
right, so the poles fall on the lateral surfaces of the two hemispheres and the equator
$theta_1 = 90 degree$ runs along the midline, through the corpus callosum. The hemispheres are
$theta_1 < 90 degree$ (left) and $theta_1 > 90 degree$ (right).

Only the long axis is taken from the fit. The middle and short axes are about 10% apart when CMCF
stops, so their order cannot orient the s-rep, and the meridian is instead set by a sign convention
in the data frame. This qualifies the claim of the prior report (§2.4) that the ellipsoid's
principal axes orient the s-rep without pre-alignment: the fit fixes the poles, but the origin of
$theta_2$ needs the data to be coarsely aligned.

// TODO: decide whether to propose an alignment-free meridian (e.g. from extents) or to state coarse alignment as a
// requirement.

#figure(
  rect(width: 100%, height: 8em)[TODO: the fitted ellipsoid with the poles, the equator and the
    $theta_2 = 0$ meridian, and the same coordinate lines resampled onto the original white and pial
    surfaces.],
  caption: [The skeletal coordinate frame.],
) <fig:frame>

== Sampling density <sec:density>

// TODO (abstract): not in the abstract. It bears on correspondence only indirectly (how densely each subject is
// sampled, not whether samples correspond), and the template is not implemented.

CMCF is conformal, not area-preserving, so uniform samples in $(theta_1, theta_2)$ do not sample the
cortex uniformly. CMCF compresses the lateral surface of each hemisphere into a cap of about
$35 degree$ around its pole, at 3.3--3.7 times the uniform density, and stretches the midline into
an equatorial belt at 0.12--0.2 times. Equal steps in $theta_1$ would put most samples where there
is least cortex.

We place the latitude rings at quantiles of the cortical area over $theta_1$, averaged over the
population and frozen, so that every subject shares one Cartesian $(theta_1, theta_2)$ grid and
subjects added later reuse it. A fraction $alpha$ of the rings is spaced uniformly, because the belt
still holds real structure (the callosal sulcus). The area distribution is symmetrized about the
equator, so the ring at $theta_1 = 90 degree$ separates the hemispheres.

#figure(
  kind: table,
  ```md
  | Latitudes                   | Rings in 60-120 deg | Cortical area per ring, min / max (equal = 1) |
  |-----------------------------|---------------------|-----------------------------------------------|
  | uniform in theta_1          | 11                  | 0.18 / 2.40                                   |
  | area quantiles, alpha = 0   | 3                   | 1.00 / 1.00                                   |
  | area quantiles, alpha = 0.2 | 5                   | 0.55 / 1.14                                   |
  ```,
  caption: [Latitude rings for 32 bands on the test subject.],
) <tab:latitudes>

Equal-area latitudes even out the density from pole to pole only. Within a band, grid cells still
vary 17--26 times in area on the original surface. We therefore plan to replace the
latitude-longitude grid with a template: a uniform remeshing of an early iterate of chordal CMCF,
after the minor sulci and gyri are gone but while the lobes and major sulci remain. That is not a
mean shape but a uniform sampling of typical brain structure. Its vertices are carried to
$(theta_1, theta_2)$ by the same face and barycentric weights, since the triangulation is fixed. A
template remeshed after 8 mm of cumulative motion (95th percentile) samples the original surface
with a cell-size spread of 3.7 times (@tab:template).

#figure(
  kind: table,
  ```md
  | Iterate (mm of q95 motion) | 3   | 5   | 8   | 12  | 19  | 29   | 79 (last) |
  |----------------------------|-----|-----|-----|-----|-----|------|-----------|
  | Cell-size spread p95/p5    | 2.1 | 2.9 | 3.7 | 4.3 | 6.0 | 10.1 | 95.8      |
  ```,
  caption: [Spread of the original-surface cell size for a template sampled uniformly at an early
    iterate of chordal CMCF (white surface). The latitude-longitude grid has a spread of 17 (32 by
    64) to 26 (160 by 256).],
) <tab:template>

// TODO: the template is not implemented yet. Describe the remeshing, the population template, and how the template's
// samples are mapped to each subject's (theta_1, theta_2).

== Contribution of the coordinates

// TODO: write this out. Points to make:
// - (theta_1, theta_2, tau) is a coordinate system on the gray-matter ribbon, shared across subjects: sample j at depth
//   tau names the same place in every subject, and the thickness T(theta) and image intensities can be compared there.
// - It comes from a conformal simplification of the chords, not from a spherical registration to an atlas; only the
//   long axis and two sign conventions orient it.
// - The skeletal coordinates are the only output of the simplifying map, so the correspondence claim of the
//   evolutionary framework rests on them alone (@sec:meaning).
// - Compare with FreeSurfer's spherical coordinates (prior report, §2.4).

= Evaluating the Inverse by Resampling <sec:evaluation>

== Resampling <sec:resampling>

The s-rep of a subject is computed as follows, for a set of samples $theta_j$ shared by all
subjects:

+ fit @eq:ellipsoid to the last iterate $c^K$, which gives a direction $d_i$ for every chord;
+ for each sample, locate the direction $R^T "sph"^(-1)(theta_j)$ on the sphere mesh $(d_i, F)$ as a
  face and barycentric weights (a radial projection, in the normalized coordinates of the
  ellipsoid);
+ resample the original chords with those weights, @eq:resample;
+ build the skeletal point, spokes and interior points by @eq:srep.

The resampled chords have their true length, end exactly on the original triangulated surfaces, and
are straight, so points at depth $tau$ stay inside the gray matter as often as the chords themselves
do. On the test subject, 0.0%, 0.2% and 0.1% of points at $tau = 0.25, 0.5, 0.75$ lie more than 0.5
mm outside the gray matter.

#figure(
  rect(width: 100%, height: 8em)[TODO: resampled s-rep on the original object: a coronal slice with
    skeletal points, spokes and depth layers $tau = 0, 0.25, 0.5, 0.75, 1$.],
  caption: [The s-rep resampled onto the original object.],
) <fig:resampled>

== Deformation-based parameterizing maps <sec:alternatives>

Before reaching the argument of @sec:dof, we built and evaluated several parameterizing maps that
deform space from the last iterate of chordal CMCF back to the original object, in the manner of the
slabular backward flow. We summarize them here because they motivated the decision, and because some
of their findings carry over.

=== Evaluation

Chordal CMCF keeps its triangulation, so chord $i$ of every iterate corresponds to chord $i$ of the
original. A parameterizing map can therefore be scored per chord against the truth: the distance of
each end from its true position, the chord length error, and the angle between the mapped and true
chords. All results are on one OASIS-4 subject (Koenig et al., 2020), decimated to 19,775 chords.
Those chords come from a registration made before the attachment fixes of @sec:fixes-registration.

=== Fitted LDDMM

The first alternatives were dense LDDMM registrations fitted with Deformetrica's shooting and our
extended varifold attachment (Durrleman et al., 2014). The momenta minimized the attachment to the
target plus the kinetic energy, starting from zero, by L-BFGS-B. Each chord carried its two original
features $(H^0(u), H^0(v))$ unchanged.

- *A staged registration in $RR^6$*, one per consecutive pair of CMCF iterates in reverse, each
  starting from the previous result, reproduced the original chords to 0.06 / 0.31 mm (white end,
  p50 / p95) in about 30 minutes. I needed the extended varifold in $RR^6$, where a surface has no
  normal: we replaced the normal by the tangent 2-vector $a and b$ of each face, and
  $(n_x dot n_y)^2$ by $(t_x dot t_y)^2 = cos^2 omega_1 cos^2 omega_2$, with $omega_1, omega_2$ the
  principal angles between the planes. This reduces exactly to the normal kernel in $RR^3$.
- *A staged registration in $RR^3$*, one deformation acting on both surfaces, lost the coupling
  between the two ends of each chord: 37% of chords ended more than $10 degree$ from their true
  direction. Gray-matter points carried along with it drifted toward the pial surface, and up to
  27.5% left the gray matter, because the 5 mm deformation kernel is wider than the cortex is thick.

=== Kernel-interpolated map

Chordal CMCF already gives the exact displacement of every vertex between consecutive iterates, so
no fit is needed. Each stage of this map interpolated the reversed displacements $Delta$ with a
Gaussian kernel in $RR^3$,
$
  (K(x, x) + lambda I) a = Delta, quad v(p) = sum_j K(p, x_j) a_j,
$
and moved every carried point by one explicit step $p <- p + v(p)$. With $lambda > 0$ this is the
closed-form one-step LDDMM fit with a point-correspondence data term. With the CMCF steps capped at
1 mm (@sec:schedule) it never folded, matched vertices to 0.46 / 1.29 mm and ran in about 20
seconds. Interior points, however, ended at a depth $s approx tau + 0.07$ to $0.1$ along the true
chord, and about 1% left the gray matter.

The drift was not a defect that more care would remove. It depended on the path: along the CMCF path
the drift was $+0.07$, and along a straight path in $RR^6$ between the same endpoints it was
$+0.007$, although the CMCF path is the shorter of the two in the kernel's metric. It also tracked
how densely CMCF packs the vertices at the last iterate ($r = -0.22$), not the local curvature. A
map that deforms space defines interior depth differently for every path, whereas the chord defines
it once.

=== Comparison and decision

#figure(
  kind: table,
  ```md
  | Parameterizing map           | Space | Surface error p50 / p95 (mm) | Chord angle p50 / p95 (deg) | Interior points                    | Time   |
  |------------------------------|-------|------------------------------|-----------------------------|------------------------------------|--------|
  | single fitted registration   | R6    | 36.7 / 71.4                  | 80.7 / 149.7                | cannot carry                       | --     |
  | staged fitted LDDMM          | R6    | 0.06 / 0.31                  | 0.35 / 2.26                 | cannot carry                       | 30 min |
  | staged fitted LDDMM          | R3    | 0.65 / 2.02                  | 7.73 / 44.5                 | drift; up to 27.5% leave           | 35 min |
  | kernel interpolation (Euler) | R3    | 0.46 / 1.29                  | TODO                        | drift +0.07 to 0.1; about 1% leave | 20 s   |
  | resampling (inverse CMCF)    | --    | 0 (exact)                    | 0                           | on the chord; 0.0-0.2% leave       | TODO   |
  ```,
  caption: [Parameterizing maps on the test subject, scored at the original object. Interior points
    leave the gray matter if they lie more than 0.5 mm inside the white surface or outside the pial
    surface (the fitted $RR^3$ count used a stricter test).],
) <tab:alternatives>

We discarded all of the alternatives:

- the surface samples need no deformation, since resampling is exact, and the fitted maps only
  reproduce it with error;
- the $RR^6$ maps cannot carry points of $RR^3$ (@sec:dof), so the extended varifold in $RR^6$
  served no remaining purpose;
- the $RR^3$ maps put interior points off the chord, which contradicts @eq:srep;
- the fitted maps took 20--50 minutes per subject and depended on Deformetrica internals.

// TODO (abstract): the extended varifold in R6 (the 2-vector kernel) is unrelated to the abstract.
// TODO: say how much of this to keep. The 2-vector kernel is a tidy generalization; it may deserve an appendix even
// though nothing uses it.

= Limitations and Next Steps <sec:next>

== Chord quality <sec:chord-quality>

The s-rep's interior is now the chords, so their quality is the main limitation. On the test subject
the registered chords are 60% longer than the distance to the nearest pial point and lean
$46 degree$ from the white surface normal: the registration slides correspondence along the
surfaces. Neighboring chords differ by $29 degree$ (median), and 3.9% of chords leave the gray
matter somewhere between their ends. Chordal CMCF smooths the chords (neighbor spread $1.3 degree$
at the ellipsoid), but that regularity belongs to the simplified object, not the original. Improving
the columns is a registration problem.

#figure(
  kind: table,
  ```md
  | Chords at the original object | Length p50 | Angle to white normal p50 / p90 | Neighbor spread p50 / p90 | Leave gray matter |
  |-------------------------------|------------|---------------------------------|---------------------------|-------------------|
  | registration                  | 4.67 mm    | 46 / 73 deg                     | 29 / 52 deg               | 3.9%              |
  | nearest pial point            | 2.90 mm    | 27 / 76 deg                     | 68 / 140 deg              | 5.6%              |
  ```,
  caption: [Chords as columns. These chords predate the attachment fixes of @sec:fixes-registration;
    TODO: rerun on a current registration.],
) <tab:chords>

== Other limitations

// TODO: expand each.
- *Faceting.* Resampled points are barycentric on the decimated mesh, so their normals deviate from
  the full-resolution surface as much as the decimated mesh's own do (median $12 degree$).
- *Segmentation artifacts.* The callosal sulcus contains thin tubes where the imaging does not
  separate the sulcal banks; CMCF compresses them most.
- *Single subject.* Every number in this report is from one subject.

== Evaluating correspondence

// TODO (abstract): the abstract says the simplifying map establishes correspondence across the population, but every
// number in this report is from one subject and correspondence has not been evaluated.

// TODO: write out the evaluation plan.
// - Population: the ten OASIS-4 subjects in hand; all typical.
// - Labels: atlas labels as a soft target; FastSurfer and SLANT parcellations read at mid-depth (tau = 0.5).
// - Measure: agreement of labels at each frozen (theta_1, theta_2) sample across subjects.
// - Baselines: FreeSurfer spherical registration; the latitude-longitude grid against the template sampling.

= Conclusion <sec:conclusion>

The complete procedure is now:

- compute $H^0$ on the white matter and pial surfaces;
- register the surfaces with the $H^0$-augmented varifold attachment to obtain chords;
- simplify the chords by chordal CMCF, with steps capped in millimeters, until the chord surface is
  ellipsoidal;
- fit the ellipsoid and assign $(theta_1, theta_2)$ by the frame convention and a population
  sampling;
- parameterize the original object by resampling the original chords at the samples, and place
  interior points at depth $tau$ along them.

// TODO: closing paragraph: the parameterizing map reduces to resampling (the inverse of chordal CMCF), the
// correspondence claim rests on (theta_1, theta_2), and the column quality on the registration.

= References

// TODO: convert to a bibliography when porting to LaTeX.

D. Allemang, J. Vicory, S. Pizer. Extending the evolutionary skeletal representation to the cerebral
cortex anatomy. Shape in Medical Imaging (ShapeMI), 2026.

S. Durrleman, M. Prastawa, N. Charon, J. R. Korenberg, S. Joshi, G. Gerig, A. Trouvé. Morphometry of
anatomical shape complexes with dense deformations and sparse parameters. NeuroImage,
101:35--49, 2014.

M. Kazhdan, J. Solomon, M. Ben-Chen. Can mean-curvature flow be modified to be non-singular?
Computer Graphics Forum, 31(5):1745--1754, 2012.

L. N. Koenig et al. Select atrophied regions in Alzheimer disease (SARA): an improved volumetric
model for identifying Alzheimer disease dementia. NeuroImage: Clinical, 26:102248, 2020.

S. M. Pizer, Z. Liu, J. Zhao, N. Tapp-Hughes, J. Damon, M. Zhang, J. S. Marron, M. Taheri, J.
Vicory. Interior object geometry via fitted frames. arXiv:2407.14357, 2024.

L. Younes, K. S. Kutten, J. T. Ratnanather. Normal and equivolumetric coordinate systems for
cortical areas. MethodsX, 12:102689, 2024.
