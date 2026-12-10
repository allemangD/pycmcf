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

#import "@preview/fine-lncs:0.6.5": author, institute, lncs, proof, theorem

#let inst_kw = institute("Kitware, inc.");
#let inst_unc = institute("University of North Carolina at Chapel Hill.")

#show: lncs.with(
  title: [Exact Parameterization of the Evolutionary Skeletal Representation for the Cerebral
    Cortex],
  authors: (
    author("David Allemang", insts: (inst_unc, inst_kw), oicd: "---"),
    author("Stephen Pizer", insts: (inst_unc), oicd: "---"),
  ),
  abstract: [
    The evolutionary skeletal representation of shape (s-rep) establishes correspondence across a
    population by relating each object to a simple exemplar for its topology. We describe this
    framework in terms of two maps, generalizing the forward and backward flows of prior work: a
    simplifying map, which carries the object to the exemplar, and a parameterizing map, which
    carries the shape representation of the exemplar back to the object. Both maps have been
    established for slabular objects, but only the simplifying map for objects of annular
    ellipsoidal topology, namely the cerebral cortex. We refine the registration that selects the
    chords and show that, contrary to deformation-based backward flows, the parameterizing map
    reduces to the exact inverse of the simplifying map. This follows from the order of
    construction: a diffeomorphic registration of the white matter and pial surfaces establishes
    chords between them and fixes the interior structure of the s-rep before simplification. The
    simplifying map then only assigns skeletal coordinates, establishing correspondence across the
    population. We evaluate the inverse exactly by resampling, whereas a map that deforms ambient
    space, such as LDDMM, would displace interior points from the chords.
  ],
  keywords: (
    "Cerebral cortex shape",
    "Skeletal shape representation",
    "Annular ellipsoidal topology",
    "Correspondence",
  ),
  bibliography: bibliography("backward-flow.bib"),
)

#let bv(x) = math.bold(math.upright(x))

#show regex("\[.*?\]"): set text(red, weight: "black")

= Introduction <sec:intro>

the goal is to produce a coordinate system for the interior of each object in a population in
correspondence so that statistical analyses over the population is commensurate in dimenson and also
semantic meaning [i don't like this phrasing]. that's hard to do for objects with boundary
representations especially, because forming meaningful correspondence in the object interior
requires some parameterization of it; yet we don't have such a parameterization. the evolutionary
framework @pizer2024 addresses this by first relating each object to a simplified exemplar through
two maps. a _simplifying map_, there cmcf, takes the object boundary to that of the exemplar, where
an analytic shape representation is derived. a _parameterizing map_, there lddmm, carries that
representation back to the object, and with it the coordinates that establish correspondence across
the population. thus the quality of the correspondence, and so the quality of statistical analyses,
rests entirely in the so-called _backward_ flow. [fix 'forward' and 'backward' flow notations].

however, this is limited in that the simplifying map operates only on the object boundary;
correspondence in the interior is derived entirely from the parameterizing map because it is the
only part of the process that incorporates any information about the interior. this limitation is
severe, because it fundamentally restricts the kinds of data which can be used to inform
correspondence to data sampled on the object boundary. this information is certainly rich, including
curvatures and biological features sampled exactly at the boundary, but correspondence cannot
incorporoate biological features in the interior because there is no coordinate system with which to
sample them while correspondence is formed.

we present a method that avoids this limitation by selecting an object with different topology: the
cerebral cortex has annular ellipsoidal topology and a rich collection structural and functional
biological features, namely diffusion and functional mri.

the _interior_ of the gray matter of the cerebral cortex is a thin sheet, up to a few mm thick,
surrounding the white matter surface [cite??]. the white matter surface has ellipsoidal topology and
forms the inner boundary of the annulus; the pial surface forms the outer. thus we call this
topology _annular ellipsoidal_, where the interior is strictly the annular region between the two
boundaries. we use the term _ellipsoidal_, rather than spherical, to distinguish that the principal
axes of that ellipsoid provide important orientation information.

as in @allemang2026, our method fixes the interior structure of the object before the simplifying
map obtaining chords between the two boundaries by a diffeomorphic registration with an
$h^0$-augmented varifold attachment. the simplifying map flows the manifold of chords to a
quasi-ellipsoidal annulus. there, we expected the parameterizing map to be an augmented lddmm, as it
is in @pizer2024, but which may sample biological data within the cortex along these chords in order
to inform the correspondence.

our main finding here is that, due to the construction of the chords and the intent that they serve
as proxies for cortical columns [cite], the parameterizing map reduces to the exact inverse of the
simplifying map. the s-rep has skeletal coordinates $(theta_1, theta_2)$ and depth coordinate $tau$.
depth is implied by the chords, and so the parameterizing map need only provide skeletal
coordinates. the simplifying map cmcf preserves triangulations, so its inverse is known exactly and
we obtain the s-rep on each target object by resampling the original manifold of chords.

we built and evaluated several fitted and interpolated parameterizing maps before reaching this
conclusion. we summarize these and explain why they were ultimately rejected. finally, we provide a
qualitative demonstration of the implied correspondence on a small cohort of 10 cases from the
OASIS-4 @koenig2020 dataset and postprocessed by the CRUISE @han2004 pipeline.

// - In @sec:fixes we describe corrections and refinements to the chord selection and to chordal CMCF
//   since the prior report.
// - In @sec:goals we state the goals and non-goals of the parameterizing map for the cortex.
// - In @sec:dof we show from the order of construction and the degrees of freedom of the chordal s-rep
//   that only $(theta_1, theta_2)$ remain to be determined after the registration, so that the
//   parameterizing map is the exact inverse of chordal CMCF.
// - In @sec:theta we construct the $(theta_1, theta_2)$ coordinates on the fitted ellipsoid, which
//   carry the correspondence across the population.
// - In @sec:evaluation we evaluate the inverse by resampling, and compare it with the
//   deformation-based parameterizing maps that we tried and discarded.
// - In @sec:next we discuss limitations and the evaluation of correspondence across a population.

= Refinements to Chord Selection and the Simplifying Map <sec:fixes>

== Corrections <sec:fixes-registration>

We found and corrected errors in our implementation of the $H^0$-augmented varifold attachment of
@allemang2026.

The attachment computed normals, areas, and $H$ of the moving surface on detached position tensors,
so pytorch gradients did not backpropagate through these values. These incorrect gradients on
momenta caused approximately 2% of the reconstructed pial surface to incorrectly cross the white
matter boundary. We rewrote these terms to use pytorch tensors directly so that gradients
backpropagate correctly, and now we only observe 0.1% of such violations, exclusively in regions
with segmentation artifacts in the callosal sulcus. we view these lingering violations as
limitations of our dataset and not of the method.

Equation 6 of @allemang2026 uses the spatial width $sigma$ for the curvature term, and states the
intent that this makes units commensurate. However $H$ has units of inverse length, and so this has
the opposite of the intended effect and effectively disabled the curvature attachment in very-high
curvature regions. The chords we observed there were driven by the low-curvature regions. Instead,
we invert again so that units truly are commensurate and chord selection is driven by the ridges of
sulci and gyri directly, rather than the spaces between them.

$
  psi(x, y) = exp(-sigma^2 (H^0(bv(x)) - H^0(bv(y)))^2)
$

The registration stopped on a single step's relative improvement, so the stopping conditions
depended heavily on the random initialization of the optimizer. Here, we change the stopping
condition to the relative improvement over the average of the last 5 iterations. This is critical,
as the later iterations of chord fitting slide chord endpoints along the two surfaces; as we will
demonstrate, this is the primary driver of correspondence and so stopping early, especially by
random chance, is unacceptable.

== Step size of chordal CMCF <sec:schedule>

In @allemang2026, the cmcf rate was increased on a geometric schedule, $delta^i = delta^0 lambda^i$.
Therefore the surface motion depends heavily on $delta^0$ and $lambda$ and must be tuned per case.
if surface motion is too fast, some of the discarded parameterizing maps could fail; for example, if
surface motion in a single iteration is significantly greater than the data attachment kernel width,
deformation-based parameterizing maps may converge slowly or not at all. therefore we replace the
fixed schedule with one parameter, the maximum step size $h$ in units of millimeters. Let

$ q(Delta bv(c)) = op("p95")_i max(norm(Delta bv(u)_i), norm(Delta bv(v)_i)) $

be the 95th percentile over all chords of the largest boundary surface displacement. Then
$
  hat(r)^i = q(bv(c)^i - bv(c)^(i - 1)) / delta^i
$
estimates the speed of the surface, the displacement per unit step, so that the displacement at the
next iteration is $q(bv(c)^(i+1) - bv(c)^i) approx delta^(i+1) hat(r)^i$. We estimate the initial
speed by the definition of CMCF.
$
  hat(r)^0 = q(bv(M)^(-1) bv(L) bv(c)^0)
$

The true rate of cmcf generally slows at each iteration, and the implicit euler step moves less than
linearly in $delta$, so this estimate is almost always an over-estimate of the true rate. Then we
can use
$
  delta^(i+1) = h / hat(r)^i
$
to bound the true displacement by $h$.

Note that, since the deformation-based parameterizing maps are not used, this constraint is not
critical. It simply avoids the need for tuning the parameters $delta^0$ and $lambda$ on a
case-by-case basis.

= Skeletal Coordinates and Correspondence <sec:frame>

$tau$ is the depth along each chord, with $tau=0$ the white-matter surface and $tau=1$ the pial
surface. $theta_1$ and $theta_2$ are spherical coordinates over the skeletal surface, with poles on
the left and right. $theta_1=0$ is the pole on the subject's left, and $theta_1=pi$ that on the
right. The "equator" $theta_1=pi/2$ separates the two hemispheres. We take $theta_2=0$ toward
superior. These are each fit up to sign by the principal axes of the exemplar quasi-ellipsoid; the
sign is resolved by the data coordinate system and so relies on at least very coarse pre-alignment.

#figure(
  rect(width: 100%, height: 8em)[TODO: the fitted ellipsoid with the poles, the equator and the
    $theta_2 = 0$ meridian, and the same coordinate lines resampled onto the original white and pial
    surfaces.],
  caption: [The skeletal coordinate frame.],
) <fig:frame>

// == Contribution of the coordinates
//
// TODO: write this out. Points to make:
// - (theta_1, theta_2, tau) is a coordinate system on the gray-matter ribbon, shared across subjects: sample j at depth
//   tau names the same place in every subject, and the thickness T(theta) and image intensities can be compared there.
// - It comes from a conformal simplification of the chords, not from a spherical registration to an atlas; only the
//   long axis and two sign conventions orient it.
// - The skeletal coordinates are the only output of the simplifying map, so the correspondence claim of the
//   evolutionary framework rests on them alone (@sec:meaning).
// - Compare with FreeSurfer's spherical coordinates (prior report, §2.4).

[TODO] Each coordinate of the s-rep has an anatomical reading, and each is set by one stage of the
method. The chord is a cortical column, set by the registration, which slides the chord ends over
the two surfaces until they correspond. The depth $tau$ is the fractional depth along the column.
The skeletal coordinates $(theta_1, theta_2)$ say which column, and are set by the parameterization
of the exemplar. So the quality of the columns rests on the registration, the correspondence across
the population rests on the parameterization of the exemplar, and the exact inverse keeps the two
apart.

= The Parameterizing Map <sec:dof>

// From Claude's draft:
//
// > == Order of construction
// > Earlier s-rep methods and the chordal method set the same coordinates, in a different order
// > (@tab:order). In the earlier methods the boundary is simplified first and the interior structure is
// > built on the simplified object. In the chordal method the interior structure is built on the
// > original object, from the registration, and only then is the boundary simplified.
// >
// > #figure(
// >   kind: table,
// >   ```md
// >   | Step | Earlier s-rep methods                         | Chordal s-rep                                       |
// >   |------|-----------------------------------------------|-----------------------------------------------------|
// >   | 1    | take a boundary                               | take a boundary (white matter and pial surfaces)    |
// >   | 2    | simplify the boundary                         | set the interior structure: chords, by registration |
// >   | 3    | set the interior structure (skeleton, spokes) | set the depth tau along each chord                  |
// >   | 4    | set the coordinates (theta, tau_1, tau_2)     | simplify the boundary: chordal CMCF                 |
// >   | 5    |                                               | set (theta_1, theta_2) on the fitted ellipsoid      |
// >   ```,
// >   caption: [The order in which the two methods determine the s-rep. Steps 2 and 3 of the chordal
// >     method fix everything except the skeletal coordinates.],
// > ) <tab:order>

In @pizer2024, for slabular objects, the s-rep is analytically fitted on the exemplar, an ellipsoid.
The parameterizing map then carries the skeleton, the spokes, and the coordinates
$(theta, tau_1, tau_2)$ through each stage of the simplifying evolution back to the target object,
with corrections at each step to keep the skeleton medial and the spokes orthogonal to the boundary.
The interior structure of the s-rep does not exist on the target object until it is placed there by
the parameterizing map; therefore the parameterizing map is the only driver for correspondence, and
it cannot incorporate the interior biological structure of the target object without circular
definitions.

[struggling with phrasing here. i'll just dump the main points.]

There, the order of construction of the slabular s-rep coordinates $(theta, tau_1, tau_2)$ is:

1. flow the target object to the exemplar in stages
2. analytically fit the s-rep coordinates $(theta, tau_1, tau_2)$ to the exemplar
3. carry the s-rep to the target object in stages.

after each stage of 3, reproject to enforce constraints on internal structure. these are essential,
as these broadly imply the locational correspondence:

- the spokes must be near-orthogonal to the surface
- the level-sets of $tau_2$ (including the skeletal surface $tau_2=0$ and the boundary $tau_2=1$)
  must map to each other
- [I think I am forgetting something. I skip for now.]

Our method changes the order. Here, the order of the annular s-rep coordinates
$(theta_1, theta_2, tau)$ is:

1. fit chords to the target object, fitting $tau$.
2. flow the manifold of chords $bv(c)$ to the exemplar
3. fit skeletal coordinates $(theta_1, theta_2)$ to the exemplar.
4. carry the skeletal coordinates of the exemplar back to the target object.

However, note the constraints which inform correspondence in the slabular case. the spoke ends lie
on the boundary by construction, because the manifold of chords directly implies the boundaries and
all level sets of $tau$. the spokes are near-orthogonal to the surface by construction, due to the
$H^0$ constraint in chord assignment and due to the orthogonalizing nature of chordal CMCF. cmcf
preserves triangulations and vertex indices, so values on the exemplar can be directly resampled on
the target object (or vice versa).

therefore corresondence is entirely driven by step 3, fetting skeletal coordinates
$(theta_1, theta_2)$ on the exemplar. since we can sample data on the chords in either direction,
this is free to incorporate biological features in the closure of the object interior.

== Parameterizing the Exemplar

[TODO] The registration produces a manifold of chords joining corresponding points of the white
matter and pial surfaces, and we take these chords as proxies for cortical columns. Each chord
directly implies one spoke pair of the s-rep: its ends are the spoke tips on the two boundaries, its
midpoint is the skeletal point, and $tau$ runs linearly along it from the white matter surface to
the pial surface. So the boundaries, the skeletal surface, and every level set of $tau$ are already
fixed on the target object before anything is simplified.

[TODO] What remains is to decide which chord sits at each skeletal coordinate $(theta_1, theta_2)$.
The registration and chordal CMCF share one triangulation and never change it, so we can think of
the chords as living over a single triangulated sphere $Sigma$. Every iterate of the flow is another
embedding of the same $Sigma$, and a point of $Sigma$ names the same chord in all of them. The
parameterizing map then reduces to a map $phi$ from the sphere of coordinates $(theta_1, theta_2)$
to $Sigma$, and the s-rep at $(theta_1, theta_2, tau)$ is the point at depth $tau$ along the
original chord at $phi(theta_1, theta_2)$.

== Carrying the Parameterization to the Target

[TODO] We split $phi$ into two steps. The first parameterizes the exemplar: chordal CMCF carries the
manifold of chords to a quasi-ellipsoidal annulus, and we fit an ellipsoid to it and lay the
coordinates $(theta_1, theta_2)$ over it by the frame convention of @sec:frame. This gives every
chord of the exemplar a skeletal coordinate. The second carries that parameterization back to the
target object. Chordal CMCF moves the chords but never changes the triangulation, so its inverse is
known exactly: a sample $(theta_1, theta_2)$ falls in some triangle of the exemplar, and the same
triangle with the same barycentric weights locates the chord on the target object. We therefore
evaluate the inverse by resampling the original chords, with no intermediate iterate of the flow and
no deformation to fit or interpolate.

[TODO] All of the correspondence across the population is formed in the first step; the second only
transports it, exactly, onto the chords that the registration already placed. Here we take the
parameterization of the exemplar implied by chordal CMCF itself. The flow is conformal in $RR^6$ and
quasi-conformal on each boundary surface @kazhdan2012, so it preserves the local arrangement of the
cortical sheet, which has some biological motivation; but it does not use any biological features.
In principle the first step could be replaced by a remapping over the exemplar that does.

[TODO] Consider any other way to carry the parameterization back, for example a diffeomorphism
fitted from the exemplar to the target object, as the slabular s-rep does with LDDMM. On the
boundaries, the best such a map can do is send each chord of the exemplar to the same chord of the
target object, which the triangulation already does exactly; in practice it does so only up to its
fitting error (@sec:alternatives). In the interior, a deformation of space bends the straight chords
of the exemplar into curves that in general leave the original chords, so interior points no longer
sit at depth $tau$ along the columns. A deformation of $RR^6$ can match chords directly, but it
moves only chords; a single point in the gray matter has no image under it at all.

[TODO] Therefore another map can only reproduce the inverse or make the fit worse, and it makes the
fit worse precisely by departing from the columns that the registration established. Every choice
that forms correspondence belongs in the parameterization of the exemplar instead. There, a
remapping may draw on biological features sampled along the chords, such as diffusion or functional
MRI: the chords carry features from the target object to the exemplar exactly as they carry
coordinates back, and whatever correspondence the remapping forms is then carried back without
disturbing the columns.

== Resampling <sec:resampling>

[TODO] The s-rep of each target object is sampled at a fixed set of skeletal coordinates
$(theta_1, theta_2)$ shared by every object in the population, so that a given sample names the same
place in every object. Any set of samples will do, so long as every object uses the same one. One
could take a latitude-longitude grid, for example, but then the density of the grid over the cortex
becomes a concern, since chordal CMCF compresses some regions of the cortex more than others. For
the qualitative demonstration here we sidestep this by choosing one case of the cohort as a
template: the skeletal coordinates of its chords are the samples, and every other case is resampled
at them.

[TODO] To locate the samples, we normalize the exemplar by its fitted ellipsoid, so that each chord
of the exemplar has a direction on the unit sphere and the chords together form a triangulated
sphere. Each sample is a direction on that sphere, and so it falls in one triangle with some
barycentric weights. The same triangle and weights applied to the original chords give the resampled
chord on the target object, and from it the spoke tips, the skeletal point, and the interior points
at each depth $tau$. No intermediate iterate of the flow enters, and nothing is fitted.

[TODO] The resampled chords are straight and have their original length, and their ends lie exactly
on the white matter surface and on the registered pial surface, since a barycentric combination of
the corners of a triangle lies on that triangle. So interior points stay inside the gray matter
wherever the chords do: on the test subject, at most 0.2% of points at $tau = 0.25, 0.5, 0.75$ lie
more than 0.5 mm outside the gray matter.

#figure(
  rect(width: 100%, height: 8em)[TODO: resampled s-rep on the original object: a coronal slice with
    skeletal points, spokes and depth layers $tau = 0, 0.25, 0.5, 0.75, 1$.],
  caption: [The s-rep resampled onto the original object.],
) <fig:resampled>

= Deformation-based parameterizing maps <sec:alternatives>

// Before reaching the argument of @sec:dof, we built and evaluated several parameterizing maps that
// deform space from the last iterate of chordal CMCF back to the original object, in the manner of the
// slabular backward flow. We summarize them here because they motivated the decision, and because some
// of their findings carry over.

// == Evaluation
//
// Chordal CMCF keeps its triangulation, so chord $i$ of every iterate corresponds to chord $i$ of the
// original. A parameterizing map can therefore be scored per chord against the truth: the distance of
// each end from its true position, the chord length error, and the angle between the mapped and true
// chords. All results are on one OASIS-4 subject (Koenig et al., 2020), decimated to 19,775 chords.

== Fitted LDDMM

// The first alternatives were dense LDDMM registrations fitted with Deformetrica's shooting and our
// extended varifold attachment (Durrleman et al., 2014). The momenta minimized the attachment to the
// target plus the kinetic energy, starting from zero, by L-BFGS-B. Each chord carried its two original
// features $(H^0(u), H^0(v))$ unchanged.
//
// - *A staged registration in $RR^6$*, one per consecutive pair of CMCF iterates in reverse, each
//   starting from the previous result, reproduced the original chords to 0.06 / 0.31 mm (white end,
//   p50 / p95) in about 30 minutes. I needed the extended varifold in $RR^6$, where a surface has no
//   normal: we replaced the normal by the tangent 2-vector $a and b$ of each face, and
//   $(n_x dot n_y)^2$ by $(t_x dot t_y)^2 = cos^2 omega_1 cos^2 omega_2$, with $omega_1, omega_2$ the
//   principal angles between the planes. This reduces exactly to the normal kernel in $RR^3$.
// - *A staged registration in $RR^3$*, one deformation acting on both surfaces, lost the coupling
//   between the two ends of each chord: 37% of chords ended more than $10 degree$ from their true
//   direction. Gray-matter points carried along with it drifted toward the pial surface, and up to
//   27.5% left the gray matter, because the 5 mm deformation kernel is wider than the cortex is thick.

== Kernel-interpolated extension

// Chordal CMCF already gives the exact displacement of every vertex between consecutive iterates, so
// no fit is needed. Each stage of this map interpolated the reversed displacements $Delta$ with a
// Gaussian kernel in $RR^3$,
// $
//   (K(x, x) + lambda I) a = Delta, quad v(p) = sum_j K(p, x_j) a_j,
// $
// and moved every carried point by one explicit step $p <- p + v(p)$. With $lambda > 0$ this is the
// closed-form one-step LDDMM fit with a point-correspondence data term. With the CMCF steps capped at
// 1 mm (@sec:schedule) it never folded, matched vertices to 0.46 / 1.29 mm and ran in about 20
// seconds. Interior points, however, ended at a depth $s approx tau + 0.07$ to $0.1$ along the true
// chord, and about 1% left the gray matter.
//
// The drift was not a defect that more care would remove. It depended on the path: along the CMCF path
// the drift was $+0.07$, and along a straight path in $RR^6$ between the same endpoints it was
// $+0.007$, although the CMCF path is the shorter of the two in the kernel's metric. It also tracked
// how densely CMCF packs the vertices at the last iterate ($r = -0.22$), not the local curvature. A
// map that deforms space defines interior depth differently for every path, whereas the chord defines
// it once.

== Comparison and decision

// #figure(
//   kind: table,
//   ```md
//   | Parameterizing map           | Space | Surface error p50 / p95 (mm) | Chord angle p50 / p95 (deg) | Interior points                    | Time   |
//   |------------------------------|-------|------------------------------|-----------------------------|------------------------------------|--------|
//   | single fitted registration   | R6    | 36.7 / 71.4                  | 80.7 / 149.7                | cannot carry                       | --     |
//   | staged fitted LDDMM          | R6    | 0.06 / 0.31                  | 0.35 / 2.26                 | cannot carry                       | 30 min |
//   | staged fitted LDDMM          | R3    | 0.65 / 2.02                  | 7.73 / 44.5                 | drift; up to 27.5% leave           | 35 min |
//   | kernel interpolation (Euler) | R3    | 0.46 / 1.29                  | TODO                        | drift +0.07 to 0.1; about 1% leave | 20 s   |
//   | resampling (inverse CMCF)    | --    | 0 (exact)                    | 0                           | on the chord; 0.0-0.2% leave       | TODO   |
//   ```,
//   caption: [Parameterizing maps on the test subject, scored at the original object. Interior points
//     leave the gray matter if they lie more than 0.5 mm inside the white surface or outside the pial
//     surface (the fitted $RR^3$ count used a stricter test).],
// ) <tab:alternatives>
//
// We discarded all of the alternatives:
//
// - the surface samples need no deformation, since resampling is exact, and the fitted maps only
//   reproduce it with error;
// - the $RR^6$ maps cannot carry points of $RR^3$ (@sec:dof), so the extended varifold in $RR^6$
//   served no remaining purpose;
// - the $RR^3$ maps put interior points off the chord, which contradicts @eq:srep;
// - the fitted maps took 20--50 minutes per subject and depended on Deformetrica internals.
//
// // TODO (abstract): the extended varifold in R6 (the 2-vector kernel) is unrelated to the abstract.
// // TODO: say how much of this to keep. The 2-vector kernel is a tidy generalization; it may deserve an appendix even
// // though nothing uses it.

= Experimental Parameters

// *Parameters.* The registration now uses a deformation kernel of 4.0 mm (2.75 mm in the prior
// report), a data kernel of 5.0 mm (4.0 mm), noise standard deviation 1.0 (8.5), 11 time points with
// RK2 (5), and a frozen template and control points. The surfaces are decimated by 90% (50%).

// TODO: give the reasons for the parameter changes, or drop the ones that are not worth reporting. Also mention the
// restored upstream Varifold, which matters for the baseline comparisons of @sec:next.

= Conclusion <sec:conclusion>

// The complete procedure is now:
//
// - compute $H^0$ on the white matter and pial surfaces;
// - register the surfaces with the $H^0$-augmented varifold attachment to obtain chords;
// - simplify the chords by chordal CMCF, with steps capped in millimeters, until the chord surface is
//   ellipsoidal;
// - fit the ellipsoid and assign $(theta_1, theta_2)$ by the frame convention and a population
//   sampling;
// - parameterize the original object by resampling the original chords at the samples, and place
//   interior points at depth $tau$ along them.

// TODO: closing paragraph: the parameterizing map reduces to resampling (the inverse of chordal CMCF), the
// correspondence claim rests on (theta_1, theta_2), and the column quality on the registration.
