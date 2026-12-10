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

== The s-rep as a function of the chords

[MUST rework this. i like the precision of introducing phi and sigma but i don't like those names
and i don't like this phrasing.]

[for this venue, i think it is reasonable to hand-wave away the exact details of

// Let $Sigma$ be the triangulated sphere given by the mesh connectivity $F$, which the registration
// and chordal CMCF share and never change. The registration gives the original chords as a
// piecewise-linear map
// $ c^0 : Sigma -> RR^6, quad c^0(p) = (u(p), v(p)), $
// where $u$ lies on the white matter surface and $v$ on the corresponding point of the pial surface.
// Each iterate $k$ of chordal CMCF is another piecewise-linear map $c^k : Sigma -> RR^6$ on the same
// triangulation, so a point $p in Sigma$ names the same material chord in every iterate.
//
// The annular s-rep at skeletal coordinate $theta = (theta_1, theta_2) in S^2$ is built from one
// chord. Write $phi : S^2 -> Sigma$ for the parameterization that assigns a chord to each skeletal
// coordinate, and $(u(theta), v(theta)) = c^0(phi(theta))$.

== Chordal CMCF determines $phi$

[we use phi, but one could imagine some remapping over the exemplar ellipsoid. the important thing
that i like is this idea of framing the flow as a sort of mapping from the exemplar and all the
correspondence can be derived from the exemplar. we just choose to take the parameterization implied
by cmcf because it has nice quasiconformal (or, in r6, conformal) properties that make some
biological sense: but in principle one would want to investigate options that map biological
features from the target to the exemplar, and then make correspondence there incorporating those
features]

// The simplifying map supplies $phi$. The last iterate $c^K$ of chordal CMCF is approximately an
// ellipsoid in $RR^6$,
// $ c^K (p) approx mu + A d(p), quad A in RR^(6 times 3), quad norm(d(p)) = 1, $ <eq:ellipsoid>
// and the fit assigns each point of $Sigma$ a direction $d(p) in S^2$.
//
// The parameterization is the inverse,
// $ phi = d^(-1) compose R^T compose "sph"^(-1). $ <eq:phi>
//
// Because $c^K$ and $c^0$ share the triangulation, $d^(-1)$ is evaluated exactly: the direction of a
// sample lies in some face $f$ of the sphere mesh $(d_i, F)$ with barycentric weights $beta$, and
// $ c^0(phi(theta)) = sum_(k=1)^3 beta_k c^0_(F_(f k)). $ <eq:resample>
// The parameterizing map is therefore exactly the inverse of chordal CMCF, evaluated by resampling. No
// intermediate iterate is needed, and nothing is fitted, interpolated or shot.

== What another parameterizing map could add

[i like the broad structure of this, but it references details that i'd like to remove or simplify.
(or that i have already removed above). if we can frame things such that there is the distinction
between 'parameterizing the exemplar' and 'carry that parameterization back to the object', it is
clear that we might want to change the first in principle, but we'd never want to choose anything
but the inverse to carry it back.]

// Consider any other parameterizing map $Psi$, such as a diffeomorphism fitted from the last iterate
// to the original object. It can only reproduce \@eq:resample or depart from it.
//
// - *Surface samples.* For $Psi$ to be correct it must carry each vertex $c^K_i$ to $c^0_i$, which the
//   triangulation already does. At best $Psi(c^K (phi(theta)))$ equals \@eq:resample up to
//   interpolation inside a face; in practice it differs by the fitting error of $Psi$
//   (@sec:alternatives).
// - *Interior points.* A diffeomorphism of $RR^3$ maps the straight chord of the last iterate to a
//   curve that is in general not the straight chord of the original object. Any departure contradicts
//   \@eq:srep: the skeletal point would no longer be collinear with the chord, and depth would no
//   longer be measured along the column.
// - *Diffeomorphisms of $RR^6$.* A diffeomorphism of $RR^6$ is generated by momenta on points of
//   $RR^6$ and moves only points of $RR^6$, that is, chords. A single point of $RR^3$, such as a
//   gray-matter point, a landmark or a label location, has no image under it. The only objects it can
//   carry are chords, and the triangulation already corresponds those exactly.
//
// So every degree of freedom that such a map has beyond $phi$ is a freedom to violate the
// construction.

== Physical meaning <sec:meaning>

[as before, i like the broad structure but it touches too many details for this venue]

// Each ingredient of \@eq:srep has an anatomical reading, and each is determined by one stage of the
// pipeline.
//
// - *The chord* $c^0(p)$ approximates a cortical column: its ends are where the column meets the white
//   matter and the pia, and its length is the t-link thickness. It is set by the registration, the
//   only stage that sees both surfaces and their curvature features $H^0$ together.
// - *The depth* $tau$ is the fractional cortical depth along the column, and $hat(tau) = T tau$ the
//   absolute depth. It is linear along the chord by definition. A remapping $gamma(tau)$ for Bok's
//   equivolume principle @younes2024 would act on $tau$ alone.
// - *The skeletal coordinates* $(theta_1, theta_2)$ identify the column: its tangential position over
//   the cortical sheet. They are set by chordal CMCF and the ellipsoid frame. They are where the claim
//   of correspondence across a population lies.
//
// The two concerns are therefore decoupled. The quality of the columns (orientation, thickness,
// staying inside the gray matter) rests on the registration alone. The quality of correspondence
// across subjects rests on the conformal parameterization by CMCF and on the frame convention.

= Skeletal Coordinates and Correspondence <sec:theta>

== Frame convention <sec:frame>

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

= Evaluating the Inverse by Resampling <sec:evaluation>

== Resampling <sec:resampling>

// The s-rep of a subject is computed as follows, for a set of samples $theta_j$ shared by all
// subjects:
//
// + fit @eq:ellipsoid to the last iterate $c^K$, which gives a direction $d_i$ for every chord;
// + for each sample, locate the direction $R^T "sph"^(-1)(theta_j)$ on the sphere mesh $(d_i, F)$ as a
//   face and barycentric weights (a radial projection, in the normalized coordinates of the
//   ellipsoid);
// + resample the original chords with those weights, @eq:resample;
// + build the skeletal point, spokes and interior points by @eq:srep.
//
// The resampled chords have their true length, end exactly on the original triangulated surfaces, and
// are straight, so points at depth $tau$ stay inside the gray matter as often as the chords themselves
// do. On the test subject, 0.0%, 0.2% and 0.1% of points at $tau = 0.25, 0.5, 0.75$ lie more than 0.5
// mm outside the gray matter.
//
// #figure(
//   rect(width: 100%, height: 8em)[TODO: resampled s-rep on the original object: a coronal slice with
//     skeletal points, spokes and depth layers $tau = 0, 0.25, 0.5, 0.75, 1$.],
//   caption: [The s-rep resampled onto the original object.],
// ) <fig:resampled>

== Deformation-based parameterizing maps <sec:alternatives>

// Before reaching the argument of @sec:dof, we built and evaluated several parameterizing maps that
// deform space from the last iterate of chordal CMCF back to the original object, in the manner of the
// slabular backward flow. We summarize them here because they motivated the decision, and because some
// of their findings carry over.

=== Evaluation

// Chordal CMCF keeps its triangulation, so chord $i$ of every iterate corresponds to chord $i$ of the
// original. A parameterizing map can therefore be scored per chord against the truth: the distance of
// each end from its true position, the chord length error, and the angle between the mapped and true
// chords. All results are on one OASIS-4 subject (Koenig et al., 2020), decimated to 19,775 chords.

=== Fitted LDDMM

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

=== Kernel-interpolated map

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

=== Comparison and decision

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

= Limitations and Next Steps <sec:next>

== Chord quality <sec:chord-quality>

// The s-rep's interior is now the chords, so their quality is the main limitation. On the test subject
// the registered chords are 60% longer than the distance to the nearest pial point and lean
// $46 degree$ from the white surface normal: the registration slides correspondence along the
// surfaces. Neighboring chords differ by $29 degree$ (median), and 3.9% of chords leave the gray
// matter somewhere between their ends. Chordal CMCF smooths the chords (neighbor spread $1.3 degree$
// at the ellipsoid), but that regularity belongs to the simplified object, not the original. Improving
// the columns is a registration problem.
//
// #figure(
//   kind: table,
//   ```md
//   | Chords at the original object | Length p50 | Angle to white normal p50 / p90 | Neighbor spread p50 / p90 | Leave gray matter |
//   |-------------------------------|------------|---------------------------------|---------------------------|-------------------|
//   | registration                  | 4.67 mm    | 46 / 73 deg                     | 29 / 52 deg               | 3.9%              |
//   | nearest pial point            | 2.90 mm    | 27 / 76 deg                     | 68 / 140 deg              | 5.6%              |
//   ```,
//   caption: [Chords as columns. These chords predate the attachment fixes of @sec:fixes-registration;
//     TODO: rerun on a current registration.],
// ) <tab:chords>

== Other limitations

// // TODO: expand each.
// - *Faceting.* Resampled points are barycentric on the decimated mesh, so their normals deviate from
//   the full-resolution surface as much as the decimated mesh's own do (median $12 degree$).
// - *Segmentation artifacts.* The callosal sulcus contains thin tubes where the imaging does not
//   separate the sulcal banks; CMCF compresses them most.
// - *Single subject.* Every number in this report is from one subject.

== Evaluating correspondence

// TODO: write out the evaluation plan.
// - Population: the ten OASIS-4 subjects in hand; all typical.
// - Labels: atlas labels as a soft target; FastSurfer and SLANT parcellations read at mid-depth (tau = 0.5).
// - Measure: agreement of labels at each frozen (theta_1, theta_2) sample across subjects.
// - Baselines: FreeSurfer spherical registration; the latitude-longitude grid against the template sampling.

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
