# Directional Two-Site DMRG Sweeps

**Status:** implemented finite-chain ground-state run for immediate host or
single-device packed CUDA MPS and environment storage.

In the resident CUDA path, MPS sites, cached environments, two-site centers,
Krylov vectors, R/A/B/C intermediates, charge-sector matrices and selected
factors remain in CUDA storage across bonds and sweeps. MPO coefficient
blocks remain immediately host-readable and are compiled into the sparse
effective-Hamiltonian plan. The host receives the compact spectrum for
global selection and returns the selected diagonal bond diagnostic.

For bitwise replay of a sweep, start from identical MPS and MPO data and fix
the contraction provider, local Krylov reductions, truncation method and SVD driver. A
provider-dependent change near a truncation cutoff can change which states
survive and therefore the next bond problem. [Bitwise reproducibility](../architecture/reproducibility.md)

The first sweep API combines the existing finite-chain components without
introducing a new tensor representation:

```cpp
TwoSiteDmrgOptions<double> options;
options.local_solver.matvec_iterations = 4;
options.truncation.maximum_retained_extent = 256;
options.truncation.maximum_discarded_weight = 1.0e-10;

auto steps = sweep_two_site_dmrg(
    mps,
    mpo,
    environments,
    MpsSweepDirection::left_to_right,
    options);
```

The default [cluster rule](../tensor/operations.md#svd-truncation-and-degenerate-clusters)
can retain more than 256 states in this example. The bond uses the actual
selected multiplicities. `options.truncation.clusters.mode` controls the cut.
Use `linalg::ClusterMode::Split` for an exact extent limit when a nonempty
bond is essential. `Drop` can remove the entire leading cluster.

Every Krylov vector, effective-Hamiltonian operand, split factor, and installed
site remains a symmetry-aware `BlockTensor`; its boundary spaces and stored
block keys determine the contraction and decomposition worklists.

For repeated alternating sweeps:

```cpp
TwoSiteDmrgRunOptions<double> run_options;
run_options.maximum_sweeps = 10;
run_options.energy_tolerance = 1.0e-10;
run_options.bond_options = options;

auto result = run_two_site_dmrg(mps, mpo, environments, run_options);
```

One run-level sweep is one complete directional traversal. Directions alternate
from `initial_direction`, which defaults to left-to-right.

On the host, the scalar type must support both the real tridiagonal
eigensolver for [local Lanczos](../krylov/algorithms.md#dmrg-fixed-step-lanczos)
and the [sector SVD](two_site_splitting.md). With the corresponding MPLAPACK
kernels, this includes `float80`, `float128`, `mpreal` and their complex
counterparts. Complex `float80` needs the complex binary80 SVD.

## Choosing the bond truncation

`TwoSiteDmrgOptions::truncation_method` controls the split after the local
Lanczos solve. Both methods use the same global Schmidt-state selection,
including minimum and maximum extents and the rule for clusters at the cut.
`TwoSiteDmrgStepResult::truncation_method` records which method supplied the
installed sites.

| `DmrgTruncationMethod` | Behavior |
| --- | --- |
| `Automatic` (default) | Use SVD on the host. On a CUDA center, try the density matrix when the bond can discard enough weight. An explicit `svd_driver` selects SVD. |
| `Svd` | Use direct SVD on every bond. Choose this for an accurate entanglement spectrum or a very small truncation error. |
| `Eigensolver` | Use the [directional density matrix](two_site_splitting.md#directional-density-projection) on the host or CUDA, regardless of weight. Combining this with `svd_driver` is an error. |

The automatic threshold is `4096 * numeric_limits<Real>::epsilon(p)`, about
`9.095e-13` in fp64 and `4.883e-4` in fp32. The threshold uses the center's
working precision. The decision is local to each bond update.

1. Use direct SVD if no cut is possible, or if
   `truncation.maximum_discarded_weight` is below the threshold and the rank
   cap cannot bind. The available rank is the sum of the smaller dimensions
   of the paired charge sectors.
2. With only extent limits or with a requested weight below the threshold,
   check whether the cap covers the old bond and the cluster mode is
   `Keep` or `Split`. The old center then fits the cap, so the best
   approximation at the cap is at least as accurate as a multiple of the
   old center. A smaller rank selected under a weight budget meets that
   budget. Use SVD directly when four times the squared [Lanczos distance
   bound](../krylov/algorithms.md#dmrg-fixed-step-lanczos) lies below the
   threshold. The factor of four leaves room for rounding.
3. Otherwise diagonalize and select states. Accept the projection if **either**
   the requested maximum discarded weight **or** the selected relative
   discarded weight reaches the threshold. For example, an fp64 budget of
   `1e-12` qualifies even if the actual tail is smaller. With just a rank cap,
   the measured tail decides.
4. If neither condition holds, release the eigensystems and repeat the split
   by SVD on the original center. Only the accepted split changes the MPS.
   Use `Svd` to avoid a second solve with very small singular-value or
   normalized squared singular-value cutoffs.

The reported weight sums the discarded squared singular values of the
accepted spectrum and divides by its total squared norm. A density matrix
squares the condition number. In a 40-site fp64 Heisenberg comparison at a
`1e-12` budget, the smallest kept singular value differed by up to 0.065%
from direct SVD of the same center. Other centers can have larger errors.
Nearly tied charges can exchange places at the cut. A zero density tail can
hide a nonzero Schmidt value, so only a density split retaining all paired
states certifies the terminal energy for convergence.

`TwoSiteDmrgOptions::svd_driver` selects the exact SVD for each charge
sector. Leaving it empty selects `linalg::SvdDriver::DivideAndConquer`
on host fp32, fp64 and binary128 centers, real or complex. Host binary80,
MPFR/MPC and CUDA centers use `linalg::SvdDriver::Default`. Set the field
to `Default` explicitly to use `gesvd` on the host. DMRG rejects Jacobi
and explicit divide and conquer on unsupported centers.

For both automatic and explicit divide and conquer, the
[host block SVD](../symmetry/block_tensor.md#9-block-svd-decomposition-selection-and-materialization)
uses `gesvd` directly for any sector whose `gesdd` workspace exceeds
the LAPACK integer range. It also retries a nonconverged `gesdd`
sector once with `gesvd`. Selection ranks the combined spectrum across
all charges.

For runtime precision, supply the same finite `Precision p` to the
[MPS and MPO builders](models.md#working-precision). The cache takes its
boundary precisions from the end sites. Each bond takes its working precision
from the two-site center. The local solve, sector split, installed sites and
refreshed environments keep that precision.

```cpp
auto const p = Precision::bits(256);
auto mps = models::make_neel_product_mps<mpreal>(4, local, p);
auto const mpo = models::make_spin_half_heisenberg_mpo<mpreal>(4, local, p);
MpoEnvironmentCache environments(mps, mpo, 0, 0);
TwoSiteDmrgRunOptions<mpreal> options;
options.maximum_sweeps = 12;
auto result = run_two_site_dmrg(mps, mpo, environments, options);
```

The optional final storage-policy tag selects the representation and block
execution policy of the transient two-site center and all Krylov vectors:

```cpp
auto result = run_two_site_dmrg(
    mps,
    mpo,
    environments,
    run_options,
    ParallelPackedCompleteBlockStorage<>{});
```

This does not change the persistent MPS or MPO storage. With an active
`TbbScheduler`, independent center-output blocks execute through synchronous
lightweight task batches, while every contribution to one output block remains
serial within its batch item. Without a scheduler, a batch runs on the caller
and [warns once per process](../async/schedulers.md#lightweight-task-batches)
for batches with more than one item. The environment cache selects its own
block execution policy within the MPS memory domain.
`ParallelPackedCompleteBlockStorage<CudaStorage>` selects a packed CUDA center
and CUDA Krylov vectors. A CUDA-resident run also uses packed CUDA policies for
the persistent MPS and environment cache; storage domains are never changed
implicitly by the center policy.

## Performance Measurements

Performance instrumentation is opt-in and separate from the mathematical run
result. The coarse collector records inclusive host wall durations for the run,
each sweep and bond update, center construction, the local eigensolver,
block SVD, density eigensolver, state selection, factor materialization,
environment update and each application of the effective Hamiltonian.

```cpp
TwoSiteDmrgPerformanceMeasurements measurements;

auto result = run_two_site_dmrg(
    mps,
    mpo,
    environments,
    run_options,
    measurements,
    ParallelPackedCompleteBlockStorage<>{});
```

`DetailedTwoSiteDmrgPerformanceMeasurements` additionally times Krylov vector
allocation, update, and reduction calls and retains item timing for every
per-charge factorization batch. A density attempt followed by an SVD records
both solves, two selections and one factor materialization. Ordinary
overloads instantiate
`performance::NoMeasurements`; optimized builds contain no profiling branch,
clock read, counter, or measurement state on that path.

Parent and child phase durations are inclusive and must not be added together.
For CUDA work that returns before device completion, a host timer includes
submission and any waits within that phase. It cannot isolate device execution.
The fine Krylov events intentionally perform clock reads around individual
vector primitives and therefore belong only to detailed attribution runs. The
generic measurement levels, batch fields, and overhead contract are in
[Performance Measurements](../development/performance_measurements.md).

## One Bond Step

`optimize_two_site_dmrg_bond()` optimizes adjacent sites `i` and `i+1`.
In [codomain-first coordinates](../symmetry/conventions.md), the first site's
right input is the second site's left output. The single operation
`contract_adjacent<1>(site_i, site_i_plus_1)` yields the canonical center
`C[l,p,q; r] = Σₘ site_i[l,p; m] site_i_plus_1[m,q; r]`.

1. Contract the two current MPS sites over their shared bond directly in the
   selected local leaf memory domain. A complete policy allocates every
   symmetry-legal center block and zeros blocks without a contribution. A
   sparse center policy is widened once into an explicitly complete sparse key
   set. Per-block async and generalized-diagonal center policies are not
   accepted by this synchronous solver.
2. Obtain `left[i]` and `right[i+2]` from the attached
   `MpoEnvironmentCache`. If their leaf memory domain differs from the center,
   materialize owned packed sparse copies in the center domain.
3. Compile a fixed-center `TwoSiteEffectiveHamiltonian` from those
   environments and the two MPO sites. This also prepares the R/A/B/C
   grouping, output order, and reusable intermediate workspace. Same-domain
   environments remain zero-copy identity views. Transferred environments are
   owned by the effective-Hamiltonian object for the complete local solve.
4. Perform the configured fixed number of three-term Lanczos steps and use the
   smallest Ritz vector of that local projection.
5. Select states globally across charges using the chosen bond truncation method.
6. Preserve the existing internal-bond label and install the directional MPS
   split with `FiniteMps::replace_pair()`.
7. Rebuild the environment immediately beyond the completed site.

The default is four effective-Hamiltonian applications per bond. The local
solver does not test Ritz convergence, perform a restart, or fully
reorthogonalize the basis. It exits early only for an exact numerical
invariant-subspace breakdown or when the local vector-space dimension is less
than four. The resulting approximate Ritz vector is installed and the sweep
continues so that the environments, rather than one stale local problem, are
converged. Invalid solver or truncation options and failed factor materialization
leave the MPS unchanged.

The complete local key structure is essential for optimization. A sparse MPS
may omit a numerically zero site block even though the Hamiltonian couples its
current center into the corresponding legal two-site block. Restricting Krylov
to the contraction's initially stored keys would reject that valid coupling or
solve the wrong local problem.

The cache must be attached to the exact MPS and MPO objects passed to the
step, not merely owners of the same types. This prevents a compound operation
from solving with environments belonging to another chain instance.

## Direction And Cache State

For a left-to-right step, singular values are absorbed into site `i+1`. Site
`i` is left as the selected isometry, and the step rebuilds `left[i+1]` from
the still-valid `left[i]`:

```text
active pair:       i, i+1
reused inputs:     left[i], right[i+2]
completed site:    i
refreshed entry:   left[i+1]
next pair:         i+1, i+2
```

For a right-to-left step, singular values are absorbed into site `i`. Site
`i+1` is the selected isometry, and the step rebuilds `right[i+1]` from the
still-valid `right[i+2]`:

```text
active pair:       i, i+1
reused inputs:     left[i], right[i+2]
completed site:    i+1
refreshed entry:   right[i+1]
next pair:         i-1, i
```

The revision cache invalidates the other entries affected by pair replacement.
They remain absent until a later step requires them.

## Results

Each `TwoSiteDmrgStepResult` records:

- the left site index and sweep direction;
- the lowest local Ritz value before truncation;
- its three-term-recurrence Ritz residual estimate;
- Lanczos projection-step and matrix-vector counts;
- the accepted method, selected diagonal Schmidt tensor and truncation statistics.

`local_energy` is deliberately not called the installed-state energy. Bond
truncation changes the optimized center and can raise its expectation value.
The run controller does not perform a second effective-Hamiltonian apply to
measure that post-truncation value.

## Full Traversal

`sweep_two_site_dmrg()` visits every bond exactly once:

```text
left_to_right:  0, 1, ..., L-2
right_to_left:  L-2, ..., 1, 0
```

It returns step results in visitation order. Environments are built lazily;
the caller does not need to call `build_all()` before a sweep. Repeated sweeps
reuse the two chain-boundary entries and the directional entries retained or
refreshed by preceding steps.

## Alternating Run And Convergence

`run_two_site_dmrg()` repeatedly calls the directional traversal and retains a
compact `TwoSiteDmrgSweepSummary` rather than all installed bond spectra. Each
summary records:

- the sweep index and direction;
- the terminal local Ritz energy and terminal discarded weight;
- whether that terminal energy is the installed global-state energy;
- its change from the preceding valid terminal energy;
- maximum discarded weight, retained bond dimension, and residual bound;
- total local iteration and effective-Hamiltonian application counts.

At the terminal pair, the active bond lies next to a one-dimensional chain
boundary. The optimized center is considered unchanged after zero discarded
weight in a direct SVD or after retaining every paired state in a density
split. Under the mixed-canonical sweep invariant, the terminal
local Ritz value is therefore also the installed whole-chain expectation
value. Only such energies participate in convergence. Any other terminal
split clears the preceding comparison state, so even a large energy tolerance
cannot report convergence from provisional local values.

Convergence compares consecutive valid terminal energies with

```text
abs(E_n - E_(n-1)) <= tolerance * max(1, abs(E_n), abs(E_(n-1)))
```

A zero configured tolerance selects `100 * numeric_limits<Real>::epsilon(p)`
at the terminal energy's precision. A positive tolerance can have any
precision. The comparison uses its stored value rounded to `p`.
At least two valid terminal energies are therefore required. Reaching
`maximum_sweeps` without satisfying the criterion returns normally with
`converged == false`.

The input MPS must be canonical for `initial_direction`. A normalized rank-one
product MPS is canonical from both directions; in particular,
`models::make_neel_product_mps()` satisfies this precondition. Each directional
split preserves the mixed-canonical state needed by the next update.

The registered `spin_half_heisenberg_dmrg_example` exercises this path on the
length-four open chain. Without truncation it reaches the exact energy
`-(3 + 2 sqrt(3))/4` while preserving U(1) block structure.
MPLAPACK-enabled builds also register real and complex `uni20::float128` runs
through the same BlockTensor contraction, fixed-step Lanczos, block-SVD, and
materialization path. Their analytic energy check uses a decimal reference and
tolerance beyond double precision, so this is execution coverage rather than
only a template-instantiation probe.

The first larger CPU scaling measurements, the exact block-level parallel
boundary, and cross-library orientation points are recorded in
[DMRG Performance Baselines](dmrg_performance_baselines.md). The current
effective-Hamiltonian plan schedules estimated-expensive output groups first.
Per-charge solves run as lightweight batch items in estimated cost order.
The density path also batches projections of the selected basis.

## Current Limits

This checkpoint is synchronous and supports immediate host or single-device
packed CUDA MPS and environment blocks. It requires `BlockSpace` MPS bonds,
`LocalSpace` MPO auxiliaries, bosonic Abelian symmetry and the current
sparse MPO effective-Hamiltonian planner. The CUDA sector split supports
`float`, `double` and their complex counterparts. The CUDA Heisenberg
example runs real fp64.

It does not yet provide energy or variance measurement after truncation,
generic canonicalization of an arbitrary initial MPS, adaptive local-work
schedules, noise or subspace expansion, excited-state projection, per-bond
truncation policies, async block solves, multi-device CUDA, MPI, or
checkpoint/restart.
Those are separate layers over the verified directional state transition.
Legal center keys are initially found by scanning the Cartesian product of
key-bearing factors; a charge-indexed planner can replace that structural setup
when large sector counts make it material.
