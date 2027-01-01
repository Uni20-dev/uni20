# Krylov Algorithms

This document is the implementation inventory for Uni20's native Krylov
solvers. Keep it synchronized with solver entry points, supported scalar types,
public parameters, default policies, and internal convergence or restart tuning.

LAPACK-style scalar tags are used throughout. Complex scalar spellings follow
the project [Scalar Policy](../tensor/scalar_policy.md):

| tag | scalar type |
| --- | --- |
| `s` | `float` |
| `d` | `double` |
| `c` | `uni20::complex<float>` |
| `z` | `uni20::complex<double>` |
| `f128` | optional `uni20::float128` |
| `cf128` | optional `uni20::complex<uni20::float128>` |

With `UNI20_ENABLE_FLOAT128=ON` and `UNI20_BACKEND_MPLAPACK=ON`, Uni20 enables the optional MPLAPACK binary128
backend for maintained matrix-free eigensolvers and exponential actions. CMake
prefers a compatible installed MPLAPACK package and otherwise fetches the pinned
3.0.0 release. The shared typed tests include binary80 and MPFR/MPC for
Lanczos when the corresponding real MPLAPACK provider is configured.
The dedicated binary128 targets cover additional stress cases. See
[Krylov Precision Validation](precision_validation.md) for the test-level `f128`
and `cf128` validation matrix.

Dense provider coverage is tracked separately in
[Dense BLAS/LAPACK Wrapper Coverage](../linalg/dense_blas_lapack_coverage.md).

## Linear solves: GMRES and refinement

`gmres_with_info` implements restarted fixed right-preconditioned GMRES, and
`gmres_refine_with_info` adds matrix-free mixed-precision residual refinement.
Both support configured real/complex float32/64/80/128 and MPFR/MPC, independently
of projected LAPACK availability. See [the full operation contract](gmres_refinement.md)
for callback precision, failure/publication rules, and the distinction between
relative residual and backward error.

When no norm callback is supplied, a significantly negative self-product
raises `std::invalid_argument` at both fixed and runtime precision.

GMRES defaults to a restart length of 30, 1000 Arnoldi steps, a relative target
of `sqrt(epsilon)` and zero absolute tolerance. Refinement defaults to ten
corrections and a relative target of working-precision epsilon. Both require a
recomputed true residual for acceptance. Modified Gram-Schmidt performs a second
pass when the first reduces the norm below its pre-orthogonalization value
divided by `sqrt(2)`; a remaining Arnoldi extension at most epsilon times that
original norm is treated as breakdown and checked against the true residual.
Optional original-operator 2-norm, inverse 2-norm and condition estimates provide
backward-error and solution-error estimates, without extra matvecs or changing
the stopping policy. Refinement evaluates its outer diagnostics at residual
precision. Supply inner estimates independently. Tolerances are comparison
limits, so the solver accepts their stored values even at fewer bits.
Operator estimates enter the returned diagnostics and must have at least
the diagnostic precision or be exact. To accept a lower-precision estimate
explicitly, use `assume_exact(estimate).at(p)`. Refinement uses the stored
working solution at residual precision when computing corrections.

## Matrix-Free Boundary

Host scalar calculations use the shared
[`uni20::math` interface](../tensor/scalar_math_design.md) and `uni20::isfinite`.
This keeps ADL and extension-precision handling in core; it does not expand the
projected-solver scalar/backend coverage listed here.

Native Krylov solvers operate through a matrix-free interface. The Krylov layer
does not inspect vector storage and assumes only vector allocation, copy,
`axpy`, scaling, zeroing, norm, inner product, and `matvec` operations. The
problem dimension comes from the operation object and is checked against the
prototype or initial vector.

A backend can supply a scaled `norm(x)` to avoid squaring extreme
magnitudes. Otherwise the solver measures `inner_product(x, x)`. For
fixed-precision types, the solver retries up to twice on a copy scaled
by powers of two. It scales down for a nonfinite square and up for a
finite square with a zero or subnormal real part. Both cases can
occur with a positive definite mass matrix. Terms of opposite signs in
`x* B x` can overflow and sum to NaN, or round in the subnormal range
and leave a zero or negative sum. The solver undoes the scale after
taking the square root. Lanczos and Arnoldi reject nonfinite norms and
zero start norms. The exponential actions return zero for a zero vector.

When the Taylor action needs the initial norm, a nonfinite value raises
`std::invalid_argument`. A nonfinite term or state norm during iteration
instead signals nonconvergence, with or without a norm hook. The default
is to throw `std::runtime_error`. With `throw_on_nonconvergence = false`,
the result has `converged = false` and an infinite `estimated_error`.

Normalization usually takes one reciprocal scaling. If the reciprocal
lies outside the scalar range, two inverse square-root factors bring the
vector to unit scale. A subnormal norm can have very few significant bits,
so the solver measures the rescaled vector again and corrects its length.
Projected exponential actions multiply by the original norm at the end,
so rounding a subnormal start norm can still limit their relative accuracy.
These safeguards cannot recover products lost to overflow or underflow
inside a caller's matrix-vector operation.

Lanczos, Arnoldi, GMRES and exponential actions inherit the replay conditions
of the initial vector, matvec, inner products, norms and projected dense solves.
Run-dependent rounding can change a tolerance comparison and the iteration
count. Fix those operations and the solver parameters to replay an iteration
history. [Bitwise reproducibility](../architecture/reproducibility.md)

Block-vector legs follow the BlockTensor key order, which is
[codomain-first](../symmetry/conventions.md). Krylov basis-vector order is
independent of that choice.

[`BlockTensorVectorOps<Tensor>`](../../src/uni20/krylov/block_tensor_vector.hpp) accepts
an owning [unique-fusion](../symmetry/categories.md#capabilities)
`BlockTensor` with sparse or complete storage. Its constructor fixes the
category, symmetry, codomain, domain, stored-key pattern, scalar type and
storage policy. A borrowed prototype must have the same category.
The dimension counts stored numerical components, so a diagonal block
contributes only its diagonal entries. `allocate_like`
reproduces that block structure, while vector operations remain blockwise and
never form a symmetry-erasing dense projection. An application-specific
operator may compose or derive from this adapter and supply `matvec`.
For refinement, `KrylovVectorSpace` retains a prototype descriptor by value,
separately from the owning work-vector type. `BlockTensorVectorOps::prototype_view`
uses an identity block-tensor view; allocating from it preserves the frozen
structure, storage policy and leaf allocation context. Temporary views are
accepted without borrowing their metadata; the underlying resources must still
outlive the solve. See the [refinement contract](gmres_refinement.md#mixed-precision-refinement).

At entry, `vector_dimension` checks the symmetry, both boundaries (including
labels), and the complete stored-key pattern against the prototype. A matching
dimension alone is insufficient. Workspace allocation and vector arithmetic
require membership in that space. Debug builds recheck these preconditions.

`BlockTensorMatrixFreeOps<Tensor, Operator>` owns an output-first callable
and invokes `operation(output, input)` on members of the frozen space. The
callable may retain immutable Hamiltonian and environment state. It must
overwrite the output while preserving the block structure. Debug builds
check both operands before each apply. In every build, a two-site Hamiltonian
rejects a center whose stored keys are not closed under the operator. The MPO
implementation checks closure when constructing its plan. On each local
application, `copy` checks that the destination stores every block of the
permuted result before writing to the center.

Packed CUDA BlockTensor vectors use the same interface. Allocation preserves
the prototype's CUDA resources; fixed vector updates dispatch per-block CUDA
kernels; and full inner products and norms use cuBLAS over exhaustive raw CUDA
descriptors, synchronizing only the host scalar result. The Krylov algorithm
does not branch on storage. Its small projected tridiagonal eigensystem remains
host-resident and uses the ordinary LAPACK path.

Generalized symmetric paths may additionally use `metric_inner_product(x, y)`.
When it is absent, the current wrapper applies `B*y` into backend-owned scratch
and then calls the ordinary inner product. Generalized Lanczos measures
the start in the metric first. If the metric norm itself is zero or
unrepresentable, it retries on the Euclidean unit vector, with or without
a backend norm hook. The basis and residuals use the metric norm throughout.
For a singular mass matrix, a residual in the null space of `B` has zero
metric norm even if its entries are large. If scaling up the copy produces
a nonfinite product, the solver keeps the last finite square and its scale.

A significantly negative real self-product raises `std::invalid_argument`.
The test follows any subnormal retries. For generalized Lanczos, the sum of
the absolute dot-product terms is at most $\|x\|\,\|Bx\|$. Near a null
direction, cancellation in the application of $B$ can matter more than
rounding in the dot product. Even $y=Bx$ can consist of rounding noise
pointing almost along the null space. Starting with $y$, the solver
estimates the scale of $B$ with up to three normalized products.
It treats a negative square as zero as soon as its magnitude is within

$$
16 n \epsilon \max\left(\|x\|\,\|y\|,\;\|x\|^2 \|Bv\|\right),
\qquad v = y / \|y\|.
$$

If necessary the next direction is $Bv / \|Bv\|$. A zero image leaves
the scale unresolved. Here $n$ is the problem dimension. Extra products
occur only on a negative square. Even a fused metric backend must supply the matching
action of $B$ for this check. If the scale cannot be resolved, the solver
keeps the zero norm. This diagnostic catches many invalid metrics. It
cannot certify definiteness from the directions visited by the solver.

The matrix-free boundary does not remove the local dense projected problem.
Active projected eigensystem and Schur entry points use matrix-level linalg
operations backed by `LapackBackend`; projected exponentials use the same
dispatch layer. The projection uses host `DenseMatrix` storage even when
the application vectors are on a CUDA device.
Hermitian Lanczos requires a real tridiagonal eigensolver. Complex Arnoldi
requires dense complex LAPACK coverage. Exponential actions need dense
coverage for the projected scalar.
The provider routines for these operations are listed in
[Dense BLAS/LAPACK Wrapper Coverage](../linalg/dense_blas_lapack_coverage.md).

## Algorithm Inventory

### Symmetric And Hermitian Lanczos

The native symmetric/Hermitian solver supports real symmetric and complex
Hermitian vector spaces. The Lanczos basis uses the vector-field scalar, while
the projected tridiagonal problem, Ritz values, residual bounds, tolerances, and
spectral-transform metadata use the corresponding real scalar.

All four solvers require `krylov::LanczosScalar<S>`. For a real or complex
vector field this checks `linalg::TridiagonalEigenReal<make_real_t<S>>`.
The real projection uses LAPACK for `float` and `double`, or the corresponding
MPLAPACK component for `float128`, `float80` or `mpreal`. The last two use a
dense symmetric solve on the small projection, even for complex vectors.
They need no complex eigensolver.

Pass the working precision last for MPFR or MPC, for example
`symmetric_lanczos_standard<mpreal>(ops, start, params, p)`. The same
argument applies to restart, transformed and generalized solves. Fixed
types default to their native precision. The solver takes epsilon, default
tolerances and QR workspace precision from `p`. User tolerances may have
any precision. The spectral shift and starting values follow the
[operand precision policy](../tensor/precision_policy.md). Exact values
and values with more bits are rounded to `p`. Fewer bits cause an error.

The caller supplies matrix-free and metric operations that work at `p`,
including scratch allocation. The solver rounds norms and inner products
returned at higher precision to `p` before using them in the recurrence.
For runtime scalars the solver uses `ops.copy(dst, src, p)` when available
to prepare the starting vector. The dense host adapter implements this overload. An
opaque backend using ordinary `copy(dst, src)` must supply the start at
the working precision.

| entry point | `s` | `d` | `c` | `z` | description |
| --- | --- | --- | --- | --- | --- |
| `symmetric_lanczos_standard` | yes | yes | yes | yes | Full-projection Lanczos solve without restart. |
| `symmetric_lanczos_restarted_standard` | yes | yes | yes | yes | Restarted Lanczos in regular standard mode. |
| `symmetric_lanczos_restarted_transformed` | yes | yes | yes | yes | Restarted Lanczos on caller-supplied transformed operator. |
| `symmetric_lanczos_restarted_generalized_transformed` | yes | yes | yes | yes | Restarted generalized path using a `B` metric. |

### DMRG Fixed-Step Lanczos

`tensor_network::dmrg_lanczos_ground_state` is deliberately separate from the
generic convergence-seeking solvers above. A finite-DMRG local problem is an
intermediate optimization problem defined by the current environments. Solving
that local problem to a tight residual while its environments are still poor
wastes work that is better spent advancing the sweep and refreshing those
environments.

The DMRG solver therefore:

- performs at most `DmrgLanczosOptions::matvec_iterations` Hamiltonian
  applications, with a default of four;
- uses the Hermitian three-term recurrence without full reorthogonalization;
- stops early only on numerical breakdown or when the local problem
  dimension is smaller than the requested work;
- solves the resulting small real tridiagonal problem and returns its smallest
  Ritz vector unconditionally;
- reports a residual estimate for diagnostics, not as an acceptance criterion;
- never restarts and does not accept a local convergence tolerance.

The solver stops before normalizing a residual of norm at most
$10\epsilon s$, where $s$ is the largest magnitude of the diagonal and
subdiagonal entries so far. For complex vectors the running scale also
includes the norms of $Hq_j-\beta_{j-1}q_{j-1}$ before removal of the
diagonal term. The breakdown threshold scales with the Hamiltonian even
below unit scale.

At a zero-energy eigenvector the first product can consist entirely of
rounding noise. Later products may reveal the size of the cancelling
terms. After the recurrence a complex solve raises `std::runtime_error`
if any projected diagonal has imaginary part larger in magnitude than
$100\epsilon\max(1,s)$ using the final scale. A one-step solve or an
operator that cancels in every direction may never expose that scale.
The unit floor allows absolute imaginary errors up to $100\epsilon$,
so this diagnostic can miss non-Hermiticity below that threshold.

The result's `initial_span_distance_bound` bounds the distance of the Ritz
vector to the span of the initial vector, divided by the Ritz norm. For
projected coefficients $z_j$, let $c = \sum_{j>0}|z_j|$. Each basis vector
has unit norm, so the correction has norm at most $c$ and the Ritz vector
has norm at least $|z_0|-c$. The bound is $c/(|z_0|-c)$ when $|z_0|>2c$
and one otherwise. This argument needs no orthogonality and no additional
vector reductions. The [bond truncation](../tensor_network/two_site_dmrg_sweeps.md#choosing-the-bond-truncation)
uses the bound to avoid a second factorization on nearly unchanged centers.

The local solver uses the same scalar domain as symmetric Lanczos.
For runtime scalars call `dmrg_lanczos_ground_state<S>(ops, initial, options, p)`.
The [two-site sweep](../tensor_network/two_site_dmrg_sweeps.md) takes
`p` from the center and also needs a sector SVD for its scalar and storage.

This is a fixed-work DMRG policy, not a cheaper general eigensolver. Adaptive
DMRG work schedules may be added later, but they must respond to sweep and
environment progress rather than simply importing the generic Ritz-convergence
contract.

The transformed path supports the following eigenvalue maps:

| transform | projected eigenvalue `theta` maps to physical eigenvalue |
| --- | --- |
| `Regular` | `lambda = theta` |
| `ShiftInvert` | `lambda = sigma + 1 / theta` |
| `Buckling` | `lambda = sigma * theta / (theta - 1)` |
| `Cayley` | `lambda = sigma * (theta + 1) / (theta - 1)` |
| `GeneralizedInverse` | `lambda = theta` |

Only eigenvalues are mapped. Residual bounds, diagnostics and convergence
tests refer to the transformed operator `OP`, including for generalized
problems. A pole raises `std::domain_error`. An out-of-range result raises
`std::overflow_error`. Buckling and Cayley form the ratio first when the
numerator product risks overflow. Shift-invert can add the two terms at
half scale when the reciprocal alone would overflow.

Implicit QR compares the off-diagonal magnitude with
`epsilon * abs(d[i]) + epsilon * abs(d[i+1])`. Near fixed-precision range limits,
a common power of two scales the tridiagonal and the shifts during
the rotations. The returned tridiagonal has its original scale.

### Nonsymmetric Arnoldi

Restarted Arnoldi forms a projected Schur decomposition and reorders its
retained blocks. The real and complex restart paths need `gees` and `trexc`.
The packed binary80 and MPFR/MPC adapters expose dense SVD and nonsymmetric
eigenpairs, but have no Schur reordering kernel. Those precisions can factorize
the host charge sectors in HOTRG. Its restarted transfer eigensolve still
requires a scalar with the projected Schur routines.

| entry point | `s` | `d` | `c` | `z` | description |
| --- | --- | --- | --- | --- | --- |
| `real_nonsymmetric_arnoldi_standard` | yes | yes | n/a | n/a | Full-projection real Arnoldi solve. |
| `real_nonsymmetric_arnoldi_restarted_standard` | yes | yes | n/a | n/a | Restarted real Arnoldi using real Schur data. |
| `complex_nonsymmetric_arnoldi_standard` | n/a | n/a | yes | yes | Complex Arnoldi solve; uses complex Schur restart when restart is needed. |

Real nonsymmetric solves classify selected Ritz values with
`RealNonsymmetricPolicy`. The default policy is `RequireRealEigenpairs`, which
accepts only numerically real selected eigenpairs. Complex-pair handling in real
vector output remains an interface design point; complex arithmetic is the
available path when complex eigenpairs are required.

`classify_ritz_reality(theta)` deduces the complex scalar from the Ritz value;
`extract_complex_arnoldi_ritz(factorization)` deduces it from the factorization.
Both calls allow the real-valued tolerance and scale arguments to be omitted.
When specifying a template argument explicitly, use the complex scalar type.
The threshold is the pair tolerance times the larger of the projected scale
and the Ritz magnitude. A standalone call defaults to the Ritz magnitude.
This keeps a small imaginary pair distinguishable from a real eigenvalue
when the whole spectrum is small.

### Scale of the native eigenproblem

Lanczos and Arnoldi track a running magnitude `S` across restart cycles.
Lanczos uses the largest action norm in the recurrence, diagonal magnitude
or residual norm seen so far. Arnoldi uses the largest magnitude among its
projected coefficients and residual row. Both include retained couplings
in operator units. These estimates reuse the projection without another
matrix-vector product.

A numerical breakdown stops basis growth. Ritz acceptance is a separate
decision using the measured residual. At zero scale an exact zero residual
suffices. For nonzero scale, the floor near a zero Ritz value scales with
`S`, so changing units preserves the test. A positive `breakdown_tolerance`
is relative to `S` during expansion, including below unit scale.

At a restart the retained vectors can converge while the next direction
is still usable. Lanczos checks the compressed residual for cancellation
relative to the larger of its norm and the magnitude of the trailing
coupling. Ritz acceptance still uses `S`. Arnoldi stops if the whole
retained coupling row is zero. Otherwise it tests the norm of the
unweighted residual against `breakdown_tolerance * S`, since that is the
vector it normalizes for expansion.

Arnoldi keeps the residual row even when the next vector would be too small
to normalize. Its bound is the magnitude of that row applied to a normalized
projected eigenvector. Immediately after Schur compression the row can have
several nonzero entries. After expansion only the last coefficient contributes.

### Krylov Exponential Actions

Matrix-free exponential actions approximate `exp(t A) v` without exposing
application-space vector storage. They are not ARPACK replacement routines, but
they reuse the same opaque vector-operation boundary and local dense projected
matrix infrastructure.

| entry point | `s` | `d` | `c` | `z` | description |
| --- | --- | --- | --- | --- | --- |
| `hermitian_krylov_exponential_action` | yes | yes | yes | yes | Lanczos approximation `||v|| V_m exp(t T_m) e_1`, with optional adaptive relative tolerance for unitary/nonexpansive actions. |
| `nonsymmetric_krylov_exponential_action` | yes | yes | yes | yes | Fixed-subspace Arnoldi approximation `||v|| V_m exp(t H_m) e_1`. |
| `taylor_exponential_action` | yes | yes | yes | yes | Validation-oriented scaled Taylor action using a caller-supplied operator norm bound. |

The projected exponential invokes `matrix_exponential_op` through the linalg
dispatcher. Its current selected implementation is the CPU dense
scaling-and-squaring Padé kernel, with direct trigonometric paths for exactly
real 2x2 and 3x3 skew-symmetric scaled matrices (the 3x3 rotation angle must
be representable). See the
[dense exponential contract](../linalg/dense_operation_contracts.md#matrix-exponential)
for the large-norm accuracy limits of the general path. It accepts real multipliers and complex
multipliers; a real projected matrix with a complex multiplier promotes to a
complex projected exponential. The Taylor action is an independent
reference/emergency path, not an automatic fallback from Lanczos or Arnoldi. It
uses scaled Taylor series steps with a geometric tail estimate and an explicit
caller-supplied bound for `||A||`. Taylor scaling-step selection and
tail-error amplification are computed in the solver real scalar type, so
extended-precision real types retain their own precision.

For `mpreal` and `uni20::complex<mpreal>`, pass a finite working precision
after the options. The vector operations and input vector must use that
precision. The time and operator norm bound must be exact or have at
least the working precision, while the tolerance and step limit can have
any precision. The solver uses the stored values of both limits and
computes diagnostics at the working precision. The defaults use an exact
step limit of one half and a truncation budget of 100 times the working
epsilon. Fixed types can omit the precision or supply their native one.

```cpp
auto p = uni20::Precision::bits(256);
auto result = uni20::krylov::taylor_exponential_action<uni20::mpreal>(
    ops, initial, time, operator_norm_bound, {}, p);
```

This path uses matrix-vector products and vector algebra. It needs no
projected eigensolver or matrix exponential.

The Hermitian and Arnoldi actions check the projected coefficients, the
norm of the reconstructed action and the selected error estimate in both
fixed and adaptive modes. A nonfinite value raises `std::runtime_error` by
default. With `throw_on_nonconvergence = false`, the result and retained
diagnostics have `converged = false` and an infinite `error_estimate`.
Even at exact breakdown a zero defect says nothing about overflow in
the exponential. A zero input returns zero directly without a projection.

For adaptive Hermitian actions, automatic unitary acceptance requires an
exactly zero real part of the time coefficient. Other times require the
caller to verify nonexpansiveness and set `assume_nonexpansive`. A small
nonzero Lanczos remainder can matter over a long interval. The solver
continues when it can normalize a new direction and the target remains unmet.
At the dimension limit, even a numerical breakdown must pass the same
estimate test. A zero remainder gives a zero defect. The test controls
the estimated projection error and excludes dense solver roundoff.

Both fixed and adaptive projections use the same [integrated defect](exponential_estimators.md#defect-integral-stopping-rule).
For real time of either sign, the projected corner keeps one sign. Its
integral is a corner of the projected `phi_1` function. The estimate adds
an allowance for rounding in the eigenvector components. A nonzero
imaginary part requires quadrature, even for a decaying action. A coarse
grid can reject a projection. Acceptance requires a resolved grid or
a sufficiently small spectral bound. The solver checks the grid spacing
against both the relative phase and the real exponent.

Taylor estimates roundoff as `epsilon * scaling_steps * peak_norm`. The peak
includes the initial vector and each completed step, at a cost of one extra
vector norm per step. This is a heuristic. It cannot bound cancellation or
errors in a user-supplied matrix-vector product. If the state has little
overlap with a growing eigenvector, roundoff along that direction can grow
rapidly while the state norm stays small. The action can then report
convergence even when the actual error exceeds the target.

An explicit absolute tolerance covers both truncation and roundoff. Taylor
reserves half the tolerance for truncation to leave room for rounding.
The default instead targets `100 * epsilon` for truncation and adds the
roundoff estimate to the diagnostic tolerance. Both modes divide the
truncation budget equally among the scaled steps. Each step compares its
estimated tail after amplification by `exp(remaining_steps * step_norm_bound)`
with its share. The sum of those amplified tails and estimated roundoff
must be finite and within the reported tolerance.

`examples/krylov/krylov_exponential_probe_example.cpp` compares Lanczos, Taylor,
and exact diagonal exponential actions on deliberately awkward spectra. It
reports both an example-local full-reorthogonalized Lanczos recurrence,
mirroring the native Hermitian path while exposing projected data, and an
example-local legacy three-term recurrence so precision-floor and
loss-of-orthogonality effects can be inspected side by side. The probe
distinguishes the raw last projected exponential coefficient, matching the
historical Cytnx `abs(B_mat(i,0))` stopping indicator, from the endpoint defect
and direct defect-integral estimates used by the native Hermitian result. It
also reports Hermite-quadrature, Saad/Jia-Lv `phi_1`, and
Hochbruck-Lubich/Jawecki-style leading-bound estimates; see
[Krylov Exponential Estimators](exponential_estimators.md). Its
rebound diagnostics are intended to expose cases where asking for an
unrealistically small tolerance keeps increasing the Krylov dimension after the
true action error has already reached the scalar precision floor. The probe
also reports the final basis off-diagonal Gram defect and the largest
reorthogonalization correction ratio, which help distinguish estimator underflow
from loss of useful Lanczos orthogonality. Full Al-Mohy/Higham-style norm
estimation, block right-hand sides, adaptive Lanczos time stepping, restart
control, and broader benchmark examples are still future work.

`examples/krylov/krylov_exponential_orthogonality_example.cpp` is a smaller teaching
example focused on this failure mode. Its default float run requests
`tol=1e-8`, below the `sqrt(eps(float))` warning scale that motivated the old
TDVP/Cytnx policy for non-reorthogonalized or lightly reorthogonalized Lanczos.
It shows a case where the residual estimate falls below the requested tolerance
while the exact diagonal reference error has already saturated. The same table
contrasts the full-reorthogonalized Hermitian path with a legacy three-term
recurrence, making the Gram defect and reorthogonalization correction pressure
visible. This warning scale is not a hard limit for full-reorthogonalized double
precision; it is a conservative default for Lanczos exponential actions that do
not maintain or monitor basis orthogonality strongly enough to certify tighter
tolerances.

`examples/krylov/krylov_exponential_matrix_market_probe_example.cpp` is the real
Matrix Market stress case for this issue. Its default input is the copied TDVP
harmonic-oscillator fixture in `tests/krylov/matrix_market/tdvp_lanczos/`, with
the initial vector from the same directory and the old problematic coefficient
`t = -0.1968473663975394 i`. In `complex<double>`, the default run shows the
old raw projected-tail indicator falling below `1e-8` while the independent
Taylor reference action error is still above `1e-8`. The Taylor reference
uses the default tolerance. The probe reports its effective absolute
target, including the roundoff allowance, as `reference tol`. This probe
is a convergence diagnostic and benchmark aid. The library never switches
to the Taylor reference automatically.

Real vector spaces accept real time/coefficient values. Complex vector spaces
also accept complex time values, so unitary actions such as `exp(-i t H) v` can
use the Hermitian/Lanczos path without hiding the phase in the matrix-free
operator.

### Optional MPLAPACK Binary128 Algorithm Inventory

These entry points are available only when `UNI20_ENABLE_FLOAT128=ON` and `UNI20_BACKEND_MPLAPACK=ON` and the
configured MPLAPACK package provides a real binary128 type. The table records
intended algorithm-level scalar coverage; dedicated stress-test coverage is
tracked separately in [Krylov Precision Validation](precision_validation.md).

| entry point | `f128` | `cf128` | notes |
| --- | --- | --- | --- |
| `symmetric_lanczos_standard` | yes | yes | `f128` is directly probed; `cf128` follows the same real tridiagonal projected eigensystem path but does not yet have a dedicated binary128 stress test. |
| `symmetric_lanczos_restarted_standard` | yes | yes | Templated path; no dedicated binary128 restart stress test yet. |
| `symmetric_lanczos_restarted_transformed` | yes | yes | Templated transformed path; no dedicated binary128 stress test yet. |
| `symmetric_lanczos_restarted_generalized_transformed` | yes | yes | Templated generalized transformed path; no dedicated binary128 stress test yet. |
| `real_nonsymmetric_arnoldi_standard` | yes | n/a | Full-projection real binary128 Arnoldi is directly probed. |
| `real_nonsymmetric_arnoldi_restarted_standard` | yes | n/a | Restarted path uses the active real Schur wrapper surface; no dedicated binary128 restart stress test yet. |
| `complex_nonsymmetric_arnoldi_standard` | n/a | yes | Full-projection complex binary128 Arnoldi is directly probed; restart uses the active complex Schur wrapper surface. |
| `hermitian_krylov_exponential_action` | yes | yes | `f128` is directly probed; `cf128` uses the binary128 complex dense exponential instantiations but does not yet have a dedicated stress test. |
| `nonsymmetric_krylov_exponential_action` | yes | yes | Templated path backed by binary128 real and complex dense exponential instantiations; no dedicated binary128 stress test yet. |
| `taylor_exponential_action` | yes | yes | Scalar-generic validation path; no dedicated binary128 stress test yet. |

## Relationship To ARPACK

The native eigensolvers intentionally follow ARPACK's core IRLM/IRAM ideas:
Lanczos or Arnoldi expansion, Rayleigh-Ritz or Schur extraction, implicit QR
shift filtering, and restart from the compressed Krylov factorization. The
implementation is not a wrapper around ARPACK. It uses Uni20's matrix-free
interface, native result/diagnostic types, full reentrancy, and no Fortran work
arrays or reverse communication.

ARPACK remains useful as an external behavior and performance oracle. Vendored
ARPACK adapters, imported upstream tests, broad Matrix Market comparison
suites, and convergence dashboards should live in a separate validation and
benchmarking repository rather than in core Uni20.

## Public Parameters

### SymmetricEigenParams<Scalar>

| parameter | default | applies to | meaning |
| --- | --- | --- | --- |
| `eigenvalue_count` | `1` | all symmetric paths | Number of requested converged eigenpairs, `nev`. |
| `retained_ritz_count` | `0` | restarted native paths | Restart dimension, `nkeep`; zero selects the default policy. |
| `krylov_dimension` | `0` | all symmetric paths | Lanczos subspace dimension, `ncv`; zero selects the default policy. |
| `max_iterations` | `300` | restarted native paths | Restart-cycle budget. |
| `tolerance` | `0` | all symmetric paths | Ritz convergence tolerance; zero selects `100 * epsilon`. |
| `breakdown_tolerance` | `0` | native symmetric paths | Relative breakdown threshold. Zero selects `10 * epsilon`. |
| `spectrum` | `LargestMagnitude` | all symmetric paths | Wanted part of the spectrum. |
| `compute_eigenvectors` | `true` | all symmetric paths | Whether to return Ritz vector approximations. |
| `early_convergence_check` | `false` | restarted native paths | Check wanted Ritz residuals after each eligible expansion step. |
| `diagnostics` | `None` | all symmetric paths | Optional projected-problem and restart diagnostics. |

Supported symmetric selectors are `LargestMagnitude`, `SmallestMagnitude`,
`LargestAlgebraic`, `SmallestAlgebraic`, and `BothEnds`.

### DmrgLanczosOptions<Real>

| parameter | default | meaning |
| --- | --- | --- |
| `matvec_iterations` | `4` | Maximum effective-Hamiltonian applications in one DMRG local update. |

This policy is declared in the tensor-network module because its fixed-work
semantics depend on the surrounding DMRG sweep. It is not part of
`SymmetricEigenParams`.

### SymmetricTransformOptions<Scalar>

| parameter | default | meaning |
| --- | --- | --- |
| `transform` | `Regular` | Spectral transform used to map projected Ritz values back to physical eigenvalues. |
| `sigma` | `0` | Shift for shift-invert, buckling, and Cayley transforms. |

The caller supplies the transformed operation. The options only describe how to
map converged Ritz values and residual diagnostics back to the original problem.

### NonsymmetricEigenParams<Scalar>

| parameter | default | applies to | meaning |
| --- | --- | --- | --- |
| `eigenvalue_count` | `1` | all nonsymmetric paths | Number of requested converged eigenpairs, `nev`. |
| `retained_ritz_count` | `0` | restarted native paths | Restart dimension, `nkeep`; zero selects the default policy. |
| `krylov_dimension` | `0` | all nonsymmetric paths | Arnoldi subspace dimension, `ncv`; zero selects the default policy. |
| `max_iterations` | `300` | restarted native paths | Matvec budget for native nonsymmetric restarted solves. |
| `tolerance` | `0` | all nonsymmetric paths | Ritz convergence tolerance; zero selects `100 * epsilon`. |
| `complex_pair_tolerance` | `0` | real nonsymmetric paths | Reality classification tolerance; zero selects `sqrt(epsilon)`. |
| `spectrum` | `LargestMagnitude` | all nonsymmetric paths | Wanted part of the spectrum. |
| `compute_eigenvectors` | `true` | all nonsymmetric paths | Whether to return right Ritz vector approximations. |
| `real_policy` | `RequireRealEigenpairs` | real nonsymmetric paths | Policy for selected complex Ritz values in real arithmetic. |
| `early_convergence_check` | `false` | restarted native paths | Check wanted Ritz residuals after each eligible expansion step. |
| `diagnostics` | `None` | all nonsymmetric paths | Optional projected-problem and restart diagnostics. |

Supported nonsymmetric selectors are `LargestMagnitude`, `SmallestMagnitude`,
`LargestReal`, `SmallestReal`, `LargestImaginary`, and `SmallestImaginary`.
Algebraic and both-ends selectors are symmetric-only.

### KrylovExponentialParams<Scalar>

| parameter | default | applies to | meaning |
| --- | --- | --- | --- |
| `krylov_dimension` | `0` | Hermitian and nonsymmetric exponential actions | Fixed projection dimension, or adaptive maximum when `relative_tolerance > 0`; zero selects the default policy. |
| `minimum_krylov_dimension` | `0` | Hermitian adaptive exponential action | Minimum projection dimension before relative-tolerance acceptance; zero selects `1`. |
| `relative_tolerance` | `0` | Hermitian adaptive exponential action | Relative error target for unitary/nonexpansive Hermitian actions; zero keeps fixed-dimension mode. |
| `estimate_safety_factor` | `1` | Hermitian adaptive exponential action | Multiplier applied to the direct defect-integral estimate before comparing with `relative_tolerance * ||v||`. |
| `breakdown_tolerance` | `0` | Hermitian and nonsymmetric exponential actions | Absolute Hermitian threshold or the threshold passed to `arnoldi_factorize`. Zero selects `10 * epsilon`. |
| `assume_nonexpansive` | `false` | Hermitian adaptive exponential action | Allows adaptive acceptance when the caller has verified nonexpansiveness but the time coefficient is not automatically recognized as unitary. |
| `throw_on_nonconvergence` | `true` | Hermitian and nonsymmetric exponential actions | Throw for a nonfinite action or estimate, or an unmet adaptive Hermitian tolerance. |
| `diagnostics` | `None` | Hermitian and nonsymmetric exponential actions | Optional projected-dimension, residual, and matvec diagnostics. |

### TaylorExponentialParams<Scalar>

| parameter | default | applies to | meaning |
| --- | --- | --- | --- |
| `tolerance` | `0` | Taylor exponential action | Absolute action tolerance including roundoff. Zero selects `100 * epsilon` plus the estimated roundoff. |
| `step_norm_limit` | `0.5` | Taylor exponential action | Target upper bound for `||h A||` in each scaled Taylor step. |
| `max_taylor_degree` | `200` | Taylor exponential action | Maximum Taylor degree within one scaled step. |
| `max_scaling_steps` | `100000` | Taylor exponential action | Maximum number of scaled Taylor steps. |
| `throw_on_nonconvergence` | `true` | Taylor exponential action | Throw if a term or state norm becomes nonfinite, a step exceeds its share, or the accumulated estimate exceeds the tolerance. |
| `diagnostics` | `None` | Taylor exponential action | Optional scaling, Taylor-degree, norm-bound, target and error diagnostics. |

## Default Dimension Policy

Explicit user parameters always win. Defaults are used only when
`krylov_dimension == 0` or `retained_ritz_count == 0`.

| family | default `ncv` | default `nkeep` |
| --- | --- | --- |
| Symmetric Lanczos | `min(problem_dimension, max(20, 2*nev + 1))` | `nev` |
| Nonsymmetric Arnoldi | `min(problem_dimension, max(20, 6*nev + 8))` | `min(ncv - 1, max(2*nev, nev + 4))` |
| Fixed-dimension exponential action | `min(problem_dimension, 30)` | n/a |
| Adaptive Hermitian exponential action | `min(problem_dimension, 64)` maximum cap; `1` minimum | n/a |
| Taylor exponential action | n/a | n/a |

Restarted native solvers require:

```text
nev <= nkeep < ncv <= problem_dimension
```

With `early_convergence_check` enabled, restarted Arnoldi and Lanczos first
check at projected dimension `2 * eigenvalue_count + 1`. After a restart,
they check after the first new column beyond the retained basis. Breakdown,
the cycle boundary and the iteration budget retain their usual checks.
Diagnostics report the stopping dimension in `final_projected_dimension`.

An early check trades an extra small projected eigensolve for potential
matvec savings. A converged Ritz pair can precede a more desirable eigenvalue
whose component in the start vector is weak. A single-vector start can also
resolve only one direction of an exactly degenerate eigenspace. Early stopping
can therefore miss wanted levels or their multiplicities.

## Internal Tuning Parameters

These values are implementation details, but they affect convergence behavior
and should be changed deliberately.

| tuning value | current value | applies to | purpose |
| --- | --- | --- | --- |
| Effective Ritz tolerance when user tolerance is zero | `100 * epsilon` | symmetric and nonsymmetric | ARPACK-style automatic tolerance floor. |
| Residual convergence scale | `tol * max(epsilon^(2/3) * S, abs(theta))` | symmetric and nonsymmetric | The near-zero allowance follows the projected operator scale. |
| Symmetric/Lanczos happy-breakdown threshold | `breakdown_tolerance * S`, default `10 * epsilon * S` | symmetric Lanczos | Immediately after compression the local residual scale replaces `S` for this test. |
| Arnoldi happy-breakdown threshold | `breakdown_tolerance * S`, default `10 * epsilon * S` | nonsymmetric Arnoldi | Tests the direction to normalize and retains the measured residual row. |
| Arnoldi orthogonalization passes | one pass, with a second DGKS-style pass after a `0.717` shrink test | nonsymmetric Arnoldi | Keeps full reorthogonalization when needed without unconditionally doubling the orthogonalization work. |
| Lanczos residual reorthogonalization threshold | `0.717` shrink test | symmetric Lanczos | Controls whether an additional reorthogonalization pass is taken. |
| Symmetric implicit QR deflation threshold | `epsilon * (abs(d_i) + abs(d_{i+1}))` | symmetric restart | Splits negligible tridiagonal subdiagonal entries. |
| Default complex-pair tolerance | `sqrt(epsilon)` | real nonsymmetric classification | Classifies nearly real Ritz values. |
| Ambiguous complex-pair band | `10 * complex_pair_tolerance` | real nonsymmetric classification | Separates numerically real, ambiguous, and complex Ritz values. |
| Symmetric restart shift count | `order - retained_count` | symmetric restart | Number of unwanted Ritz values used as implicit shifts. |
| Exponential action breakdown threshold | `10 * epsilon` by default | exponential actions | Absolute for Hermitian projection, relative to the projected scale for Arnoldi. |
| Hermitian exponential adaptive acceptance | direct defect integral `<= relative_tolerance * ||v|| / estimate_safety_factor` | unitary/nonexpansive Hermitian exponential action | Stops at the first projected dimension satisfying the Jawecki-Auzinger-Koch defect-integral bound. |
| Hermitian defect integral for real time | Projected `phi_1` corner plus a rounding allowance | Fixed and adaptive Hermitian actions | Applies whenever the imaginary part of the time coefficient is zero. |
| Hermitian defect-integral quadrature | 1024 Simpson panels, doubling up to 65536 for confirmation | Time with a nonzero imaginary part | A resolved panel spans at most one radian of relative phase and one unit of real exponent. Beyond the cap use the [spectral bound](exponential_estimators.md#time-with-a-nonzero-imaginary-part). |
| Taylor action step norm limit | `0.5` | Taylor exponential action | Keeps each scaled Taylor step in the monotone tail-bound regime. |
| Taylor default truncation budget | `100 * epsilon` | Taylor exponential action | The default total target also includes the roundoff estimate. |

The symmetric restart planner also protects numerically exact invariant
directions: unwanted Ritz values with zero residual bounds may force a larger
retained count rather than being used as shifts. When too few requested Ritz
values have converged, it may retain extra guard vectors to avoid an overly
aggressive restart.

## Results And Diagnostics

Symmetric results report eigenvalues, residual bounds, optional eigenvectors,
converged count, iteration count, matvec count, status, and optional
diagnostics. `matvec_count` is the stable operator-work counter. The exact
meaning of `iteration_count` is solver-family specific; for restarted symmetric
Lanczos it is the number of restart cycles completed.

Nonsymmetric results report complex eigenvalues, residual bounds, optional right
eigenvectors, real/ambiguous/complex classification for real arithmetic solves,
converged count, iteration count, matvec count, status, and optional
diagnostics.

Both `EigenResult` and `NonsymmetricEigenResult` report `converged[i]`
alongside `eigenvalues[i]` and `residual_bounds[i]`, even when eigenvectors
and diagnostics are disabled. Each flag records the solver's Ritz test.
`converged_count` counts true flags in the returned values. They need
not form a prefix. For a transformed solve the test uses the transformed
problem before the eigenvalues are mapped back. Restarted Lanczos filters
its converged-only results and their flags together.

Diagnostics can include projected eigenvalues, Ritz residual bounds, final
Lanczos or Arnoldi residual norm, restart counts, and projected departure from
normality where implemented. For the projected matrix `H`, the departure
is `||H* H - H H*||_F / max(1, ||H||_F^2)`, where `H*` denotes the
adjoint. A power of two chosen from the largest component scales the
matrix before forming the commutator. For `||H||_F < 1` the numerator
is rescaled to preserve the unit floor in the denominator.

Exponential action results report the action vector, projected dimension,
matvec count, initial norm, final Krylov residual norm, a top-level
`error_estimate`, endpoint defect estimate, Hermitian defect-integral estimate,
target error, convergence state, happy-breakdown state, and optional summary
diagnostics. For Hermitian actions, `error_estimate` is the defect integral
estimated by the real-time formula, quadrature or the spectral bound.
For nonsymmetric Arnoldi actions, it is currently the endpoint defect
estimate. A future Arnoldi defect-integral rule must include a nonexpansive or
semigroup-growth bound; the projected scalar defect integral alone is only a
diagnostic for general non-Hermitian operators. Hermitian exponential diagnostics
additionally include final-basis Gram defects and reorthogonalization correction
metrics when diagnostics are enabled.

Taylor exponential action results report the action vector, scaling step count,
maximum Taylor degree used, matvec count, estimated total error, convergence
state, and optional diagnostics containing the effective tolerance, supplied
operator-norm bound and final step tail estimate.

## Known Gaps

- Real nonsymmetric complex-pair output through real Schur two-planes is not a
  finished user-facing result path.
- Krylov exponential actions do not yet implement adaptive time stepping,
  restart control, nonsymmetric Arnoldi semigroup/error bounds,
  Al-Mohy/Higham-style norm estimation, or broad benchmark dashboards. The
  Hermitian path does support adaptive relative tolerance for
  unitary/nonexpansive single-step actions.
- Type-specific stress hardening for `s`, `d`, `c`, and `z` remains ongoing.

### Runtime-precision Ritz classification

The standalone `classify_ritz_reality(theta, ...)` helper accepts
`complex<mpreal>`. Its automatic tolerance is `sqrt(epsilon(theta.real()))`, using
the value's working precision. Exact inputs require an explicit positive,
finite-precision tolerance; that precision also supplies approximate evaluation
of their complex magnitude. `default_complex_pair_tolerance(exemplar)` exposes
the same value-based policy. The zero-argument overload is available only for
scalars with type-wide epsilon. This helper support does not imply MPFR support
throughout the Krylov solvers.
