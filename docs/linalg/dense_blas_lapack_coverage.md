# Dense BLAS/LAPACK Wrapper Coverage

This document inventories dense BLAS/LAPACK components that were developed for
projected Krylov problems and broader dense linear-algebra experiments. It is
a provider/wrapper coverage survey, not the Krylov algorithm contract.

Most broad utility rows below are retained in
[`dense_subspace_unused.hpp`](../../src/uni20/krylov/dense_subspace_unused.hpp).
That header is quarantined from the default Krylov API and is not used by the
maintained projected-problem path. Dedicated ordinary-precision and optional
MPLAPACK binary128 regression sources still compile and exercise the inventory;
this coverage does not make those helpers a supported linalg API. Rows
explicitly described as dispatched are supported linalg operations and lower
through the [dense linalg layer](../../src/uni20/linalg/); the maintained Krylov
path uses the subset required by its algorithms.

The raw host BLAS interface provides `axpy` for single- and double-precision
real and complex vectors. It uses the configured BLAS integer ABI and a
one-thread budget. The [right-first R/A/B/C executor](../tensor_network/rabc_contraction_scheduling.md)
uses this wrapper for contiguous chunks of weighted intermediates.

Rank-two host copies can use typed BLIS/AOCL `bli_?copym` on positive-stride matrices
or oneMKL/OpenBLAS `?omatcopy` on packed matrices. Build-time probes
qualify each scalar and orientation for [bit-exact copy](mdspan_dispatch.md#bit-exact-host-matrix-copies).

Uniform batches dispatch through `gemm_batch_op`. For native and binary128 real and
complex BLAS types, the host adapter submits large independent batches of
one-thread GEMMs to the installed scheduler. Without a scheduler they run
on the caller, with the [once-per-process warning](../async/schedulers.md#lightweight-task-batches).
Smaller native batches can use the detected
`cblas_?gemm_batch_strided` and `cblas_?gemm_batch` entry points according to
layout and provider crossovers. The CUDA adapter uses
`cublas{S,D,C,Z}gemmStridedBatched` or `cublas{S,D,C,Z}gemmBatched`.
Both can loop over ordinary GEMM for the remaining instances. The portable batch
can schedule binary80 and finite MPFR/MPC products and forwards the
operation precision. See the [batch descriptor contract](mdspan_dispatch.md#uniform-gemm-batches).

Keep this inventory synchronized with provider declarations and with any
helpers promoted from the quarantined survey into operation-tag linalg
backends.

The optional [MPFR/MPC provider](mplapack_mpfr.md) uses explicit-precision
provider arrays. It supplies real/complex GEMM through `BlasBackend`, and square
solves, reusable LU/log determinants, LU condition estimates, QR/LQ, QR and SVD
least squares, self-adjoint eigensystems, SVD and
general eigensystems through `LapackBackend`.

Independently of this provider, `CpuReferenceBackend` supports finite and
exact MPFR/MPC GEMM, `assign_product` and pairwise contractions. Its finite
loops convert operands to the operation precision before multiplication.

| MPFR/MPC operation | Real provider | Complex provider |
| --- | --- | --- |
| GEMM | `Rgemm` | `Cgemm` |
| LU and square solve | `Rgetrf`, `Rgetrs` | `Cgetrf`, `Cgetrs` |
| LU reciprocal condition estimate (one/infinity norm) | `Rgecon` | `Cgecon` |
| Three-precision LU refinement | Reuses `Rgetrf`/`Rgetrs`; host residual/update arithmetic | Reuses `Cgetrf`/`Cgetrs`; host residual/update arithmetic |
| Rank-aware minimum-norm least squares | `Rgelss` | `Cgelss` |
| Thin Q only, tall or square workspace | `Rgeqrf`, `Rorgqr` | unsupported by the packed adapter |
| Reduced QR | `Rgeqrf`, `Rorgqr` | `Cgeqrf`, `Cungqr` |
| Full-column-rank least squares | Reduced QR above, then scalar triangular solve | Reduced QR above, then scalar triangular solve |
| Reduced LQ | `Rgelqf`, `Rorglq` | `Cgelqf`, `Cunglq` |
| Self-adjoint eigensystem | `Rsyev` | `Cheev` |
| SVD, including values-only and one-sided factors | `Rgesvd` | `Cgesvd` |
| General eigenvalues/right eigenvectors | `Rgeev` | `Cgeev` |

The host tridiagonal operation packs the real diagonal and subdiagonal
into the upper triangle of a dense matrix and uses the same self-adjoint
eigensolver for MPFR and binary80. This enables symmetric and Hermitian
Lanczos, including the fixed-step DMRG solver. Schur and the direct
tridiagonal wrappers retain their own scalar requirements.
Native float32/64 and binary128 also have active real/complex GELSS and GECON
operation adapters, and support complex QR/LQ through their
`geqrf`/`ungqr` and `gelqf`/`unglq` provider wrappers.

The optional [binary80 adapter](mplapack_binary80.md) covers real and complex
GEMM through `BlasBackend` and real LU/solve, QR/LQ, self-adjoint/general
eigensystems and all SVD forms, GELSS and GECON through `LapackBackend`. Its decomposition
routines match the MPFR table above. Complex LU and decompositions require a
`long double` provider; they are disabled for distinct `_Float64x` because its
generic complex division can silently overflow. This does not extend the broad
raw-wrapper BLAS/LAPACK scalar traits or Schur coverage.

CUDA provider coverage is currently narrower: cuBLAS `S/D/C/ZGEMM`, conjugate
dot products, and Euclidean norms have checked provider wrappers and a
Tensor-facing `CublasBackend`. Ordinary
async `gemm`, `assign_product`, and `add_product` resolve `CudaTensor` operands
through their deferred `mdspec()` descriptors. Their `CudaTask` awaits a
provider-handle/stream execution lease from the device resource set before
invoking the prepared provider leaf. Ordinary direct Tensor GEMM stages the
same BLAS-compatible layouts and blocks for resource admission. Both paths open
synchronized buffer access and enqueue the provider call. Column- and row-major
outputs are supported. For zero inner dimension the adapter handles
`C = beta*C` without acquiring a cuBLAS handle, including for batches.

The Tensor-level GEMM conformance suite applies one shared semantic matrix to
every statically eligible host backend and to cuBLAS. It covers all four
ordinary scalar families, canonical and mixed row/column layouts, padded
leading dimensions, and lazy conjugation. CUDA-specific cases additionally
cover nonzero buffer offsets, transpose and conjugate-transpose subviews,
clean unsupported-layout decline before resource admission, cross-device
rejection, and exact or partial output/input alias rejection.

The cuBLAS inner-product and norm adapters accept exhaustive raw CUDA mdspecs for all
four ordinary scalar families and return host scalars. The provider stream is
synchronized before return. Packed BlockTensor tests cover nonzero descriptor
offsets. The [CUDA reference kernels](../../src/uni20/linalg/backends/cuda/)
also handle positive-strided operands and device-resident results. Tensor-valued
sums can use [cuTENSOR](../backends/cuda/cutensor.md#tensor-sums-and-permutations).

On CUDA, `qr` and `qr_factorization` compute reduced Q and R for real and complex
fp32/fp64 inputs with cuSOLVER `geqrf` and `orgqr`/`ungqr`. The destructive kernel takes
column-major work and outputs on the same device, including wide work matrices.
CUDA `lq` and `lq_factorization` apply the same routines to the transpose.
Transposing the upper trapezoid and the reduced basis gives lower-trapezoidal L
and a Q with orthonormal rows. Both factors stay on the input device.
`orthonormal_basis` selects the Q-only kernel on tall or square inputs. Both
the LAPACK and cuSOLVER kernels form Q in the workspace and skip extracting R.
The direct host kernel also serves MPLAPACK binary128. The binary80 and MPFR
adapters convert the column-major workspace to provider scalars, form Q and
convert it back at the operation precision.

CUDA square solves and reusable LU factors use cuSOLVER Xgetrf and Xgetrs
for single- and double-precision real and complex matrices. See
[LU storage and pivot conventions](lu.md#ownership-and-permutation-convention).
The backend-neutral reciprocal condition estimator uses ordinary and adjoint Xgetrs solves with device-resident probes.

Full-column-rank CUDA least squares uses cuSOLVER Householder QR and reflector
application, then cuBLAS TRSM. It returns a device solution and recomputes the
residual norms against the original matrices. See [least squares](least_squares.md).

The optional cuSOLVER backend uses `cusolverDn{S,D,C,Z}gesvd` for exact SVD on
real and complex fp32/fp64 matrices. The provider kernel takes a destructive
tall column-major workspace and supports independent reduced or full vector
outputs. Preserving `svd` handles wide inputs by factoring their transpose.
U, real singular values and V† remain on the operand device. The blocking
adapter checks the device `devInfo` on the host before returning. One-sided
`svd_left` and `svd_right` request only the chosen basis from `gesvd`, with
reduced or full extent. The basis and spectrum stay on the original device.
`SvdDriver::Jacobi` runs `cusolverDn{S,D,C,Z}gesvdj` instead for reduced factors.
The value-producing CUDA calls reject `SvdDriver::DivideAndConquer` with
`std::invalid_argument`.
Exact singular values use `cusolverDn{S,D,C,Z}gesvd` with `jobu = jobvt = 'N'`
for real and complex `float` and `double`. They accept tall column-major
workspace or wide row-major workspace read as its transpose, and
`linalg::singular_values` returns CUDA-resident values for CUDA inputs. See the
[cuSOLVER architecture](../backends/cuda/cusolver.md#svd-boundary).

With cuTensorNet enabled, an explicit `CutensornetBackend` provides reduced
QR and exact truncated SVD on CUDA for real and complex fp32/fp64 matrices and
ordered tensor partitions. Its GESVD, GESVDJ and GESVDP drivers all use Uni20's
full-spectrum rank selection and diagnostics. See [tensor SVD and QR](../backends/cuda/cutensornet.md#tensor-svd-and-qr).

CUDA `self_adjoint_eigh` uses cuSOLVER `syevd` for real symmetric and `heevd`
for complex Hermitian fp32/fp64 matrices in square column-major workspaces. The
real eigenvalues are ascending and the corresponding eigenvectors occupy columns
of the work matrix when requested. Preserving `eigh` copies the input to
column-major work on the same device and returns both tensors there.

CUDA `nonsymmetric_eigen` uses cuSOLVER Xgeev (CUDA 12.6 Update 2 onward) for real
and complex float and double. Eigenvalues are returned through the caller's
host span. Requested right eigenvectors stay on the input device. For real
matrices the adapter expands cuSOLVER's packed conjugate pairs into complex
columns. Disjoint views of one buffer may hold the input and the eigenvectors.
If their pitched arrays would overlap in Xgeev, the adapter computes the
eigenvectors in compact device storage and copies back the logical columns.
The adapter requires each provider matrix to satisfy `n * ld < 2^31`.

CUDA `symmetric_tridiagonal_eigen` uses cuSOLVER Xstedc (CUDA 13.2 Update 1
onward). It uploads the two input bands, returns ascending eigenvalues in the diagonal span, and
writes any requested orthonormal vectors to the device. Configuration probes
both symbols. A configured CUDA backend without the requested routine
declines with `api_version_too_old`. The Hessenberg-to-Schur, dense Schur
and Schur-reorder operations remain host-only through LAPACK.

On the host, `eigh(matrix, EighDriver::DivideAndConquer)` selects
`syevd`/`heevd`. The destructive `self_adjoint_eigh` also accepts
`.driver = EighDriver::DivideAndConquer` in its options.
`svd(matrix, {.driver = SvdDriver::DivideAndConquer})` selects `gesdd`
for factors whose shapes fit one paired reduced or full job. It uses
separate factor outputs when the caller supplies an rvalue.
`svd_left` and `svd_right` take the driver after the vector extent; with
`DivideAndConquer`, `gesdd` computes both factors and the call returns the
requested one. These options
are available for direct LAPACK float32/64 and MPLAPACK binary128. The
packed binary80 and MPFR/MPC adapters support the default drivers; a
non-default SVD driver is refused there with `SvdDriverDispatchError`
(see [SVD driver selection](../tensor/operations.md#svd-driver-selection)).
The divide-and-conquer drivers reject shapes whose documented workspace
bounds exceed the configured LAPACK integer range before querying the provider.

`eigh(matrix, EigenvalueIndexRange{first, last})` selects a half-open range
in ascending eigenvalue order. It returns `last - first` values and a matrix
with that many eigenvector columns. On the host, real and complex fp32, fp64
and configured MPLAPACK binary128 use `sytrd`/`hetrd`, then `stedc` with
an identity starting basis. The kernel scales the input triangle as in
`syevd`/`heevd` and restores the eigenvalue scale on output. It solves
the entire real tridiagonal problem and applies `ormtr`/`unmtr` only to
the requested columns. This avoids inverse iteration, which can return
nonorthogonal vectors for small eigenvalues even with a successful status.
The tridiagonal basis takes `n²` real entries in addition to the
divide-and-conquer workspace. Solver failures are reported as errors.

CUDA uses `syevdx` or `heevdx` for real or complex fp32/fp64 and keeps the
result on the input device. The packed binary80 and MPFR/MPC eigensystem
adapters cover the full solver.

The matrix exponential uses the same dispatched LU solve for its Padé denominator.
See the [matrix exponential contract](dense_operation_contracts.md#matrix-exponential)
for scalar and placement coverage.

The explicit `svd_gesvdr` provider call computes compact leading singular triplets with cuSOLVER's own sketch. See [cuSOLVER randomized SVD](../backends/cuda/cusolver.md#randomized-svd).

Explicit Jacobi decompositions are available with `eigh_jacobi(matrix, options,
triangle)` and `svd_jacobi(matrix, options)` for real or complex
fp32/fp64 CUDA matrices. They preserve the input and return device-resident factors.
Jacobi SVD returns reduced factors for square, tall, and wide matrices. Both
calls block to return cuSOLVER's convergence status, internal residual norm,
and sweep count. `svd`, `truncated_svd`, `svd_left` and `svd_right` run the same
SVD solver at its default settings with `SvdDriver::Jacobi` and raise
`JacobiNotConvergedError` if it does not converge. See [CUDA Jacobi decompositions](../backends/cuda/cusolver.md#jacobi-decompositions).

Fixed-output dense Tensor contraction has direct and residual-axis host BLAS
lowerings for native scalars and configured MPLAPACK GEMM providers, including
finite MPFR/MPC scalars with explicit operation precision. They jointly merge the logical M, N, and K
stride groups, project directly representable slices to rank-two mdspecs, and
reuse GEMM dispatch. With jointly mergeable K, the looped strategy batches
the longest regular group of remaining free indices and enumerates the
others. The default host path can repair individual projected matrices for
BLAS. The separate [packed GEMM strategy](tensor_contraction.md#packed-gemm)
uses a per-call workspace limit. Host packing requires `UNI20_BACKEND_BLAS=ON`
and supports `float`, `double`, `cdouble` and the configured real and complex
binary80, binary128 and finite MPFR/MPC GEMM providers. CUDA supports
`double` and `cdouble` here.

The indexed CPU reference path supports fixed scalars and both exact and
finite runtime arithmetic. In finite mode it converts participating values
to the selected precision before multiplying and accumulating.

For upstream BLIS and AOCL, CMake checks the typed `bli_*gemm` and `bli_*copym`
interfaces separately for the four native scalar types. Host GEMM dispatch
can use independent forward row and column strides for both inputs and the
output. Unscaled matrix copy uses the same stride pairs after the scalar
and storage orientation pass the representation probe. Copies require disjoint storage
ranges and default accessors.

For enabled vendor extensions, CMake tests host `cgemm_` and `zgemm_`
separately for conjugation without transpose (`R`). This option is confined
to the entry point that passed. Native BLIS can also apply conjugation via
its typed interface. [Host GEMM dispatch](../architecture/kernel_dispatch.md#host-matrix-layout-repair)
describes the crossover and the fallback.

CMake probes the selected BLAS library for grouped and strided CBLAS batch
entry points across all four native BLAS types. These configuration results
describe provider capabilities. The numerical wrappers that use a given
routine are listed below. See [BLAS/LAPACK detection](../getting_started.md#blaslapack-detection)
for MKL, OpenBLAS and BLIS configuration.

## Scalar Tags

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

## Ordinary Precision Inventory

| component | `s` | `d` | `c` | `z` | role |
| --- | --- | --- | --- | --- | --- |
| Dense vector and matrix primitives | yes | yes | yes | yes | Local BLAS-like operations over Krylov subspace data. |
| Dense matrix norms | yes | yes | yes | yes | Active `matrix_norm_op` dispatch covers general maximum-entry, induced one/infinity, and Frobenius norms. LAPACK `lange` handles direct real layouts and complex Frobenius norms; the accessor-respecting CPU backend preserves mathematical complex-magnitude semantics for the remaining complex forms. CUDA reference supports all four norms on affine device views, with either a device scalar or an explicitly requested host result. Quarantined projected helpers additionally survey `lansy`/`lanhe` and `lantr`. |
| Dense general linear solve | yes | yes | yes | yes | Active destructive `linear_solve_op` dispatch uses LAPACK `getrf`/`getrs` for compatible column-major workspaces and accessor-respecting pivoted Gaussian elimination as the native CPU fallback; runtime MPFR/MPC uses the shared CPU LU factor/solve implementation without MPLAPACK. `solve` preserves inputs; `solve_inplace` is strict and destructive; `solve_inplace_with_info` reports recoverable numerical failures. See [square solves](linear_solve.md). |
| Dense real refined linear solve | yes | yes | n/a | n/a | Dense projected utility solve through LAPACK `getrf`/`getrs` followed by `gerfs`, returning forward/backward error estimates. |
| Dense real expert linear solve | yes | yes | n/a | n/a | Dense projected utility solve through LAPACK `gesvx`, returning condition estimates, forward/backward error bounds, equilibration, and condition diagnostics. |
| Dense real equilibration | yes | yes | n/a | n/a | Dense projected row/column scaling diagnostics through LAPACK `geequ`. |
| Dense LU factorization and solve | yes | yes | yes | yes | Active `lu_factor_op`/`lu_solve_op` dispatch exposes owning reusable LU through LAPACK `getrf`/`getrs`, with a CPU reference fallback for native and MPFR/MPC scalars. Runtime CPU factorization and solves convert values to finite working precision and require no MPLAPACK. `slogdet` reduces these factors without forming the determinant product; see [LU](lu.md). |
| Dense real general-band factorization and solve | yes | yes | n/a | n/a | Dense projected reusable general-band LU solve through LAPACK `gbtrf`/`gbtrs`. |
| Dense real general-band refined solve | yes | yes | n/a | n/a | Dense projected general-band solve through LAPACK `gbtrf`/`gbtrs` followed by `gbrfs`, returning forward/backward error estimates. |
| Dense real general-band expert solve | yes | yes | n/a | n/a | Dense projected general-band expert solve with condition and forward/backward error diagnostics through LAPACK `gbsvx`. |
| Dense real general-band equilibration | yes | yes | n/a | n/a | Dense projected general-band row/column scaling diagnostics through LAPACK `gbequ`/`gbequb`. |
| Dense real general-band reciprocal condition estimate | yes | yes | n/a | n/a | Dense projected general-band one-norm reciprocal condition estimate through LAPACK `gbtrf`/`gbcon`. |
| Dense real general tridiagonal solve, condition, and refinement | yes | yes | n/a | n/a | Dense projected reusable general tridiagonal LU solve plus diagnostics through LAPACK `gtsv`/`gttrf`/`gttrs`/`gtcon`/`gtrfs`/`gtsvx`. |
| Dense general reciprocal condition estimate | yes | yes | yes | yes | Active `lu_rcond_op` provides one-/infinity-norm estimates from reusable factors through `gecon`; the older dense projected helper exposes one-norm only. |
| Dense real triangular solve | yes | yes | n/a | n/a | Dense projected triangular solve through LAPACK `trtrs`. |
| Dense real triangular refined solve | yes | yes | n/a | n/a | Dense projected triangular solve through LAPACK `trtrs` followed by `trrfs`, returning forward/backward error estimates. |
| Dense real triangular inverse | yes | yes | n/a | n/a | Dense projected triangular inverse through LAPACK `trtri`. |
| Dense real triangular reciprocal condition estimate | yes | yes | n/a | n/a | Dense projected triangular one-norm reciprocal condition estimate through LAPACK `trcon`. |
| Dense real Sylvester equation solve | yes | yes | n/a | n/a | Dense projected Sylvester equation solve through LAPACK `trsyl`, returning LAPACK's scale factor and perturbation diagnostic. |
| Dense general inverse | yes | yes | yes | yes | Dense projected utility inverse through LAPACK `getrf`/`getri`. |
| Dense real least-squares solve | yes | yes | n/a | n/a | Dense projected least-squares/minimum-norm solve through LAPACK `gels`. |
| Dense SVD least-squares solve | yes | yes | yes | yes | Active `svd_least_squares_op` calls `gelss` with working-precision epsilon as the default relative cutoff, reporting rank and optional singular values. The quarantined real projected helper retains its separate `100 * epsilon()` policy. |
| Dense real divide-and-conquer SVD least-squares solve | yes | yes | n/a | n/a | Dense projected least-squares solve with singular values and rank through LAPACK `gelsd`; default rank threshold is `100 * uni20::numeric_limits<Scalar>::epsilon()`. |
| Dense real rank-revealing least-squares solve | yes | yes | n/a | n/a | Dense projected least-squares solve with column pivoting through LAPACK `gelsy`; default rank threshold is `100 * uni20::numeric_limits<Scalar>::epsilon()`. |
| Dense real symmetric positive definite solve | yes | yes | n/a | n/a | Dense projected SPD solve through LAPACK `potrf`/`potrs`. |
| Dense real symmetric positive definite factorization and solve | yes | yes | n/a | n/a | Dense projected reusable SPD Cholesky solve through LAPACK `potrf`/`potrs`. |
| Dense real symmetric positive definite band solve, condition, and refinement | yes | yes | n/a | n/a | Dense projected reusable SPD band Cholesky solve plus diagnostics through LAPACK `pbsv`/`pbtrf`/`pbtrs`/`pbcon`/`pbrfs`/`pbsvx`. |
| Dense real symmetric positive definite tridiagonal solve, condition, and refinement | yes | yes | n/a | n/a | Dense projected reusable SPD tridiagonal solve plus diagnostics through LAPACK `ptsv`/`pttrf`/`pttrs`/`ptcon`/`ptrfs`/`ptsvx`. |
| Dense real symmetric positive definite refined solve | yes | yes | n/a | n/a | Dense projected SPD solve through LAPACK `potrf`/`potrs` followed by `porfs`, returning forward/backward error estimates. |
| Dense real symmetric positive definite expert solve | yes | yes | n/a | n/a | Dense projected SPD expert solve with condition and forward/backward error diagnostics through LAPACK `posvx`. |
| Dense real symmetric positive definite equilibration | yes | yes | n/a | n/a | Dense projected SPD symmetric scaling diagnostics through LAPACK `poequ`. |
| Dense real symmetric positive definite reciprocal condition estimate | yes | yes | n/a | n/a | Dense projected SPD one-norm reciprocal condition estimate through LAPACK `potrf`/`pocon`. |
| Dense real symmetric positive definite factorized reciprocal condition estimate | yes | yes | n/a | n/a | Dense projected SPD one-norm reciprocal condition estimate from reusable Cholesky factors through LAPACK `pocon`. |
| Dense real symmetric positive definite inverse | yes | yes | n/a | n/a | Dense projected SPD inverse through LAPACK `potrf`/`potri`. |
| Dense real pivoted Cholesky factorization | yes | yes | n/a | n/a | Dense projected positive-semidefinite rank-revealing Cholesky factorization through LAPACK `pstrf`. |
| Dense real symmetric indefinite solve | yes | yes | n/a | n/a | Dense projected symmetric indefinite solve through LAPACK `sytrf`/`sytrs`. |
| Dense real symmetric indefinite factorization and solve | yes | yes | n/a | n/a | Dense projected reusable Bunch-Kaufman solve through LAPACK `sytrf`/`sytrs`. |
| Dense real symmetric indefinite refined solve | yes | yes | n/a | n/a | Dense projected symmetric indefinite solve through LAPACK `sytrf`/`sytrs` followed by `syrfs`, returning forward/backward error estimates. |
| Dense real symmetric indefinite inverse | yes | yes | n/a | n/a | Dense projected symmetric indefinite inverse through LAPACK `sytrf`/`sytri`. |
| Dense real symmetric indefinite expert solve | yes | yes | n/a | n/a | Dense projected symmetric indefinite expert solve with condition and forward/backward error diagnostics through LAPACK `sysvx`. |
| Dense real symmetric indefinite reciprocal condition estimate | yes | yes | n/a | n/a | Dense projected symmetric indefinite one-norm reciprocal condition estimate through LAPACK `sytrf`/`sycon`. |
| Dense real symmetric indefinite factorized reciprocal condition estimate | yes | yes | n/a | n/a | Dense projected symmetric indefinite one-norm reciprocal condition estimate from reusable Bunch-Kaufman factors through LAPACK `sycon`. |
| Compact QR factor application | yes | yes | yes | yes | LAPACK `ormqr` and `unmqr` apply the implicit Q to the leading left vectors of tall sectors. Real projected helpers use `ormqr`. |
| Thin Q of a tall or square matrix | yes | yes | yes | yes | `orthonormal_basis_op` forms Q in the workspace with `geqrf` and `orgqr`/`ungqr`. |
| Dense real/complex QR factorization | yes | yes | yes | yes | Active `qr_op` dispatch computes reduced QR through LAPACK `geqrf` and `orgqr`/`ungqr`. `qr_factorization` exposes destructive workspace semantics; `qr` preserves its input and returns owning column-major factors. |
| Compact LQ factor application | yes | yes | yes | yes | LAPACK `ormlq` and `unmlq` apply the implicit Q to the leading rows of Vh for wide sectors. Real projected helpers use `ormlq`. |
| Dense real/complex LQ factorization | yes | yes | yes | yes | Active `lq_op` dispatch computes reduced LQ through LAPACK `gelqf` and `orglq`/`unglq`. `lq_factorization` exposes destructive workspace semantics; `lq` preserves its input and returns owning column-major factors. |
| Dense real compact QL factor application | yes | yes | n/a | n/a | Dense projected Householder QL factor application through LAPACK `ormql`. |
| Dense real QL factorization | yes | yes | n/a | n/a | Dense projected reduced QL through LAPACK `geqlf`/`orgql`. |
| Dense real compact RQ factor application | yes | yes | n/a | n/a | Dense projected Householder RQ factor application through LAPACK `ormrq`. |
| Dense real RQ factorization | yes | yes | n/a | n/a | Dense projected reduced RQ through LAPACK `gerqf`/`orgrq`. |
| Dense real bidiagonal reduction | yes | yes | n/a | n/a | Dense projected bidiagonal reduction and orthogonal-factor materialization through LAPACK `gebrd`/`orgbr`. |
| Dense real bidiagonal orthogonal-factor application | yes | yes | n/a | n/a | Dense projected bidiagonal Householder factor application through LAPACK `ormbr`. |
| Dense real bidiagonal singular values | yes | yes | n/a | n/a | Dense projected bidiagonal singular values through LAPACK `bdsqr`. |
| Dense real bidiagonal divide-and-conquer singular value decomposition | yes | yes | n/a | n/a | Dense projected bidiagonal SVD through LAPACK `bdsdc`, with optional explicit singular vectors. |
| Dense selected real bidiagonal singular value decomposition | yes | yes | n/a | n/a | Dense projected selected bidiagonal SVD through LAPACK `bdsvdx`, using 0-based inclusive decreasing singular-value index ranges. |
| Dense real pivoted QR factorization | yes | yes | n/a | n/a | Dense projected reduced QR with column pivoting through LAPACK `geqp3` and `orgqr`. |
| Dense real Hessenberg reduction | yes | yes | n/a | n/a | Dense projected orthogonal Hessenberg reduction through LAPACK `gehrd`/`orghr`. |
| Dense real Hessenberg orthogonal-factor application | yes | yes | n/a | n/a | Dense projected Hessenberg Householder factor application through LAPACK `ormhr`. |
| Dense real symmetric tridiagonal reduction | yes | yes | n/a | n/a | Dense projected symmetric tridiagonal reduction and Householder factor application through LAPACK `sytrd`/`orgtr`/`ormtr`. |
| Dense symmetric tridiagonal eigenvalues | yes | yes | n/a | n/a | Dense projected symmetric tridiagonal eigenvalues through LAPACK `sterf`. |
| Dense symmetric tridiagonal divide-and-conquer eigensystem | yes | yes | n/a | n/a | Dense projected symmetric tridiagonal eigensystem through LAPACK `stevd`. |
| Dense selected symmetric tridiagonal eigensystem | yes | yes | n/a | n/a | Dense projected symmetric tridiagonal eigensystem through LAPACK `stevr` using 0-based inclusive index ranges. |
| Dense singular value decomposition | yes | yes | yes | yes | Dispatched exact Tensor SVD through LAPACK `gesvd`, with singular-values-only, left-only, right-only, and complete APIs. `truncated_svd` is a separate dense policy layer with rank, cutoff, and discarded-weight criteria, rank-zero support, stable same-precision statistics, and preserving/consuming synchronous and Async forms. With the default driver, reduced consuming exact factors may adopt the input allocation through LAPACK overwrite jobs. Complex singular values use the underlying real scalar type. |
| Dense divide-and-conquer singular value decomposition | yes | yes | yes | yes | Dispatched host `svd` with `SvdDriver::DivideAndConquer` uses LAPACK `gesdd` for paired reduced or full factors. `svd_left` and `svd_right` with that driver also use `gesdd` and return the requested factor. |
| Dense selected singular value decomposition | yes | yes | yes | yes | Dense projected selected SVD through LAPACK `gesvdx`, using 0-based inclusive decreasing singular-value index ranges. Complex singular values use the underlying real scalar type. |
| [Leading BlockTensor triplets](../symmetry/block_tensor.md#selecting-leading-sector-triplets) | yes | yes | yes | yes | `gebrd` reduces the sector or its square QR/LQ factor to real bidiagonal form. Values-only `bdsqr` preserves small values for selection and discarded weight. `bdsdc` supplies the vectors and `ormbr` or `unmbr` applies the reflectors to the requested vectors. |
| Dense real symmetric eigensystem | yes | yes | n/a | n/a | Dense projected Hermitian reference or utility problem. |
| Dense real divide-and-conquer symmetric eigensystem | yes | yes | n/a | n/a | Dispatched host `eigh` and `self_adjoint_eigh` with `EighDriver::DivideAndConquer` use LAPACK `syevd`. |
| Dense real selected symmetric eigensystem | yes | yes | n/a | n/a | Dense projected Hermitian reference or utility problem through LAPACK `syevr` using 0-based inclusive index ranges. |
| Dense generalized real symmetric eigensystem | yes | yes | n/a | n/a | Dense type-1 generalized Hermitian utility problem through LAPACK `sygv`. |
| Dense generalized real divide-and-conquer symmetric eigensystem | yes | yes | n/a | n/a | Dense type-1 generalized Hermitian utility problem through LAPACK `sygvd`. |
| Dense generalized real selected symmetric eigensystem | yes | yes | n/a | n/a | Dense type-1 generalized Hermitian utility problem through LAPACK `sygvx` using 0-based inclusive index ranges. |
| Dense complex Hermitian eigensystem | n/a | n/a | yes | yes | Dense projected Hermitian reference or utility problem through LAPACK `heev`. |
| Dense complex divide-and-conquer Hermitian eigensystem | n/a | n/a | yes | yes | Dispatched host `eigh` and `self_adjoint_eigh` with `EighDriver::DivideAndConquer` use LAPACK `heevd`. |
| Dense complex selected Hermitian eigensystem | n/a | n/a | yes | yes | Dense projected Hermitian reference or utility problem through LAPACK `heevr` using 0-based inclusive index ranges. |
| Dense generalized complex Hermitian eigensystem | n/a | n/a | yes | yes | Dense type-1 generalized Hermitian utility problem through LAPACK `hegv`. |
| Dense generalized complex divide-and-conquer Hermitian eigensystem | n/a | n/a | yes | yes | Dense type-1 generalized Hermitian utility problem through LAPACK `hegvd`. |
| Dense generalized complex selected Hermitian eigensystem | n/a | n/a | yes | yes | Dense type-1 generalized Hermitian utility problem through LAPACK `hegvx` using 0-based inclusive index ranges. |
| Symmetric tridiagonal eigensystem | yes | yes | n/a | n/a | Dispatched Lanczos projected eigensystem through LAPACK `sterf` for eigenvalues-only and `steqr` for eigenvectors. |
| Real nonsymmetric eigensystem | yes | yes | n/a | n/a | Dispatched Arnoldi Ritz extraction through LAPACK `geev`, including complex-pair unpacking. |
| Real nonsymmetric expert eigensystem | yes | yes | n/a | n/a | Dense projected real nonsymmetric eigensystem through LAPACK `geevx`, returning balancing data and reciprocal eigenvalue/eigenvector condition estimates. |
| Real nonsymmetric balancing and right-vector backtransform | yes | yes | n/a | n/a | Dense projected real nonsymmetric balancing helpers through LAPACK `gebal` and `gebak`. |
| Generalized real nonsymmetric eigensystem | yes | yes | n/a | n/a | Dense projected real nonsymmetric matrix pencil through LAPACK `ggev`, preserving `alpha`/`beta` data and finite ratios. |
| Generalized real nonsymmetric expert eigensystem | yes | yes | n/a | n/a | Dense projected real nonsymmetric matrix pencil through LAPACK `ggevx`, preserving `alpha`/`beta` data and returning balancing data and reciprocal condition estimates. |
| Generalized real nonsymmetric balancing and right-vector backtransform | yes | yes | n/a | n/a | Dense projected real nonsymmetric pencil balancing helpers through LAPACK `ggbal` and `ggbak`. |
| Generalized real Hessenberg reduction | yes | yes | n/a | n/a | Dense projected real QZ building block through LAPACK `gghrd`, assuming the second matrix is already upper triangular. |
| Generalized real Hessenberg Schur factorization | yes | yes | n/a | n/a | Dense projected real QZ iteration through LAPACK `hgeqz`, assuming generalized Hessenberg/upper-triangular input. |
| Generalized real Schur factorization | yes | yes | n/a | n/a | Dense projected real generalized Schur/QZ factorization through LAPACK `gges`, preserving `alpha`/`beta` data and finite ratios. |
| Generalized real Schur reordering | yes | yes | n/a | n/a | Dense projected real generalized Schur/QZ block reordering through LAPACK `tgexc`, preserving aligned `alpha`/`beta` data. |
| Generalized real Schur selected subspace condition estimates | yes | yes | n/a | n/a | Dense projected real generalized Schur/QZ selected deflating subspace through LAPACK `tgsen`, returning `PL`, `PR`, and F-norm `DIF` estimates. |
| Generalized real Schur right eigenvectors | yes | yes | n/a | n/a | Dense projected real generalized Schur/QZ eigenvector extraction through LAPACK `tgevc`, unpacked into complex columns. |
| Generalized real Schur eigenpair condition estimates | yes | yes | n/a | n/a | Dense projected real generalized Schur/QZ eigenvalue/eigenvector conditioning through LAPACK `tgsna`. |
| Real Schur factorization and reordering | yes | yes | n/a | n/a | Dispatched real nonsymmetric implicit restart through LAPACK `gees` and `trexc`. |
| Real Hessenberg Schur factorization | yes | yes | n/a | n/a | Dispatched projected upper-Hessenberg-to-real-Schur factorization through LAPACK `hseqr`. |
| Real Schur selected subspace condition estimates | yes | yes | n/a | n/a | Dense projected real Schur block selection through LAPACK `trsen`, returning reciprocal eigenvalue-cluster and invariant-subspace condition estimates. |
| Real Schur right eigenvectors | yes | yes | n/a | n/a | Dense projected real Schur eigenvector extraction through LAPACK `trevc`, unpacked into complex columns. |
| Real Schur eigenpair condition estimates | yes | yes | n/a | n/a | Dense projected real Schur eigenvalue/eigenvector conditioning through LAPACK `trsna`. |
| Complex nonsymmetric eigensystem | n/a | n/a | yes | yes | Dispatched Arnoldi Ritz extraction through LAPACK `geev`. |
| Complex Schur factorization and reordering | n/a | n/a | yes | yes | Dispatched complex nonsymmetric implicit restart through LAPACK `gees` and `trexc`. |

## Optional MPLAPACK Binary128 Dense Inventory

These rows are available only when `UNI20_ENABLE_FLOAT128=ON` and `UNI20_BACKEND_MPLAPACK=ON` and the configured
MPLAPACK package provides a real binary128 type. This table covers dense
provider/helper support; algorithm-level binary128 coverage remains in
[Krylov Algorithms](../krylov/algorithms.md).

| component or entry point | `f128` | `cf128` | notes |
| --- | --- | --- | --- |
| Dense vector and matrix primitives | yes | yes | Scalar-generic Krylov host-side helpers. |
| MPBLAS wrapper surface | yes | yes | Current wrapper surface covers projected `gemm`, `gemv`, rank-update, symmetric-rank, and Hermitian-rank operations used by active paths. |
| Checked LAPACK norms, core LU, orthogonal factorizations, and SVD wrappers | yes | yes | Provider wrappers cover `lange`, `lansy`/`lanhe`, `lantr`, `gesv`, `getrf`, `getrs`, `getri`, `gecon`, real `geqrf`/`orgqr` and `gelqf`/`orglq`, plus `gesvd`, `gesdd`, and `gesvdx`. |
| Compact QR and LQ factor application | yes | yes | `Rormqr`/`Cunmqr` and `Rormlq`/`Cunmlq` apply the implicit orthogonal or unitary factors. |
| Bidiagonal SVD wrappers | yes | yes | `Rgebrd`/`Cgebrd`, real `Rbdsqr` and `Rbdsdc`, and `Rormbr`/`Cunmbr` are available. Binary128 BlockTensor truncation uses the full SVD. |
| Dispatched SVD least squares and LU conditioning | yes | yes | `svd_least_squares_op` uses `Rgelss`/`Cgelss`; `lu_rcond_op` uses `Rgecon`/`Cgecon`, with shared precision probes. |
| Tensor/linalg CPU helper probes | yes | n/a | Current probes cover dispatched real one-norm evaluation, dense solve, Q-only and reduced QR/LQ, tensor reductions, and matrix-exponential prescaling in binary128 over `uni20::DenseMatrix`. |
| Broad dense projected real helper inventory | regression | n/a | Quarantined API inventory exercised by the optional MPLAPACK binary128 regression target. |
| Dense projected complex eigensystem and Schur helper inventory | n/a | regression | Quarantined API inventory exercised by the optional MPLAPACK binary128 regression target. |
| Symmetric tridiagonal projected eigensystem | yes | n/a | Uses MPLAPACK `Rsterf`/`Rsteqr`; this is the projected problem behind real and complex Hermitian Lanczos. |
| Real nonsymmetric projected eigensystem and Schur kernels | yes | n/a | Active wrapper surface covers `Rgeev`, `Rgees`, `Rhseqr`, and `Rtrexc`. |
| Complex nonsymmetric projected eigensystem and Schur kernels | n/a | yes | Active wrapper surface covers `Cgeev`, `Cgees`, and `Ctrexc`. |

## Related Documentation

- [BLAS/LAPACK mdspan wrappers](blas_lapack_wrappers.md)
- [Mdspan linear algebra dispatch](mdspan_dispatch.md)
- [MPLAPACK binary128 setup](mplapack_binary128.md)
- [Krylov precision validation](../krylov/precision_validation.md)
- [Dense linalg source map](../../src/uni20/linalg/)
- [LAPACK provider source map](../../src/uni20/backend/lapack/)
