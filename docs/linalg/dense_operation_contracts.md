# Dense Operation Contracts

The API comments in [`linalg/ops/`](../../src/uni20/linalg/ops/) define the
dimensions, mutation, and output meaning of each dense operation. This guide
explains how to use the fixed-output and destructive spectral interfaces.
For preserving and consuming value operations such as `eigh`, `qr`, and `svd`,
see the [Tensor operation inventory](../tensor/operations.md#dense-linear-algebra-support).

A dense product, solve or factorization can return different result bits if the
selected numerical provider changes its reduction order between calls. For replay,
fix the backend and driver as well as the input. For spectral routines, this also
fixes the choice of algorithm for resolving signs and degenerate subspaces.
[Bitwise reproducibility](../architecture/reproducibility.md)

## Fixed Outputs and Backend Selection

`gemm`, `gemv`, `set_matrix`, and `matrix_exponential` write existing storage;
they do not resize it. In contrast, `assign_product` can resize an owning
output. The following GEMM overwrites `C` without reading its old elements:

```cpp
#include <uni20/linalg/ops/gemm.hpp>
#include <uni20/tensor/tensor.hpp>

uni20::DenseMatrix<double> A(2, 3), B(3, 4);
// Fill A and B with the input matrices.
uni20::DenseMatrix<double> C(uni20::uninitialized, 2, 4);
uni20::linalg::gemm(C, 1.0, A, B, 0.0); // C = A * B
```

GEMM/GEMV outputs must not overlap their inputs. Transposed and conjugated
views express the operation on the input; a provider must honor those view
semantics. A pointer-shaped storage handle alone is not enough to establish
BLAS compatibility.

An explicit selector is the first argument, for example
`gemm(CpuReferenceBackend{}, C, 1.0, A, B, 0.0)` within `uni20::linalg`.
Otherwise, the operands' storage policy selects the backend candidates.
Backend support for a scalar, layout, or memory domain is separate from the
mathematical contract. See [kernel dispatch](../architecture/kernel_dispatch.md)
for eligibility, runtime decline, and error handling, and
[provider coverage](dense_blas_lapack_coverage.md) for the implemented routines.

## Working Precision

`gemm`, `gemv`, `assign_product`, `add_product`, square solves, QR/SVD least squares, LU factorization, and
matrix-form logarithmic determinants, QR/LQ, self-adjoint and general eigensystems,
SVD and truncated SVD accept an explicit `Precision` for both
fixed and runtime scalar types. For example, the native GEMM above also accepts:

```cpp
auto p = uni20::precision_of(A);
uni20::linalg::gemm(C, 1.0, A, B, 0.0, p);
```

With `beta == 1`, the CPU reference kernels for GEMM and GEMV add the old
output directly at the working precision. Multiplication by `(1, 0)` could
otherwise change a signed zero or turn the finite component of `(inf, 5)`
into a NaN. In exact mode this shortcut requires an exact one. An approximate
one still multiplies the old output, so an output fixed at exact precision
rejects the result. This also applies when GEMM has zero `alpha` or an empty
inner dimension.

A fixed scalar requires its native precision. Synchronous calls reject
incompatible requests before output mutation or resizing. Without an explicit
request, runtime operations infer precision from participating tensor defaults,
with exact defaults neutral.
GEMM and GEMV include the output default when `beta` is nonzero. Differing finite
defaults require an explicit choice. A finite input below the selected
precision is rejected before preparing the output, as described in the
[precision policy](../tensor/precision_policy.md). These arguments do not extend provider
coverage to other operations. See the [generic precision contract](../tensor/scalar_policy.md#generic-precision),
[square solves](linear_solve.md#working-precision), [least squares](least_squares.md), and [LU precision policy](lu.md#precision-and-providers).

For real MPFR GEMM and GEMV the direct CPU loop reads stored operands
in place, rounding wider inputs before the multiply-add. Fusing a term
with the running sum can change the last bits compared with rounding
the product separately. Complex GEMV uses element-wise conversion and
ordinary complex multiplication and addition. See the
[vector residual example](../tensor/precision_policy.md#matrix-products).

`lu_rcond` always uses its owning LU factors' precision and retained original
norms (or an explicitly supplied norm); it does not take a new precision.

For decompositions, the input matrix alone supplies the inferred precision;
preexisting output defaults do not participate. Approximation requires finite
precision, including for all-exact inputs and empty shapes. `qr(A, p)`,
`lq(A, p)`, `eigh(A, p[, triangle])`, `svd(A, p[, options])`,
`singular_values(A, p)` and `svd_left/right(A, p[, extent[, driver]])` apply it explicitly.
Destructive forms place `p` before optional settings; `nonsymmetric_eigen`
places it after the required vector flag. Owning outputs and successful
workspaces record `p`; output views preserve parent defaults.
Async precision validation occurs inside the scheduled task. A failed
preserving call leaves its input readable; a failed consuming call propagates
the error to its input writer epoch as well as every result epoch. The
synchronous guarantee of rejection before consumption does not apply to a
consuming async call. See the [async failure contract](../tensor/operations.md#failures).
See [MPFR decompositions](mplapack_mpfr.md#dense-decompositions) and the
[binary80 adapter](mplapack_binary80.md) for provider
coverage, workspace handling and async behavior.

## Norms and Initialization

For a matrix `A`, `MatrixNorm` selects:

| Choice | Definition |
|---|---|
| `MaxAbs` | Largest `abs(A[i,j])`. |
| `One` | Largest column sum of `abs(A[i,j])`. |
| `Infinity` | Largest row sum of `abs(A[i,j])`. |
| `Frobenius` | Square root of the sum of `abs(A[i,j])²`. |

Here `abs` is mathematical complex magnitude, not the sum of the magnitudes
of the real and imaginary components. All four choices give zero if either
dimension is zero. For synchronous Tensor inputs, `matrix_norm(A, kind)`
returns a real rank-zero Tensor with the input's owning storage policy;
`matrix_norm_host(A, kind)` returns a host C++ scalar. These differ in result
residency, not norm definition.

For `Async<Tensor>` inputs, both functions return their respective results
wrapped in `Async`: a scalar Tensor for `matrix_norm`, and a real C++ scalar
for `matrix_norm_host`. The `_host` suffix describes result residency; it
does not imply blocking evaluation.

`set_matrix(A, diagonal, off_diagonal, region)` also accepts rectangular
matrices. `Upper` selects `row <= column`, `Lower` selects `row >= column`,
and `All` selects every entry. Unselected entries are unchanged. Thus an
identity initialization requires `All` (the default); setting only `Upper`
does not clear any existing lower-triangular entries.

## Matrix Exponential

`matrix_exponential(output, input, time)` computes `exp(time * input)`, not
entrywise exponentiation. Both matrices have the same square shape. Complex
time can require complex output even for real input. The current CPU
implementation copies its input before writing output, but that is not a
general overlap guarantee across backends or Async wrappers. Async fixed
input/output operations require distinct epoch queues.

The CPU implementation recognizes exactly real, exactly skew-symmetric
`time * input` matrices of order two or three. For a planar generator
`[[0, -theta], [theta, 0]]`, it evaluates the analytical rotation using scalar
`sin(theta)` and `cos(theta)` at the original angle, including complex storage
whose entries have zero imaginary parts. The 3x3 path uses Rodrigues' formula
when its rotation angle is representable. These computations retain the
underlying real scalar's precision and range.

The shared Padé algorithm compares the one-norm with the first four bounds
below, choosing the lowest eligible degree. Above the fourth bound it uses
degree 13. The last bound controls scaling of the fourth- and sixth-power
norm estimates. Real and complex matrices use the precision of the real
component. Float retains the conservative double bounds. The table shows
rounded values for orientation.

| Significand bits | θ₃ | θ₅ | θ₇ | θ₉ | θ₁₃ |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 24 or 53 | 0.0149559 | 0.253940 | 0.950418 | 2.09785 | 5.37192 |
| 64 | 0.00419685 | 0.118481 | 0.551704 | 1.37599 | 4.02461 |
| 113 | 0.0000146053 | 0.00396841 | 0.0487820 | 0.208803 | 1.09578 |

For the diagonal Padé approximant `r_m`, expand
`log(r_m(z)) - z = sum c_k z^k` about zero. Higham's backward-error bound
uses the positive root of `sum |c_k| θ^(k-1) = 2^(-p)` for precision `p`.
One way to reproduce the coefficients is to differentiate first. For
`r_m(z) = P(z)/P(-z)` with leading coefficient `a_m` of `P`, the derivative
of the error for the odd degrees above is `a_m² z^(2m) / (P(z) P(-z))`.
Expand the reciprocal and integrate term by term. The 64- and 113-bit
bounds are rounded down and stored as binary chunks to preserve those bits.
These bounds control approximation error. The solve and subsequent
squarings also incur rounding error.

The algorithm solves `(V - U)Y = 2U` and forms the rational approximant `I + Y`.
For strictly upper triangular `A = time * input`, the entries on and below
the diagonal are exactly zero. The LU solve needs no row swaps, so `Y` has
a zero diagonal and `I + Y` has an exact unit diagonal. The degree-13 branch
evaluates exactly lower triangular input using
`exp(A) = transpose(exp(transpose(A)))`, with or without prescaling. Strictly
lower triangular input therefore also starts repeated squaring with an exact
unit diagonal. The infinity-norms of the transposed fourth and sixth powers
give the original powers' one-norms for choosing the number of squarings.

For general degree-13 input, if the LU of the Padé denominator swaps rows,
the algorithm also factors its transpose. If that factorization succeeds
without swaps, it solves the transposed system and transposes the update back.
The denominator and right-hand side commute in exact arithmetic. This choice
can keep pivot-induced errors in small entries from growing during squaring.

Binary64 host and CUDA regression cases cover graded bidiagonal chains with a
nonzero corner, their transposes, and signed dense matrices with large lower
entries and tiny upper entries. The exact unit-diagonal property above applies
to strictly triangular input. Dense rank-one cancellation and strongly graded
tridiagonal matrices with reciprocal off-diagonals remain outside the accuracy
guarantee. See the [measurements and scope decision](https://github.com/Uni20-dev/uni20/issues/333).

GEMM, matrix norms and the LU solve dispatch in the input memory domain.
With cuSOLVER enabled, CUDA accepts strided device matrices with matching
fp32, fp64 or corresponding complex element types. Input and output must be
on the same device. CUDA matrix exponentiation requires synchronous dispatch.
An Async CUDA exponential reports `requires synchronous dispatch` on its output
before allocating workspace or acquiring a stream. The host Async path accepts
immediate or Async time. A real matrix with complex time requires complex input
storage on CUDA. Work matrices stay on that device. Norms, LU status and the degree-13 pivot sequences are
read on the host for control flow.

CUDA uses the general Padé algorithm for all matrix orders. At very large norms,
repeated squaring can amplify roundoff in both magnitude and phase, even when
the exact exponential is unitary. The general path therefore has no guarantee
of unitarity or phase accuracy for arbitrarily large skew-Hermitian inputs.
Finite, bounded output alone is insufficient evidence of an accurate result.

## Destructive Eigensystems

These interfaces require preallocated outputs and do not preserve their
input workspaces. Make a copy first when the original matrix is still needed.

| Operation | Input/workspace | Successful output |
|---|---|---|
| `symmetric_tridiagonal_eigen` | Real diagonal of length `n` and subdiagonal of length `n-1` (both empty for `n=0`). | Diagonal becomes ascending eigenvalues; subdiagonal is destroyed. Requested `n x n` vectors are orthonormal columns. |
| `nonsymmetric_eigen` | Real or complex `n x n` matrix, destroyed. | Length-`n` complex eigenvalues and optional `n x n` complex right eigenvectors. |
| `schur` | Real or complex `n x n` matrix, overwritten by `T`. | Length-`n` complex eigenvalues and optional `n x n` Schur vectors `Q`. |
| `hessenberg_schur` | Real upper-Hessenberg `n x n` matrix, overwritten by `T`. | Same output interpretation as real `schur`, relative to the supplied Hessenberg matrix. |

For nonsymmetric eigenanalysis, column `j` is the right eigenvector satisfying
`A * v = eigenvalues[j] * v`, with unit Euclidean norm. The eigenvalues are not
sorted. Real input produces consecutive conjugate pairs, positive imaginary
part first. Uni20 unpacks the provider's real representation into ordinary
complex columns. See [LAPACK GEEV](https://www.netlib.org/lapack/double/dgeev.f)
for the underlying normalization and pair convention.

The host LAPACK backend checks every logical input entry for NaN and
infinity before calling `geev`, including the packed path and calls
without eigenvectors. Under the throwing error policy the failure is
`uni20::lapack::LapackError` with routine `geev` and `info() == -4`.
Uni20 assigns this code to identify the matrix argument `A`. The
provider has not run at this point.

For `symmetric_tridiagonal_eigen`, pass a final finite `Precision p` for
`mpreal`. Both input spans must contain exact values or values with at
least `p` bits. The operation validates both spans before modifying either
output. It rounds inputs with extra bits and writes the eigenvalues and
requested vectors at `p`. With `compute_vectors == false`, the supplied
vector tensor keeps its previous precision. The binary80 and MPFR host
kernels allocate an $n \times n$ dense workspace even for eigenvalues alone.
They target small projected problems.

For tridiagonal input, vectors belong to the supplied tridiagonal matrix;
they do not include any earlier dense-to-tridiagonal transformation. Likewise,
`hessenberg_schur` initializes its own `Q` instead of accumulating a prior
Hessenberg reduction. Its input must already have zeros below the first
subdiagonal. [LAPACK STEQR](https://www.netlib.org/lapack/double/dsteqr.f)
describes the tridiagonal eigenvalue ordering and vector convention.

When the vector flag is false, vector elements are unchanged and the vector
shape is ignored. The API still requires a tensor argument of a supported
type: a `0 x 0` host tensor of the appropriate scalar type is suitable for
the LAPACK path. It is not a null-pointer overload. Workspaces and requested
outputs must not overlap.

Convergence failures use Uni20's error policy. These interfaces do not return
partial-result diagnostics or roll back overwritten workspaces. Do not treat
their output buffers as successful results after an error.

## Schur Vectors and Reordering

Schur decomposition gives `A = Q * T * adjoint(Q)`. For real input, `Q` is
orthogonal and `T` is upper quasi-triangular with real 1x1 and 2x2 diagonal
blocks. For complex input, `Q` is unitary and `T` is upper triangular.
Schur vectors are generally different from eigenvectors; no eigenvalue
sorting is requested by the decomposition.

`reorder_schur(T, Q, from, to, update_vectors)` moves a diagonal block using
**zero-based matrix row indices**, not ordinal block numbers. The form must
already be in Schur canonical form, as returned by `schur`. For real 2x2
blocks, either row selects the block, and the final start row can differ from
`to` because of block sizes. Uni20 does not return LAPACK's adjusted index.
Complex forms move individual diagonal entries. Both indices must be less
than the matrix order; an empty form has no valid reordering call.

With vector updates enabled, supply the existing Schur vectors in `Q`; they
change along with `T` to preserve the
decomposition of the original matrix. With updates disabled, its elements
are unchanged. Any separately saved eigenvalue array is also unchanged and
must not be assumed to match the new block order. A failed real block swap
may leave a partially reordered form. These are the semantics of
[LAPACK TREXC](https://www.netlib.org/lapack/double/dtrexc.f), with indices
translated from one-based provider indexing at the Uni20 boundary.
