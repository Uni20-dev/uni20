# Mdspan Linear Algebra Dispatch Plan

**Status:** implemented first vertical slices plus forward plan. The mdspan
linalg dispatch layer now covers GEMM/GEMV, accessor-respecting CPU fallbacks,
full and partial sum reductions, full inner-product and stable-norm reductions,
Tensor output-shape preparation, matrix products, explicit copy/materialization,
matrix initialization and exponential front ends, and the LAPACK projected
eigensystem/Schur operations used by native Krylov. Broader BLAS/LAPACK
coverage and domain-aware prepared operands remain design work.

This note records the implemented mdspan wrappers over the existing Uni20
BLAS/LAPACK backend layer and the next steps for extending them. These wrappers
are the first real consumer of the kernel-dispatch design in
[`../architecture/kernel_dispatch.md`](../architecture/kernel_dispatch.md).

The static CPO name in this note is `kernel_accepts_types(...)`. It returns a
`KernelTypeAcceptance` value (`no`, `maybe`, or `yes`) for the C++ argument
types. It does not inspect extents, strides, pointer values, library
availability, or device state. Those checks belong to the runtime attempt,
`try_kernel(...)`.

Related notes:

- [`../architecture/backend_dispatch.md`](../architecture/backend_dispatch.md) - compile-time capability,
  runtime attempt, and fallback contract.
- [`../architecture/kernel_dispatch.md`](../architecture/kernel_dispatch.md) - operation tags and ordered
  backend lists.
- [`blas_lapack_wrappers.md`](blas_lapack_wrappers.md) -
  first concrete mdspan BLAS/LAPACK wrapper layer above the existing provider
  facades.
- [`../tensor/dispatch_and_view_semantics_draft.md`](../tensor/dispatch_and_view_semantics_draft.md)
  - tensor/front-end operation roles versus resolved mdspan leaf kernels.
- [`../tensor_network/sparse_matrix.md`](../tensor_network/sparse_matrix.md) - sparse Matrix Market helpers and current matrix
  vocabulary.
- [`mplapack_binary128.md`](mplapack_binary128.md) - current
  binary128 LAPACK provider setup.

## Goal

The tensor/linalg frontend should accept tensor views rather than a Krylov-only
matrix class or vendor-specific pointer API. Once it has selected a backend
list, fixed-operation dispatch should use normalized mdspecs. The
selected backend lowers those descriptors to execution-domain mdspans for its
lower-level implementation.

The intended contract is:

1. Compile-time checks decide whether a backend is even a candidate for the
   operand types.
2. Runtime checks decide whether a particular view instance can be represented
   by the backend call.
3. The backend performs the operation or declines cleanly.

For LAPACK, this means the type-level check verifies host-accessible scalar
storage with a supported scalar type and the required rank/mutability. The
runtime check verifies details such as extents fitting `blas_int` and matrix
strides being representable by LAPACK.

Matrix operands for this layer are rank-2 views. Vector operands such as
eigenvalue arrays, Householder coefficients, pivots, and work/result vectors are
rank-1 views. Rank is therefore an immediate compile-time filter in the linalg
concepts, not a runtime LAPACK-layout check.

## Existing Inputs

Uni20 already has the pieces to build on:

- `uni20::StridedMdspanLike` and `uni20::MutableStridedMdspanLike` in
  `src/uni20/mdspan/concepts.hpp`.
- Checked LAPACK wrappers in `src/uni20/backend/lapack/lapack.hpp`.
- Provider-specific unchecked wrappers under `src/uni20/backend/lapack/reference`
  and `src/uni20/backend/lapack/mplapack`.
- The owning `uni20::DenseMatrix<T, LayoutPolicy>` Tensor alias in
  `src/uni20/tensor/tensor.hpp`.
- Krylov dense subspace helpers in `src/uni20/krylov/dense_subspace.hpp`.

The abandoned `../cytnx-mdspan` prototype is useful for operation-tag examples
and diagnostic formatting, but Uni20 should not copy its `std::variant` dispatch
funnel for the first pass. Uni20's current draft design uses an ordered backend
list with a type-level capability CPO and a runtime attempt CPO.

## Non-Goals

- Do not redeclare raw Fortran symbols in the mdspan layer. It should call the
  existing `uni20::lapack::*` wrappers.
- Do not make MPLAPACK a separate front-end backend. MPLAPACK is the configured
  provider beneath `uni20::lapack` for supported binary128 types.
- Do not add hidden copies in strict low-level `try_kernel(...)` wrappers as a
  surprise fallback. Prepared-view helpers may materialize input-only operands
  into explicit scratch matrices, and higher-level tensor operations may own
  output copy-back policy deliberately.
- Do not introduce runtime `std::variant` backend selection yet. It can be
  layered on later as another backend-list entry if Python or plugin boundaries
  need it.

## Layer Shape

The final layering should look like this:

1. **Tensor/linalg front end**
   - Accepts Uni20 tensors, tensor refs, matrix adaptors, or explicit mdspans.
   - Derives or receives a backend selector.
2. **Kernel dispatch**
   - Walks an ordered backend list for an operation tag.
   - Uses `kernel_accepts_types(...)` / detected `try_kernel(...)`.
   - Calls the first backend whose runtime `try_kernel(...)` succeeds.
   - Passes fixed existing operands as normalized `MdspecLike`
     refinements.
   - Retains tensor or shared-storage objects only for operation-declared
     replaceable outputs.
3. **Backend lowering**
   - May prepare an output, for example a replaceable output with
     `prepare_output(...)`, and still decline; a later backend may reuse or
     replace it.
   - Declines only while a later backend can still run the operation: before
     changing an input or a value the operation reads, and before committing a
     result.
   - Interprets or acquires normalized descriptors in the backend's execution
     domain.
   - Produces resolved mdspan-like views or provider descriptors.
4. **Linalg leaf kernel**
   - Converts extents, strides, storage orientation, view-derived readable
     transforms, and triangle flags to the vendor wrapper call.
   - Does not participate in operation-tag redispatch.

Descriptor normalization preserves rather than projects the operand. Future
symmetry-aware, distributed, file-backed, and remote-storage descriptors must
retain their sector metadata, distribution, communicator, file mapping, or
resource identity through dispatch. Extracting a descriptor never implies a
dense conversion, host transfer, or data acquisition.

Public bare-mdspan convenience calls may require an explicit backend selector
because they cannot derive a default Uni20 backend stack. They pass a
const-normalized input and mutable output directly through the same
mdspec dispatch boundary. Resolved-mdspan functions below the backend
are lower-level Uni20 module or provider interfaces and do not participate in
the operation-tag dispatch walk.

## Mdspan Concepts

The first implementation refines the existing Uni20 mdspan concepts instead of
introducing unrelated concept names. Generic rank filters are not specific to
linalg and live with the mdspan concepts. The linalg layer should then add
scalar-family and host-addressability refinements.

Implemented generic mdspan refinement:

```cpp
template <class View, std::size_t Rank>
concept RankedStridedMdspanLike =
    uni20::StridedMdspanLike<std::remove_cvref_t<View>> &&
    std::remove_cvref_t<View>::rank() == Rank;

template <class View, std::size_t Rank>
concept MutableRankedStridedMdspanLike =
    uni20::MutableStridedMdspanLike<std::remove_cvref_t<View>> &&
    std::remove_cvref_t<View>::rank() == Rank;
```

Candidate linalg refinements:

```cpp
template <class View>
concept LinalgMatrixView =
    RankedStridedMdspanLike<View, 2> &&
    uni20::RealOrComplex<
        std::remove_cv_t<typename std::remove_cvref_t<View>::element_type>>;

template <class View>
concept MutableLinalgMatrixView =
    MutableRankedStridedMdspanLike<View, 2> &&
    LinalgMatrixView<View>;

template <class View>
concept LinalgVectorView =
    RankedStridedMdspanLike<View, 1> &&
    uni20::RealOrComplex<
        std::remove_cv_t<typename std::remove_cvref_t<View>::element_type>>;

template <class View>
concept MutableLinalgVectorView =
    MutableRankedStridedMdspanLike<View, 1> &&
    LinalgVectorView<View>;

template <class View>
concept RealLinalgMatrixView =
    RankedStridedMdspanLike<View, 2> &&
    uni20::Real<
        std::remove_cv_t<typename std::remove_cvref_t<View>::element_type>>;

template <class View>
concept ComplexLinalgMatrixView =
    RankedStridedMdspanLike<View, 2> &&
    uni20::Complex<
        std::remove_cv_t<typename std::remove_cvref_t<View>::element_type>>;

template <class View>
concept RealLinalgVectorView =
    RankedStridedMdspanLike<View, 1> &&
    uni20::Real<
        std::remove_cv_t<typename std::remove_cvref_t<View>::element_type>>;

template <class View>
concept ComplexLinalgVectorView =
    RankedStridedMdspanLike<View, 1> &&
    uni20::Complex<
        std::remove_cv_t<typename std::remove_cvref_t<View>::element_type>>;

template <class View, std::size_t Rank>
concept HostRawAddressableRankedView =
    RankedStridedMdspanLike<View, Rank> &&
    raw_host_accessor_v<typename std::remove_cvref_t<View>::accessor_type> &&
    raw_data_handle_compatible_v<std::remove_cvref_t<View>>;

// From src/uni20/mdspan/conjugate_accessor.hpp:
// accessor_applies_conjugation_v<Accessor>
// mdspan_needs_conjugation_v<View>

template <class View, std::size_t Rank>
concept BlasScalarRankedView =
    HostRawAddressableRankedView<View, Rank> &&
    uni20::BlasScalar<
        std::remove_cv_t<typename std::remove_cvref_t<View>::element_type>>;

template <class View, std::size_t Rank>
concept LapackScalarRankedView =
    HostRawAddressableRankedView<View, Rank> &&
    uni20::LapackRealOrComplex<
        std::remove_cv_t<typename std::remove_cvref_t<View>::element_type>>;
```

The exact names can change, but the split matters:

- `StridedMdspanLike`: structural mdspan-like API with runtime strides.
- `RankedStridedMdspanLike<View, Rank>`: structural mdspan-like API plus a static
  rank requirement; this belongs in the generic mdspan layer and is implemented
  in `src/uni20/mdspan/concepts.hpp`.
- `LinalgMatrixView` and `LinalgVectorView`: rank-specific real-or-complex
  linalg operands.
- `RealLinalgMatrixView`, `ComplexLinalgMatrixView`,
  `RealLinalgVectorView`, and `ComplexLinalgVectorView`: longer names for
  operations that need a specific scalar family.
- `HostRawAddressableRankedView`: memory can be passed to a host pointer ABI.
  A pointer-like `data_handle_type` alone is not enough to prove this. Accessor
  semantics matter: a conjugating accessor can preserve the original pointer
  handle while changing the values returned by `access(...)`. Provider-facing
  direct concepts should therefore distinguish "storage handle can be passed to
  the ABI" from "the accessor is identity-like or otherwise explicitly lowered
  into provider transform metadata". The default direct-memory case is an
  mdspan with `uni20::default_accessor<T>`. Import a supported standard mdspan with `uni20::mdspan{view}` before provider dispatch. Other accessors
  are direct only when the wrapper recognizes and lowers their semantics. The BLAS
  adapter currently treats Uni20's C++26-style `conjugated_accessor` as
  lowerable for readable inputs because it maps to `MatrixTransform`; arbitrary
  transform accessors still require materialization or a generic path.
- `BlasScalarRankedView` and `LapackScalarRankedView`: element type is exactly
  supported by the configured BLAS or LAPACK layer. These are backend
  refinements, not base linalg concepts. Keep both names because BLAS and LAPACK
  coverage may diverge for extension scalar types.
- `accessor_applies_conjugation_v` and `mdspan_needs_conjugation_v` live in
  `src/uni20/mdspan/conjugate_accessor.hpp`. The generic mdspan `conj(...)`
  helper returns a read-only conjugating accessor view for complex mdspans,
  cancels to the const original view when applied twice, and is a no-op for
  non-complex values while still returning a const identity mdspan view. A
  `conj(Tensor)` returns a tensor view whose mdspan accessor advertises the
  same trait, so the mdspan-to-BLAS adapter discovers
  conjugation from the accessor instead of from tensor-specific side metadata.
  The accessor follows the C++26 `std::linalg::conjugated_accessor` direction
  in WG21 P3050R3, but Uni20 keeps `uni20::conj` as the value-level
  customization point instead of adopting `conj-if-needed` terminology.
- mutability constraints belong to each operation.
- Generic writable/LHS operands should be structural views with ordinary
  raw/default-style accessors. Component views such as `real(x)` and `imag(x)`
  are slice-like structural views with adjusted handles and strides, not proxy
  accessor adaptors. Writable proxy or semantic-transform accessors are special
  operation-specific cases that need an explicit assignment law and backend
  lowering. The general policy is in
  `docs/tensor/dispatch_and_view_semantics_draft.md`.

The implementation can add named mutable real/complex aliases such as
`MutableRealLinalgVectorView` when call sites become clearer, but the important
policy is that the short names are real-or-complex and the longer names state a
specific scalar family.

The compile-time check should reject device accessors, arbitrary transform
accessors, unsupported scalar types, rank mismatches, and const outputs before
the function body is instantiated. A transform accessor can still be eligible
when it exposes raw host storage and declares a BLAS-lowerable operation such as
accessor-level conjugation through a trait.

## Parameter Order

New Uni20 linalg and kernel APIs should put mutable outputs first. This applies
to mdspan leaf wrappers, tensor-facing linalg wrappers, and backend
runtime-attempt overloads.

Examples:

```cpp
matvec(y, A, x);
gemm(C, alpha, A, B, beta);
self_adjoint_eigh(eigenvalues, matrix_work);
schur(schur_form, schur_vectors, eigenvalues, matrix_work);
```

For update operations, the updated object is both input and output, but it still
appears first. API tags and backend selectors appear before outputs; options
that are ordinary configuration values follow the required operands unless they
must prefix a parameter pack. Older draft documents may still contain
BLAS/LAPACK-style output-last examples; new code should use the prefix-tag,
output-first convention unless an external ABI boundary forces another order.

## Mdspan BLAS/LAPACK Wrapper Layer

The first concrete implementation target is a new mdspan wrapper layer above
the existing BLAS/LAPACK backend facades. The detailed plan lives in
[`blas_lapack_wrappers.md`](blas_lapack_wrappers.md).

The important split is:

- `src/uni20/backend/blas` and `src/uni20/backend/lapack` remain provider and
  ABI facades. They own vendor detection, LP64/ILP64 details, raw declarations,
  checked LAPACK status handling, and MPLAPACK provider overloads.
- the new `src/uni20/linalg` mdspan wrapper layer owns view interpretation:
  ranked mdspan concepts, mdspan-storage-first `MdspanMatrixStage` descriptors,
  derived provider-ready `BlasReadableMatrix` and `BlasWritableMatrix` objects,
  transform helpers, direct no-copy runtime acceptance or decline, prepared
  input temporaries, and operation-specific rewrites such as row-major GEMM
  output handling.
- operation-tag backend implementations wrap the mdspan helpers; the descriptor
  helpers remain independently testable below the generic backend-list
  dispatcher.

This keeps dense linalg policy out of the raw provider wrappers while giving the
kernel-dispatch design a real, testable leaf-kernel boundary.

The staging object should store logical mdspan extents, the non-unit stride,
and the integer mdspan axis whose stride is `1`. It should not store a BLAS
transpose flag. Helpers derive the provider-ready BLAS rows, columns, leading
dimension, and readable-input transform from those storage facts plus accessor
metadata such as conjugation.

## Kernel Dispatch Interface

The mdspan linalg layer supplies lower-level implementations used by the
operation-tag model. The fixed-operand operation families select from tensor
policy, normalize each fixed operand once, and dispatch those descriptors to
the candidate backends. This includes copy, GEMM, GEMV, elementwise transforms,
reductions, matrix initialization and exponentiation, and the fixed-output
LAPACK eigensystem, Schur, and SVD operations. Each selected host backend
acquires access and calls its ordinary mdspan implementation. GEMV additionally
lowers rank-one BLAS increments before LAPACK workspace policy enters the
picture.

Backend CPOs put the backend value first, then the operation tag, then ordinary
reference parameters matching the public call order. A separate
`state_type<State>` / `backend_type<Backend>` tag layer is not needed for the
first pass.

```cpp
#include <uni20/linalg/operation_tags.hpp>

struct BlasBackend {};
struct CpuReferenceBackend {};

template <MutableRankedMdspecLike<2> C, class Alpha,
          RankedMdspecLike<2> A, RankedMdspecLike<2> B, class Beta>
consteval auto
kernel_accepts_types(BlasBackend const&, gemm_op const&, C&, Alpha const&,
                     A&, B&, Beta const&)
{
  if constexpr (/* host, same scalar, BLAS scalar, rank-2 writable/readable */) {
    return kernel_types_maybe; // strides and transforms are runtime
  } else {
    return kernel_types_no;
  }
}

template <class C, class Scalar, class A, class B>
KernelAttempt try_kernel(BlasBackend, gemm_op, C& c, Scalar alpha, A& a,
                         B& b, Scalar beta)
{
  auto c_access = acquire_host_write_access_sync(c);
  auto a_access = acquire_host_read_access_sync(a);
  auto b_access = acquire_host_read_access_sync(b);
  return uni20::linalg::blas::try_gemm(
      c_access.mdspan(), alpha, a_access.mdspan(), b_access.mdspan(), beta);
}
```

`try_kernel(...)` assumes dispatch has already obtained a non-`no` result from
`kernel_accepts_types(...)`. Its template parameters can be unconstrained.
When two execution overloads share a call shape, a constraint may select
between implementations, for example native BLAS and binary80 GEMM. A
constrained lower-level helper whose callability establishes eligibility must
retain its constraints. See [the type-domain contract](../architecture/kernel_dispatch.md#expressing-the-accepted-type-domain).

The tensor frontend normalizes fixed operands before calling the generic
dispatcher:

```cpp
auto c_span = mdspec_of(c);
auto a_span = mdspec_of(std::as_const(a));
auto b_span = mdspec_of(std::as_const(b));

dispatch_kernel(backend_list{BlasBackend{}, CpuReferenceBackend{}},
                gemm_op{}, c_span, alpha, a_span, b_span, beta);
```

Here `c`, `a`, and `b` model the appropriate tensor-view concepts, while the
operation-tag customization receives their normalized mdspecs. Direct
calls such as `blas::try_gemm(...)` operate below dispatch on resolved mdspans.

The first LAPACK wrapper can then use the same pattern with richer operand
rules:

```cpp
#include <uni20/linalg/backend_selector.hpp>
#include <uni20/linalg/operation_tags.hpp>

template <class D, class E, class Z>
consteval auto
kernel_accepts_types(LapackBackend const&,
                     symmetric_tridiagonal_eigen_op const&,
                     D&, E&, Z&)
{
  if constexpr (mutable_lapack_candidate_real_vector<D> &&
                mutable_lapack_candidate_real_vector<E> &&
                mutable_lapack_candidate_matrix<Z>) {
    return kernel_types_maybe; // extents, strides, and aliasing are runtime
  } else {
    return kernel_types_no;
  }
}

template <class D, class E, class Z>
KernelAttempt try_kernel(LapackBackend,
                          symmetric_tridiagonal_eigen_op op,
                          D&& diagonal, E&& subdiagonal, Z&& eigenvectors)
{
  auto vectors = try_lapack_writable_matrix(eigenvectors);
  if (!vectors) {
    return KernelAttempt::unsupported_layout;
  }

  // Allocate LAPACK work and call sterf or steqr through the checked wrappers.
  return KernelAttempt::success;
}
```

The workspace query and allocation in this example are LAPACK work storage, not
operand materialization. The wrapper still counts as direct if it does not copy,
pack, transpose, or conjugate the user-visible matrix/vector operands.

`kernel_accepts_types(...)` should stay type-level. It should not inspect
runtime strides, sizes, pointer values, or backend state. The dispatcher
inspects its result type through unevaluated `decltype` and `std::declval`
expressions. The runtime attempt does the value checks and returns a specific
non-success `KernelAttempt` if the selected backend cannot represent this
particular view.

The acceptance constants encode the decision in their types, so the dispatcher
does not need synthetic objects, a tuple, or an explicit type-pack token:

```cpp
template <class Backend, class Op, class... Args>
consteval KernelTypeAcceptance backend_type_acceptance()
{
  using backend_type = std::remove_cvref_t<Backend>;
  using op_type = std::remove_cvref_t<Op>;
  if constexpr (requires {
                  kernel_accepts_types(std::declval<backend_type const&>(),
                                       std::declval<op_type const&>(),
                                       std::declval<std::remove_reference_t<Args>&>()...);
                }) {
    using result_type = std::remove_cvref_t<decltype(kernel_accepts_types(
        std::declval<backend_type const&>(), std::declval<op_type const&>(),
        std::declval<std::remove_reference_t<Args>&>()...))>;
    constexpr auto acceptance = result_type::value;
    if constexpr (acceptance == KernelTypeAcceptance::no) {
      return KernelTypeAcceptance::no;
    } else {
      static_assert(backend_has_try_kernel<backend_type, op_type, Args...>());
      return acceptance;
    }
  }

  return KernelTypeAcceptance::no;
}
```

`kernel_accepts_types(...)` owns type eligibility and may be narrowly
constrained. If it is not callable for the exact argument types, that backend is
a hard `no`; a callable `try_kernel(...)` does not change the result.
`try_kernel(...)` can therefore remain unconstrained, and the dispatcher does
not instantiate it for rejected types. This single-backend query remains a
detail helper. Public code uses
`probe_dispatch_kernel(backends, op, args...)`, which returns `yes` if any
candidate is `yes`, otherwise `maybe` if any is `maybe`, otherwise `no`.

## Implemented Example: Self-Adjoint Eigensolver

The standard dense symmetric/Hermitian eigensolver is now implemented. It
exercises real and complex scalar paths and shows the distinction between type
eligibility and runtime view representability.

### Public Shape

Use an output-first, in-place work-matrix signature:

```cpp
struct SelfAdjointEighOptions {
  bool compute_vectors = true;
  MatrixTriangle triangle = MatrixTriangle::Upper;
};

template <class W, class A>
void self_adjoint_eigh(W&& eigenvalues, A&& matrix_work,
                       SelfAdjointEighOptions options = {});

template <class BackendSelector, class W, class A>
  requires BackendSelectorLike<BackendSelector>
void self_adjoint_eigh(BackendSelector selector, W&& eigenvalues,
                       A&& matrix_work, SelfAdjointEighOptions options = {});
```

`matrix_work` is mutable because LAPACK overwrites its input. If
`compute_vectors` is true, `matrix_work` contains the eigenvectors on return.
If `compute_vectors` is false, `matrix_work` should be treated as destroyed
workspace. The higher-level `eigh(matrix)` value API has a preserving lvalue
form that copies into an explicit column-major temporary and a consuming owning
rvalue form that may reuse the input allocation:

```cpp
auto preserved = eigh(matrix);
auto consumed = eigh(std::move(matrix));
```

Reuse is valid because the matrix is a single update operand: LAPACK's `A`
argument is both the input matrix and, for `jobz = 'V'`, the eigenvector output.
For directly addressable column-major storage, the consuming wrapper transfers
the allocation unchanged. For square row-major storage, it adopts the same
allocation under a column-major `{1, LDA}` mapping, exchanges `Upper` and
`Lower`, and conjugates complex eigenvectors after LAPACK. This preserves a
padded leading dimension and any unused storage tail. A mapping without a
unit-stride axis is copied into column-major work storage instead.

This should not be represented as arbitrary aliasing between independent
parameters. If a higher-level API has separate `input` and `eigenvectors`
arguments, then it should either:

- detect exact full aliasing and lower to the in-place wrapper, or
- reject aliasing and copy `input` into a work matrix before calling LAPACK.

Partial overlap must be rejected. The eigenvalue vector must not alias the
matrix work storage or LAPACK workspace.

The scalar relation is:

```text
matrix element type:      T or uni20::complex<T>
eigenvalue element type:  T
```

So `ssyev`/`dsyev`/`Rsyev` cover real matrices, and
`cheev`/`zheev`/`Cheev` cover complex Hermitian matrices.

### Compile-Time Eligibility

The operation-specific concept can be written in terms of the generic rank and
scalar-family concepts:

```cpp
template <class View>
using view_value_t =
    std::remove_cv_t<typename std::remove_cvref_t<View>::element_type>;

template <class A, class W>
concept SelfAdjointEighOperands =
    MutableLinalgMatrixView<A> &&
    MutableLinalgVectorView<W> &&
    uni20::LapackScalar<view_value_t<A>> &&
    uni20::LapackReal<view_value_t<W>> &&
    std::same_as<view_value_t<W>, uni20::make_real_t<view_value_t<A>>>;
```

For the LAPACK backend this is not quite enough, because LAPACK also needs raw
host-addressable storage:

```cpp
template <class A, class W>
concept LapackSelfAdjointEighOperands =
    SelfAdjointEighOperands<A, W> &&
    HostRawAddressableRankedView<A, 2> &&
    HostRawAddressableRankedView<W, 1>;
```

Then the backend type check is concise:

```cpp
template <class W, class A>
consteval auto
kernel_accepts_types(LapackBackend const&, self_adjoint_eigh_op const&,
                     W&, A&)
{
  if constexpr (LapackSelfAdjointEighOperands<A, W>) {
    return kernel_types_maybe;
  } else {
    return kernel_types_no;
  }
}
```

This rejects, at compile time:

- rank-3 tensors accidentally passed as matrices.
- rank-2 matrices accidentally passed as eigenvalue vectors.
- const output views.
- integer or unsupported scalar types.
- complex eigenvalue output for a Hermitian problem.
- device accessors and arbitrary transform accessors that cannot be passed to a
  host pointer ABI. Accessor-declared conjugation is allowed for readable BLAS
  operands only when the accessor still exposes raw storage and the BLAS
  wrapper knows how to lower or materialize it.

### Runtime Representability

The strict first LAPACK implementation should require direct writable matrix
representation with unit stride along mdspan axis `0`:

```text
matrix_work.rank() == 2          // compile-time checked
matrix_work.extent(0) == n
matrix_work.extent(1) == n
matrix_work.stride(0) == 1
lda = matrix_work.stride(1)
eigenvalues.rank() == 1          // compile-time checked
eigenvalues.extent(0) == n
eigenvalues.stride(0) == 1       // first pass; non-unit vector increments can be added later
```

In descriptor terms, this is `unit_stride_axis == 0` and
`nonunit_stride == stride(1)`. `stride(1) == 1` row-major-like matrices should
initially decline. Real
symmetric value-only solves can probably support row-major-as-transposed by
flipping `uplo`, but complex Hermitian eigenvectors are easy to mishandle
because row-major storage interpreted as column-major storage represents a
transpose. Keeping the first wrapper strict avoids silently returning
conjugated/transposed eigenvector data. A higher-level tensor wrapper can make
an explicit column-major temporary when it wants to support arbitrary strided
inputs.

### Runtime Attempt

The runtime attempt is schematic but should have this shape:

```cpp
template <class W, class A>
KernelAttempt try_kernel(LapackBackend, self_adjoint_eigh_op op,
                          W&& eigenvalues, A&& matrix_work)
{
  auto matrix_stage = try_blas_column_major_writable_stage(matrix_work);
  auto values = try_lapack_contiguous_vector(eigenvalues);
  if (!matrix_stage || !values) {
    return KernelAttempt::unsupported_layout;
  }

  auto const matrix_blas = blas_writable_matrix(*matrix_stage);
  blas_int const rows = matrix_blas.rows;
  blas_int const cols = matrix_blas.cols;
  CHECK_EQUAL(rows, cols);
  CHECK_EQUAL(values->size, rows);

  char const jobz = op.compute_vectors ? 'V' : 'N';
  char const uplo = lapack_triangle(op.triangle);
  blas_int const n = rows;
  blas_int const lda = matrix_blas.leading_dimension;

  using MatrixScalar = view_value_t<A>;
  using Real = view_value_t<W>;

  if constexpr (uni20::LapackReal<MatrixScalar>) {
    MatrixScalar work_query{};
    uni20::lapack::syev(jobz, uplo, n, matrix_blas.data, lda, values->data,
                        &work_query, -1);

    blas_int const lwork = checked_lwork(work_query);
    std::vector<MatrixScalar> work(static_cast<std::size_t>(lwork));
    uni20::lapack::syev(jobz, uplo, n, matrix_blas.data, lda, values->data,
                        work.data(), lwork);
  } else {
    MatrixScalar work_query{};
    std::vector<Real> rwork(heev_rwork_size(n));
    uni20::lapack::heev(jobz, uplo, n, matrix_blas.data, lda, values->data,
                        &work_query, -1, rwork.data());

    blas_int const lwork = checked_lwork(real_part(work_query));
    std::vector<MatrixScalar> work(static_cast<std::size_t>(lwork));
    uni20::lapack::heev(jobz, uplo, n, matrix_blas.data, lda, values->data,
                        work.data(), lwork, rwork.data());
  }

  return KernelAttempt::success;
}
```

The actual helper names can differ, but the responsibilities should stay split:

- `kernel_accepts_types(...)` says this backend can compile for these view
  types, returning `maybe` for direct LAPACK views because extents, strides,
  aliasing, and provider availability are runtime facts.
- `try_blas_column_major_writable_stage(...)` checks the particular extents,
  strides, and writable storage orientation.
- prepared-view helpers may materialize input-only matrices into an owned
  `Matrix` scratch before calling a direct LAPACK wrapper.
- `uni20::lapack::syev/heev` perform the provider-dispatched LAPACK call.
- LAPACK convergence errors throw through the checked wrapper after the backend
  has accepted the operation.

### Tests For This Wrapper

Minimal tests:

- `float`, `double`, `uni20::complex<float>`, and `uni20::complex<double>`.
- binary128 real and complex when MPLAPACK is enabled.
- rank and scalar rejection through `static_assert`.
- runtime decline for a rank-2 view with neither stride equal to `1`.
- runtime decline for `unit_stride_axis == 1` row-major-like matrices until
  that case is explicitly implemented.
- eigenvalues agree with the current Krylov dense helper.
- eigenvectors, when requested, satisfy
  `||A v_i - lambda_i v_i|| / scale` within the scalar-specific tolerance.

## Error Semantics

Low-level `try_kernel(...)` functions return a specific non-success
`KernelAttempt` for a clean runtime decline, which leaves a later backend able to
run the operation: inputs and the values the operation reads are unchanged.
Preparing an output is permitted; see the
[output contract](../tensor/operations.md#output-contract). Once a LAPACK routine has been
called, a terminal positive `INFO` raises a structured
`LapackError`; dispatch must not continue because update operands may already
have been overwritten. A negative `INFO` is an unconditional invariant failure:
it means the provider rejected arguments constructed by the checked Uni20
wrapper. Positive values explicitly documented as usable operation statuses
remain operation-specific return values. Decline categories are stable enum
values rather than backend-constructed strings.

Public convenience wrappers turn "all backends declined" into a structured
`KernelDispatchError`. Its presentation report lists the operation and each
backend's `no`/`maybe`/`yes` type acceptance, together with its structured
runtime result or `not eligible`. This records the dispatch decision without
requiring each backend to construct text.

The internal `_or_error` forms (`detail::dispatch_kernel_or_error` and
`detail::dispatch_at_precision_or_error`) make the same walk and return the
error, so that an entry point can refine it before raising.

Operand metadata such as extents, strides, scalar type, layout type, and
accessor kind may be added to optional structured diagnostics later.

## Initial Operation Set

Direct mdspan GEMM proves the BLAS matrix descriptor, transform helpers, and
row-major writable output rewrite. GEMV additionally proves rank-one descriptors
and mixed-rank dispatch. The first LAPACK mdspan wrappers cover the operations
needed by the active native Krylov projected problems. The remaining rows are
candidates to add only when an algorithm or example needs them:

| Operation | LAPACK routines | Status/reason |
| --- | --- | --- |
| LU conditioning | `gecon` | `lu_rcond_op` estimates one-/infinity-norm reciprocal conditioning from reusable factors and captured original norms. This direct provider kernel is also the host comparison for the public Higham estimator, which uses normal and adjoint LU solves on CPU or CUDA. |
| symmetric tridiagonal eigensystem | `sterf`, `steqr` | Implemented for Lanczos projected diagonalization. |
| real and complex Schur decomposition | `gees`, `hseqr`, `trexc` | Implemented for Arnoldi restarts and reordering. |
| nonsymmetric eigensystem | `geev` | Implemented for projected Ritz extraction and validation. |
| symmetric/Hermitian dense eigensystem | `syev`, `heev`, `syevd`, `heevd` | In-place `self_adjoint_eigh` and preserving `eigh` use `syev`/`heev` by default. On supported host scalars, `EighDriver::DivideAndConquer` selects `syevd`/`heevd`. |
| QR/LQ factorization | `geqrf`, `orgqr`, `gelqf`, `orglq` | Reduced real/complex QR and LQ are dispatched through destructive-workspace, preserving and consuming Tensor APIs. Complex Q uses `ungqr`/`unglq`; MPFR/MPC adds explicit-precision provider packing. |
| SVD and least squares | `gesvd`, `gesdd`, `gesvdx`, `gelss`, `gelsd` | Exact real and complex SVD uses `gesvd` by default. Tensor APIs cover singular values only, either factor separately, or both factors. Preserving and consuming Async forms mirror them. On supported host scalars, `SvdDriver::DivideAndConquer` selects `gesdd`: for both factors it uses separate factor outputs, and for one factor it computes both and returns the requested one. With the default driver, reduced consuming factors may reuse the input allocation through `JOBU='O'` or `JOBVT='O'`. Dense `truncated_svd` is a Tensor policy layer over reduced exact SVD rather than a new mdspan kernel. [Full-column-rank least squares](least_squares.md) dispatches through reduced QR with recoverable diagnostics. `svd_least_squares` adds rank-aware minimum-norm solves through `gelss`, with epsilon-based truncation, residuals and recoverable nonconvergence. Divide-and-conquer and pivoted-QR least-squares methods remain future coverage. |

Do not expose every backend wrapper through mdspan immediately. Add wrappers
when a Uni20 algorithm or example needs them, and keep unused wrappers in a
separate tested header if we want to preserve prototype coverage.

## Implementation Phases

### Phase 1: Mdspan BLAS/LAPACK Wrapper Layer

Implement the wrapper layer described in
[`blas_lapack_wrappers.md`](blas_lapack_wrappers.md).

The completed BLAS slices are:

1. linalg-specific mdspan concept refinements;
2. mdspan-storage-first `MdspanMatrixStage` helpers, derived
   `BlasReadableMatrix`/`BlasWritableMatrix` helpers, and transform helpers;
3. direct mdspan GEMM over existing `uni20::blas::gemm`, including row-major
   writable output rewrite tests;
4. rank-one `MdspanVectorStage` and provider-ready vector operands;
5. direct mdspan GEMV, accessor-respecting CPU fallback, and fixed-output Tensor
   forwarding;
6. strict column-major writable descriptor helpers for LAPACK update operands.

The completed LAPACK slice adds checked workspace conversion and strict direct
column-major adapters for tridiagonal eigensystems, nonsymmetric eigensystems,
Schur decomposition, Hessenberg Schur reduction, and Schur reordering. Runtime
layout decline occurs before mutation; provider `INFO` failures are terminal.

This layer should call `uni20::blas::*` and `uni20::lapack::*`, never raw
Fortran symbols, and should keep strict direct wrappers non-owning and no-copy.
Prepared wrappers may later own input-only materialization by contract.

### Phase 2: Kernel Dispatch Skeleton

The generic pieces from `../architecture/kernel_dispatch.md` are implemented for the mdspan
dense-linalg layer:

- `backend_list<...>`.
- backend values, usually empty stateless tags in the first pass.
- `kernel_accepts_types(backend const&, op const&, args&...)` detection using
  private type-probe lvalues.
- ordered `try_dispatch_kernel(...)` returning whether a runtime candidate ran.
- checked `dispatch_kernel(...)`, which reports an exhausted list through
  `ERROR`.
- `dynamic_dispatch_kernel(...)` for Python and runtime-erased boundaries that
  must convert a type-level `no` into a runtime `ERROR`.
- a whole-selector entry-point constraint, not recursive-tail assertions.

Tests should use fake backends to verify:

- compile-time ineligible backend is skipped.
- runtime decline falls through to the next backend.
- forced single-backend dispatch reports a clean failure.
- a later eligible backend prevents a whole-list static assertion.

### Phase 3: Tensor Linalg Convenience API

Bare-mdspan convenience overloads adapt their operands to tensor views before
generic dispatch:

```cpp
symmetric_tridiagonal_eigen(
    LapackBackend{}, diagonal, subdiagonal, eigenvectors);
schur(LapackBackend{}, matrix_work, eigenvalues, schur_vectors);
```

Add operation-specific convenience functions only where the Tensor layer has
real policy work to perform, such as allocating results, selecting storage
backends, or resolving Tensor mdspans. Mutable outputs should appear first. For
in-place LAPACK-style operations, the overwritten work matrix is a mutable
output/update operand and should be grouped with the other output operands
before read-only inputs.

### Phase 4: DenseMatrix and Tensor Integration

This checkpoint is implemented. `uni20::DenseMatrix<T, LayoutPolicy>` is an
owning rank-2 alias of the concrete `Tensor` class, column-major by default,
and exposes its mdspan through the ordinary Tensor interface. The active Krylov
projected eigensystem, Schur, reorder, matrix-set, and matrix-exponential paths
now use matrix-level linalg front ends rather than raw pointer-level LAPACK
calls. Explicit row/column layout conversion remains where a Krylov algorithm
genuinely needs a differently ordered representation.

### Phase 5: Tensor Front-End Dispatch

The Tensor front-end checkpoints now:

- derive a default backend selector from tensor storage policy.
- enforce operation-specific ranked Tensor views.
- lower fixed operands through `mdspec()` before dispatch; the generic
  CPU path does not require stridedness, while BLAS lowering does.
- use the same operation tag and backend-list walk as explicit mdspan calls.
- distinguish fixed `gemm_op`/`gemv` and `add_product` updates from
  replaceable-output `assign_product_op` overwrites. `gemm_op` remains fixed
  even when `beta` is numerically zero; overwrite permission is carried by the
  operation type rather than inferred from a scalar value.
- provide lazy read-only `conj(tensor)` views and explicit eager `copy` and
  `make_tensor` operations. `make_tensor(conj(input))` allocates first and then
  dispatches `copy_op`.

Replaceable-output backend adapters call `prepare_output(...)` before resolving
the writable mdspan. They may still return a clean decline after preparation;
the next backend receives the prepared output and may reuse or replace it.
Fixed-output GEMM and GEMV only validate their existing outputs and remain
unchanged on decline.

The current BLAS `assign_product_op` adapter provides a stronger guarantee by
resolving its input mdspans and probing BLAS with prospective output
mapping/accessor metadata. The probe uses no usable data handle and performs no
provider call. This avoids provisional host-output preparation, but that extra
preflight is an implementation choice rather than a dispatch requirement.

This is where CUDA, MPI/block tensor placement, async scheduling, and temporary
allocation policy enter. They should not be forced into the first LAPACK mdspan
wrapper step.

## Testing Strategy

Use three classes of tests:

1. **Compile-time concept tests**
   - Verify accepted and rejected scalar/accessor/rank/mutability combinations.
   - Verify default/raw accessors derive `mdspan_needs_conjugation_v == false`.
   - Use `uni20::conj(mdspan)` to verify accessor-derived conjugation metadata
     and double-conjugation cancellation.
2. **Runtime view-representation tests**
   - Verify `layout_left`, `layout_right`, and `layout_stride` descriptors.
   - Check submatrix and padded views where one stride remains `1`.
   - Reject views where neither stride is `1`.
3. **Numerical backend tests**
   - Compare mdspan LAPACK wrappers against current Krylov dense helpers.
   - Exercise `float`, `double`, `uni20::complex<float>`,
     `uni20::complex<double>`, and binary128 types when MPLAPACK is enabled.
   - Include row-major-as-transposed tests only for operations where that
     semantic is explicitly supported.

For kernel dispatch itself, use fake backends first. That keeps dispatch
semantics independent of LAPACK availability and makes compile-time and runtime
decline behavior easy to test.

## Design Decisions To Preserve

- Leaf linalg kernels accept strided mdspan-like views.
- Backend type compatibility is compile-time.
- Backend instance representability is runtime.
- LAPACK requires raw host-addressable storage and supported scalar types.
- At least one matrix stride must be `1` before a direct LAPACK call is even a
  candidate.
- Provider selection remains inside `uni20::lapack`.
- `std::variant` dispatch is deferred.
- Strict direct `try_kernel(...)` wrappers do not hide layout copies. Higher
  linalg wrappers may use prepared-view helpers that own input scratch matrices
  or explicit output copy-back semantics.
- Materialization policy is part of the wrapper contract: direct-only for leaf
  dispatch, input temporaries for ergonomic value wrappers, and output copy-back
  only when explicitly requested or documented.
- `conj(...)` remains a view. Indexed copy evaluates its accessor.

### Bit-exact host matrix copies

For rank-two operands with the same native BLAS scalar and ordinary host
accessors, BLIS and AOCL use typed `bli_?copym` when available. It accepts
independent positive row and column strides, including padding, across the
provider integer range. Its representation probe also covers padded and
non-unit strides in both physical orders. A failing same-order or opposite-order
probe disables that provider path for the scalar and orientation. BLIS also
declines intersecting storage spans.

With oneMKL or OpenBLAS, the BLAS backend can use oneMKL `mkl_?omatcopy` or OpenBLAS
`cblas_?omatcopy` at unit scale. This path accepts packed row-major
and column-major storage. Opposite storage orders select transpose. Equal
storage orders select ordinary copy. Packing both matrices satisfies the
provider's full-array storage requirement. [oneMKL array contract](https://www.intel.com/content/www/us/en/docs/onemkl/developer-reference-c/2023-2/mkl-omatcopy.html)

CMake tests the linked provider separately for copy and transpose for each
scalar. Each mode must preserve the complete representation, including NaN
payloads, signed zero and both components of complex values. The probe covers
tiny, rectangular and square matrices through 1024 × 1024, with aligned and
offset pointers and exceptional values at the first, middle and last elements.
The `?omatcopy` path declines padding, intersecting storage spans, and any extent
above 1024. After a provider declines, host dispatch tries the tiled backend.
An unavailable symbol, a failed check or a cross build without an emulator
leaves that mode disabled. Qualify on the target CPU and provider installation
when deploying a build. The vendor's normal CMake backend switch
can disable the extension while retaining ordinary BLAS.

### Tiled host permutations

For small forward-strided packing copies, the host storage selector can prefer
the CPU reference loop. The crossover covers a short common run in at most
4096 elements and small transposed legs (both at most 32, destination span at
most 524288 elements) for native float and double, real or complex, at rank
three and above. These bounds come from TTGT packing measurements. An explicit
`CpuTilingBackend{}` always requests the tiled kernel. Short contiguous runs
in that kernel share one outer-coordinate decode per batch.

Host storage tries `CpuTilingBackend` after the vendor providers and before
`CpuReferenceBackend`. It accepts same-type copies, scaled assignments, scaled
additions, and weighted updates of affine host views with ordinary accessors.
Scaled assignment reads the source element by const reference and evaluates
`dst = alpha * src`. Scaled addition and unit-beta updates evaluate
`dst += alpha * src`. The tiled type probes check these expressions on the
actual coefficient and element types.
The output mapping must be unique. Custom accessors keep their indexed
semantics through the reference backend.

The shared iteration plan accounts for each view's origin, normalizes reversed
output strides, and coalesces axes only when every operand allows it. The same executor runs
copies, unary negate/square/reciprocal, binary arithmetic and three-input
multiply-add. It chooses the fastest output axis. When all inputs share it,
the executor processes linear runs. Otherwise it tiles that axis against the
fastest axis of the widest mismatched input. Equal element widths select the
first mismatched input. Each remaining operand keeps its own strides.
Outer axes retain decreasing destination-stride order.

For bytewise copies, `parallel_copy_threshold` is 256 KiB of logical payload
(element count times element size, counted once, excluding view padding).
Smaller copies run on the calling thread. At the threshold, the executor has
about eight batches of tiles or short runs, each targeting 64 KiB of reads
plus writes. Once the host leases are ready, the kernel submits these
batches through `async::execute_batch` with `BatchIsolation::isolated`.

Copy parallelism comes from the [installed scheduler](../async/schedulers.md#lightweight-task-batches).
A `TbbScheduler(n)` uses its oneTBB arena with at most `n` participants and
respects any tighter batch limit. A `DebugScheduler` runs serially. With no
scheduler installed the caller runs every batch, even inside a oneTBB arena.
The first multi-item call to `async::execute_batch` without a scheduler warns
once per process. The copy joins before releasing the leases. Each batch writes
distinct output elements, so changing the thread count preserves every bit.

Native arithmetic can use isolated batches on an installed scheduler. For
weighted operations, the factor must also be a native arithmetic type.
Class assignment and operations on user-defined elements or factors run on
the calling thread. This preserves allocator confinement and thread-local
settings such as the MPFR exponent range.

The copy operation preserves the representation of scalar types and of complex
float and double, including signaling NaNs and signed zero. Other class types
use element assignment, which also supports potentially overlapping subobjects
and preserves the value and precision of owning MPFR and MPC elements. The
ordinary copy precondition permits self-copy and requires that the operands
have no destructive overlap.

## Open Questions

- Which operations should support row-major-as-transposed views without copying?
- Which public wrappers should default to `input_temporaries`, and which should
  require `direct_only` unless the caller opts into materialization?
- What diagnostics should report materialization decisions: copied input,
  transpose rewrite, conjugation, output copy-back, and scratch size?
- Should mdspan convenience wrappers throw directly, or should all leaf wrappers
  expose both `try_*` and `*_or_throw` forms?
- What is the final namespace split between `uni20::linalg`, `uni20::kernel`,
  and `uni20::backend`?
- How much diagnostic formatting should be included in the first pass versus
  deferred until the tensor front end starts using backend lists?
- Should simple BLAS-like operations be added in this same layer, or should the
  first pass stay focused on LAPACK routines needed by Krylov?

<a id="uniform-gemm-batches"></a>

## Uniform GEMM batches

A `gemm_batch_op` describes independent updates
`C[i] = alpha * A[i] * B[i] + beta * C[i]`. Pass rank-two descriptors for the
first matrices. The three forward strides count elements between origins.
For the bond-3 HOTRG contraction, the following dispatch multiplies three
9-by-9 matrices by one shared matrix. Each product owns nine consecutive
entries in each 27-element column of the output.

```cpp
using namespace uni20::linalg;
gemm_batch_op batch{.count = 3, .lhs_stride = 81, .rhs_stride = 0, .output_stride = 9};
auto selector = select_backend(batch, output_tensor, lhs_tensor, rhs_tensor);
dispatch_kernel(selector, batch, output_descriptor, alpha, lhs_descriptor, rhs_descriptor, beta);
```

Every addressed element must exist in the underlying allocation. Output
element sets must be mutually disjoint and disjoint from both inputs. Their
bounding spans may overlap. A zero count does no work. A zero inner extent
applies ordinary GEMM's beta scaling to every output slice.

Each output matrix has its own accumulation. The host crossover uses the
configured provider, scalar, dimensions, strides and thread settings. The
chosen provider can still affect the result bits within each matrix. To replay
a supported host batch with reference arithmetic, dispatch it with
`PortableGemmBatchBackend{CpuReferenceBackend{}}`.
[Provider reproducibility](../architecture/reproducibility.md)

Row-major output swaps both the input matrices and their batch strides.
An input with the [host GEMM `R` option](blas_lapack_wrappers.md) keeps the
batch on ordinary GEMM calls, including scheduler tiles for eligible products.
The grouped and strided CBLAS entry points receive only `N/T/C` plans.
Host BLAS lowers immediately accessible matrices once. It can prove output
independence when whole matrix spans are separate or when all the slices
fit side by side in each column, as in the HOTRG example. Otherwise it runs
ordinary GEMMs in index order. The disjointness requirement above still
applies to callers.

### Single products and scheduled batches

For a single host GEMM in real or complex fp32 or fp64, at least
16,777,216 scalar products (`M * N * K`) and a reported
[`async::batch_concurrency()`][lightweight-task-batches] above one enable
output tiling. This includes a batch of one, a product after layout repair
and a large product within a block contraction. Serial block storage still
visits blocks in order. Parallel block storage can submit a nested batch
so that workers finishing small blocks can help with a large block.

For each output extent `d`, round `d / 128` to the nearest integer and
clamp to one through five slices. Increase that count if rounding `d / 192`
gives more slices. Ties round up. With two to four participants, if both
axes have more slices than participants, use one tile per participant to
reduce repeated packing. Split the longer axis for two or three participants
and use a 2 × 2 grid for four. Divide each extent evenly and give the first
slices one extra element each until the remainder is exhausted.

For example, a 576 × 576 output gives two tiles with two participants,
four with four, and 25 with eight or 32. At fixed concurrency the grid
depends only on the output extents. Changing concurrency can change the
last bits of the result.

For configured real and complex binary80, binary128 and finite MPFR/MPC
products the threshold is **32,768** scalar products. These kernels spend
more time per multiply-add. They target a tile width of 32. Round the short
axis to the nearest number of 32-element slices, with at least one slice.
Round the long-axis count to the nearest positive multiple of
`participants / gcd(participants, short_axis_slices)`, capped at its extent.
This gives each participant the same number of tiles when the long axis
permits it. For example, a 64 × 64 result uses a 2 × 2 grid at two or four
participants, 2 × 3 at three and 2 × 4 at eight. Remainders are distributed
as for native BLAS.

For ordinary `mpreal` and `complex<mpreal>` arrays, `CpuTilingBackend` uses this grid for
GEMM and for GEMV with one output column. Each tile holds at most 32
running sums at a time. It reads the inputs directly, including stored
digits marked with `assume_exact`, and uses the caller's MPFR exponent
bounds. It rounds wider inputs to the operation precision before multiplying.
Each real term uses one fused multiply-add. Each complex term uses two
fused multiply-subtracts for the real component and two fused multiply-adds
for the imaginary component. The inner index advances in the same order
for every thread count. Exact operations use the reference path.

Binary128 uses direct BLAS descriptors. For binary80 and MPFR/MPC, MPLAPACK GEMM
checks A, B and C independently. A compact column-major host matrix with
the default accessor lends its elements to the synchronous MPLAPACK
adapter. Other views, including padded and conjugated matrices, use a
temporary column-major matrix populated through the accessor. The same
rule applies to each product in a uniform batch or contraction.

The adapter converts the required elements to provider storage once.
Every tile shares these inputs and writes its own part of the converted
output. After the tiles finish, the adapter writes the result to C or
its temporary. Only a temporary needs a further copy through C's accessor.
Each MPFR/MPC tile uses the [operation precision and caller's exponent range](mplapack_mpfr.md).

Each isolated batch item computes
`C[I,J] = alpha * A[I,:] * B[:,J] + beta * C[I,J]` with the original
leading dimensions and one BLAS thread. Each output has one writer and
one application of beta. A zero beta requires no previous output value.
One participant, a one-tile grid or an explicit `CallOptions::exclusive_arena`
keeps the whole product in one call. This includes a `DebugScheduler`, no
installed scheduler and any TBB configuration limited to one participant.

For the four native BLAS scalar types, batches with at least two independent
outputs and at least 16,777,216 scalar products (`count * M * N * K`) use
[`async::execute_batch`][lightweight-task-batches]
with `BatchIsolation::isolated`. This fixed threshold estimates work across
the batch. The installed scheduler controls concurrency. A `TbbScheduler`
uses its own arena and respects its batch limit. A `DebugScheduler` runs
the entries serially. Without an installed scheduler the caller runs them
in index order and warns once per process, sharing the warning with other
uses of `async::execute_batch`.

Uniform batches of the extended types use the **32,768** threshold on
`count * M * N * K`. Binary128 follows the direct batch rules, with no
vendor grouped or strided call. The default MPFR/MPC kernel schedules
whole products at this threshold even without BLAS or MPLAPACK. Each task
reads its operands directly, uses the caller's MPFR exponent bounds and
runs one product without submitting inner tiles. The portable binary80
and packed MPFR/MPC adapters can also schedule whole products for
immediate host spans with default accessors
or conjugated inputs over default accessors. If there are fewer products
than participants and each product reaches the threshold, the caller
visits them in order and tiles each one. This keeps packing and the
thread-local MPFR environment of a whole batch entry within one worker.
Deferred access and other accessors keep their ordered loop. With one
participant or no scheduler the caller runs the products in order.

For a [looped host contraction](tensor_contraction.md) with multiple
participants, the planner can prove independence across several regular
batches. For native BLAS types and binary128, direct calls and layout
repair then apply the scalar's threshold to the combined work and group
adjacent products into ranges.

In a direct BLAS batch with `count < async::batch_concurrency()`, each entry that meets
the single-product threshold can submit its own isolated tile batch.
Otherwise the scheduler has enough independent products and keeps each
entry whole to avoid repeated packing. For example, eight large entries
stay whole with eight participants and can use tiles with 32. The two
calls can differ in the last bits. When the backend loops over entries
serially, each entry follows the single-product rule. Read-only inputs may
be shared. Follow the [provider thread settings][host-blas-threading]
for concurrent one-thread calls, including OpenMP builds of OpenBLAS.

<!--!
[lightweight-task-batches]: #lightweight-task-batches
[host-blas-threading]: #host-blas-threading
-->
[lightweight-task-batches]: ../async/schedulers.md#lightweight-task-batches
[host-blas-threading]: ../../src/uni20/backend/blas/README.md#host-blas-threading

Smaller independent batches use the prepared serial loop unless a native
CBLAS routine meets its provider crossover. These small batches skip the
output independence check unless they qualify for grouped CBLAS, which
checks independence before allocating pointer arrays. The strided interface requires
tightly packed matrices whose strides fit the provider integer type, ensuring
the full final stride is backed by storage. Grouped CBLAS takes one pointer
per matrix, including repeated input pointers and interleaved output slices.

- On oneMKL 2024.0, packed strided calls require at least six matrices and
  a minimum dimension of 8. Grouped calls require at least four matrices
  and a minimum dimension of 4. Both use an isolated one-thread call.
- On AOCL 6.0, the measured crossover for grouped double GEMM (at least
  two matrices with minimum dimension 320) already exceeds the parallel
  threshold. The calibration benchmark can still request grouped calls
  when the global BLIS runtime uses one thread.
- OpenBLAS uses ordinary GEMMs. Native interfaces must pass numerical
  configure checks across all four scalar types before calibration.

With `UNI20_BUILD_BENCH=ON`, build `uni20_blas_batch_benchmarks` to recalibrate.
The benchmark times each available native call and the prepared loop on the
same operands. Packed cases exercise strided and grouped interfaces. HOTRG
cases share the right operand and interleave the output columns. Each grouped
measurement includes construction of the provider's pointer arrays. The
`PermutedBlockSectors` benchmark times the fixed-output U(1) block contraction
that submits these batches. Its arguments set the sector count, matrix
dimension, products per sector and arena participants. Use it alongside the
single-batch timings to account for the contraction's working set.

For a zero inner dimension, the [CUDA adapter](../backends/cuda/kernel_dispatch.md#gemm-provider-coverage)
checks the output batch span and applies `beta` without a cuBLAS handle.
For ordinary products it checks all three buffer ranges before submission. Positive,
separate matrix spans use a strided batch. For shared inputs or interleaved
outputs, devices supporting stream-ordered allocation build three pointer
arrays in one temporary allocation. Construction, GEMM and release are ordered
on the leased stream. Other devices loop over ordinary GEMM for these layouts.
Both paths use one set of buffer accesses. Single products also use the loop. See the [oneMKL strided batch storage requirements](https://www.intel.com/content/www/us/en/docs/onemkl/developer-reference-c/2026-2/cblas-gemm-batch-strided.html)
and [cuBLAS batch interfaces](https://docs.nvidia.com/cuda/archive/12.9.1/cublas/index.html#cublas-t-gemmbatched).

The portable fallback retains the mapping and accessor semantics of
each slice and uses one selected GEMM backend throughout. The first slice may
decline. A failure after a successful slice is terminal, since replay would
apply beta twice. Pass the same trailing precision argument as for `gemm_op`
when dispatching runtime-precision operands.
