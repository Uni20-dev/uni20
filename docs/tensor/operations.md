# Tensor Operations, Semantics, and Async Support

**Status:** canonical guide for the currently implemented dense Tensor
operation model. This page records behavior that exists in the codebase and
separately identifies operations that do not yet have an Async wrapper.

This guide covers local dense tensors, tensor-level views, and their lowering
to dense kernels. Symmetry-aware `BlockTensor` operations resolve sector
selection and block structure first, then lower their dense leaves through the
same operation surface.

The distinction between C++ scalar results, rank-zero Tensor results, and
explicit storage transfers is specified in
[Scalar Tensors, Host Scalars, and Storage Transfer](scalar_tensors_and_transfer.md).

## Header Map

The main entry points are:

```cpp
#include <uni20/tensor/tensor.hpp>       // Tensor, DenseMatrix, generated values, views, reshape
#include <uni20/tensor/copy.hpp>         // copy, make_tensor, materializing reshape
#include <uni20/tensor/transform.hpp>    // elementwise overwrite and update
#include <uni20/tensor/reductions.hpp>   // sums, inner products, and Euclidean norms
#include <uni20/tensor/async.hpp>        // async::conj, async::reshape_view
#include <uni20/linalg/linalg.hpp>       // synchronous dense linalg operations
#include <uni20/linalg/async.hpp>        // implemented Async linalg wrappers
```

Including a narrower operation header is preferred in library implementation
files when it keeps dependencies clear.

## Layer Model

Tensor operations have three distinct layers:

```text
Tensor operation
  -> shape, ownership, and output policy
  -> storage-derived backend selector
  -> fixed-operand MdspecLike normalization
  -> backend dispatch on normalized descriptors
  -> backend-specific execution-domain acquisition
  -> resolved mdspan leaf kernel
```

An Async operation adds scheduling around the same synchronous operation:

```text
Async<Tensor> operands
  -> enroll ReadBuffer and WriteBuffer epochs
  -> scheduled coroutine awaits stored Tensor values
  -> fixed-operand normalization or replaceable-output dispatch
  -> descriptor acquisition and resolved mdspan leaf kernel
```

Leaf kernels do not receive `Tensor` or `Async<Tensor>`. They receive resolved
mdspan-like operands after ownership, storage domain, output policy, and async
ordering have been handled by higher layers.

Operation-tag `kernel_accepts_types(...)` and `try_kernel(...)` overloads are
backend adapters and therefore accept normalized `MdspecLike` fixed operands,
not tensor views or resolved mdspans. A backend calls an ordinary lower-level
function such as `cpu::gemm` or `cpu::gemv`, or a provider adapter such as
`blas::try_gemm` or `blas::try_gemv`, after acquiring the required
execution-domain leases.

### Type Roles

| Type or concept | Role |
|---|---|
| `Tensor<Element, Rank, ...>` | Concrete column-major-default owner with compile-time rank and runtime extents on every axis by default. |
| `BasicTensor<Element, Extents, ...>` | Extents-first alias for a `Tensor` specialization with mixed or static extents. |
| `ColumnMajorTensor`, `RowMajorTensor`, `StridedTensor` | Named runtime-extents owner aliases for an explicit physical layout policy. |
| `DenseMatrix<Element, Layout>` | Rank-two host `Tensor`; column-major by default. |
| `CudaTensor<Element, Rank, Layout>` | Owning CUDA device Tensor. It uses the installed runtime's default device unless explicit device resources are supplied, and its mdspan handle is opaque to host element access. Direct operations may block during resource admission; async matrix products lower through `CudaTask` and cuBLAS. |
| `CudaMatrix<Element, Layout>` | Rank-two `CudaTensor`; column-major by default. |
| `ScalarTensor<Element, StoragePolicy, ...>` | Rank-zero owning Tensor that retains storage, backend, lifetime, and Async semantics. |
| `GeneratedTensor` | Compact, layout-neutral read-only tensor whose accessor computes values without dense element storage. |
| `TensorView` | Readable tensor-level object exposing extents, a normalized `MdspecLike` representation, and a backend selector. It is a concept, not a base class. |
| `MutableTensorView` | `TensorView` whose normalized writable mdspec permits eventual element assignment. |
| `ImmediateTensorView` | `TensorView` whose normalized mdspec is already an mdspan and which exposes `mdspan()` directly. |
| `MutableImmediateTensorView` | `ImmediateTensorView` whose resolved mdspan permits writes. |
| `OwningTensor` | Explicit opt-in classification whose move operation transfers the storage and lifetime exposed by `mdspan()`. |
| `StridedTensorView` | `TensorView` whose normalized mdspec has a strided mapping. |
| `StridedImmediateTensorView` | Immediate tensor view whose resolved mdspan has a strided mapping. Operations such as reshape may require this refinement. |
| Resolved mdspan | Short-lived leaf-kernel operand containing handle, mapping, extents, and accessor semantics. |

Tensor objects deliberately do not model mdspan concepts. Front-end operations
accept tensor concepts, normalize fixed operands to mdspecs after backend
selection, and acquire resolved mdspans inside the selected backend.

## Operation Vocabulary

Names communicate ownership and mutation. New operations should use these
forms unless the underlying mathematical convention makes another name
materially clearer.

| Form | Semantic contract |
|---|---|
| `foo_view(x)` | Return a no-copy alias. The result does not extend an ordinary synchronous source lifetime unless its type explicitly says otherwise. |
| `foo_inplace(x)` | Mutate the existing tensor, its elements, or its descriptor. No independent value is returned. |
| `assign_foo(out, ...)` | Overwrite `out`. A resizable output may replace its shape and allocation. Old output values do not participate. |
| `add_foo(out, ...)` | Compound update. Existing output values participate, so shape is fixed and the output must already exist. |
| `foo(x)` returning an owner | Preserve lvalue inputs and allocate or materialize an owning result. |
| `foo(std::move(x))` | Grant permission to consume an owning input and transfer its allocation. Reuse is not guaranteed. |
| `Tensor(view)` | Eagerly materialize a readable tensor view using CTAD and the inferred physical layout, in the view's storage domain. |
| `make_tensor(view)` | Explicit eager materialization boundary for a view or generated expression, in the view's storage domain. |
| `to_host(x)`, `to_device(x, device)`, `copy(out, x)` | The only operations that move values between host and CUDA storage. Owning tensors do not convert across domains. |

There is no general rule that assignment to an arbitrary tensor view means
element assignment. A plain mdspan assignment rebinds a descriptor. A future
write-through slice proxy must define that behavior explicitly.

### Assignment by Object Category

| Object | Meaning of ordinary assignment |
|---|---|
| Owning `Tensor` or `BasicTensor` | Replace the owned value and descriptor state through the concrete type's copy/move assignment. Storage may be reused or replaced. |
| Plain mdspan | Rebind the mdspan descriptor. Elements are not copied. |
| Read-only semantic view | Assignment through the view is unavailable. |
| Future write-through slice/ref | Assign elements into the referenced region according to an explicitly documented contract. |

Elementwise copying remains the named `copy(out, in)` operation. This avoids
making descriptor assignment depend on whether a particular view happens to
own storage.

## Core Semantic Rules

### Readable, Mutable, and Owning Are Independent

A type may own compact descriptor state without owning a writable dense
allocation. `GeneratedTensor` is readable but neither mutable nor an
`OwningTensor`. A lazy conjugating view is also readable and non-owning.

Only a mutable owning rvalue is eligible for storage transfer. Passing a view
by value does not make it consumable.

### Views and Materialization

Structural views change addressing while preserving the direct write law.
Examples include reshape and future slice or component views. They may be
writable when their accessor and source permit it.

Future `real(x)` and `imag(x)` views of non-const complex storage are structural
component slices: they change scalar type, handle, and stride and may be
writable. They are not writable proxy-accessor transformations. Generic mutable
operation outputs should normally expose direct/default-access semantics;
writable proxy accessors require an operation-specific assignment law and
backend lowering.

Semantic transform views change values observed through an accessor. Complex
`conj(x)` is therefore read-only. For real tensors, `conj(x)` returns a const
identity view. Applying `conj` twice returns a read-only view of the original
values rather than a writable left-hand side.

When `transform_view` combines mdspans with the same shape, each operand
retains its physical offsets. Two `int32_t` inputs use 32-bit offsets.
Combining `int32_t` and `uint32_t` uses signed 64-bit offsets. If no
standard integer type covers both ranges, the zip keeps each child mapping.

`make_diagonal_mdspan` preserves the physical component mapping's index type
and stride, including when `diagonal_components(view)` recovers the component
view. The diagonal's logical mapping flattens coordinates into a separate wide
index. Construction checks the component count, rebased component span and
logical size before forming the view. It throws `std::overflow_error` if the
chosen mapping cannot represent them. For example, a 50,000 × 50,000 diagonal
stores 50,000 components but its last logical offset is 2,499,999,999.

Materialization is explicit:

```cpp
auto lazy = uni20::conj(matrix);
auto owned = uni20::Tensor(lazy);
auto equivalent = uni20::make_tensor(lazy);

uni20::Tensor<uni20::complex<double>, 2> output;
uni20::copy(output, lazy);
```

`make_tensor` accepts an optional compile-time layout policy:

```cpp
auto inferred = uni20::make_tensor(view);
auto row_major = uni20::make_tensor<uni20::RowMajor>(view);
```

The constructor and inferred `make_tensor` form preserve canonical row-major or
column-major physical sources. Generated and other noncanonical sources use
`Tensor`'s default column-major layout. `RowMajorTensor(view)` and
`ColumnMajorTensor(view)` work when that inferred specialization belongs to the
named alias; use `make_tensor<Layout>(view)` when the destination layout must be
changed. A runtime optional layout is intentionally not used because layout is
part of the concrete return type.

The [fixed-precision input rule](scalar_policy.md#fixed-precision-inputs-and-decimal-literals)
applies to `copy(out, in)`. A narrower floating-point tensor must be marked
with `assume_exact(in)` if its stored digits are the intended input.
`copy` observes accessor semantics. A raw pointer-shaped data handle is not
enough to bypass an accessor; a provider backend may do so only for a default
accessor or a recognized accessor whose semantics it lowers explicitly.
A bare mdspan carries no storage policy, so its `copy` or `make_tensor`
operation requires an explicit backend selector. Tensor-level views supply
their selector through storage policy. A bare-mdspan `make_tensor` produces a
host tensor and therefore requires a host-readable mdspan.

Linear-algebra value operations with only a host provider require an explicit
`to_host` transfer for CUDA operands.
With cuSOLVER enabled, `svd`, `svd_left`, `svd_right`, `singular_values`, `truncated_svd`, and full or
index-selected `eigh` support real and complex fp32/fp64 CUDA matrices.

### Output Shape

Output operations use two contracts:

```cpp
uni20::require_output(output, required);            // validate only
uni20::prepare_output(output, required);            // resize owner or validate fixed view
uni20::prepare_output(output, required, placement); // shape plus backend storage requirement
```

Operation and backend code share the public `TensorExtentsLike`,
`tensor_extents_equal`, and `convert_tensor_extents` contracts when inspecting
or converting a proposed output shape. These are tensor output-policy
interfaces; callers should not depend on their implementation helpers in
`uni20::detail`.

An update operation uses `require_output` because old output values participate.
An overwrite backend may use `prepare_output`. A resizable owner retains a
matching allocation and calls `reset_shape` only when the shape differs. A
placement-aware overload additionally retains compatible storage or replaces
it through the Tensor's storage policy. A fixed view can never resize or
replace storage.

Shape preparation must happen before resolving the output mdspan because
resizing may invalidate its handle.

`prepare_output` may invalidate storage and resolved views. For an operation
whose contract declares the output replaceable, a backend may prepare it before
completing all acceptance checks. If that backend then declines, a later
backend receives the prepared output and may reuse or replace it. If every backend declines, the output
remains valid but its shape, allocation, placement, and values may reflect
provisional preparation.

What a backend may leave behind when it declines is the
[output contract](#output-contract): a later backend must still be able to run.
Once a backend commits to the operation, later failure is terminal and must not
trigger fallback.

### Move and Storage Reuse

`std::move` grants permission; it does not promise reuse. The operation may
still materialize when layout, accessor, storage policy, scalar type, or backend
requirements are incompatible.

Current examples are:

```cpp
auto reshaped = uni20::reshape(std::move(tensor), 6, 4);
auto eigensystem = uni20::linalg::eigh(std::move(matrix));
```

Existing synchronous views into transferred storage are invalidated under
ordinary C++ moved-from owner rules. Uni20 does not track them dynamically.

Owning shape constructors initialize numerical elements to zero. The tag-first
`uni20::uninitialized` form supplies overwrite destinations without that fill;
copy/materialization and computed-output paths use it internally. See
[construction and initialization](creation_and_reshape.md#owning-tensor-initialization).

### Operand Roles and Aliasing

An operation assigns each tensor operand one semantic role:

| Role | Old values participate? | Shape policy | Aliasing contract |
|---|---|---|---|
| read-only input | yes | fixed | may alias another read-only input |
| overwrite output | no | may resize before mdspan resolution | must not overlap any input |
| update output | yes | fixed | appears once as the operation's read/write operand and must not overlap any other input |

An update output is not modelled as two operands that happen to alias. For
example:

```text
assign_transform(out, generator)      means out = generator()
assign_transform(out, op, lhs, rhs)   means out = op(lhs, rhs)
transform_inplace(out, op, rhs)       means out = op(old(out), rhs)
transform_inplace(out, op)            means out = op(old(out))
fill(out, value)                      means out = value
```

The first form has three physical operands. The second has two, not three: the
old value of `out` is read through the same output descriptor that is later
written. This distinction preserves the real memory-traversal problem for
backend optimization and avoids inventing an alias that lower layers must
rediscover.

Unless an operation explicitly assigns the output an update role, mutable
output storage must not overlap an input. An update output must likewise not
overlap any additional read-only input. `assign_product` and `add_product`
cheaply reject the obvious same-object case, but they do not attempt a complete
strided range-overlap proof. C++ callers remain responsible for less obvious
overlap.

Backend interfaces should receive an update output once and encode
read-modify-write behavior in the operation or kernel contract. A backend may
decline unsupported overlap or traversal cases, but it must not reinterpret an
overwrite operation as an implicitly aliased update.

Async lowering preserves the same roles:

- an overwrite or update output enrolls one `WriteBuffer`;
- an update reads the old output value through that writer;
- every other tensor input enrolls one `ReadBuffer`;
- no input reader may share the output's `EpochQueue`.

Acquiring both a `ReadBuffer` and `WriteBuffer` for the update output would
create two epochs rather than one read/write operand and can self-block.
`A = f(A)` is therefore represented as a unary update, not as an aliased
overwrite. `A = f(A, B)` is represented as an update of `A` with distinct input
`B`. Read-only inputs may share a queue with one another.

Future AD lowering must also preserve the role distinction. The old value of an
update output is a primal dependency, but it is not a second aliased tensor
operand. If reverse propagation needs that value after mutation, the AD layer
must save or reconstruct it explicitly rather than relying on an input/output
alias hidden inside the kernel call.

### Output Contract

A kernel may modify an output and then decline. The rule is that a later kernel
can still run, if it could have run before the output was modified.

That is all that a declined or rejected call has to leave behind. It holds for
a backend that declines, and for what the operation itself does before it tries
any backend.

- **What a later kernel reads must still be there.** The inputs, and the old
  values of an output that the operation updates, are part of the operation.
- **What a later kernel overwrites may change.** An output may be given the
  shape, storage and precision that the result needs, and an output that is
  only overwritten may lose its old values. See [output shape](#output-shape)
  and [tensor precision](mpreal.md#operations).
- **Nothing is undone.** If every kernel declines, the output stays as it was
  last left.
- **Validating first is a courtesy.** An operation checks what is cheap before
  it modifies anything, but no implementation is required to. A check that an
  operation documents, such as rejecting a precision that a fixed scalar type
  cannot have, still holds.

A kernel that has committed or published a result can no longer decline. A
failure after that point is terminal; see the
[fallback contract](../architecture/kernel_dispatch.md#fallback-contract).

### Backend Selection

Default backend selection comes from storage policy and operation type. An
explicit-selector overload is available for backend-sensitive code and tests.
Concrete backends may still decline after mdspans reveal unsupported layout or
accessor details.

`GeneratedStorage` is backend-neutral. `GeneratedTensor` resolves a synthetic,
non-strided `GeneratedLayout`; its offset encoding is an accessor implementation
detail rather than a physical row-major claim. In a mixed operation, concrete
storage selects the backend list. With only generated operands, the host
reference backend is the fallback. Each kernel still decides whether it
understands the generated accessor.

Host reference reductions visit indices in a fixed order for a given layout.
On CUDA, a full `sum_host` uses fixed block partials. Tensor-valued sums may
use cuTENSOR, and contiguous inner products and norms may use cuBLAS. Those
provider paths have their own replay conditions, including concurrent stream
use. The same conditions apply to async overloads. [Reduction order and provider settings](../architecture/reproducibility.md)

## Core Tensor Operation Support

In the tables below, "Not implemented" means there is no public overload that
accepts `Async<Tensor>` operands. A developer can still await values in an
operation-specific Tensor coroutine and call `co_dispatch_kernel`; a backend
without a coroutine implementation runs its ordinary `try_kernel` inline. The
wrapper must still implement the ownership, buffer, aliasing, and failure
contracts described later in this guide.

| Operation | Synchronous semantics | Allocation or alias behavior | Dedicated Async support |
|---|---|---|---|
| `full`, `zeros`, `ones`, `eye` | Create readable generated tensors. | Compact generator state; no dense element allocation. | No Async-specific overload. |
| `conj(x)` | Read-only lazy semantic view. | Aliases the source; no copy. | `async::conj(x)` returns an owner-retaining alias on the same epoch queue. |
| `reshape_view(x, ...)` | No-copy reshape of a static `layout_left` or `layout_right` source. | Aliases an lvalue source and preserves its canonical layout type and accessor. | `async::reshape_view(x, ...)` returns an owner-retaining alias on the same epoch queue. |
| `reshape_view_left`, `reshape_view_right` | Explicitly ordered no-copy reshape of a general strided source. | Requires a unique, exhaustive canonical mapping in the selected order. | Matching async overloads retain the parent and queue. |
| `reshape_inplace(x, ...)` | Replace a canonical owning tensor mapping at the same compile-time rank. | Keeps the allocation; existing copied descriptors keep their old mapping. | Implemented; publishes the mapping change through one writer epoch. |
| `reshape(x, ...)` | Return an owning reshaped value. | Canonical lvalue copies; canonical owning rvalue may transfer; deferred non-owning and generated inputs materialize before owning reshape. | Preserving and consuming forms return an independent Async owner; the consuming form may transfer the input allocation. |
| `copy(out, in)` | Overwrite while observing input accessor semantics. Matching contiguous host/CUDA transfers use the CUDA runtime; other host/CUDA layouts stage through one contiguous transfer. Same-device positive-strided CUDA mappings of any rank use 32- or 64-bit logical-index elementwise execution, and strided copies between devices stage through the destination device. | Resizes a resizable output or validates a fixed output. CUDA strided copy supports jointly compacted differing layouts, padding, and buffer-view offsets; non-strided or unregistered accessor lowerings decline. | Implemented for host and CUDA Tensor operands. CUDA-to-CUDA submission is nonblocking; the scheduled task waits for pageable transfers on the device’s [transfer stream](../backends/cuda/buffers.md#host-transfers). An empty context-bound output still needs input placement or prior construction. |
| `assign_transform(out, function, inputs...)` | Nullary or variadic elementwise overwrite through backend dispatch. With no input, the callable generates every output value. The CUDA reference backend registers same-element-type unary and binary arithmetic function objects plus stateful `linalg::scale<Factor>` for positive-strided raw CUDA operands. | A nullary overwrite requires fixed output shape. Other forms resize a resizable output to the first input or validate a fixed output. | Implemented for all-Async Tensor operands. The callable is immediate state owned by the coroutine. |
| `fill(out, value)` | Constant nullary overwrite; the old output value is never read. | Requires fixed output shape and preserves storage. | Implemented for synchronous and Async host tensors. Async fill takes one write epoch. |
| `transform_inplace(out, function, inputs...)` | Variadic elementwise update with the old output as the callable's first argument. | Output shape is fixed and the output appears once as a read/write operand. | Implemented for all-Async Tensor operands with one output writer and distinct input readers. |
| `make_tensor(view)` | Materialize a readable tensor or mdspan as an owning tensor in its storage domain. | Allocates an inferred runtime-extents owner; CUDA sources stay on their device. | Implemented for `Async<TensorView>`; returns an independent async owner. |
| `to_host`, `to_device` | Materialize at an explicit pageable-host or CUDA placement boundary. | Returns an owning canonical-layout Tensor in the requested domain. | Implemented for Async input. `to_device` requires explicit device resources or an enrolled device; the scheduler thread waits for pageable transfer completion. |
| `conjugate_inplace(x)` | Eager element mutation. CPU accessors are evaluated directly; positive-strided CUDA `cfloat` and `cdouble` storage uses the CUDA reference elementwise executor. Real and integer values return as a no-op. | Reuses existing storage and takes one exclusive execution-domain access when work is required. | Implemented through one writer epoch. |
| `sum(input)` | Full reduction returning a same-element-type `ScalarTensor`. | Allocates a rank-zero result in the selected storage domain; an explicit scalar output is also supported. | Implemented; returns `Async<ScalarTensor>` or writes an explicit async scalar output. |
| `sum(input, axes...)` | Remove one or more runtime-selected axes; negative axes are accepted. | Allocates rank `R - sizeof...(axes)`, preserves canonical input layout, and retains surviving-axis order. CUDA reference and cuTENSOR both accept positive-strided device inputs and outputs. Explicit outputs may resize. | Implemented; returns an async storage-preserving result or writes an explicit async output. |
| `sum_host(input)` | Full sum returning a C++ scalar. | The CPU path writes the scalar directly. CUDA supports `float`, `double`, `cfloat`, and `cdouble` with a positive-strided pointer mapping. It uses component-wise Neumaier summation in `double` throughout a fixed reduction tree and transfers a single result. | Returns `Async<Element>`. CUDA submission requires a CUDA-aware scheduler for the input device. |
| `maximum_host(input)` | Largest signed real entry as a C++ scalar. Requires a nonempty input. NaNs propagate. | CPU and deterministic CUDA reduction. CUDA supports positive-strided `float` and `double` with the default pointer accessor. | Synchronous API. |
| `diagonal_view<A, B, ...>(input)` | Borrow a dense view with one shared index per axis pair, up to the smaller extent. | Preserves the source storage and accessor. See [Trace As A Dense Reduction Primitive](../linalg/trace_reduction.md). | Synchronous tensor view. |
| `inner_product(lhs, rhs)` | Conjugate-linear-left full reduction returning a `ScalarTensor`. | Allocates a rank-zero result in the selected storage domain; an explicit scalar output is also supported. | Implemented; returns an Async scalar Tensor or writes an explicit async scalar output. |
| `inner_product_host(lhs, rhs)` | Same inner product returning a C++ scalar. | CPU path writes the host result directly without allocating a scalar tensor. CUDA operands use cuBLAS when contiguous in one order, otherwise a deterministic reference reduction over any positive-strided layouts. | Returns `Async<Element>`. CUDA submission requires a CUDA-aware scheduler for the input device. |
| `norm(input)` | Stable Euclidean full reduction returning a real `ScalarTensor`. | Uses scaled sum-of-squares in the CPU reference backend. | Implemented; returns an Async real scalar Tensor or writes an explicit async scalar output. |
| `norm_host(input)` | Same Euclidean norm returning a real C++ scalar. | CPU path writes the host result directly. CUDA operands use cuBLAS when contiguous, otherwise a deterministic, overflow-safe reference reduction. | Returns `Async<Real>`. CUDA submission requires a CUDA-aware scheduler for the input device. |
| `require_output`, `prepare_output` | Output-policy helpers for operation authors. | Validate only, or construct/resize/replace when the output type permits it. | Preparation may remain after a backend declines; see the [output contract](#output-contract). |

With cuTENSOR enabled, tensor-valued CUDA sums allocate on the input device.
They accumulate in the input's real precision. The CUDA `sum_host` path uses
compensated double-precision accumulation and transfers the scalar result.
[cuTENSOR reductions](../backends/cuda/cutensor.md#tensor-sums-and-permutations)

For runtime-precision scalars, a tensor returned by `sum`, `inner_product`,
`norm` or `matrix_norm` has the precision of its input, synchronous or async.
A sum over no elements or the norm of zeros is computed as an exact zero, and
storing it rounds it into that precision. The `_host` forms return that exact
zero as a C++ scalar; it takes the precision of whatever it is combined with.
An input built without a precision gives a result without one.

For a rank-`R` result, generalized `eye<T>(n0, ..., n{R-1})` returns
one exactly when all indices agree. It includes scalar one, an all-ones
rank-one tensor, rectangular identity matrices, and higher-rank tensor-network
copy tensors.

The reshape contracts, including `-1` inference and contiguous-order rules,
are detailed in [Generated Tensors and Reshape](creation_and_reshape.md).

Elementwise transform callables are stored by value in
`linalg::transform_op<F>` or `linalg::transform_inplace_op<F>` and invoked as
const objects. Their arguments are element values: an update receives the old
output value first, followed by its read-only input values. Bare mdspan operands
require an explicit backend selector. Tensor operands derive their selector
from storage policy. The CPU reference backend accepts arbitrary rank and input
arity, respects accessor semantics, and uses logical-index traversal when an
operand is not strided. Named callable types may gain optimized backend
implementations without changing these front-end signatures.

Overwrite and update transforms require the output not to overlap any separate
input operand. Backends may share one allocation access for views proven or
assumed disjoint, but they do not make destructive overlap element-order safe.

Uni20-owned tensor function objects intended for execution through an accessor
use `UNI20_HOST_DEVICE`. A CUDA-accessible transform's stored callable must do
the same. This makes the expression device-callable but does not install a
precompiled CUDA backend specialization; the selected backend still needs an
explicit typed lowering or a sufficient type-erased execution plan.
The named unary `negate`, `square`, and `reciprocal`; stateful `scale<Factor>`;
and binary `add`, `subtract`, `multiply`, and `divide` function objects are
registered this way. Ordinary host code uses the same objects, while the CUDA
reference backend lowers supported scalar combinations to precompiled overwrite
kernels. This initial CUDA set preserves the input element type. Comparisons and
complex-to-real functions such as magnitude require a heterogeneous output
contract and are intentionally separate.

On host storage, `CpuTilingBackend` handles same-type permutations with ordinary
accessors for `copy`, `scale`, `add_scaled`, and `axpby`. Zero beta overwrites
the destination without reading it, and unit beta adds directly to the old
destination. For a native floating-point element or a complex float or double,
a unit factor of the same type or its real component type takes the copy path.
Other combinations evaluate the product, including its conversions and precision
rules. A real factor on a complex element scales its components independently.
See the
[tiled host permutation contract](../linalg/mdspan_dispatch.md#tiled-host-permutations).

A three-input assignment can use `assign_transform(out, linalg::multiply_add{}, x, y, z)`
to compute `x * y + z` in one traversal. The CUDA reference backend accepts
same-type real or complex FP32 and FP64 tensors. The expression permits the
compiler's usual floating-point contraction.

CUDA matrix transforms with a raw pointer accessor can combine a compact
`layout_blocked<TileRows, TileColumns>` operand with other blocked or
forward-strided matrices. The reference backend registers negate, square,
reciprocal, add, subtract, multiply and divide on these layouts.

The elementwise operations `scale<Factor>`, `add_scaled<Factor>`, and
`axpby<Factor>` own their coefficients. `Factor` must be an unqualified value
type. Constructing an operation from a mutable or const lvalue deduces the
unqualified type and copies its value into the operation. Move-only coefficients
can be moved into an operation when the selected backend supports their arithmetic.

On CUDA, the coefficient type is either the element type or its real component
type. Both coefficients of `axpby` have the same type.

```cpp
auto a = permute<1, 0>(input);
assign_transform(out, linalg::scale{alpha}, a);
transform_inplace(out, linalg::add_scaled{alpha}, a);
transform_inplace(out, linalg::axpby{alpha, beta}, a);
```

The last form computes `alpha * a + beta * out`. With zero beta it overwrites
the destination without reading its elements. On CUDA, unit scale and unit-alpha,
zero-beta `axpby` copy a raw input bit for bit. For a conjugated input they
preserve the real component and negate the imaginary component, including the
sign of zero. Rank-zero views copy the element at each mapping’s logical origin.
On one device,
`CudaTilingBackend` handles raw affine views, including reversed strides.
The `add_scaled` callable returns `out + alpha * input`. The tiled host
kernel evaluates `out += alpha * input` for both `add_scaled` and unit-beta
`axpby`, reading the input by const reference.
Real-typed factors on complex tensors scale the two components independently. When the coefficient and element types match and the axis order
changes, cuTENSOR can fuse scaling with permutation for both real and complex tensors.

See [CUDA complex arithmetic semantics](../backends/cuda/kernel_dispatch.md#complex-arithmetic-semantics)
for infinity recovery and explicit backend selection, and
[cuTENSOR arithmetic permutations](../backends/cuda/cutensor.md#arithmetic-permutations)
for provider eligibility.

The Async overloads keep the same argument order and require every Tensor
operand to be `Async<T>`. The callable is not itself an async operand: it is
decayed into the operation value and retained by the coroutine. Overwrite may
construct an empty async output from the first input's extents; update requires
an existing output. Input queues may coincide with one another, but the output
queue must be distinct from every input queue. Mutable owner-retaining async
aliases are fixed-shape outputs: the coroutine holds their writer, copies the
bound descriptor locally, and dispatches through that copy without retargeting
the alias.

Async sums normalize and validate runtime axes before task submission because
rank and axis validity do not depend on stored values. Output shape
construction, resizing, and backend dispatch occur after the input epoch is
readable. A value-returning sum creates an independent result epoch;
`sum_host` likewise returns `Async<Element>` and does not call `get_wait()`
internally. Explicit outputs must have a distinct epoch queue from the input.
Mutable async aliases are accepted as fixed-shape outputs and write through
their bound descriptor.

For full async `sum`, `norm`, and `inner_product` with a CUDA tensor result,
a fresh result uses the input device (the left operand for an inner product).
This also applies to an unconstructed explicit output. The CUDA reference
backend waits for a stream by suspending the task, including when the caller
supplies an already allocated output. A single stream suffices for allocation
and reduction.

For async `sum_host`, `inner_product_host`, and `norm_host` on CUDA tensors, install `TbbCudaScheduler`
with the input device enrolled. Use `DebugCudaScheduler` for single-threaded
testing and debugging.
See [Choosing a Scheduler](../async/schedulers.md#choosing-a-scheduler) for a
complete `sum_host` example. These reductions suspend while waiting
for a stream (and a cuBLAS handle when used). The task waits for the scalar
readback on its leased stream before publishing the result.

Async copies that allocate or resize a CUDA Tensor also use a CUDA-aware
scheduler. A fresh owning CUDA destination inherits the source device for a
device-to-device copy and uses the runtime default device for a host upload. A resized
destination stays on its existing device. Allocation releases its stream before
the selected copy backend acquires execution resources, so one stream suffices
for an ordinary device-to-device copy.

## Dense Linear Algebra Support

These are tensor-front-end operations even though their leaf kernels receive
mdspans or spans. [Dense operation contracts](../linalg/dense_operation_contracts.md)
explains fixed-output requirements, norm definitions, destructive spectral
workspaces, and Schur reordering indices.

| Operation | Synchronous contract | Output/storage behavior | Async support |
|---|---|---|---|
| `contract` | Fixed-output pairwise contraction `C = alpha * contract(A, B) + beta * C` over explicit normalized axis pairs. | Caller supplies a shape-compatible output; no resize. Surviving left axes precede surviving right axes. | Implemented for all-Async Tensor operands; `alpha` and `beta` may be immediate or Async. |
| `gemm` | Fixed-output `C = alpha * A * B + beta * C`. | Caller supplies compatible output; no resize. | Implemented for all-Async tensor operands; `alpha` and `beta` may be immediate or Async. |
| `gemv` | Fixed-output `y = alpha * A * x + beta * y`. | Caller supplies compatible output; no resize. | Implemented for all-Async Tensor operands; `alpha` and `beta` may be immediate or Async. |
| `assign_product` | Overwrite matrix product. | Output may resize; old values are ignored. | Implemented for all-Async tensor operands; `alpha` may be immediate or Async. |
| `add_product` | Accumulate `output += alpha * lhs * rhs`. | Output must exist and have the required shape. | Implemented as the `beta = 1` forwarding form of async `gemm`; `alpha` may be immediate or Async. |
| `set_matrix` | Set diagonal/off-diagonal values in a selected matrix region. | In-place mutation. | Implemented; diagonal and off-diagonal values may be immediate or Async. |
| `matrix_norm`, `matrix_norm_host` | Maximum-entry, induced one/infinity, or Frobenius matrix norm selected by `MatrixNorm`. | Returns a storage-preserving real rank-zero Tensor or a host scalar. Complex norms use mathematical magnitude. | Implemented; the Tensor form may also write an explicit async scalar output. |
| `solve_inplace` | Solve `A * X = B` using destructive coefficient and RHS workspaces. | `B` contains `X` on return; `A` contains backend factorization data. An `N x 0` right-hand side is a vacuous no-op that preserves both workspaces without testing singularity. Numerical failures are terminal errors. | Implemented; both writer epochs receive any failure. |
| `solve_inplace_with_info` | Solve `A * X = B` with recoverable numerical diagnostics and optional real-scalar pivot tolerance. | Returns `SolveInfo`; `B` is a valid solution only on success. Workspaces may change on numerical failure, but dispatch must not retry another backend. See [square solves](../linalg/linear_solve.md). | Synchronous only; no async diagnostic-returning overload yet. |
| `solve` | Preserve `A` and `B` and return `X`. | Copies `A` and `B` into owning column-major work matrices on the host or their shared CUDA device. The copy of `B` becomes the solution `X`. | Implemented; returns an independent async solution. |
| `lu_factor`, `lu_factor_with_info` | Preserve a square matrix and return reusable packed LU factors and pivots. | The read-only column-major factors and pivots stay on the host or the input CUDA device. Use `pivots()` on the host or `pivots_host()` on CUDA for zero-based row swaps. The recoverable result contains factors only on success. See [LU](../linalg/lu.md). | Synchronous only. |
| `lu_rcond`, `lu_rcond_with_info` | One-/infinity-norm reciprocal condition estimate from normal and adjoint solves with reusable LU factors. | Uses factor precision and original norms captured by default, with opt-out and explicit-norm override. Preserves factors on every outcome. | Synchronous only. |
| `lu_solve`, `lu_solve_inplace`, `lu_solve_inplace_with_info` | Reuse completed factors for one or more RHS columns. | Factors remain unchanged on success or failure. Preserving solves return an owner; in-place forms overwrite the RHS. Factor precision determines solve precision. | Synchronous only. |
| `slogdet`, `slogdet_with_info` | Signed or complex-phase logarithmic determinant of a matrix or completed LU. | Matrix form factors once; factor form reduces in O(n). Singular returns phase zero and negative-infinite log magnitude. | Synchronous only. |
| `least_squares_with_info`, `least_squares` | Full-column-rank QR fit of rectangular `A * X` to `B`. | Preserves inputs; returns an owning solution and recoverable diagnostics/residual norms, or a strict solution. See [least squares](../linalg/least_squares.md). | Synchronous only. |
| `svd_least_squares_with_info`, `svd_least_squares` | Minimum-norm solve for tall, wide or rank-deficient matrices through GELSS. | Preserves inputs; returns rank, epsilon-based relative cutoff, residual norms and optional singular values. Nonconvergence is recoverable. | Synchronous only. |
| `qr_factorization`, `lq_factorization` | Reduced real or complex QR or LQ using a destructive matrix workspace. | The operation overwrites the workspace and may resize factor outputs. It replaces owning CUDA factors on another device using the workspace's `DeviceResources`. | No direct wrapper; use async `qr` or `lq`. |
| `qr(matrix)`, `lq(matrix)` | Preserve or consume a real or complex matrix and return owning reduced factors. | Preserving calls copy the input into column-major workspace. Consuming calls reuse a canonical owning column-major tensor as workspace and copy other inputs. With cuSOLVER, CUDA inputs of real or complex `float` or `double` keep the workspace and both factors on the input device. QR returns `Q: m x k`, `R: k x n`; LQ returns `L: m x k`, `Q: k x n`, where `k = min(m,n)`. | Preserving and consuming forms return two independent Async outputs. |
| `matrix_exponential` | Compute into a fixed rank-two output. | Caller supplies compatible output. | CPU supports Async input and output with immediate or Async time. CUDA requires synchronous dispatch. |
| `self_adjoint_eigh` | Destructive LAPACK-style workspace operation. | Matrix workspace is overwritten; eigenvalue output may resize. | No direct wrapper. |
| `eigh(matrix)` | Preserving value operation returning eigenvalues and eigenvectors. | Materializes work storage and returns two owners. | Implemented; returns two independent Async outputs. |
| `eigh(std::move(matrix))` | Consuming value operation. | May transfer a compatible owning allocation to eigenvectors. | Implemented for `Async<OwningTensor>&&`; consumes the stored value on success. |
| `singular_value_decomposition` | Destructive exact SVD workspace operation. | Matrix workspace is overwritten; `U`, `s`, and `Vh` outputs may resize. | No direct wrapper; use async `singular_values` or `svd`. |
| `singular_values(matrix)` | Exact singular values only. | Preserving form materializes work storage; consuming form may destroy a compatible owning input in place. CUDA-buffer inputs of real or complex `float`/`double` keep work on their device and return a `CudaTensor` there when cuSOLVER is built. | Preserving and consuming forms return one independent Async output. |
| `svd_left(matrix)` | Exact left singular vectors and singular values. | Reduced by default; full left extent is optional. A consuming reduced call with the default driver may adopt the input allocation through `JOBU='O'`. | Preserving and consuming forms return two independent Async outputs. |
| `svd_right(matrix)` | Exact singular values and `Vh`. | Reduced by default; full right extent is optional. A consuming reduced call with the default driver may adopt the input allocation through `JOBVT='O'`. | Preserving and consuming forms return two independent Async outputs. |
| `svd(matrix)` | Exact `U`, `s`, and `Vh`. | Preserving form materializes work storage. Consuming form may adopt one reduced factor, preserving a padded leading dimension; left/right full extents remain independent. | Preserving and consuming forms return three independent Async outputs. |
| `truncated_svd(matrix, policy)` | Truncated reduced `U`, `s`, and `Vh` plus `SvdTruncationInfo`. | Applies minimum/maximum rank, absolute singular-value, normalized squared singular-value, and discarded-weight criteria. Rank zero is valid. Consuming exact-SVD workspace reuse is permitted, but returned factors are right-sized owners. | CUDA factors await host rank selection when cutoffs or a cluster can change their size. |
| `nonsymmetric_eigen` | LAPACK-style nonsymmetric eigensystem. | Destructive matrix workspace and caller-provided outputs. | No value API yet; no application-level async wrapper. |
| `schur`, `hessenberg_schur` | LAPACK-style decomposition. | Destructive matrix workspace and caller-provided outputs. | No value API yet; no application-level async wrapper. |
| `reorder_schur` | Reorder an existing Schur form. | In-place mutation of Schur form and optionally vectors. | No value API yet; no application-level async wrapper. |
| `symmetric_tridiagonal_eigen` | Tridiagonal eigensystem over caller-provided spans and tensor output. | LAPACK-style mutable work/output buffers. | No value API yet; no application-level async wrapper. |

### SVD driver selection

Pass `SvdOptions` independently of the rank, cutoff and cluster policy.
For example, to use LAPACK divide and conquer on the host,

```cpp
linalg::SvdOptions options{.driver = linalg::SvdDriver::DivideAndConquer};
auto exact = linalg::svd(matrix, options);
auto cut = linalg::truncated_svd(matrix, policy, options);
auto grouped = linalg::truncated_svd(t, std::array{0, 2}, std::array{1, 3}, policy, options);
```

`svd_left` and `svd_right` take the driver as an argument after the vector extent.
The synchronous and `Async` forms accept the same arguments,

```cpp
auto [u, s] = linalg::svd_left(matrix, linalg::SvdVectorExtent::Reduced, linalg::SvdDriver::DivideAndConquer);
```

The driver defaults to `SvdDriver::Default` and precedes the optional working
precision, so a precision passed positionally after the extent must follow the
driver. In the forms that take the precision immediately after the matrix, the
driver is the last argument. With `DivideAndConquer`, `gesdd` computes both
factors internally and the call returns the requested one. A consuming one-sided
call adopts the input allocation only with the `Default` driver. Every row of
this table except cuTensorNet applies to the one-sided calls too:

| Input | Default exact driver | `DivideAndConquer` | `Jacobi` |
| --- | --- | --- | --- |
| Host real and complex fp32 and fp64 | LAPACK `gesvd` | LAPACK `gesdd` | Refused with `SvdDriverDispatchError` |
| Host binary128 with MPLAPACK | `gesvd` | `gesdd` | Refused with `SvdDriverDispatchError` |
| Configured packed binary80 and MPFR/MPC | `gesvd` | Refused with `SvdDriverDispatchError` | Refused with `SvdDriverDispatchError` |
| CUDA real and complex fp32 and fp64 | cuSOLVER `gesvd` | Rejected with `std::invalid_argument` | cuSOLVER `gesvdj` |
| Explicit cuTensorNet selector | Algorithm configured on the selector | Unsupported | Unsupported; configure `gesvdj` on the selector |

On a CUDA matrix `Jacobi` runs `gesvdj` at cuSOLVER's default tolerance and
sweep limit. If the solver stops at the sweep limit, the call raises
`JacobiNotConvergedError`, whose `convergence()` holds the residual and the
sweep count, and returns no factors. Like a dispatch error it aborts unless
errors are set to throw. Uni20 runs `gesvdj` in economy mode, so for a nonempty
matrix a request for a `Full` factor larger than the reduced one is refused with
`SvdDriverDispatchError`. A `Full` factor on the shorter side of the matrix has
the reduced size and is computed. An empty matrix needs no solver, and its
`Full` factors are identities as with `Default`. Use
[`svd_jacobi`](../backends/cuda/cusolver.md#jacobi-decompositions) to set the
tolerance or the sweep limit, or to keep the factors of a run that did not
converge.

A refused driver is reported in one of two ways. An SVD call that asks for a
non-default driver and that no backend runs fails at dispatch with
`SvdDriverDispatchError`, a `KernelDispatchError` whose `driver()` returns the
requested driver and whose text and report name it. The error does not say why
the backends declined; its backend attempts carry each backend's own result,
which need not concern the driver (a kernel that declines a call because of its
driver returns `unsupported_instance`). Like every dispatch error it aborts
unless errors are set to throw. The packed adapters refuse a one-sided call in
this way for an empty input too. The value-producing CUDA calls (`svd`,
`svd_left`, `svd_right`, `truncated_svd`, the block SVD) refuse
`DivideAndConquer` earlier, with `std::invalid_argument`; the destructive
`singular_value_decomposition` on CUDA tensors goes to dispatch. Like `svd`,
`svd_left` and `svd_right` refuse it before the working precision is checked and
also for an empty input.

The matrix forms also accept a leading backend selector. Preserving and
consuming `Async` matrix calls take the same options and schedule the
decomposition with those options. Supply an explicit working precision
immediately after the matrix, as in `truncated_svd(matrix, p, policy, options)`.
Truncation always requires reduced vector extents. The exact dense call
can request full extents on either side. Grouped tensor calls are
synchronous. The [BlockTensor SVD](../symmetry/block_tensor.md#9-block-svd-decomposition-selection-and-materialization)
applies the chosen driver to each sector. It accepts `Default`, and
`DivideAndConquer` on the host. It rejects `Jacobi` with
`std::invalid_argument` on the host and on CUDA.

### SVD truncation and degenerate clusters

`linalg::truncated_svd` and `select_svd_states` share the same selection rule.
Start with the largest rank required by the absolute singular-value cutoff,
normalized squared cutoff and maximum discarded weight. With no accuracy
criteria, start with the full rank. Clamp to the requested minimum and
maximum, then resolve the cluster crossing this boundary.

```cpp
linalg::SvdTruncationPolicy<double> policy{
    .maximum_retained_extent = 64,
    .clusters = {.mode = linalg::ClusterMode::Drop, .relative_tolerance = 1e-8}};
auto [u, s, vh, info] = linalg::truncated_svd(matrix, policy);
```

| `clusters.mode` | Effect on a boundary inside a cluster |
| --- | --- |
| `Keep` (default) | Keep all partners. The rank can exceed the maximum. |
| `Drop` | Remove all partners. The rank can fall below the minimum, even to zero, or miss an accuracy goal. |
| `Split` | Keep exactly the original prefix, even at an exact tie. |

The cluster is measured from one value next to the cut: the last retained
one for `Keep`, and the first discarded one for `Drop`. It contains the
values on the other side of the cut that differ from this one by at most

- `clusters.relative_tolerance` times the larger of the two values, or
- 32 epsilons times the largest value of the spectrum.

The default tolerance is `epsilon^(3/8)` at the working precision, which is
1.3e-6 in fp64 and 2.5e-3 in fp32. It is much wider than one rounding error
because an algorithm that truncates repeatedly splits a multiplet a little
more at each step. A tolerance of zero joins only exact ties. A value at or
below 32 epsilons times the largest value never joins a cluster,
independently of the chosen tolerance. This leaves a cut in the numerical
null space alone, including an all-zero spectrum. It does not discard small
values by itself. Set a cutoff to remove them.

For example, a limit of two on `[5, 3, 3, 1]` yields three, one or two
states for `Keep`, `Drop` or `Split`. Size subsequent work from
`info.retained_rank`. The signed `info.cluster_adjustment` is the number
of states added or removed, zero for an unchanged cut. Discarded weight
and extreme retained and discarded values describe the final rank.

#### Moving the cut to a wide gap

A narrow gap between two *different* multiplets also amplifies rounding: the
error of the projector is about the rounding error divided by the gap. No
tolerance prevents this. In an iterative algorithm, such a gap can also break a
symmetry that the tensors do not impose. In one CTMRG test a level crossed the
cut, and the asymmetry grew by a factor of about `0.07 / gap` per step while the
relative gap was below 0.02. In fp64 it stopped at `3e-8` and decayed after the
crossing. In fp32 it reached the level spacing, and the symmetry was lost for
good.

`clusters.gap_window` lets the cut move to a wider gap nearby. It is a fraction
of the requested rank `r`, zero by default. A value of 0.25 permits a cut
between `r` and `1.25 r` with `Keep`, and between `0.75 r` and `r` with `Drop`;
the bounds are rounded outwards to a whole state. `Split` ignores it. Consider a
window for fp32 or wherever a symmetry is not built into the tensors. `Drop`
keeps the rank within the limit. A symmetry that the blocks already carry gains
nothing from it.

```cpp
linalg::SvdTruncationPolicy<double> policy{
    .maximum_retained_extent = 64, .clusters = {.gap_window = 0.25}};
```

Only cuts whose two neighbours are not in one cluster are considered. Take
the cut nearest to `r` whose gap in `sqrt(s)` is at least as large as every
later one. If there is none in the window, take the cut with the largest
relative gap. If every cut in the window falls inside a cluster, resolve the
cluster as without a window, which can move the cut further.

A symmetric spectrum can have equal gaps. Gaps count as equal if they differ by
at most `clusters.relative_tolerance` times the larger one, and the cut nearest
to `r` wins, so that rounding does not choose between them. This margin does not
cover values far below the largest one, whose rounding errors are relative to
that largest value. With the default tolerance, rounding can still decide below
about 1e-9 of it in fp64 and 3e-4 in fp32.

The later gaps come from the complete spectrum. With a gap window, both
BlockTensor `truncated_svd` and
[`truncated_eigh`](../symmetry/block_tensor.md#self-adjoint-block-eigendecomposition)
factor every sector completely. The staged `block_eigh` rejects a gap window
together with `leading`. Ranking values at or below 32 epsilons times the
largest one count as zero in this search. This includes negative eigenvalues
in algebraic order. Modulus order uses their magnitudes instead.

### Ordered tensor cuts

The synchronous calls accept two nonempty axis lists. Together they must
contain each axis exactly once. For a tensor with indices `[u,l,r,d]`, the
two TRG cuts are

```cpp
auto [u1, s1, vh1] = linalg::svd(t, std::array{0, 1}, std::array{2, 3});
auto [u2, s2, vh2, info] =
    linalg::truncated_svd(t, std::array{0, 2}, std::array{1, 3}, policy);
```

The second cut returns `u2[u,r,k]`, `s2[k]` and `vh2[k,l,d]`. Summing their
product over `k` reconstructs the retained approximation at `[u,l,r,d]`.
The input may be a strided view. Matrix backends pack the cut in the
input's memory domain with the first axis of each list varying fastest.
The factors recover the listed order without a second permutation.
Both calls accept trailing [driver options](#svd-driver-selection).
The existing asynchronous SVD calls take matrices.

### CUDA SVD truncation

For real and complex fp32/fp64 CUDA inputs, `truncated_svd` keeps all three factors on
the input device. It transfers the full singular-value vector for the host statistics,
including when only an extent bound was requested. The synchronous call returns those
statistics by value. See the [cuSOLVER SVD boundary](../backends/cuda/cusolver.md#svd-boundary).

The optional cuTensorNet backend also accepts complex CUDA inputs. An explicit
`CutensornetBackend` selects the exact SVD driver. For a higher-rank tensor,
`svd(backend, tensor, row_axes, column_axes)` requests reduced factors and
`truncated_svd(backend, tensor, row_axes, column_axes, policy)` uses the same
cutoffs and statistics. Both pass the modes directly to cuTensorNet. `qr(backend, tensor, row_axes, column_axes)` factors the
same ordered partition. See [cuTensorNet decompositions](../backends/cuda/cutensornet.md#tensor-svd-and-qr).

### Working precision and asynchronous operands

`gemm`, `gemv`, `assign_product`, `add_product`, square solves, LU factorization,
matrix-form `slogdet`, QR/SVD least squares, QR/LQ, eigensystems, SVD and truncated SVD accept a working
precision through the same API for fixed and runtime scalar types. Their existing
Async forms accept it too. Fixed types reject mismatched precision requests;
omitted runtime precision is inferred from participating tensor defaults after
the inputs become readable. Schur, tridiagonal eigensystems and matrix
exponentials still need separate runtime-precision integration.
See [generic precision](scalar_policy.md#generic-precision) and
[dense operation contracts](../linalg/dense_operation_contracts.md#working-precision).

Preserving Async `solve`, `qr`, `lq`, `eigh`, exact SVD, and truncated SVD overloads
accept `Async<Tensor>` whenever `Tensor` models the appropriate ranked
`TensorView`. This includes deferred views: the preserving synchronous
operation materializes its work tensor through ordinary backend-dispatched
copy. Consuming overloads, where provided, require a mutable owning
`TensorView`, but not immediate access. Taking the stored async value is the
semantic consumption; compatible immediate owners may additionally reuse or
transfer their allocation as an optimization.

Async tensor wrappers constrain fixed operands at the `TensorView` or
`MutableTensorView` level. They must not require `ImmediateTensorView` merely
because the currently selected backend eventually needs an mdspan. After the
stored values become readable, the wrapper preserves their mdspecs through
dispatch and the selected backend acquires the execution-domain leases.
Whether a backend implementation exists for a particular storage domain is a
separate kernel-acceptance question.

Async `gemm`, `assign_product`, and `add_product` accept mutable owner-retaining
aliases as outputs. They write through the bound view without resizing or
rebinding it. The view must already have the product shape, its layout and
accessor must be supported by the selected backend, and its epoch queue must
be distinct from both input queues.

The fixed-output `contract`, `gemm`, and `gemv` forms are low-level tensor front ends. New
ordinary application code should prefer operation-specific overwrite, update,
or value-returning APIs where those exist because their output policy is
explicit.

For fixed-precision scalars, `assign_product` and `gemm` use distinct dispatch
operations:

```cpp
auto lhs_span = mdspec_of(std::as_const(lhs));
auto rhs_span = mdspec_of(std::as_const(rhs));
dispatch_kernel(
    selector, assign_product_op{}, output, alpha, lhs_span, rhs_span);

auto output_span = mdspec_of(output);
dispatch_kernel(
    selector, gemm_op{}, output_span, alpha, lhs_span, rhs_span, beta);
```

`assign_product_op` is a replaceable-output overwrite. The previous output value
is irrelevant, so an output type that supports replacement may change its shape
or storage. `gemm_op` is a fixed-output update: its output must already exist and
its storage is never rebound. This remains true when `beta` is numerically zero.
Dispatch does not inspect `beta` to infer overwrite permission because a backend
may represent scalar parameters with opaque or device-resident handles.

Backends may lower both operation tags to the same provider GEMM implementation.
The `assign_product_op` adapter supplies zero in the representation required by
that backend; `gemm_op` forwards the caller's `beta`. Shape and storage
preparation occur in the `assign_product_op` backend adapter, where the backend
has enough information to state its storage requirements. The synchronous form
receives a concrete Tensor output. The async form receives an independent
output's potentially unconstructed `shared_storage<Tensor>`, or a local copy
of a mutable alias's fixed bound view while its writer retains the parent epoch.

The frontends select their backend lists while tensor policy is still
available, then normalize fixed operands exactly once before dispatch.
`gemm_op` backend customizations therefore accept
`MutableMdspecLike` and `MdspecLike` refinements, not tensor views.
`assign_product_op` receives normalized readable inputs but retains its
tensor-level output because that output may not exist until the selected
backend supplies placement and storage requirements.

Host backends require only the product shape. The cuBLAS backend also requires
the output to use the operands' CUDA device, after first rejecting operands that
reside on different devices. This requirement is a `cuda::Device`, not a stream
pool or `DeviceResources`; `CudaStorage` resolves the device through the
process-wide CUDA runtime when it must allocate a new buffer. A matching
allocation is retained, a shape mismatch on the same device preserves its
existing storage resources, and a device mismatch replaces the allocation.
Operands that reside on different CUDA devices produce
`KernelAttempt::incompatible_devices` before output preparation.

For `assign_product_op`, the BLAS backend resolves the readable input mdspans
and probes the prospective output metadata before calling `prepare_output`.
`unsupported_instance`, `unsupported_layout`, and `unsupported_transform`
therefore leave a wrong-shaped concrete output unchanged and leave deferred
output storage unconstructed. After the probe succeeds, BLAS prepares the real
output and is committed to execution.

The cuBLAS `assign_product_op` adapter uses the provisional-preparation
contract instead: it may prepare the actual CUDA output and then decline an
unsupported layout or transform. A later CUDA backend receives that prepared
output and may reuse or replace it. Within one cuBLAS attempt, the readable
input descriptors have already been normalized by the frontend and the writable
output is normalized once after preparation. The adapter then invokes the
private cuBLAS mdspan implementation directly rather than redispatching those
operands as `gemm_op`.

The runtime-precision host path first resolves precision and prepares the
`assign_product` output in the frontend, then dispatches `gemm_op` with zero
`beta` and the resolved precision. Its backend converts the numerical inputs.
An owning output takes the operation precision before the backend writes. A
structural view cannot change the precision of its tensor, so a view output of a
tensor at another precision is rejected. See the
[MPFR/MPC adapter](../linalg/mplapack_mpfr.md).

For `CudaTensor`, `gemm`, `assign_product`, and `add_product` retain their
Tensor epoch buffers while awaiting `co_dispatch_kernel`. The cuBLAS backend's
`try_make_kernel_task` returns a nested `CudaTask` bound to the operand device. It
inherits the compatible unified scheduler, awaits an idle cuBLAS handle and
stream, and publishes CUDA buffer completion records before returning. Column-
and row-major outputs are supported. A direct non-Async Tensor `gemm` uses the
same operand preparation and provider leaf but may block during resource
admission. Async `gemm` and `add_product` require an existing compatible output;
`assign_product` uses its distinct replaceable-output dispatch operation and may
prepare an unconstructed or resizable output.

## Async Tensor Contract

### All Tensor Operands Are Async

An Async overload does not mix synchronous and asynchronous tensor operands:

```cpp
uni20::async::Async<uni20::DenseMatrix<double>> lhs = /* ... */;
uni20::async::Async<uni20::DenseMatrix<double>> rhs = /* ... */;
uni20::async::Async<uni20::DenseMatrix<double>> output;

uni20::linalg::assign_product(output, lhs, rhs);
```

Ordinary scalar/configuration values are passed by value. An operation may
explicitly allow an `Async<Scalar>`; matrix-product `alpha` does. Borrowed
objects such as spans and string views remain borrowed even when their
descriptor is passed by value and require separate lifetime analysis.

### Async Is a Scheduling Wrapper

The wrapper resolves the immutable selector from tensor/storage types before
scheduling, enrolls buffers, and moves all coroutine state into a named
coroutine or captureless static coroutine lambda. The coroutine awaits stored
Tensor values and invokes backend dispatch. Runtime backend declines still
happen after the Tensor values are available.

Do not make `Async<Tensor>` model `TensorView`, and do not add Async awareness
to leaf backends.

### Overwrite and Update Outputs

For async `assign_product`, backend dispatch receives the output's
`shared_storage<Tensor>`. The selected backend may construct an unconstructed
output or prepare an existing one through `prepare_output`.

For async `add_product`, output is both input and output. It uses one
`WriteBuffer`, must already be constructed, and cannot resize. Taking separate
read and write buffers for the same timeline is incorrect.

Independent-value async write-proxy assignment follows the stored type. The
first write constructs uninitialized storage when possible; later writes invoke
the stored type's assignment operator. Alias proxies instead expose their
descriptor read-only and route supported assignment through `assign_through`.
Use explicit `emplace` for value reconstruction and named tensor operations for
backend-dispatched element evaluation.

Direct assignment to the outer `Async<T>` handle is a separate decision.
Independent owning tensors detach onto fresh storage and a fresh queue. Mutable
async tensor aliases retain the parent's owner and queue and obtain
write-through assignment from `MutableTensorView` plus the tensor
`assign_through` customization. Const and conjugating async views are not
assignable. Exact `Async<View>` assignment follows the same rule: mutable views
write through and read-only views reject the expression.

### Async Views and Lifetime

`async::conj(parent)` returns `Async<ConjugatedTensorView<...>>` for complex
tensors and an async const identity view for real tensors. The alias owns its
descriptor, retains the parent storage control block, and shares the parent's
exact `EpochQueue`.

`async::reshape_view(parent, extents...)` returns an owner-retaining structural
alias for a statically canonical layout. The explicit `reshape_view_left` and
`reshape_view_right` overloads select an order for a general strided parent. An
alias can be created before the parent value is constructed; shape and layout
validation occurs when the shared parent epoch is first readable. A mutable
parent produces a mutable write-through alias, while a const parent produces a
read-only alias.

Nested async views retain the complete descriptor-owner chain and use one
shared timeline. Reshape descriptors preserve the selected order in their
static `layout_left` or `layout_right` result type. No runtime order metadata
needs to be forwarded through semantic views such as conjugation.

Future structural aliases such as slices must use the same owner-retaining
mechanism. Wrapping a raw synchronous view in a fresh `Async` would create an
independent queue for aliased bytes and is incorrect.

### Multiple Outputs and Consuming Inputs

Async `eigh` returns independent handles:

```cpp
auto [eigenvalues, eigenvectors] = uni20::linalg::eigh(matrix);
```

This avoids an extraction coroutine and allows either result to flow directly
into downstream work. Every output writer is an exception sink.

The consuming overload accepts `Async<OwningTensor>&&`, enrolls the input as a
writer, and removes its stored value with the consuming buffer API. On success,
the input timeline no longer contains a readable matrix. The writer remains
gated until both outputs are committed so a failure can reach the input and
both output epochs consistently.

### Failures

An early backend decline is not a failure. What it may leave behind is the
[output contract](#output-contract). Once a synchronous operation fails to produce its result, the
async task fails rather than trying another backend.

Unhandled coroutine exceptions propagate to every output `WriteBuffer` passed
to the task. Reads of those output epochs observe the failure. Synchronous
`CHECK` and `PANIC` still identify internal logic errors and may terminate the
process; bindings must validate user input before entering such paths.

Precision validation inside a scheduled decomposition follows the same rule.
A preserving call leaves its input readable when the requested precision is
invalid. A consuming call has enrolled the input as a writer, so the input and
all result epochs observe the precision error. It does not promise rejection
before consumption or input preservation. Validation before `take()` inside
the coroutine would still propagate the exception to that input writer epoch.

## Adding an Async Operation

Before adding an Async overload:

1. Implement and test the synchronous Tensor operation first.
2. Classify every output as overwrite, update, allocating, or consuming.
3. Decide whether outputs are one `Async<Result>` or several independent Async
   values. Prefer independent handles when downstream operations use results
   separately.
4. Resolve the default selector from Tensor/storage types before scheduling.
5. Reject obvious output/input queue aliasing before buffer enrollment.
6. Use one `WriteBuffer` for each mutated timeline and `ReadBuffer` for each
   distinct read-only Tensor input. An update output obtains its old value
   through that writer and is never enrolled again as an input.
7. Pass selectors, options, and other ordinary state into the coroutine by
   value. Never use a capturing coroutine lambda; scheduled coroutine lambdas
   must be `static`.
8. Await Tensor values before resolving mdspans, then call the synchronous
   Tensor operation.
9. Ensure every output writer receives task failures.
10. Test pending-input lifetime, unconstructed outputs, aliases, numerical
    behavior, and exception propagation.

Keep wrappers operation-specific until several more implementations establish
a genuinely reusable output and lifetime pattern.

## Current Gaps

The following are intentionally not implied by the current API:

- no Async general slice alias
- no direct Async wrapper for low-level LAPACK workspace operations
- no allocating value API, and therefore no application-level Async wrapper,
  for the nonsymmetric eigen, Schur, or tridiagonal workspace fronts
- no general concrete synchronous `TensorRef` slice proxy
- no subrange epoch tracking; async aliases conservatively share a whole parent
  queue
These are implementation targets, not compatibility promises. New work should
preserve the semantic categories in this document while choosing the clearest
API for the operation.

## Related Documents

- [Generated Tensors and Reshape](creation_and_reshape.md)
- [Kernel Dispatch Design](../architecture/kernel_dispatch.md)
- [Backend Dispatch Design](../architecture/backend_dispatch.md)
- [Async Tensor Kernel Authoring](../async/kernel_authoring.md)
- [Async Runtime Model](../async/runtime_model.md)
- [Async Buffers and Awaiters](../async/buffers_and_awaiters.md)
- [Async Tensor Lifetime and Dispatch Draft](../async/tensor_lifetime_and_dispatch_draft.md)
- [Tensor Dispatch and View Semantics Draft](dispatch_and_view_semantics_draft.md)
