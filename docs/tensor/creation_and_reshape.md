# Tensor Construction, Generated Values, and Reshape

For the wider operation taxonomy and current Async support, see
[Tensor Operations, Semantics, and Async Support](operations.md).

`Tensor::size()` returns the product of the extents as `uni20::size_type`.
A rank-zero tensor has one element, and a tensor with any zero extent has none.
For a `2 × 2` tensor with strides `(1, 3)`, `size()` is 4 and
`mapping().required_span_size()` is 5 because the mapping skips one element.
An adopted buffer can be larger still. Use `storage().size()` for its element count.

## Owning Tensor Initialization

Shape construction initializes owned numerical elements to zero on both host and
CUDA storage. Other host element types are value-initialized; CUDA zero
initialization requires a supported numerical representation. A custom accessor
still interprets stored values according to its own semantics.

This is an API guarantee. Partially populating an ordinary numerical tensor is
valid: every untouched stored element remains zero.

| Construction | Initial stored numerical values |
| --- | --- |
| `DenseMatrix<T>(rows, cols)` for fixed-precision numeric `T` | Zero, including native complex types. |
| `DenseMatrix<T>(rows, cols, p)` for `mpreal` or `complex<mpreal>` | Actual zeros at precision `p`. |
| `DenseMatrix<T>(rows, cols, p)` for fixed-precision numeric `T` | Zero; `p` must equal `native_precision<T>()`. No precision metadata is stored. |
| `DenseMatrix<T>(uninitialized, rows, cols)` (optional trailing `p`) | Unspecified native values or unset runtime-precision scalars; write before reading. |

For runtime-precision elements, `uninitialized` with a trailing precision
sets that precision even before the first write. At finite precision, exact
values round on assignment and values at another finite precision are
rejected. Omitting the precision leaves each unset element free to acquire
its own. Ordinary nonempty zero construction needs a precision.
See [tensor precision](mpreal.md#tensor-precision).

Composite operations can allocate work with `make_tensor_like(uninitialized, source, rows, cols)`
from `<uni20/tensor/allocate_like.hpp>`. The result is a column-major owner with the requested
shape and the source's element type, memory domain and default precision. A device buffer
supplies its allocation resources. An empty view without a buffer uses the domain's default.
Pass a precision before the dimensions to select an explicit working precision.

For host tensors, `precision_of(tensor)` and `at_precision(tensor, p)` work with
both fixed and runtime scalar types. Fixed types validate their native precision
without storing extra metadata. See the [generic precision contract](scalar_policy.md#generic-precision).

```cpp
uni20::DenseMatrix<double> diagonal(2, 2);
diagonal[0, 0] = 3.0;
diagonal[1, 1] = 2.0;  // off-diagonal elements are zero

uni20::DenseMatrix<double> scratch(uni20::uninitialized, 2, 2);
uni20::linalg::assign_product(scratch, lhs, rhs);  // supplies every output value
```

The `uni20::uninitialized` tag is the first constructor argument. It is also
available with explicit extents, mapping builders, strides, storage contexts,
and placement. Each element must receive a value before that value is consumed.
The tag does not bypass required construction or destruction of nontrivial
objects. It does not change the Tensor type or add runtime initialization state.

Host tensors can also hold non-numerical elements. The
[string tests](../../tests/tensor/test_tensor_strings.cpp) exercise
construction, copy, move, reshape, views, fill and transforms with
`Tensor<std::string, 2>`.

The tensor layer passes `StorageInitialization::Zero` or `Uninitialized` to its
storage factory. Low-level `HostBuffer(size)` and `CudaBuffer(size)` allocation
does not promise numerical zeros; do not infer Tensor construction behavior from
those raw-buffer APIs. Initialization tests live in
[`test_tensor_initialization.cpp`](../../tests/tensor/test_tensor_initialization.cpp)
and [`test_tensor_precision.cpp`](../../tests/tensor/test_tensor_precision.cpp).

Positive-rank default construction remains empty and allocation-free. Default
rank-zero construction allocates its one element and initializes it to zero;
`ScalarTensor<double>(uni20::uninitialized)` requests an overwrite destination.

`reset_shape(extents)` and `replace(extents, placement)` discard the old values
and zero-initialize replacement storage. Their tag-first overloads request
uninitialized replacement storage. `prepare_output` chooses these overloads
when an overwrite operation needs new storage; it retains existing storage and
values when shape and placement already match. Generic output types without an
uninitialized overload still use their ordinary construction/reset capability.
Copy construction, view materialization, and storage adoption preserve source
values; materialization and computed outputs avoid a preliminary zero-fill.

BlockTensor construction follows the same policy for its stored legal blocks.
The tag changes payload initialization without changing symmetry metadata,
stored keys, or placement. Packed alignment padding remains defined zero in
both modes. See [block tensor storage](../symmetry/block_tensor_prototype.md).

CUDA initialization is ordered through the existing buffer completion ledger.
A subsequent consumer on another stream waits for initialization through normal
access acquisition; construction does not introduce a device-wide barrier.

Explicitly uninitialized storage may contain signalling NaNs for diagnostics.
`UNI20_FILL_UNINITIALIZED_SNAN=AUTO` enables this in Debug and DebugOpt;
`ON` and `OFF` override it independently of `NDEBUG` and sanitizer selection.
NaN filling does not provide a usable initial numerical value or guarantee a
floating-point trap. See [initialization diagnostics](../development/testing.md#initialization-diagnostics).

## Generated Values

Uni20 represents uniform and identity-like values as compact readable tensors:

```cpp
auto zero = uni20::zeros<double>(2, 3);
auto one = uni20::ones<double>(2, 3);
auto filled = uni20::full(4.0, 2, 3);
auto identity = uni20::eye<double>(2, 3, 4);
```

The C++ `full` factory puts the fill value first so its scalar type can be
inferred; Python bindings may provide Python-specific argument ordering
independently.

These objects model `ImmediateTensorView`, but their accessors return generated values
rather than references into a dense element allocation. Consequently they do
not model `MutableImmediateTensorView`, `StridedImmediateTensorView`, or reusable dense
`OwningTensor`. Their `GeneratedLayout` maps logical indices to synthetic
accessor offsets; it does not claim a row-major or column-major physical order.

Algorithms that need writable storage, such as destructive LAPACK routines,
materialize a work tensor through the normal copy and backend-dispatch path:

```cpp
auto default_owner = uni20::Tensor(uni20::ones<double>(3, 4, 5));
auto equivalent = uni20::make_tensor(uni20::ones<double>(3, 4, 5));
auto row_owner =
    uni20::make_tensor<uni20::RowMajor>(uni20::ones<double>(3, 4, 5));
```

`Tensor(view)` and `make_tensor(view)` both eagerly materialize a tensor view
in the view's own storage domain. A host-readable or generated source produces
a host tensor; a CUDA source produces a CUDA tensor on the source's device.
Materialization never transfers between host and device: `to_host`,
`to_device`, and `copy(destination, source)` are the explicit transfers, and an
owning tensor of one domain cannot be constructed from a source in the other.
`Tensor t(cuda_tensor)` does not compile, because CTAD from an owning tensor
selects the copy constructor and owning CUDA tensors are not copyable; use
`make_tensor(cuda_tensor)` for a same-device copy.
Without an explicit policy, CTAD and `make_tensor` preserve a canonical
`layout_left` or `layout_right` physical source. A generated or otherwise
noncanonical source uses the ordinary `Tensor` default, `ColumnMajor`.
`make_tensor<Layout>(view)` is the explicit spelling when the output layout
must differ from the inferred layout; layout changes the concrete return type.
Materialization traverses canonical output storage in its native order, so a
generated source does not impose strided writes on the destination.

`GeneratedStorage` is backend-neutral. When generated and concretely stored
operands participate in one operation, the concrete storage policy selects the
default backend list. Each candidate kernel still decides whether it supports
the generated accessor. With no concrete operand, generated storage provides
the host reference backend as its default.

### Generalized `eye`

For a rank-`R` result with extents `(n0, ..., n{R-1})`, `eye` is defined by

```text
eye[i0, ..., i{R-1}] = 1  if i0 == i1 == ... == i{R-1}
                        0  otherwise.
```

The extents need not be equal. Rank-zero `eye<T>()` is scalar one; rank-one
`eye<T>(n)` is an all-ones vector; rank-two `eye<T>(m, n)` is the ordinary
rectangular identity matrix. This is also the tensor-network copy tensor, so a
separate `copy_tensor` factory is unnecessary.

## Axis Permutations

`permute<Axes...>(tensor)` returns a borrowed dense tensor view. Output axis
`j` is source axis `Axes[j]`; the axis list must be a compile-time bijection.

```cpp
Tensor<double, 3> tensor(2, 3, 4);
auto view = permute<2, 0, 1>(tensor);  // shape (4, 2, 3)
view[3, 1, 2] = 7;                    // writes tensor[1, 2, 3]
auto packed = Tensor(view);           // independent contiguous owner
```

This first implementation supports zero-origin strided mappings representable
by `layout_stride`, including canonical row/column-major and padded layouts.
It permutes extents and strides without copying elements or acquiring storage
access. Nonidentity permutations use Uni20 `layout_stride` and require a unique
mapping whose extents and strides satisfy that layout. They preserve the strides
of empty and singleton axes. Identity permutations preserve the source layout type. Compile-time extents, accessor
semantics, deferred storage descriptors, and backend selectors are retained.
The mdspan/mdspec overload applies the same metadata operation below the tensor
layer; BlockTensor uses that shared mapping helper for its dense blocks.
Generated and other non-strided mappings are not supported yet.

Const sources and const view interfaces remain read-only. Tensor lvalues and
temporary borrowed descriptor views are accepted; temporary owners are
rejected. Nested permutation descriptors do not retain intermediate views.
The payload owner must remain alive and must not be moved or structurally
modified while a synchronous view is used. Runtime-precision views retain a
live binding to the precision of their source, so a tensor lvalue source must
itself stay alive while the view is used. A view cannot change that precision;
an operation that changes it on the source is seen through the view.

`async::permute<Axes...>(parent)` retains the parent storage and shares its
exact epoch queue. It can be created before the parent value is constructed;
metadata and precision are resolved when the parent epoch becomes readable.
Mutable aliases support write-through assignment for owning tensors and custom
TensorView models through the same ADL customization. Const aliases are read-only,
and parent failures propagate to readers of the alias.

A permutation view does not rearrange physical memory. Prefer `Tensor(view)`
for ordinary owning materialization: the spelling makes the result's owning
tensor type explicit while CTAD deduces its scalar type, rank, and storage
domain. `make_tensor(view)` remains equivalent here; use
`make_tensor<RowMajor>(view)` when selecting the physical layout explicitly.
A subsequent `reshape_view_left` or `reshape_view_right` still requires canonical contiguous
strides, except for an empty view; permuting axes alone does not make arbitrary groups fusible for GEMM.
Automatic contraction packing is separate from this view API.

## Reshape Operations

Uni20 separates aliasing, object mutation, and owning value construction:

```cpp
auto alias = uni20::reshape_view(x, 3, 2);
uni20::reshape_inplace(x, 3, 2);
auto copied = uni20::reshape(x, 3, 2);
auto transferred = uni20::reshape(std::move(x), 3, 2);
```

One requested extent may be `-1`; Uni20 infers it from the source element
count. All forms reject mismatched element counts and ambiguous inference.

### `reshape_view`

`reshape_view` never allocates or copies elements. It preserves the source data
handle or deferred data descriptor and its accessor. Automatic order selection
is available only when the source's static layout type is `layout_left` or `layout_right`; the
result preserves that same layout type.

For a general strided mapping, select the interpretation explicitly:

```cpp
auto column_alias = uni20::reshape_view_left(strided, 3, 2);
auto row_alias = uni20::reshape_view_right(strided, 3, 2);
```

Both explicit forms require a unique, exhaustive, canonical contiguous mapping
in the selected order. Singleton-axis strides are ignored because they do not
affect addressing. A contiguous rank-one source is compatible with either
choice, and the selected result layout resolves the otherwise unavoidable
ambiguity. Non-contiguous mappings are rejected by every no-copy form.

A tensor-level view accepts lvalues only because its descriptor does not extend
the lifetime of addressable source storage. Mutability follows the source
accessor: reshaping a mutable tensor gives a mutable alias, while a const source
remains read-only. Generated tensors are layout-neutral and do not have a
structural `reshape_view`; use owning `reshape` when a value-level reshape is
required.

A synchronous reshape stores its read and write descriptors by value. For
example, a helper can reshape a local permutation of a CUDA tensor and return
the result. The local permutation can go out of scope as long as the underlying
buffer remains valid. Construction validates the shape using metadata
alone. Operations such as `copy(matrix, source)` acquire device access when
they execute. Runtime-precision views retain the source's live precision binding.

Repeated tensor-level reshapes preserve order through the result's static
`layout_left` or `layout_right` type. No runtime provenance flag is required,
including when an intermediate shape contains singleton extents.

For asynchronous tensors, `async::reshape_view(parent, ...)` returns an
owner-retaining `Async<View>` whose `View` models `TensorView`, on the parent's
exact epoch queue. The alias may be created while the parent value is still
pending. Once the parent epoch becomes readable, it validates the mapping and
rebuilds the parent's mdspan or deferred mdspec with the reshaped mapping. The
result models `ImmediateTensorView` exactly when the parent does; reshaping a
deferred descriptor does not acquire its data handle. A parent failure
propagates through the alias. Mutable aliases support write-through assignment;
aliases of a const parent are read-only. The async API also provides
`reshape_view_left` and `reshape_view_right` for strided parents whose order
must be selected explicitly.

The owning Async forms use independent result epochs. `reshape(async_input,
...)` preserves the stored value, while `reshape(std::move(async_input), ...)`
consumes it and may transfer a compatible allocation. `reshape_inplace` enrolls
one writer and publishes the mapping change on the original timeline.

### `reshape_inplace`

`reshape_inplace` replaces a canonically laid-out owning tensor mapping without
moving or reallocating its storage. The overload is capability-constrained
rather than tied to a concrete tensor spelling. Because mdspan rank is part of
the C++ type, the new shape must have the same rank. Existing standalone mdspan
descriptors retain their old mappings, as normal for copied view descriptors.

### Owning `reshape`

Plain `reshape` always returns an owning tensor. Its canonical, storage-
transfer-capable overload takes the source by value:

- passing an lvalue creates an independent copy;
- passing an owning rvalue grants permission to transfer its allocation;
- the returned type has the requested compile-time rank and preserves the
  source's canonical layout type.

As with consuming eigensolver overloads, `std::move` grants permission to reuse
storage but is not a separate operation name. There is therefore no
`reshape_move` or `reshape_copy` API.

Immediately accessible canonical non-owning sources are reshaped before
materialization so their contiguous sequence is preserved. Deferred non-owning
views are first materialized through their selected backend, then reshaped by
transferring the resulting owning allocation. Layout-neutral generated inputs
similarly materialize in the default or explicitly requested layout:

```cpp
auto column_result = uni20::reshape(uni20::eye<double>(2, 3), 3, 2);
auto row_result =
    uni20::reshape<uni20::RowMajor>(uni20::eye<double>(2, 3), 3, 2);
```

Plain reshape does not guess an order for a `layout_stride` source. Use
`reshape_view_left` or `reshape_view_right`, then materialize the selected view
when an owning result is required. Python bindings can build NumPy-compatible
`C`, `F`, `A`, and copy policies from these explicit primitives without adding
runtime layout ambiguity to the C++ return types.
