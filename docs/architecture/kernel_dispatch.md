# Kernel dispatch

This document defines the current Uni20 kernel-dispatch contract. It is normative for
backend selection, type eligibility, runtime decline, fallback, diagnostics, and
coroutine-aware kernel execution.

Provider-specific lowering belongs in the relevant backend documentation. Tensor shape
management and mdspan lowering are described in
[`../linalg/mdspan_dispatch.md`](../linalg/mdspan_dispatch.md). Execution resources and
scheduler behavior are described in [`execution.md`](execution.md).

## The model in one paragraph

Kernel dispatch walks an ordered backend selector for an operation tag.
`kernel_accepts_types` classifies each backend as `no`, `maybe`, or `yes` from the
argument types. A `no` candidate is not instantiated, a `maybe` candidate may cleanly
decline at runtime, and a `yes` candidate must succeed. `try_kernel` performs the
runtime attempt. A non-success result is a decline. After a decline a later
candidate must still be able to run the operation, if it could have run it before:
the inputs and the values that the operation reads are unchanged, and no result has
been committed. A backend may otherwise modify an output before it declines, for
example to construct, resize or replace it, and a later backend may reuse or replace
what it prepared.
`dispatch_kernel` reports exhaustion, while `try_dispatch_kernel` returns whether any
candidate accepted the operation. `co_dispatch_kernel` follows the same ordered walk
and may use `try_make_kernel_task` when a backend needs to suspend for resource admission.

## Scope

Kernel dispatch answers one question:

> Which implementation in an ordered backend selector can perform this operation on
> these tensor-view operand types and values?

Apart from preparing an output, which the
[output contract](../tensor/operations.md#output-contract) allows, it does not:

- choose tensor shapes or allocate outputs;
- transfer values between storage domains;
- flatten symmetry-aware values to dense storage;
- infer raw provider access from a pointer-shaped mdspan handle;
- define epoch dependencies for `Async<T>`;
- plan distributed communication.

Those responsibilities belong to higher-level operation wrappers or lower-level
provider adapters.

## Core vocabulary

### Dispatch operand boundary

Each operation tag defines its operand boundary. Fixed existing operands no
longer need tensor policy after the frontend has selected a backend list.
Copy, fixed-output matrix products, elementwise transforms, reductions, matrix
initialization and exponentiation, and fixed-output LAPACK decompositions
therefore enter `probe_dispatch_kernel`, `kernel_type_candidates`,
`try_dispatch_kernel`, `dispatch_kernel`, or `co_dispatch_kernel` as
`MdspecLike` operands, with the applicable mutable and ranked
refinements. Their `kernel_accepts_types`, `try_kernel`, and
`try_make_kernel_task` customizations use the same descriptor types. Scalar
coefficients, axes, host `std::span` work arrays, and other non-tensor
parameters remain ordinary values.

The tensor frontend must select the backend while storage and execution policy
are still available, then normalize each fixed operand exactly once. A readable
input is normalized through the tensor's const interface and a writable output
through its mutable interface. An `ImmediateTensorView` produces an ordinary
mdspan; a descriptor-backed `TensorView` produces concrete `mdspec` metadata.
A bare mdspan convenience API directly supplies the
same normalized descriptor boundary and does not need a temporary tensor
facade.

The frontend materializes each fixed descriptor as a local value before the
backend walk. This copies the mapping, accessor, and data descriptor; it does
not acquire a handle, migrate data, or extend the lifetime of underlying
storage. A descriptor may be borrowed, so its source storage must remain alive
through every backend attempt and any work whose access lease refers to it.
Async frontends retain the applicable epoch storage while descriptor values are
held in the coroutine or kernel-task frame.

Normalization preserves the mathematical object and every resource identity
needed by a selected backend. A descriptor for a future block-sparse,
distributed, file-backed, or remotely staged tensor may therefore carry
symmetry sectors, distribution metadata, communicators, file mappings, or
storage-placement identities in addition to extents, mapping, and accessor
state. Normalization never means dense projection, host materialization, or
storage transfer.

Host `assign_product` prepares its output before dispatch and uses the same
`gemm_op{}` selector as `gemm` and `add_product`. CUDA delegates placement to
the backend through `assign_product_op{}`. Its
synchronous output is a mutable tensor object and its async output may be an
unconstructed `shared_storage<Tensor>`, while its readable fixed inputs are
normalized before the backend walk. The selected backend chooses and prepares
the output, then normalizes the resulting fixed descriptor.

Functions that operate directly on resolved mdspans sit below operation dispatch.
They are provider/library API calls or lower-level Uni20 module interfaces, not
`xxxx_op{}` dispatch customization points. This separation keeps acquisition,
execution-domain validation, and accessor lowering inside the selected backend.

Within a replaceable-output backend attempt, retain the readable descriptors
received from dispatch. Prepare the output before retaining its writable
descriptor because preparation may invalidate an earlier descriptor. After
lowering, invoke the backend's private descriptor or provider implementation
directly; do not redispatch the resolved operands through another operation-tag
customization.

### Operation tag

An operation tag is a lightweight value identifying a kernel family. Operation tags
must define a stable static `name` used by diagnostics.

Examples include `assign_product_op`, `gemm_op`, `gemv_op`, and
decomposition-specific operation tags.

The operation tag is passed to all backend customization points. This keeps the
dispatcher generic and allows one backend value to implement many operations.

Operation tags also carry output semantics that cannot safely be inferred from
runtime scalar values. `assign_product_op` permits a replaceable output because
the old output value is irrelevant. Its dispatch signature has no `beta`
argument. `gemm_op` treats the output as an existing fixed-storage operand and
never authorizes rebinding, even when `beta` is numerically zero or is represented
by an opaque backend scalar handle. A backend may lower both operations to one
provider GEMM implementation after applying their different output contracts.
Because `assign_product_op` declares its output replaceable, a candidate may prepare
that output before its final layout or transform check. A decline may therefore leave
the output prepared for the next candidate; see the
[output contract](../tensor/operations.md#output-contract).

### Backend

A backend is a named value that participates in dispatch. Backend values must define a
stable static `name`.

A backend may be stateless or may hold configuration and shared runtime state. The
ordered backend selector preserves backend values and their order. Dispatch presents
each backend as a stable lvalue during the walk.

### Backend selector

A selector is either one backend value or a `backend_list<...>`. A single backend is
normalized to a one-entry list.

```cpp
backend_list{
    LapackBackend{},
    BlasBackend{},
    CpuReferenceBackend{},
};
```

Order is semantic. The first eligible backend that succeeds performs the operation.

Backend families do not imply one scalar representation or provider ABI.
For example, configured MPFR GEMM specializes `BlasBackend`, and MPFR LU and
square solves specialize `LapackBackend`. Their scalar-specific kernels pack
provider objects and establish working precision per invocation. Native kernels
can use compatible storage directly. Type acceptance remains operation-specific;
membership in a backend family does not imply coverage of all its operations.

Tensor operation wrappers normally obtain a selector from the operand storage policies:

```cpp
auto selector = select_backend(operation, output, lhs, rhs);
```

Code that has only tensor types may use the type-based form:

```cpp
auto selector =
    select_backend_for<OutputTensor, LhsTensor, RhsTensor>(operation);
```

An operation backend that delegates lower-level work and retains only the
nested storage policy may use:

```cpp
auto selector =
    select_backend_for_storage<LeafStoragePolicy>(nested_operation);
```

This applies the same user-override and library-default precedence as ordinary
tensor-based selection.

Selector resolution is based on static tensor and storage-policy information. It does
not inspect tensor values. Every tensor operand declares a storage policy; a type
without one does not model `TensorView`, and a bare mdspan is passed with an explicit
selector instead. Backend-neutral storage policies may participate with a
backend-bound storage policy, but incompatible backend-bound storage policies require
an explicit selector or an explicit transfer.

### Selector resolution

Default Tensor operations resolve selectors in the following order:

| Priority | Mechanism | Meaning |
|---|---|---|
| 1 | Explicit selector argument | Per-call selection; the default-selection mechanism is bypassed. |
| 2 | `backend_selector_override<Operation, StoragePolicy>` | User replacement for one operation and storage-policy combination. |
| 3 | `backend_selector_default<Operation, StoragePolicy>` | Uni20-owned operation-specific composition of the storage selector. |
| 4 | `StoragePolicy::backend_selector()` | General execution capabilities supplied by the storage policy. |

A library operation-specific default defines:

```cpp
static auto select(Operation const& operation,
                   StorageSelector storage_selector);
```

The storage selector is passed by value, so the default may retain it inside
stateful operation-specific backends. This supports orthogonal policy layers.
For example, a tensor-contraction default can return Direct-GEMM, Looped-GEMM,
and Packed-GEMM contraction backends that each retain the BLAS/CPU or
cuBLAS/CUDA selector supplied by storage. A default can also append a staging
backend that retains the selector for the same operation: the `CudaStorage`
`copy_op` default ends with `CudaPeerStagingBackend`, which completes a copy
between devices through two copies dispatched to the unmodified storage
selector. Because the retained selector is the one supplied by storage, the
staging backend never appears in its own nested list.

`backend_selector_default` is a Uni20 library customization. A user who needs
to replace the selected list specializes `backend_selector_override` instead:

```cpp
template<>
struct backend_selector_override<my_operation, my_storage_policy>
{
    static auto select(my_operation const&)
    {
      return backend_list{KnownGoodBackend{}};
    }
};
```

The override is a complete replacement. Uni20 does not prepend or append the
library default, and exhaustion does not fall back to it. This permits a user
to remove a faulty or unsuitable kernel immediately without modifying Uni20.
An explicit selector passed to an operation has still higher priority because
the operation does not call `select_backend` in that overload.

## Backend customization points

A backend participates in an operation through free functions found by ordinary
overload resolution and argument-dependent lookup.

### Type eligibility

```cpp
kernel_accepts_types(backend, operation, args...)
```

The function is evaluated at compile time and must return one of:

```cpp
kernel_types_no
kernel_types_maybe
kernel_types_yes
```

The dispatcher probes argument types as unevaluated stable lvalues. Reference
qualification is removed and then restored as an lvalue reference; cv-qualification is
preserved. The probe therefore matches the lvalue argument form used during the runtime
walk without evaluating or copying values.

If no matching `kernel_accepts_types` customization exists, the result is a hard
`kernel_types_no`.

A backend returning `maybe` or `yes` must provide a matching `try_kernel`
customization. The dispatcher checks that contract at compile time.

#### `no`

`no` means that this backend does not implement the operation for these argument types.
The runtime implementation is not instantiated for this candidate.

Use `no` for static incompatibilities such as:

- unsupported scalar or element types;
- incompatible rank;
- an output type that is not writable;
- an accessor or handle category the backend cannot lower;
- a kernel family not implemented by the backend.

#### `maybe`

`maybe` means that the argument types are supported, but runtime values determine
whether this backend can perform this instance.

Typical runtime checks include:

- shape;
- stride and layout representation;
- transform support;
- aliasing;
- device identity;
- provider availability;
- bounded execution-resource admission.

A `maybe` backend may return any non-success `KernelAttempt`, subject to the clean
decline contract.

#### `yes`

`yes` means that every valid runtime instance of the admitted argument types is handled
by this backend. Its `try_kernel` call must return `KernelAttempt::success`.

The dispatcher checks this invariant. Do not use `yes` merely because a backend is the
last configured fallback. Use it only when the implementation is total over its
admitted type domain.

#### Expressing the accepted type domain

Put static eligibility in `kernel_accepts_types`. Once the probe admits the
argument types, `try_kernel` can use ordinary template parameters. A `maybe`
implementation can still decline on instance properties such as strides or
device placement. If multiple execution overloads match the admitted call,
retain the constraint that selects the implementation and identify the
distinction in a `// Overload resolution:` comment before its declaration.
Run `python3 scripts/check-kernel-constraints.py` from the repository root
to check these declarations.

`kernel_accepts_types` may state its constraints directly or probe a constrained
lower-level implementation function:

```cpp
if constexpr (requires {
    {
        detail::try_gemm(output, alpha, lhs, rhs, beta)
    } -> std::same_as<KernelAttempt>;
}) {
    return kernel_types_maybe;
} else {
    return kernel_types_no;
}
```

This is useful when the constrained lower-level function is the single source of truth
for the backend's static domain.

Do not infer support by probing an unconstrained function template whose body contains
the real requirements. Callability does not instantiate and validate the function
body. In that case, put the constraints on the probed function or state them directly
in `kernel_accepts_types`.

The synchronous and coroutine implementations of a backend must admit the same static
domain unless the operation contract explicitly distinguishes them.

### Runtime attempt

```cpp
try_kernel(backend, operation, args...) -> KernelAttempt
```

`try_kernel` receives the same stable lvalue arguments used by the dispatch walk. It
returns one of:

```cpp
KernelAttempt::success
KernelAttempt::unsupported_instance
KernelAttempt::unsupported_shape
KernelAttempt::unsupported_layout
KernelAttempt::unsupported_alignment
KernelAttempt::unsupported_accessor
KernelAttempt::unsupported_transform
KernelAttempt::incompatible_devices
KernelAttempt::unavailable
KernelAttempt::insufficient_resources
KernelAttempt::scratch_limit_exceeded
KernelAttempt::api_version_too_old
KernelAttempt::failed_correctness_probe
```

Use `unsupported_alignment` when an operand address fails a provider's
alignment requirement. Check the actual view offset before submission.

Use `scratch_limit_exceeded` when the required workspace exceeds the backend's per-call
scratch cap and the backend declines before allocating memory or submitting work. Use
`insufficient_resources` for other resource shortages.
Use `api_version_too_old` when a known provider version requirement excludes the operation.
Use `failed_correctness_probe` when the configured routine failed a numerical or
representation check for the requested mode. An absent symbol or an untested
configuration alone does not establish either reason. For example, a BLAS matrix
copy can qualify for copy and fail the bit-exact transpose probe. A batched BLAS
operation that completes through its prepared GEMM loop returns `success`.

Every value other than `success` is a clean decline. The requirement on a
decline is that a later candidate can still run the operation, if it could have
run it before. So a decline leaves the inputs and the values that the operation
reads unchanged, and it publishes no result. A backend may otherwise modify an
output before it declines, for example by constructing, resizing or replacing
it, and later candidates receive that output and may reuse or replace it.

The Tensor operation may prepare an output in the same way before the walk: its
shape, its storage and, for runtime-precision scalars, its precision. None of
this is undone when the call is then rejected. See the
[output contract](../tensor/operations.md#output-contract).

Terminal failures are not represented by `KernelAttempt`. Once execution is committed,
provider failures, task failures, and operation failures are reported through the
operation's ordinary error or exception mechanism.

Dispatch success does not certify numerical success. An operation may define a
separate recoverable status output: for example, `linear_solve_op` writes
`SolveInfo` and returns `KernelAttempt::success` even when it encounters a
singular matrix. The backend handled the operation, and dispatch must not retry
another backend on the overwritten workspaces. See [square linear
solves](../linalg/linear_solve.md) for that operation's numerical contract.

### Optional coroutine attempt

A backend that needs suspendable resource admission may additionally define:

```cpp
try_make_kernel_task(backend, operation, args...)
    -> KernelTaskAttempt<ConcreteTask>
```

`ConcreteTask` must derive from `async::BasicTask`.

`try_make_kernel_task` is an ordinary fallible task factory, not a coroutine.
Any coroutine it creates uses a `co_`-prefixed name.

`KernelTaskAttempt` represents one of three states:

1. **Decline:** a non-success `KernelAttempt` and no task.
2. **Completed success:** `success` and no task.
3. **Deferred success:** `success` and a task.

A decline follows the same rule as an ordinary `try_kernel` decline: a later
candidate can still run the operation.
A completed success represents an operation that is already finished, such as a
zero-size output. A deferred success commits the backend when the task is awaited;
failures after that point are terminal and must not trigger fallback.

An async backend that must allocate a replaceable output before checking its
layout can also define `try_make_output_preparation_task(backend, operation, args...)`.
It returns an optional task. Dispatch awaits an engaged task before calling
that backend's ordinary task factory. The preparation may construct or resize
only outputs the operation declares replaceable. The usual clean-decline
contract then applies to the prepared operands. Preparation and execution
follow the [async operand and execution lease order](../async/kernel_authoring.md#lease-order).

Backends without `try_make_kernel_task` are invoked through their ordinary `try_kernel`
implementation on the current scheduler thread. A backend/operation pair can specialize
`kernel_requires_synchronous_dispatch<Backend, Op>` to `true` when its execution requires
a synchronous caller. Coroutine dispatch records `requires synchronous dispatch` for
that candidate and continues with the next backend.

## Type probing and candidate filtering

The dispatch layer provides three related facilities.

### `probe_dispatch_kernel`

```cpp
auto acceptance = probe_dispatch_kernel(selector, operation, args...);
```

This returns the aggregate type-level result for the selector:

- `yes` if at least one backend reports `yes`;
- otherwise `maybe` if at least one backend reports `maybe`;
- otherwise `no`.

No runtime values or backend state are inspected.

### `kernel_type_candidates_t`

```cpp
using candidates =
    kernel_type_candidates_t<Selector, Operation, Args...>;
```

This is the ordered `backend_list` type obtained by removing every backend whose
type-level result is `no`.

### `kernel_type_candidates`

```cpp
auto candidates =
    kernel_type_candidates(selector, operation, args...);
```

This returns the corresponding backend values. Candidate order and backend state are
preserved.

These facilities are useful for compile-time conformance tests and for code that needs
to inspect or exercise each statically eligible backend independently.

## Runtime dispatch front ends

### `try_dispatch_kernel`

```cpp
bool succeeded =
    try_dispatch_kernel(selector, operation, args...);
```

This function is available when at least one backend accepts the argument types. It
walks candidates in selector order and returns:

- `true` when a backend succeeds;
- `false` when every eligible backend cleanly declines.

A `yes` candidate must succeed and therefore terminates the walk.
On `false`, the inputs and the values that the operation reads are unchanged, so
another attempt can still run. An output remains valid but may contain provisional
preparation. This postcondition does not require restoring an output's previous
allocation, and the values of an output that is only overwritten are unspecified.

### `dispatch_kernel`

```cpp
dispatch_kernel(selector, operation, args...);
```

This function performs the same ordered walk but reports
`KernelDispatchFailure::all_candidates_declined` if no candidate succeeds.

It is constrained to calls with at least one type-eligible backend. This gives normal
C++ callers an early compile-time error when the configured selector cannot implement
the operation for the argument types.

### `dynamic_dispatch_kernel`

```cpp
dynamic_dispatch_kernel(selector, operation, args...);
```

This boundary remains callable even when no backend accepts the concrete argument
types. It is intended for runtime-erased interfaces such as Python bindings.

It reports:

- `KernelDispatchFailure::no_eligible_backend` when all type-level results are `no`;
- `KernelDispatchFailure::all_candidates_declined` when candidates exist but all
  decline at runtime.

Do not use `dynamic_dispatch_kernel` merely to avoid satisfying the static dispatch
contract in ordinary C++ code.

## Coroutine-aware dispatch

```cpp
co_await co_dispatch_kernel(selector, operation, args...);
```

`co_dispatch_kernel` uses the same type eligibility, candidate order, decline rules,
diagnostics, and exhaustion behavior as `dispatch_kernel`.

For each eligible backend:

1. If `try_make_kernel_task` is available, the coroutine obtains a
   `KernelTaskAttempt`.
2. A clean decline continues to the next candidate, which receives any output that
   was prepared.
3. A completed success terminates the walk.
4. A deferred success awaits the task and then terminates the walk.
5. If no task customization exists, an async-eligible candidate uses ordinary `try_kernel`.

Operation arguments are stable lvalues owned by the calling coroutine. This avoids
copying arbitrary tensor views and keeps type probing and invocation consistent.

`co_dispatch_kernel` does not enroll epochs or await `Async<T>` operands. An async
operation wrapper must first establish the correct epoch reads and writes and await the
resolved inputs. An operation-declared replaceable output may remain unconstructed when
backend dispatch begins, allowing the attempted backend to choose its placement.

Async legality comes from epoch causality. Scheduler timing and fortunate task order
are not correctness arguments.

## Tensor, mdspan, and provider boundaries

The usual dense operation path has four layers:

```text
Tensor operation wrapper
    -> selector resolution and fixed-operand mdspec normalization
    -> operation-tag dispatch over normalized descriptors
    -> selected backend acquisition/lowering to execution-domain mdspans
    -> provider API or lower-level Uni20 module
```

### Tensor operation wrapper

The Tensor-level operation owns semantic policy that cannot be expressed by a
fixed-output leaf kernel, including:

- shape validation;
- output construction or resizing;
- aliasing rules visible at the Tensor abstraction;
- selector resolution from storage policies;
- async epoch enrollment and failure propagation.

For example, an assigning matrix product may construct or resize its output before
calling a fixed-output GEMM kernel, while an additive matrix product requires an
existing shape-compatible output.

### Fixed-descriptor dispatch boundary

A fixed-output operation-tag kernel receives normalized mdspecs and
scalar parameters. The backend may inspect their mappings, accessors, and data
descriptors before accepting an instance. Once selected, it obtains any
required domain-specific leases and resolves the operands to mdspans whose
handles and accessors are usable by its implementation.

Type probing and runtime invocation receive the same normalized descriptor
types. The dispatcher does not acquire leases. The backend that accepts the
execution domain owns acquisition and passes resolved mdspans directly to an
ordinary leaf routine rather than to another operation-tag customization.

Replaceable-output tags retain their tensor or output-storage operand until the
selected backend has supplied the missing shape and placement policy. That
backend lowers the output immediately after preparation and does not redispatch
it as a fixed-output operation tag.

The mdspan accessor defines value semantics. A pointer-shaped `data_handle_type` does
not prove that a backend may dereference the handle or pass it to a provider. A backend
may bypass indexed accessor operations only when it explicitly understands and lowers
that accessor's semantics.

### Lower-level boundary

Provider adapters and lower-level Uni20 modules receive arguments already normalized
to their contracts, commonly resolved mdspans or provider descriptors. These functions
do not participate in the `xxxx_op{}` backend walk. At this point the backend has
committed. Provider or lower-level failure is terminal and may not return a dispatch
decline.

Kernel dispatch never performs an implicit host/device transfer or an implicit dense
projection. A backend list for opaque device storage must contain only backends that can
legally access that storage.

## Fallback contract

Fallback is legal only after a clean decline.

The requirement is that a later candidate can still run the operation, if it could
have run it before. So before returning a non-success `KernelAttempt`, a backend
must not:

- mutate an input, or a value of an output that the operation reads;
- leave work running that can still touch the operands;
- hold a resource that a later candidate needs;
- publish or commit a completed result, or a completion event for it;
- perform communication visible outside the attempt.

A backend may otherwise modify an output before it declines. It may construct,
resize, replace or rebind it, and that may itself allocate or submit allocation
work. The next candidate receives the output as it was left and may reuse or
replace it. If every candidate declines, the output remains valid, but its storage,
placement, shape, and element values may reflect that preparation and must not be
treated as a completed result.

Preparation may inspect descriptors and create temporary local values. Any temporary
resource acquired before a possible decline must be released without externally
visible effects.

Once a backend mutates an input or a value that the operation reads; submits the
operation's work; commits a result; awaits a successful deferred task; or enters a
provider operation, failure is terminal. The dispatcher must not continue to a later
backend.

Fallback also may not change the mathematical object. Symmetry metadata, block-space
metadata, local-space metadata, and leg orientation are part of the value. A
symmetry-typed operation must not silently fall through to a dense implementation.

### Host matrix layout repair

For `mpreal` and `complex<mpreal>` products at finite precision with ordinary
host accessors, `CpuTilingBackend` reads the inputs directly and accumulates
at the operation precision. This includes marked inputs and
[one-column GEMV](../linalg/mdspan_dispatch.md#single-products-and-scheduled-batches).
An explicit `BlasBackend` selector requests the packed MPLAPACK GEMM.

Fixed-output native host GEMM tries direct BLAS (including a qualified strided BLIS
GEMM), then `LayoutRepair<BlasBackend>`, then CPU reference. An explicit
`BlasBackend{}` requests its direct implementation. To include repair, pass
`backend_list{BlasBackend{}, LayoutRepair<BlasBackend>{}}`. The operation's
storage selector override still takes precedence.

The typed BLIS call can express conjugation with independent strides.
When ordinary GEMM declines only the transform, the backend tries typed
BLIS if both output dimensions are at least 256. Smaller products keep
the usual repair and reference choices. When ordinary GEMM declines the
layout, typed BLIS remains eligible at all sizes.

The repair kernel first determines the output layout that GEMM will see.
If C needs scratch, this is the compact column-major layout. It checks A and B
against that layout, including any transpose required for row-major output.
It gathers each input whose strides or final transform the provider cannot
represent. For example, with three column-major matrices, `conj(A) B` needs
one gather for A on a provider limited to `N/T/C`. With row-major C, the
transposed product can use `C` for A and needs no gather. Callers can request
`LayoutRepair<BlasBackend>{.use_native_conjugation = false}` explicitly to
exercise the portable gather even when the library supports `R`.

For fixed-output host `gemm`, `add_product` and contractions that lower to
one GEMM, an input with a different BLAS scalar type also needs a gather.
The gather converts each entry to the output type once, even for compact
inputs. The scratch budget and transfer counts use the output element size.
The usual [precision checks](../tensor/precision_policy.md) apply before
dispatch. A narrower input needs `assume_exact`. Uniform batches and looped
contractions keep their existing same-type repair rule.

The CPU reference product also converts both inputs to the output type
before multiplying. BLAS can accumulate in a different order, so the last
bits can differ. For a residual that needs more precision, choose a result
with enough bits and mark stored operands explicitly. This repair does
not apply to runtime-precision arithmetic.

A gather reads through the input accessor, applying conjugation once.
The kernel checks all prospective descriptors and the combined scratch size
before copying. It gathers a staged C only for nonzero beta and scatters the
result after GEMM. Empty products and zero alpha use the existing fallback.

The per-call scratch limit defaults to 256 MiB. Explicit selectors can set
`LayoutRepair<BlasBackend>{.scratch_limit_bytes = bytes}`. The host pilot
requires at least 512 multiply-accumulates and three multiply-accumulates per
element transferred, counting each gather and scatter. These cutoffs reflect the
one-thread OpenBLAS FP64 crossover at square order 8 for one gathered input and
12 for three staged operands with nonzero beta. The uniform batch fallback can
apply this policy per slice after the whole-batch candidates decline.

The default host [looped contraction](../linalg/tensor_contraction.md#dispatch-boundary)
uses `LayoutRepair<BlasBackend>{.use_gemm_crossover = false}` for its projected
matrices. When a batch index occupies the unit-stride axis, direct BLAS and
general-stride BLIS still have priority, followed by repair at any size.
When the strides already fit BLAS, a separate per-product threshold favors
indexed CPU GEMM for tiny serial products that need conjugation without
transpose. Repair stages only the matrices that require it, with the same
layout checks and scratch cap.

For immediate host operands, the cap covers all concurrent ranges of a
looped contraction together. The backend checks the projected layout once,
reduces the number of ranges to fit, and allocates their scratch before the
first write. If only one set fits, it reuses that set serially. If none fits,
repair declines without touching the output.
Standalone GEMM, direct contractions and uniform batches retain the measured cutoffs.
[Measurements and decision](https://github.com/Uni20-dev/uni20/issues/304)

A successful repair records each staged operand, the logical byte count per
transfer, and the gather/scatter directions from the executed plan. A looped
host repair reports this plan once on the portable `gemm_batch` attempt.
The byte count describes one matrix transfer. A range can reuse a gathered
matrix across multiple products. If the staged
operands exceed the per-call scratch cap, the kernel returns `scratch_limit_exceeded`
before allocating or touching elements.

Destructive host QR tries LAPACK followed by `LayoutRepair<LapackBackend>`.
LAPACK accepts column-major workspace, including supported padded and singleton
views. For a unique row-major or general-stride workspace that LAPACK declines,
repair validates its prospective compact mapping and gathers that workspace.
The LAPACK QR implementation writes Q and R through their existing accessors.
On success, repair copies every logical workspace element back, including the
trailing columns of a wide matrix. Gaps and padding are outside the copy. The
cap covers the extra matrix only. LAPACK's ordinary algorithm workspace has
its existing lifetime. QR has no GEMM-style cost floor because this repair
provides a factorization for a layout that otherwise exhausts native host dispatch.
The preserving `qr(input)` overload already constructs a column-major work
matrix and uses direct LAPACK.

## Diagnostics

Backends and operation tags provide static names so diagnostics can report the ordered
walk. A backend can specialize `kernel_api_version_requirement<Backend, Operation>`
with a `constexpr std::string_view` naming the required and configured provider API
versions. The failure report and opt-in diagnostics include this text when that
backend returns `api_version_too_old`. The dispatch walk itself only returns and
compares `KernelAttempt` values.

The walk also has returning forms (`dispatch_kernel_or_error` and related
functions) that make the same attempts and return the failure; the raising forms
are built on them.

A failed dispatch records, for each configured backend:

- backend name;
- type acceptance (`no`, `maybe`, or `yes`);
- runtime result when the backend was attempted.

`KernelDispatchError` distinguishes:

- no type-eligible backend;
- candidates existed but all declined.

Diagnostics are observational. Enabling them must not change candidate order,
acceptance, execution, or fallback behavior.

### Profiling dispatches

For a runnable example that combines dispatch counts, source locations, async
task IDs and benchmark timings, see [Profile a batch of matrix products](../development/dispatch_profiling_tutorial.md).

A dispatch profile counts completed backend walks across the process, including
walks that exhausted their candidates. Use it to find which operations ran, which
backend handled each operation, and where the calls originated. For elapsed time,
use a separate benchmark run with the same compiler, optimization settings, and
providers. Device execution can continue after a backend has returned.

`UNI20_ENABLE_DISPATCH_DIAGNOSTICS` defaults to `ON`. A build with this option
set to `OFF` compiles out the runtime sink check, task-resume and batch profiling hooks,
and their storage. With diagnostics compiled in, dispatch checks for an active
observer. Coroutine resumption and synchronous batch submission check for an observation hook. An active profiler
restores the dispatch path on each resumption or direct transfer between tasks.
Ordinary dispatch errors still identify their candidate backends. Enable the
option for a profiling build and retain debug symbols to improve file and line
resolution with optimization enabled.

Set `UNI20_DISPATCH_PROFILE` in the environment before starting the program:

| Value | Report |
| --- | --- |
| Unset or `off` | Automatic profiling is disabled. An application can still install its own diagnostic sink in a diagnostics-enabled build. |
| `counts` | Count calls by dispatch path, operation and selected backend. No stack capture. |
| `caller` | Also identify the nearest recognizable application or algorithm frame. A Uni20 algorithm such as a Krylov routine can be the caller. |
| `stack` | Also retain each distinct captured stack and reference it by ID in the summary. |

`caller` and `stack` require a build with C++23 stacktrace support.
Symbol information and inlining determine the functions and source lines that
can be recovered. For example, a GNU demangler can leave a constrained Clang
template's name mangled. The source location can still identify the call when
line information is available. The caller is a best-effort label for navigating
the profile. Use `stack` to see the enclosing application when the label names
a Uni20 routine. Stack output omits recognizable profiling machinery at the
head and preserves the remaining frames in order, including unresolved symbols.
A synchronous stack can reach the algorithm that called
dispatch. An asynchronous stack describes the thread executing the coroutine.
The caller summary stops at recognized coroutine and scheduler execution
boundaries. When the capture ends there, it can show the nearest identifiable
operation wrapper or `<unknown>`. Full stacks retain the outer frames,
including an application thread that happened to be waiting for other work.
The [stack-frame probe](../../examples/common/#inspecting-stacktrace-frames)
shows what the local unwinder resolves on the application and worker threads.

Choose the output with `UNI20_DISPATCH_PROFILE_OUTPUT`. All file destinations
require a fresh path. If the file already exists, the profiler preserves it
and reports the failure on stderr.

| Destination | When data becomes available |
| --- | --- |
| Unset, `terminal:path`, or `named-json:path` | A grouped report at normal process exit, on stderr by default. Abnormal termination can lose the report. |
| `jsonl:path` | An append-only JSON Lines log. The profiler creates the file at startup and flushes one record after each dispatch walk. A reader can inspect the file while the application runs. |

When cuTENSOR receives a plan request, grouped reports also include a
`cutensor_plan_cache` table with process totals across all device handles.
`hits` counts reuse of an idle instance. `misses` includes busy matches,
disabled caching and requests the provider declines. `creations` counts
successful native plan creations, including calls served by NVIDIA's own
cache. `evictions` counts instances removed from Uni20's LRU. The JSON Lines
log continues to record individual dispatch walks. See
[cuTENSOR plan ownership](../backends/cuda/cutensor.md#plan-ownership-and-concurrency).

For a long run or a suspected hang, use `counts` to log each dispatch's
`path`, `operation` and `backend`, or `caller` to include its compact caller.
In `stack` mode each event includes its caller and a file-local `stack_id`.
The first event for each ID includes an ordered `stack` array with the
function, file and line of each frame. Later events reuse the ID and omit
the array. A null ID means no frames were captured. Read from the start of
the file to build the ID lookup. Every complete line can be decoded as soon
as it arrives, including the last complete event before a crash.

The live log grows by one line per dispatch. In one GCC 13 Debug build, a
round of the XY example below produced 13,909 dispatches from 53 stacks.
The stack log used 5.2 MB. Repeating the frames on every line would have
used 676 MB. For a long run where only aggregate counts and stacks are
needed, `stack` with `named-json:path` writes the grouped report at exit.
With DAG debugging, records for an identified task
also carry its `task_id`, `read_node_ids` and `write_node_ids`. A dispatch
record marks the end of backend selection. A device operation can still be in flight.

```sh
profile_dir=$(mktemp -d)
UNI20_DISPATCH_PROFILE=caller \
UNI20_DISPATCH_PROFILE_OUTPUT="jsonl:$profile_dir/xy.jsonl" \
./examples/xy_hotrg_example --window=2 --bond=9 --rounds=1
```

After a crash or kill, read through the last newline and ignore any unfinished
line. Each complete record is visible to other readers before the profiler
returns. A file write error stops logging for the rest of the run. Normal
shutdown preserves the same complete lines and any unfinished tail, even if
disk space becomes available again. The profiler does not request durable
storage on every dispatch. Stack symbolization and per-record I/O add overhead
to this profiling run. Collection starts during library initialization, so
dispatches during static initialization or destruction depend on ordering.

For grouped machine-readable tables, run the example with:

```sh
profile_dir=$(mktemp -d)
UNI20_DISPATCH_PROFILE=caller \
UNI20_DISPATCH_PROFILE_OUTPUT="named-json:$profile_dir/xy-profile.json" \
./examples/xy_hotrg_example --window=2 --bond=9 --rounds=1
```

In the named-JSON document, `dispatches` contains `path`, `operation`,
`backend` and `calls`. A path such as `contract -> gemm` describes the GEMM
called inside the contraction. Its count and the parent contraction's count
describe related work. A backend of `<none>` records an exhausted walk.
The `caller` field appears in caller and stack modes. In stack mode, join
`dispatches.stack_id` to the `stacks` table for the frames in call order,
starting at frame zero. Terminal reports abbreviate dynamic extents in frame
signatures. A terminal report starts each text column as wide as its longest
value so that the rows stay aligned. On a terminal, a column that does not fit
the width, such as a long caller or frame signature, wraps its values within
its cells instead. Named JSON and JSONL retain the original symbols from the
unwinder.
A null stack ID means there are no frames to display.
The programmatic `dispatch_diagnostics::scoped_sink`
can observe individual backend attempts while the process also collects a
profile.

Nested paths follow directly awaited provider tasks across suspension and worker
migration. Synchronous scheduler batch items inherit the submitting operation
and its path on every runner. An independently scheduled task starts its own path, including when
a scheduler runs it to satisfy a wait inside another kernel. A program using a
oneTBB scheduler links Uni20's `uni20_tbb` target. The first diagnostic
lookup on an application thread attaches it to oneTBB's suspend-aware storage,
so scopes already open when the thread enters an arena keep their context on return.

With `UNI20_DEBUG_DAG=ON`, the report adds a numeric `dispatch_id` to each
summary row. When an operation runs inside a Uni20 task, the `tasks` table
joins that row to the DAG's `task_id` and gives its call count. The
`task_values` table lists each observed read or write dependency of that task
by its DAG `node_id`. The IDs are copied while the task is live and remain
usable in the report after the scheduler has destroyed the coroutine. For
example, the async GEMM task owns the input and output buffer dependencies
even when an awaited provider helper runs the kernel. A programmatic sink sees
the same IDs in `dispatch_diagnostics::event::task` in a DAG diagnostics build.

## New backend or part of an existing one

One `BlasBackend` serves whichever host BLAS library the build links.

- An extra option on a standard BLAS call belongs in `BlasBackend`. For
  example, complex GEMM can request conjugation without transpose (`R`)
  when that entry point passes its numerical probe. Extensions offered by
  several libraries, such as batched GEMM, also belong here.
- A library's own function, with its own algorithm or data layout, can have a
  separate backend. It goes before `BlasBackend` in the selector.
- Libraries with their own interface are separate backends, as cuBLAS, cuTENSOR and
  cuSOLVER are.

Configure-time checks decide what the linked library can do. Kernels test for that
capability, not for the library's name. A kernel must decline an unsupported option
before calling the library, since some libraries only print an error and return. If
the fallback needs a copy, [`LayoutRepair`](#host-matrix-layout-repair) makes it, so
that the scratch limit and the transfer records apply.

The reasons are in the
[dispatch rationale](backend_dispatch.md#one-backend-for-each-blas-library).

## Backend authoring checklist

When adding a kernel to a backend:

1. Define or reuse a stable operation tag.
2. Add `kernel_accepts_types` for the exact static domain.
3. Return `yes` only when the implementation is total for that domain.
4. Provide `try_kernel` for every `maybe` or `yes` result.
5. Decline only while a later candidate can still run the operation: before
   changing an input or a value the operation reads, and before committing a
   result. Preparing an output first is allowed.
6. Return a specific `KernelAttempt` for each clean-decline category.
7. Report failures after commitment through the ordinary terminal error path.
8. Add `try_make_kernel_task` only when suspension is required.
9. Keep the ordinary and coroutine implementations on the same static domain.
10. Preserve mdspan accessor semantics.
11. Do not introduce implicit transfer or symmetry-erasing fallback.
12. Add compile-time type probes and runtime success, decline, and fallback tests.

## Required tests

Focused tests should cover:

### Type eligibility

- accepted scalar, rank, accessor, and handle combinations;
- rejected output mutability;
- rejected scalar or element combinations;
- the distinction between `maybe` and `yes`;
- candidate filtering and selector order.

### Runtime attempts

- direct success;
- each meaningful decline reason;
- after a decline, a later candidate still runs and gives the correct result;
- inputs and values that the operation reads are unchanged after a decline;
- an output prepared before a decline is reusable by the next candidate;
- fallback to the next candidate;
- exhaustion when all candidates decline;
- totality of every `yes` domain.

### Coroutine-aware dispatch

- ordinary blocking fallback when no task customization exists;
- clean task decline followed by fallback;
- completed success without a task;
- deferred success with suspension;
- terminal failure after task commitment;
- scheduler or execution-resource routing where applicable.

### Diagnostics

- no eligible backend;
- all candidates declined;
- ordered backend records;
- unchanged behavior with diagnostics enabled.

## Source map

The current implementation is primarily defined by:

- `src/uni20/linalg/backend_selector.hpp`
- `src/uni20/linalg/dispatch.hpp`
- `src/uni20/linalg/dispatch_error.hpp`
- `src/uni20/linalg/kernel_attempt.hpp`
- `src/uni20/linalg/async/dispatch.hpp`
- `src/uni20/linalg/async/kernel_task.hpp`

See [`backend_dispatch.md`](backend_dispatch.md) for design rationale. Distributed
composition is not part of the current contract; exploratory notes live in
[`distributed_kernel_dispatch.md`](distributed_kernel_dispatch.md).
