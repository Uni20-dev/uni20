# Async Tensor Kernel Authoring

This guide defines the first supported pattern for lifting synchronous Tensor
operations onto Uni20's async runtime. The implemented references are
`uni20::linalg::gemm`, `uni20::linalg::assign_product`,
`uni20::linalg::add_product`, and the
multi-output `uni20::linalg::eigh` and `uni20::linalg::svd` overloads, plus
full and axis-selective `uni20::sum`, from `<uni20/linalg/async.hpp>`.
See [Tensor Operations](../tensor/operations.md) for the canonical
operation semantics and current synchronous/Async support matrix.

## Layer Boundary

An async Tensor operation is a scheduling wrapper around the same operation-tag
kernel dispatch used by synchronous Tensor operations:

```text
Async<Tensor> handles
  -> static backend-selector resolution
  -> async::read(...) normalization of scalar operands
  -> ReadBuffer / WriteBuffer enrollment
  -> scheduled coroutine
  -> await stored Tensor values and async scalars
  -> operation-specific output preparation and mdspec normalization
  -> co_dispatch_kernel
  -> backend-specific acquisition and resolved mdspan kernel
```

Backends and leaf kernels remain unaware of `Async<T>`, epoch queues, and
schedulers. The async wrapper resolves the storage policy's static selector,
owns any frontend output preparation, normalizes fixed operands to stable
mdspecs, and then enters `co_dispatch_kernel`.

Do not add async overloads directly to a backend or make `Async<Tensor>` model
`TensorView`.

## Public Operand Contract

The first checkpoint uses a strict all-async interface:

```cpp
void gemm(Async<OutputTensor>& output,
          Alpha&& alpha,
          Async<LhsTensor> const& lhs,
          Async<RhsTensor> const& rhs,
          Beta&& beta);

void assign_product(Async<OutputTensor>& output,
                    Async<LhsTensor> const& lhs,
                    Async<RhsTensor> const& rhs,
                    Alpha&& alpha = Scalar{1});
```

The rules are:

- Every caller-supplied Tensor operand is an exact `Async<T>`.
- Synchronous and asynchronous Tensor operands are not mixed in one call.
- Inputs are passed as `Async<T> const&` and the output as `Async<T>&`.
- A scalar may be immediate or an async reader yielding a compatible value.
  `async::read(...)` turns the former into an always-ready `ValueAwaiter` and
  the latter into its real read buffer.
- Selectors, configuration values, and other non-Tensor state enter the
  coroutine by value. Async non-Tensor state enters through its buffer.
- A by-value object is not necessarily owning. Spans, string views, mdspans,
  and other borrowed descriptors still need an owner whose lifetime covers the
  task.

Async Tensor aliases such as `async::conj(tensor)` and
`async::reshape_view(tensor, ...)` are valid input operands. Their
`Async<View>` handles retain the complete parent storage chain and share its
epoch queue.

## Submission and Coroutine Phases

The non-coroutine wrapper performs only work that is valid on the async
handles:

1. Resolve the immutable default selector from the Tensor/storage types, or
   accept an explicit selector by value.
2. Classify the operation as overwrite or update and check exact output/input
   queue aliasing.
3. Normalize each immediate-or-async scalar with `async::read(...)`.
4. Enroll one `WriteBuffer` for the output and one `ReadBuffer` for each
   distinct Tensor input. For an update, the writer supplies the old output
   value; do not also enroll an output reader.
5. Move the selector, awaiters, and ordinary values into a coroutine.
6. Schedule the task.

The coroutine then:

1. Awaits the Tensor buffers and any async scalar buffers together.
2. Resolves references to the stored Tensor values.
3. Prepares an unconstructed overwrite output when supported.
4. Normalizes fixed operands to stable mdspecs and calls
   `co_dispatch_kernel` with the operation tag and resolved selector. A
   replaceable output remains shared storage until the backend prepares it.

Use a named free coroutine, or a captureless C++23 `static` lambda. Never pass
references to the `Async<T>` handles into the coroutine. The moved buffers
already retain storage, queue context, and the selected epochs, so the original
handles may be destroyed immediately after submission.

## Coroutine and Task-Factory Names

Use names that distinguish C++ coroutine bodies from ordinary functions that
return task handles:

| Function kind | Naming form | Example |
|---|---|---|
| Coroutine body containing `co_await`, `co_yield`, or `co_return` | `co_<operation>` | `co_gemm_submission(...)` |
| Ordinary function returning a task | `make_<operation>_task` | `make_prefetch_task(...)` |
| Ordinary fallible factory returning an optional or attempt wrapper | `try_make_<operation>_task` | `try_make_kernel_task(...)` |
| Ordinary function that submits work to a scheduler | `schedule_<operation>` | `schedule_async_gemm(...)` |
| Synchronous implementation | `<operation>` | `gemm(...)` |

Reserve the `co_` prefix for actual coroutine bodies. Returning `AsyncTask`,
`CudaTask`, or a wrapper around one does not by itself make an ordinary factory
a coroutine. Conversely, `_async` describes an API or execution model and does
not identify whether the function body uses the C++ coroutine mechanism.

## Access and Aliasing

An ordinary one-output operation has one writer and any number of distinct
input readers. A mutating operation reads the old output through its
`WriteBuffer`; it must not acquire a separate output `ReadBuffer` or pass the
output again as an input. This preserves the synchronous operation's semantic
distinction between overwrite and update.

For example, async `A = f(A, B)` lowers as one writer for `A` and one reader for
`B`. It does not lower as a reader for `A`, a reader for `B`, and a later writer
for `A`. Async `A = f(A)` is a unary update with only the writer for `A`.

The matrix-product wrapper rejects this exact condition before buffer
enrollment:

```text
address(output.queue()) == address(input.queue())
```

This catches the obvious same-value and parent/view alias cases that would
self-block with whole-parent queue sharing. Two inputs may share a queue because
read/read access is compatible.

This check is deliberately narrow. It does not prove that separately managed
storage ranges do not overlap, and it does not attempt to recognize arbitrary
dependency cycles. More involved invalid graphs belong to async deadlock
detection and debug task creation traces.

## Backend Selection

Default selector resolution is static: `select_backend_for<Tensors...>(op)`
uses the common storage-policy type and operation value without inspecting a
Tensor value. A user `backend_selector_override` takes precedence over a
Uni20-owned operation-specific `backend_selector_default`, which in turn may
compose the storage policy's general selector. The immutable result is chosen
before scheduling and moved into the coroutine. An explicit selector bypasses
default resolution, follows the same ownership rule, and may carry immutable
operation context.

This does not mean a concrete backend has run or accepted the operation before
scheduling. The coroutine awaits the Tensors, normalizes their fixed operands
to mdspecs, and only then enters the normal runtime backend walk. The selected
backend acquires any execution-domain leases and resolves mdspans. Layout- and
accessor-dependent declines therefore remain valid.

A future async block handle may expose a synchronous descriptor outside its
data epoch. Such a wrapper may perform more layout-dependent planning before
scheduling, but that is a different operand contract and must not be assumed
for `Async<Tensor>`.

### Operation-specific layout repair

Implement a layout repair as a kernel of `LayoutRepair<Provider>` beside the
provider's direct kernel. Give the wrapper its own type probe and runtime
attempt. Define operand roles from the operation's contract, validate the full
prospective provider call and scratch budget, then acquire access and copy.
Invoke the provider leaf directly. Host GEMM holds all operand guards until the
final scatter and completes as an ordinary blocking kernel under coroutine
dispatch. A repair kernel can overload `try_kernel_with_transfers` to report
the staged operands from its admitted plan. A null transfer pointer disables
recording. Only a successful attempt contributes records to the diagnostic.
Exceptions after commitment propagate to the calling task.

Destructive host QR holds the workspace and both factor-output guards through
the logical workspace scatter. Q and R use the provider’s indexed writes. The
preserving and consuming async QR wrappers prepare a column-major workspace
after their operand epochs become ready and take the direct LAPACK path.

A device implementation needs one admission covering the gathers, provider
call, and scatters. Its transfer and compute routines must accept the held
lease. Protect scratch, handles, and output epochs through completion of the
last transfer. See [host layout repair](../architecture/kernel_dispatch.md#host-matrix-layout-repair).

### Lease order

Await all operand epochs (`ReadBuffer` and `WriteBuffer`) before requesting a
stream or other execution lease. A task holding an execution lease must release
it before waiting for an operand epoch. This order prevents deadlock when the
stream pool is exhausted because a stream holder can finish without waiting
for an epoch held by a task waiting for a stream. CUDA buffer guards acquired
on the leased stream enqueue device dependencies. An output-preparation task
acquires its allocation stream after the operand epochs are ready, allocates
the output, and releases the lease before the execution task requests its own.

### CUDA kernel admission

A single-stream kernel defines an ordinary `prepare_kernel(admission, backend, op, args...)`.
Lower the operands and check eligibility before taking any resources. For a clean
decline or an empty result, return `admission.complete(attempt)`. For work,
give admission the operand's stream pool or its provider execution pool and a
callable that owns the prepared plan.

```cpp
auto& streams = plan.output.buffer().resources().streams();
return admission(streams, [plan = std::move(plan)](cuda::Stream const& stream) {
  submit(plan, stream);
});
```

Direct dispatch acquires the lease inline. Install a CUDA-aware scheduler such as
`DebugCudaScheduler` or `TbbCudaScheduler` for asynchronous CUDA operations.
Coroutine dispatch binds a child to the pool's device, suspends until admission and calls the same submitter. cuBLAS and
cuSOLVER reserve the provider handle before the stream. Inside the submission,
use the supplied lease for buffer access, workspace allocation and completion
publication. A final checked scalar or solver-status readback can still wait on
the device. The caller's epochs retain its operands until the child returns.
Copy preparation-local data into the callable. A failure during submission
propagates to the caller and commits the backend choice.

Use a custom task for peer staging, which allocates on the destination device
and runs two nested copies. Pageable host transfers retain their host-buffer
lifetime rules. Multi-device operations and cuTensorNet's owner-thread
submissions have their own scheduling requirements. A host-driven solver that
reads pivots, convergence, or a spectrum before choosing another operation must
release any outer execution lease before dispatching a child that needs it.

## Output Semantics

Async `gemm`, `assign_product`, `add_product`, `solve`, and `solve_inplace`
accept an optional working precision for both fixed and runtime scalar types.
The request is copied into the coroutine; inferred defaults are read after the
input epochs become readable. Fixed types reject requests that do not match
their native precision. See [generic precision](../tensor/scalar_policy.md#generic-precision).

`gemm` is a fixed-output operation:

- The output must already be constructed with the matrix-product shape.
- `alpha` and `beta` may independently be immediate or async scalar operands.
- The output's existing values participate according to `beta`; `gemm` never
  constructs or resizes the output.
- Its backend dispatch uses `gemm_op`; a numerically zero `beta` does not change
  the fixed-output contract.
- Mutable async aliases are valid outputs when their shape, layout, and accessor
  satisfy the selected backend. The coroutine holds the alias writer and copies
  its bound descriptor locally, preserving the parent allocation and binding.

`assign_product` is an overwrite operation. For fixed scalar types:

- Its backend dispatch uses `assign_product_op`, which has no `beta` argument.
- For independent values, the async front end passes the output's
  `shared_storage<Tensor>` to dispatch, so an unconstructed output remains
  representable at the backend boundary.
- For mutable aliases, it passes a local copy of the bound view to the same
  `assign_product_op` dispatch while retaining the writer. The view remains
  fixed in shape and binding; backend layout and accessor requirements still apply.
- The selected backend determines the required shape and any storage placement
  requirement, then retains, resizes, constructs, or replaces the output when
  its Tensor type supports that preparation.
- CUDA placement requirements are expressed as `cuda::Device`; `CudaStorage`
  resolves that device to its canonical allocation resources.
- The CUDA backends use `try_make_output_preparation_task` to await a stream
  when deferred output construction or replacement needs an allocation. Both
  preparation and GEMM execution follow the [lease order](#lease-order).
- A backend may lower the accepted operation to its GEMM provider using a zero
  value represented in the form that provider requires.

For runtime-precision host scalars, the coroutine resolves precision and
prepares an independent output before invoking synchronous `assign_product`;
a mutable alias instead passes its fixed bound view. That frontend dispatches
GEMM with the resolved precision. Owning outputs record that precision, while
structural views preserve the parent's default. Provider precision scopes cover
only synchronous calls after awaits; no scope survives coroutine suspension.
The fixed-scalar CUDA path retains its asynchronous backend dispatch.

`add_product` is an update operation:

- It forwards to async `gemm` with `beta = 1`.
- The output must already be constructed.
- Its existing values participate in the result.
- Its shape must already match; it is never resized.

Apply the same distinction to future overwrite and compound-update operations.

`assign_transform` and `transform_inplace` apply these rules to a variadic
reader pack. The callable is ordinary immutable task state, not an async
operand. It is moved into the coroutine and then into the synchronous operation
value after all Tensor readers and the output writer are ready. Read-only input
queues may coincide with one another; only output/input queue equality is
rejected. A mutable async alias remains fixed to its parent: while holding the
writer, the transform coroutine copies the bound descriptor locally and
dispatches through that copy rather than requesting value storage or replacing
the descriptor.

`sum` is a reduction overwrite. Runtime axes are ordinary configuration state:
the wrapper normalizes and validates them before scheduling, then moves the
fixed-rank descriptor into the coroutine. The coroutine awaits the input,
derives the required output extents, constructs or resizes an owning output,
and awaits kernel dispatch. A mutable async alias is a valid
fixed-shape output; the coroutine copies its bound descriptor under the writer
and writes through that copy. Value-returning sums create a fresh independent
result epoch, while `sum_host` creates `Async<Element>` and schedules the host
result instead of blocking the submitting thread.

`eigh` is an allocating multi-output operation. It returns
`SelfAdjointEighResult<Async<Values>, Async<Vectors>>`, not an
`Async<SelfAdjointEighResult<...>>`. The two independent output epochs can be
structured-bound and passed directly to downstream async operations without an
extra extraction coroutine. The preserving overload reads an
`Async<Tensor> const&`; the consuming overload takes `Async<Tensor>&&` and may
transfer the stored owning Tensor's allocation to the eigenvector output.

The exact SVD family follows the same allocating pattern. `singular_values`
returns one `Async<S>`, `svd_left` returns
`SvdLeftResult<Async<U>, Async<S>>`, `svd_right` returns
`SvdRightResult<Async<S>, Async<Vh>>`, and `svd` returns
`SvdResult<Async<U>, Async<S>, Async<Vh>>`. Each returned value has an
independent epoch, while one coroutine computes and commits all outputs of a
multi-output operation.

`truncated_svd` extends the same pattern to four independent outputs:
`TruncatedSvdResult<Async<U>, Async<S>, Async<Vh>,
Async<SvdTruncationInfo<Real>>>`. The decomposition task takes the matrix from
a consuming input and releases the input writer when that task ends. A policy
validation or decomposition failure in this task reaches the input and all
four outputs. After a successful decomposition, the next input writer can
proceed while separate tasks copy the retained factors and compute statistics.
A failure in either later task reaches its outputs and their dependents.

Preserving overloads read `Async<Tensor> const&`. Consuming overloads take
`Async<OwningTensor>&&`, enroll the input writer, and obtain the matrix through
`take()`. A reduced singular-vector output may adopt the consumed allocation
through LAPACK's `O` job. Full factors and incompatible mappings allocate or
materialize as needed; the rvalue grants permission to reuse storage rather
than promising that every call will do so.

## Consuming Owning Inputs

An operation that may reuse an input allocation must accept only
`Async<Tensor>` values whose stored type models `OwningTensor`. A tensor view,
including a conjugating or slicing alias, never becomes consumable merely
because its descriptor was passed by value.

Enroll a consuming input with `WriteBuffer`, then obtain the value through
`take()` or `take_release()`. Do not read the Tensor and subsequently move from
the referenced object: that would leave the async storage marked constructed
while exposing a moved-from owner to later epochs and aliases.

`take()` moves out and destroys the stored value while retaining the writer.
Use it when the consuming task needs to reconstruct the value or route its own
failures to the input. Release the writer as soon as that task has finished
using the input epoch. If taking the value is the last use of the epoch,
`take_release()` moves the value out and releases the writer immediately.

Existing views and async aliases of a consumed owner must not be used afterward. Epoch ordering prevents concurrent access, but it
does not extend the lifetime of an object removed from its storage.

## Exceptions

Passing a `WriteBuffer` as a coroutine parameter automatically makes its epoch
an exception sink. Failures from input epochs, shape checks, backend dispatch,
or the kernel are therefore observed when each output is read.

Do not convert a failed backend execution into a kernel decline. Backend
declines happen inside ordinary synchronous dispatch before side effects. Once
the selected synchronous operation fails to produce its result, the async task
fails and propagates that exception to its output.

For a task with multiple outputs, pass every output `WriteBuffer` as a coroutine
parameter and document that all output epochs receive failures. Automatic
argument processing registers every such writer; use
`propagate_exceptions_to(...)` only for an additional sink that is not already a
writer parameter.

A consuming input is an exception sink while its task holds the `WriteBuffer`.
After a successful take and release, the input storage is empty and the next
writer may reconstruct it. Failures in downstream tasks propagate through
their own output epochs.

## Reference Shape

The core implementation pattern is:

```cpp
template <class Selector, class OutputTensor, class InputTensor,
          class ConfigAwaiter>
AsyncTask operation_task(Selector const selector,
                         WriteBuffer<OutputTensor> output,
                         ReadBuffer<InputTensor> input,
                         ConfigAwaiter config)
{
  auto output_storage = output.storage();
  auto awaited = co_await all(output_storage, input, config);
  auto& storage = std::get<0>(awaited);
  auto const& value = std::get<1>(awaited);
  auto const& config_value = std::get<2>(awaited);

  prepare_output(storage, value);
  synchronous_operation(selector, *storage, value, config_value);
  co_return;
}

template <class OutputTensor, class InputTensor, class Config>
void operation(Async<OutputTensor>& output,
               Async<InputTensor> const& input,
               Config&& config)
{
  auto selector = select_backend_for<OutputTensor, InputTensor>(operation_op{});
  validate_obvious_aliasing(output, input);
  auto task = operation_task(std::move(selector), output.write(), input.read(),
                             async::read(std::forward<Config>(config)));
  task.debug_name("operation");
  schedule(std::move(task));
}
```

The actual output preparation depends on whether the operation overwrites,
updates, or produces a differently typed result.

## Review Checklist

- All Tensor operands are async, with no accidental mixed overload.
- Coroutine parameters own buffers, immediate-value awaiters, and ordinary
  operation state.
- No coroutine lambda captures state; scheduled lambdas are `static`.
- The output uses one writer rather than a read/write pair, and an update output
  is not also passed as an input.
- Simple output/input queue aliasing is rejected before enrollment when it
  would self-block.
- Static selector resolution happens before scheduling; the runtime backend
  walk happens after awaited mdspecs are available.
- Empty-output construction and update-output requirements are explicit.
- Unhandled failures reach every output epoch.
- Tests cover pending-input lifetime, numerical behavior, aliases, output
  construction/update, and failure propagation.

Keep operation-specific Tensor wrappers explicit because output construction,
mutation, and multi-output exception routing differ materially between
algorithms. Once the wrapper has awaited its values and normalized stable mdspec
operands, use generic `co_dispatch_kernel`. CPU kernels may use their ordinary entry point.
A single-lease CUDA backend uses prepared admission. A backend that needs a
different scheduling protocol supplies its own task factory.
