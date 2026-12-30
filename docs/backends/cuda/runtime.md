# CUDA Runtime Foundation

**Status:** the low-level ownership, completion-token, idle-stream-pool,
provider-resource-pool, device-buffer, scoped stream-access, and CUDA-task
resource-awaiting primitives are implemented in `src/uni20/backend/cuda/`.
The async layer provides deterministic and oneTBB unified host/multi-device
schedulers, including per-activation device selection and restoration. The
first provider consumer is the cuBLAS handle/stream execution pool and GEMM
leaf. `CudaStorage` connects `Tensor` ownership to `CudaBuffer`, and async
Tensor matrix products now lower through `CudaTask`, non-blocking resource
admission, descriptor-backed `TensorView` metadata, and `CublasBackend`. General
CUDA Tensor operations remain incomplete; direct and `Async<CudaTensor>` GEMM
paths are implemented.

This document defines the resource-management contract beneath CUDA Tensor
kernels and async lowering.

cuBLAS GEMM, batched GEMM, dot and norm can give different bits when several
streams are active. A leased handle is exclusive per call and can bind to a
different stream on the next call. For native arithmetic, configure one active
stream or the toolkit’s reproducible workspace setting. FP64 fixed-point emulation
on CUDA 13.5 also needs enough workspace to avoid an allocation-dependent fallback.
[CUDA provider settings](../../architecture/reproducibility.md)

## Process-Wide Initialization

An application installs the CUDA resource service explicitly at its startup
boundary:

```cpp
auto cuda_lifetime = uni20::cuda::initialize({
    .device_ordinals = {},       // Enroll every visible CUDA device.
    .default_device = std::nullopt,
    .streams_per_device = 8,
});
```

`cuda::Runtime` is a non-copyable, non-movable lifetime guard. The object is
retained by `main()`, but its services are process-global: ordinary code uses
`cuda::device_resources(device)` or the no-argument default-device lookup. It
does not pass the runtime through Tensor operations.

Only one runtime installation may be active. Destroying the guard first removes
the global lookup, then drains provider work and streams, destroys provider
resources, and destroys the per-device resource sets. Every CUDA Tensor,
buffer, stream, provider lease, and CUDA task must already be gone. Shutdown
with externally owned buffers still alive is a contract violation and aborts
with a diagnostic. A pooled completion token may outlive the guard because its
shared state retains the event pool.

An empty device list enrolls every visible CUDA device. An explicit list limits
the installation to those devices. The configured default must be enrolled; if
it is omitted, the first enrolled device is the default. Initialization with no
visible devices is valid, but default-device resource lookup then fails.

### Primary CUDA contexts

Uni20 uses the primary CUDA context of each enrolled device. When a host
thread calls a Uni20 CUDA API, it must have its selected device's primary
context current or have no current context and let the CUDA runtime select
one. Native streams passed to Uni20 must belong to their owning device's
primary context. Calling Uni20 with a non-primary context current has
undefined behavior.

## Default memory pool retention

Each call to `cuda::initialize()` chooses a release threshold in bytes for
the default memory pool of each enrolled device with stream-ordered
allocation support. The first available setting wins.

1. `RuntimeConfig::pool_retained_bytes` is an optional byte count. An
   explicit value, including zero, takes precedence over the environment.
2. If the field is unset, Uni20 reads `UNI20_CUDA_POOL_RETAINED_BYTES`.
   The value must contain only decimal digits and fit in `std::size_t`.
   An empty value, sign, whitespace, suffix or overflow causes
   `std::invalid_argument` before installation.
3. If both are unset, Uni20 uses 256 MiB (268435456 bytes).

For example, to leave the existing thresholds unchanged even when the
environment variable is set, pass zero.

```cpp
auto cuda_lifetime = uni20::cuda::initialize({.pool_retained_bytes = 0});
```

Uni20 only raises `cudaMemPoolAttrReleaseThreshold`. A higher value
already set by the application or another library stays in effect.
After draining device resources, shutdown restores each threshold Uni20
changed and calls `cudaMemPoolTrimTo` to return releasable idle memory
above the previous threshold. A failed installation also rolls back those
changes. The setting applies independently of peer access and leaves
custom pools alone.

The threshold controls when CUDA tries to release unused memory at
synchronization. It neither allocates memory up front nor caps live
allocations. Retained memory can speed up repeated allocations, but other
programs on the GPU cannot use it while the pool holds it.
See [CUDA memory allocation](memory_allocation.md#release-threshold).

## Block contraction packing

`RuntimeConfig::contraction_pack_bytes` limits the combined A, B and C
matrices, including alignment, for one local
[charge-packed contraction](../../linalg/tensor_contraction.md#cuda-block-products-by-coupled-charge).
An explicit value wins. If unset, initialization reads
`UNI20_CUDA_CONTRACTION_PACK_BYTES` as a nonnegative decimal byte count
and defaults to 512 MiB when absent. Zero disables this path. The budget
is independent of pool retention, copy descriptors and provider workspaces.

Each call allocates enough space for its largest group on the operation
stream and releases it after the last scatter. An oversized charge splits at
row or column block boundaries, keeping the entire reduction dimension.
If a single bound output block and its two input panels still exceed the
budget, only that charge returns to ordinary per-product dispatch. The
budget is per invocation, so concurrent calls may use more in total.
Actual allocation failures propagate as CUDA errors.

## Peer Access

By default, initialization grants direct peer access between every ordered pair
of enrolled devices for which `cudaDeviceCanAccessPeer` reports support. Peer
access needs two grants, because CUDA treats the allocation kinds separately:

- `cudaDeviceEnablePeerAccess`, made from the accessing device, covers
  `cudaMalloc` allocations;
- `cudaMemPoolSetAccess` on the owning device's default memory pool covers the
  stream-ordered `cudaMallocAsync` allocations used by `CudaBuffer`.

With both grants, kernels may dereference the peer device's buffers and
`cudaMemcpyPeerAsync` copies directly between devices. Without them, peer copies
still work but the driver stages them through host memory, and a kernel that
reads a peer pool allocation faults. On two NVLink-bridged Quadro GV100s (`NV4`)
a 256 MiB peer copy measured 7.9 GB/s without the grants and 96.9 GB/s with
them; a kernel reading the peer device's memory reached 85.2 GB/s.

`Runtime::peer_access(accessor, owner)` reports whether a pair was granted.
Shutdown revokes exactly the access this runtime added, after its allocations
are drained, so a later runtime starts from the same state.

`RuntimeConfig::peer_access_policy` controls grants. Policies apply only to
pairs that `cudaDeviceCanAccessPeer` reports as capable; other pairs are never
granted and are not failures.

| Policy | Behavior |
|---|---|
| `best_effort` (default) | Grant every capable pair. A pair whose grant fails, for example with `cudaErrorTooManyPeers` beyond eight peers on systems without NVSwitch, is rolled back, reported with a warning, and left to staged copies. |
| `required` | Grant every capable pair; a failed grant is an error. Use it where staged peer copies would make a run unacceptably slow. |
| `disabled` | Grant nothing; use it to measure or diagnose staged transfers. |

Use `nvidia-smi topo -m` to see whether a pair is connected by
NVLink (`NV#`), a PCIe switch (`PIX`/`PXB`), or across CPU sockets (`SYS`),
where peer access is usually unavailable.

Direct `DeviceResources` construction remains available for isolated unit tests
and low-level bring-up. Application and backend code should normally use the
canonical installed instance so stream and provider capacity are shared per
hardware device.

## Device Selection

`uni20::cuda::Device` is the validated identity used to refer to one visible
CUDA device. `Device::get(ordinal)` validates the ordinal and initializes a
process-wide immutable `DeviceCapabilities` snapshot on first use. Repeated
lookups return cheap values and share the same cached snapshot. `Device::count()`
and `Device::enumerate()` provide process-visible discovery, while
`Device::current()` resolves the calling thread's selected device.

The capability snapshot currently records stable hardware and CUDA-runtime
properties needed by later storage and execution policy: UUID, PCI location,
compute capability, memory size, multiprocessor/thread/shared-memory limits,
copy-engine and concurrent-kernel support, managed-memory properties,
stream-priority support, cooperative launch, and stream-ordered memory-pool
support. Provider-library availability and operation coverage are not hardware
capabilities and remain backend-specific runtime checks.

Device discovery does not create streams, schedulers, provider handles, memory
pools, or allocations, and does not change the calling thread's selected device.
The scoped runtime creates one canonical `DeviceResources` instance for each
enrolled device. `CudaTensor` construction from extents uses the default
instance; passing an explicit resource set selects another enrolled device or
an isolated test instance. Its `CudaBufferView` descriptors retain the buffer
whose resources record the allocation device.

CUDA runtime calls that operate on device-local resources must select the
resource's device. `uni20::cuda::ScopedDevice` temporarily selects a device and
restores the calling thread's previous device when it leaves scope.

The unified oneTBB scheduler has one logical device arena per CUDA device. A
oneTBB arena does not own a fixed set of workers, so a
`task_scheduler_observer` selects the device whenever a worker or application
thread enters and restores its previous device on exit. This gives every task
executing in that arena the same logical device without requiring physical
thread affinity.

Public resource wrappers must still retain their owning device and must not rely
on ambient device state. They can be constructed, destroyed, or used by code
outside the device scheduler, where `ScopedDevice` remains the correctness
mechanism.

## Stream And Completion Ownership

`uni20::cuda::Stream` is a reference-counted lease of one `StreamPool` slot.
Streams are acquired from the pool rather than constructed directly. Copies
share the same leased slot, and the slot is returned to the pool only after the
last `Stream` reference is destroyed and all previously queued CUDA work has
completed.

Each `DeviceResources` owns one pool of timing-disabled CUDA events.
Schedulers and blocking calls share the pool when they lease its streams.
`Stream::record_completion()` records the current stream tail on its device and returns an
immutable, reference-counted token. A consumer on the same or a different
device can enqueue a wait:

```cpp
Completion completion = producer.record_completion();
consumer.wait_on(completion);
```

Copies share one recording. The last reference returns the event to its pool
from the releasing thread. An enqueued wait captures the recording current at
submission, so the same event can immediately be recorded on another stream,
even while the first producer is still running. Delayed consumers keep their
token until they have submitted their wait.
[CUDA event recording semantics](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__EVENT.html#group__CUDA__EVENT).

Acquisition takes an idle handle when available and creates one on the producer
device if the cache is empty or contended. It never waits for another token or
for GPU progress. `RuntimeConfig::max_idle_completion_events_per_device`
defaults to 64 and bounds only retained idle handles. Zero disables retention.
Returning an event to a full cache destroys it on the releasing thread. CUDA
cleanup errors follow the runtime's nonthrowing fatal-diagnostic policy.

`Completion::record(device, stream)` creates a one-shot event for a native
stream, including the default stream. The last token releases the event.
Streams from a standalone `StreamPool` also use one-shot events.

Record a reservation for `cudaStreamPerThread` on the host thread that
reserved it. CUDA resolves this handle on the calling thread. Uni20 checks
the CUDA stream ID before recording and throws `std::logic_error` if it has
changed. The same rule applies to a null handle when the Uni20 CUDA runtime
is built in per-thread default stream mode. An explicit stream handle can be
handed to another thread for recording while the caller keeps the stream alive.
[CUDA default-stream behavior](https://docs.nvidia.com/cuda/cuda-runtime-api/stream-sync-behavior.html).

Stream-ordered allocation, device-to-device copies and pageable host transfers
reserve an event with `stream.prepare_completion()` before submitting work.
Code that submits to a native stream, including the default stream, reserves a
one-shot event with `PreparedCompletion::for_native_stream(device, stream)`.
In both cases, `std::move(pending).record()` publishes the reserved stream's
tail. If
recording fails, the submitter discards the event and synchronizes the stream
before releasing its buffers.

### Repeated waits on one stream

An allocation-wide operation can publish the same completion to thousands of
[disjoint logical buffers](buffers.md#disjoint-logical-buffers). Each later
guard still acquires its own ledger. Once a consumer stream has enqueued a
wait for the recording, all subsequent work on that stream is ordered after
it. The stream can skip another wait for that recording. The allocation
reclaimer applies the same rule on its own stream under its existing mutex.

Each recording has a unique 64-bit ticket shared by all copies of its
`Completion`. A stream remembers the last four tickets for which it submitted
a wait successfully. Holding just the numbers lets the event return to its
pool immediately after the last token goes away. Reusing an event or a state
address gives the next recording a fresh ticket. Only equality matters.
Ticket order says nothing about the order of operations on different streams.
If ticket allocation is exhausted, zero disables matching for new identities.

The history and a separate stream identity follow the native stream resource
through moves and successive leases. Returning the stream to the pool drains
earlier work, so a match across leases remains valid. A newly created stream
starts with an empty history even if CUDA reuses the handle. A recording
prepared through `Stream::prepare_completion()` carries the producing stream's
identity. That stream already orders later work after the recording.
Reservations made through raw native handles have no such identity.

Application threads and scheduler workers can submit through copies of a
lease concurrently. A successful CUDA wait publishes its ticket with release
ordering. A lookup that observes it with acquire ordering can rely on that
submission. Concurrent misses or eviction can cause a redundant wait. A
failed submission publishes nothing. This reasoning assumes ordinary stream
execution. [CUDA Graph capture](kernel_dispatch.md#cuda-graph-capture) is
outside this contract.

## Actually-Idle Stream Pool

A stream slot has three states:

```text
idle -> leased -> pending -> idle
```

- `idle`: all previously submitted work and the pool-return host function have
  completed; the stream may be leased.
- `leased`: one or more scoped `Stream` handles reference the stream and may
  enqueue waits and work.
- `pending`: the final stream handle has been destroyed, but queued work has not
  completed.

`StreamPool::try_acquire()` returns only an `idle` stream. It never returns a
stream merely because no host submitter currently owns it. This prevents an
unrelated operation from being queued behind a long-running kernel and
acquiring a false dependency.

Destroying the final `Stream` handle performs the following transition:

1. Mark the slot `pending`.
2. Enqueue a lightweight `cudaLaunchHostFunc` at the current stream tail.
3. When the host function runs, mark the slot `idle`.

The host function performs no CUDA calls. It only updates pool bookkeeping.
A submitter that has already waited on the host for everything it enqueued can
call `std::move(stream).release_after_host_wait()`. When `cudaStreamQuery`
reports no pending work and no other handle shares the lease, the slot becomes
`idle` at once, skipping the host function. Otherwise the call behaves like
ordinary destruction. Pageable host transfers use it.
An exhausted non-blocking acquisition queues an intrusive FIFO waiter. The pool
callback publishes the newly available stream and reschedules the owning task
through the scheduler recorded by its coroutine promise; it does not resume
coroutine work directly on CUDA's callback thread. Registration uses an
explicit handshake so readiness racing with `await_suspend()` cannot resume the
coroutine before suspension ownership has been published.

There is no explicit stream `submit()` step. Recording operation completions is
done by `Stream::record_completion()` or by scoped buffer access guards; stream
pool admission is controlled only by the lifetime of `Stream` handles.

## Streams As Admission Control

The stream pool is a natural throttle:

- it bounds simultaneously executing or queued CUDA operations;
- it limits live intermediate storage and allocator pressure;
- exhausted acquisition can suspend a coroutine instead of allowing unbounded
  device submission.

The intended awaitable API is conceptually:

```text
auto stream = co_await cuda::acquire_stream(resources.streams());
{
  auto output_access = output.write_synchronized_with(stream);
  auto input_access = input.read_synchronized_with(stream);
  enqueue CUDA work using the access pointers;
}
```

The pool exposes immediate `try_acquire()`, blocking `acquire()`, and the
CUDA-task-only `cuda::acquire_stream(pool)` awaiter. The CUDA execution model
therefore has two explicit submission channels above the same pool:

- **blocking:** resource acquisition may wait on the calling thread. This is
  suitable for non-async C++ calls, bring-up code, and tests.
- **non-blocking:** resource acquisition suspends through a Uni20 scheduler
  instead of blocking the calling thread. This requires a scheduler, but the
  scheduler may be `DebugCudaScheduler`, a one-slot `TbbCudaScheduler`, or a
  larger unified device scheduler.

The implemented `CudaStorage` policy uses `CudaBuffer<T>` as its allocation
primitive and supports non-blocking operation lowering. Async Tensor
matrix-product lowering awaits exhausted resource pools in a `CudaTask`, then
enters the non-suspending provider leaf with the acquired execution lease.
Ordinary `CublasBackend` uses the same storage and prepared leaf but calls the
blocking pool interface. The operation entry point, rather than a second
storage representation, selects blocking or suspending resource admission.

The storage policy exposes a `CudaBufferView<T>` descriptor carrying buffer
identity and element offset without a raw pointer. Its actual accessor describes
the pointer-valued data handle available after acquisition and returns `T&` from
indexed access. The accessor must be evaluated only in an execution domain where
the acquired CUDA pointer is directly accessible. Blocking versus suspending
resource admission is selected by the operation path, not by this accessor.
Per-call leases such as streams, provider handles, and workspaces remain
operation-local; they are not part of the backend selector.

A small configurable pool is expected. A reasonable initial heuristic is around
twice the maximum useful device concurrency, but measured workload behavior
should determine defaults.

## Provider Resources And Ordered Acquisition

`cuda::ResourcePool<Resource>` accepts either preconstructed resources or a
factory that creates a slot on demand. A factory-backed pool can have a
positive capacity limit. In-flight creations count toward that limit. Factories
run outside the pool mutex and may run concurrently. Idle resources can be
released and reused during construction. If creation throws, that caller gets
the exception and a waiter can use the freed capacity to try again. A CUDA task
runs its factory on the acquiring scheduler thread when its await resumes.
`ResourceLease<Resource>` is move-only and returns its slot to the oldest
queued waiter on release. The pool provides immediate, blocking, and
CUDA-task awaitable acquisition through `cuda::acquire_resource(pool)`.

Provider handles are not permanently paired with streams. The implemented
`cublas::ExecutionPool` acquires one scarce handle first, then waits for an
actually-idle stream, and returns both in one `cublas::ExecutionLease`. This
ordering avoids stranding streams behind idle handles and bounds the number of
provider operations waiting for stream capacity. Provider acquisition must
finish before buffer access guards are created.

`cuda::DeviceResources::provider_resource<Resource>(...)` lazily constructs one
instance of each concrete provider-resource type and destroys those resources
before its stream pool. `cublas::execution_pool(resources)` uses that registry so
repeated GEMM calls reuse the same handles. The installed runtime owns the
canonical resource registry for each enrolled device.

The optional [cuTensorNet provider](cutensornet.md) binds each handle to its
own host thread. Application and scheduler threads lease these handles from a
per-device pool and hand calls to their owners.

Provider pools are per-device resources, not per-thread resources. A oneTBB
worker or application thread may lease any idle handle for the enrolled device;
the lease supplies exclusive mutable access until the provider-specific release
boundary. Permanently pairing a submitting thread with a handle would make
provider capacity scale with scheduler concurrency, fragment idle handles across
workers, and prevent one submission lane from maintaining several independent
in-flight operations.

Host submission concurrency, stream count, and each provider's handle count are
independent limits:

```text
host submitters per device       default 1, configurable
actually-idle streams per device configurable
cuBLAS handles per device        provider-specific, configurable
cuSOLVER handles per device      target default 2, configurable
cuTensorNet handles per device   created on demand, optional positive limit
```

One handle must never be mutated concurrently. Multiple handles do not require
multiple host threads: an asynchronous submission lane may lease successive
handles while earlier operations retain their own leases. Conversely, a
host-blocking provider wrapper requires multiple submitting threads to use
multiple handles concurrently. Defaults therefore belong to each provider and
must not be inferred from the number of scheduler participants.

The canonical cuBLAS pool defaults to one handle per stream because ordinary
calls return before stream completion. The canonical cuSOLVER pool defaults to
two handles, capped by the stream count. A caller may establish another count
with `cublas::execution_pool(resources, count)` or
`cusolver::execution_pool(resources, count)` before the first provider use.
Later explicit configuration must request the same count. Counts cannot exceed
stream capacity because every execution lease requires both resources.

There is no resource cycle under the implemented contract:

- provider operations always acquire handle before stream;
- stream-only operations never wait for a provider handle;
- no buffer guard is retained while waiting for either resource.

The cuBLAS handle is conservatively returned from a host callback at the
operation stream tail. The stream remains governed independently by its
reference-counted pool lease. Another operation may therefore reuse the handle
with a different idle stream while an unrelated reference still retains the old
stream slot.

## Event-Based Dependencies

The runtime deliberately does not attempt stream affinity or same-stream
continuation:

- every submitted operation records a completion event;
- each operation acquires an independently selected idle stream;
- data dependencies are installed with `cudaStreamWaitEvent`;
- correctness never depends on receiving a producer's stream for its consumer.

While a producer is running, its stream is not available. Once it is available,
the producer is already complete, so preserving affinity has little value.
Avoiding affinity also removes complexity from multi-input joins, fairness,
cancellation, and scheduler policy.

If event overhead becomes significant for tiny operations, the preferred
solutions are operation coalescing, batched kernels, or CUDA graphs. Reintroduce
stream-affinity state only if profiling demonstrates a real need.

### Programmatic Dependent Launch

**Status:** not implemented. This records the one case the argument above does
not cover.

[Programmatic dependent launch](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/programmatic-dependent-launch.html)
(PDL, compute capability 9.0 and later) lets a dependent kernel start before
its predecessor finishes. The dependent calls `cudaGridDependencySynchronize()`
before it reads the predecessor's results. That call waits for the
predecessor's completion and memory flush. Work that needs only the dependent's
own inputs, such as loading a cached execution plan, overlaps the predecessor's
tail. The saving is a few microseconds per dependency edge, so it matters only
for chains of short kernels that coalescing has not already removed.

PDL needs the consumer enqueued while the producer is still running, which is
exactly when the producer's stream is unavailable to other submissions. The
submitting operation still enqueues the dependent kernel onto that busy
stream, which it already leases. CUDA offers three forms:

| Form | Scope | Fit for Uni20 |
|---|---|---|
| `cudaLaunchAttributeProgrammaticStreamSerialization` | consecutive kernels in one stream | usable among the launches of one submission, which holds one stream lease |
| Programmatic graph edges (`cudaGraphDependencyTypeProgrammatic`) | any kernel-to-kernel edge, including several predecessors | fits a future graph API for repeated structure |
| `cudaLaunchAttributeProgrammaticEvent` waited on from another stream | across streams | stream capture turns it into a programmatic edge; use outside capture is undocumented |

Rules if PDL is adopted:

- Do not reintroduce stream affinity for it. Affinity would help only
  single-input chains, since a multi-input join still needs event waits, and the
  gain per edge is small.
- Buffer release, stream-pool return, host waits, and provider and copy
  dependencies keep using the ordinary completion event. A programmatic event
  is never a release point.
- A PDL consumer calls `cudaGridDependencySynchronize()` in every block before
  it touches any buffer covered by the relaxed dependency. Its own completion
  then implies its producers' completion, so reasoning that chains completions
  through the buffer ledgers stays valid.
- Do not use cross-stream programmatic events outside capture until a test on
  compute capability 9.0 or later passes. The test should use a producer that
  stalls before writing and a consumer that checks what it read. If the driver
  does not register the event wait as a programmatic dependency,
  `cudaGridDependencySynchronize()` returns at once and the consumer reads
  early. That is a silent data race, not merely a lost optimization.
- Older devices use ordinary waits. Kernels guard the synchronization call with
  `__CUDA_ARCH__ >= 900`, so PDL is a per-device lowering choice within the same
  backend, not a separate backend.

## Device Buffers And Scoped Access

For an introductory explanation and complete first-use examples, start with
[CUDA Buffers](buffers.md). This section records how buffers fit into the wider
runtime.

`uni20::cuda::DeviceResources` owns a validated device, its idle stream pool,
and lazily constructed provider resources.
`uni20::cuda::CudaBuffer<T>` is a move-only logical device buffer associated
with that resource set. It normally owns one typed CUDA allocation, but a
validated disjoint partition may give several logical buffers shared ownership
of one allocation. Each logical buffer retains an independent completion
ledger. Physical allocation uses `cudaMallocAsync` when the device supports
stream-ordered memory pools and otherwise falls back to `cudaMalloc`. The
resource set also owns a dedicated reclamation stream and a single-stream
transfer pool, `transfer_streams()`, for pageable host transfers. The resource set must
outlive its buffers and every active stream handle acquired from its stream
pool.

A buffer retains the latest exclusive-writer completion and the submitted
reader completions since that writer. It does not reproduce an `EpochQueue`:
existing async epochs or synchronous program order establish causality, while
the retained completions represent unfinished device work.

The useful mental model is an ordinary mutable value with delayed device
completion. Concurrent reads are valid; a write cannot overlap another write or
any live read. Guard acquisition validates that ordinary value rule with a
reader count and a single-writer flag. It does not queue the caller or wait for
another host guard to release. Guard release records its stream tail in the
completion ledger, allowing the next causally ordered operation to be submitted
without waiting for the GPU to catch up.

Buffer destruction follows the same delayed-completion model. Each logical
buffer transfers its final ledger to the shared allocation. The last owner
makes the reclamation stream wait on those completions and enqueues
`cudaFreeAsync`, without waiting on the host or taking an operation-stream slot.
Runtime shutdown drains pending reclamation. The fallback for devices without
stream-ordered allocator support remains blocking.

Scoped access is used as follows:

```cpp
auto stream = resources.streams().acquire();
{
  auto out = output.write_synchronized_with(stream);
  auto a = lhs.read_synchronized_with(stream);
  auto b = rhs.read_synchronized_with(stream);

  launch_on(stream, out.data(), a.data(), b.data());
}
```

`read_synchronized_with(stream)` waits the stream on the latest writer
completion and returns a `ReadAccess<T>` exposing `T const*`.
`write_synchronized_with(stream)` waits the stream on the latest writer and
every unfinished reader, then returns a `WriteAccess<T>` exposing `T*`. Guard
destruction records a completion event at the current stream tail and briefly
locks the buffer's completion state to publish it. Independent buffers never
share this lock. Concurrent readers do not wait for one
another; a following writer waits for every unfinished reader. The full causal
and completion contract is in
[CUDA Buffer Completion Lowering](epoch_design_draft.md).

Explicit `guard.release()` performs the same completion publication before
lexical destruction. Access construction is synchronous bounded host work and
has no coroutine-awaiter form. Only acquisition of potentially unavailable
resources such as streams, provider handles, and workspaces has separate
blocking and non-blocking channels.

On devices with stream-ordered allocation, the runtime configures
[default memory pool retention](#default-memory-pool-retention).
Pool priming and the broader tensor allocation policy remain open in
[Memory Allocation](memory_allocation.md).

## Error Reporting

A device assertion, illegal address, launch failure or uncorrectable ECC error
requires a fresh process. The first checked CUDA runtime call to observe a fatal
status prints its symbolic name and numeric code, the observing operation, the
source file and line, and the device ordinal when known. An asynchronous fault
can surface at a later call. Uni20 flushes the diagnostic to standard error,
runs the registered host hook once, then calls `std::abort()`. This also applies
in exception-enabled builds. [CUDA runtime error definitions](https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__TYPES.html)

A failed cuBLAS or cuSOLVER call can return a provider status such as an allocation
failure after a device assertion. Before reporting the provider error, Uni20 queries
a stream on the bound device without waiting. If the runtime exposes a terminal
status, the fatal report identifies the provider operation and its call site.
Otherwise the original provider diagnostic applies. [CUDA stream queries](https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__STREAM.html)

Install an optional hook with `uni20::cuda::set_fatal_error_hook` from
`<uni20/backend/cuda/cuda_error.hpp>`. It takes a `noexcept` function pointer
accepting `uni20::cuda::FatalError const&`. Pass `nullptr` to clear it. The hook
runs on the observing thread, which may already hold a library lock. Use
host-only state. Return promptly and avoid CUDA calls and dependencies on a
scheduler or thread that may itself be reporting the fault.

A blocking stream or provider-handle acquisition that finds its pool exhausted
records events at the device pool's stream tails. The calling thread checks
those events and retries acquisition, yielding between passes. This can detect
a fault that occurs after the first query returns `cudaErrorNotReady`, even if
CUDA suppresses the resource-return host function. An immediate acquisition
requires no event record or query. A suspended coroutine can remain pending if
the fault suppresses the return callback and no other caller observes the failed
device. [CUDA host functions](https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__EXECUTION.html)

Allocation failure, invalid launch configuration and invalid arguments retain
the operation's normal error handling. The checked-call exception
`uni20::cuda::CudaRuntimeError` carries the status, operation and device for
`diagnostic_report`. Provider capability declines remain local to dispatch. Cleanup detects fatal statuses before unwinding or attempting a
fallback. While the report is in progress, cleanup skips CUDA event publication,
event destruction, lease-return submission and allocation reclamation on the
failed device. Other cleanup failures retain their existing fail-fast policy.

## Next Layer

The next CUDA runtime checkpoints should add:

1. Typed initial `CudaTask` admission that selects the scheduler matching Tensor
   storage placement. Shared-promise nested-await and continuation routing are
   already implemented and covered by both CUDA schedulers' tests.
2. Live-task scheduler migration as a separate capability where useful.
3. Define explicit cancellation and shutdown behavior for tasks queued on
   resource pools.
4. Extend handle slots with provider-specific reusable workspace caches.
5. Deferred CUDA execution-error propagation into async output epochs.
6. Process-wide device constants such as zero and one for host/device pointer
   modes without per-call allocation.
