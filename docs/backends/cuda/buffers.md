# CUDA Buffers

**Status:** current guide for the implemented low-level CUDA buffer API.

This guide introduces `uni20::cuda::CudaBuffer<T>` for developers writing CUDA
kernel and provider backends. Application Tensor code normally reaches these
buffers through `CudaTensor` rather than constructing them directly.

## The Mental Model

Treat a CUDA buffer like an ordinary mutable value whose device work may finish
later:

- any number of reads may overlap;
- a write cannot overlap another write or any read;
- a buffer cannot be moved, destroyed, or synchronized while a borrowed access
  object refers to it;
- releasing access submits a completion marker; it does not wait for the GPU.

`CudaBuffer<T>` keeps a completion ledger behind this value-like API. A
later operation can be submitted immediately on another stream. The buffer
inserts CUDA event waits so that device execution still follows the established
read/write order.

## Creating A Buffer

A scoped CUDA runtime owns one canonical `DeviceResources` for each enrolled
device. Each resource set owns that device's stream pool and lazily constructed
provider-resource pools such as the cuBLAS execution pool. The runtime must
outlive every buffer, stream, and provider lease acquired from it.

```cpp
#include <uni20/backend/cuda/buffer.hpp>

using namespace uni20::cuda;

auto cuda_lifetime = initialize({
    .device_ordinals = {0},
    .default_device = 0,
    .streams_per_device = 4,
});

CudaBuffer<float> values(1024);
```

The allocation uses CUDA's stream-ordered memory pool when the device supports
it, with `cudaMalloc` as the fallback. `CudaBuffer<T>` is move-only. Direct
construction from an explicit `DeviceResources&` selects another enrolled
device or an isolated resource set used by tests.
Raw `CudaBuffer` construction allocates storage without numerical
initialization. Tensor initialization is selected by `CudaStorage` above this
allocation primitive.

Each device resource set also owns a dedicated allocation-reclamation stream.
Destroying a buffer transfers its outstanding completion events to the shared
allocation. The last logical owner makes the reclamation stream wait on those
events and enqueues `cudaFreeAsync`; it does not borrow an operation-stream slot
or wait for device completion on the calling host thread. Runtime shutdown
drains the reclamation stream. Devices without stream-ordered allocator support
retain the blocking `cudaFree` fallback.

## Disjoint Logical Buffers

One physical allocation may contain several statically disjoint logical
values. `PartitionedCudaBuffer<T>` represents that case. Construction validates
the ordered, non-overlapping ranges once and consumes the whole-allocation
buffer into one `CudaBuffer<T>` per range. The children share allocation
lifetime and device resources, but each has its own reader/writer completion
ledger.

This distinction lets packed BlockTensor storage preserve one allocation while
scheduler items submit independent blocks to different CUDA streams. There is
no surviving whole-allocation buffer through which code can bypass the child
ledgers. Creating overlapping aliases remains a different operation and must
not use this partition API.

Allocation-wide operations use `PartitionedReadAccess<T>` or
`PartitionedWriteAccess<T>`. These aggregate guards acquire every child ledger
on one stream before exposing the physical allocation start. Release records
one completion and publishes that same shared token to every child. This keeps
later block-local scheduling correct without recording one equivalent event per
block. Aggregate access requires the logical ranges to cover the complete
allocation contiguously; it is not an alias around an arbitrary subset of
children.

## Tensor Storage

`CudaTensor<T, Rank>` is the owning Tensor form for CUDA device storage:

```cpp
#include <uni20/tensor/tensor.hpp>

uni20::CudaTensor<float, 2> matrix(32, 48);
uni20::CudaTensor<float, 2> output(uni20::uninitialized, 32, 48);
```

Ordinary shape construction initializes every element to numerical zero.
For nonempty allocations, CUDA zero initialization accepts native arithmetic
types and their `uni20::complex` counterparts, whose zero representations contain
only zero bytes. With `UNI20_ENABLE_FLOAT128=ON`, CUDA storage also supports
bytewise zero initialization and transfers of `uni20::float128` and
`uni20::complex<uni20::float128>`. Uni20 performs binary128 arithmetic on the host.
Zero initialization of other element types throws `std::invalid_argument`.
CUDA storage does not execute arbitrary host default constructors. Host tensors can value-initialize
nonnumeric elements with `T{}`. Such elements can still use explicitly
uninitialized CUDA storage or raw `CudaBuffer` allocation, with their contents
supplied by an appropriate device operation or transfer.
The `uninitialized` form requires a value to be written before it is read.
When `UNI20_FILL_UNINITIALIZED_SNAN` is enabled, uninitialized `float`, `double`,
and their complex counterparts receive signaling NaNs for diagnostics. Both
complex components receive the exact signaling-NaN representation through a
device byte-pattern kernel, without a floating-point conversion or host
staging allocation. Other scalar types do not receive a diagnostic NaN fill.

Initialization is submitted through a synchronized write guard on an acquired
stream. Its completion is published to the same buffer ledger used by later
operations, including operations on other streams. Initialization does not
perform a device-wide synchronization; acquiring a stream may wait for an
available pool slot. Packed tensor initialization publishes the completion to
each child buffer, and alignment padding remains zero even for uninitialized
payloads.

Host MSan and Memcheck do not track initialization through GPU execution.
For device initialization checking, run NVIDIA Compute Sanitizer's `initcheck`
with `UNI20_FILL_UNINITIALIZED_SNAN=OFF`: filling with diagnostic values would
otherwise define those bytes to the device checker.

The Tensor owns a `CudaBuffer<float>` and preserves ordinary extents and layout
metadata. Its unresolved mdspec contains a non-owning
`cuda::CudaBufferView<float>` descriptor with logical completion-domain identity
and an element offset; it provides no indexed access. A CUDA operation must lower the view
through `read_synchronized_with(stream)` or
`write_synchronized_with(stream)` before a leaf backend receives a raw pointer.

The resolved `CudaPointerAccessor<T>` uses `T*` as its data handle and `T&` as
its reference type. Its indexed access follows ordinary mdspan semantics, but
must be evaluated only in an execution domain where that CUDA pointer is
directly accessible.

For GEMM this lowering is reached through the Async Tensor API:

```cpp
uni20::linalg::assign_product(output, lhs, rhs, 1.0F);
```

Once the Tensor epochs are ready, the selected GEMM backend checks the operands.
For submission, cuBLAS awaits a handle and stream. The CUDA reference kernel
needs only a stream. Both backends acquire synchronized access to the buffers
they use on that stream.

## Submitting Work

Raw device pointers are available only through scoped access objects:

```cpp
auto stream = device_resources().streams().acquire();

{
  auto output = values.write_synchronized_with(stream);

  check(cudaMemsetAsync(output.data(), 0, output.size_bytes(),
                        stream.native_handle()),
        "cudaMemsetAsync values", values.device().ordinal());
}
```

`WriteAccess<T>` exposes `T*`. Its destructor records a completion at the
current stream tail and publishes that completion to the buffer. The access
object retains the stream lease, so the stream cannot return to the pool too
early.

Read access works the same way and exposes `T const*`:

```cpp
auto input = values.read_synchronized_with(stream);
launch_read_only_kernel(input.data(), input.size(), stream.native_handle());
```

Keep an access object alive until every operation using its pointer has been
submitted to that object's stream. Do not retain the pointer after releasing
the access.

## Consuming Read Access

Code that owns a buffer may consume it into a distinct read-access state:

```cpp
auto access = std::move(values).into_read_synchronized_with(stream);
launch_read_only_kernel(access.data(), 1024, stream.native_handle());
```

`OwningReadAccess<T>` stores the moved `CudaBuffer<T>` directly. Unlike
`ReadAccess<T>`, it has no back-pointer to a separately owned buffer and remains
valid when the access state itself moves. Its `release()` or destruction
publishes the stream-ordered read completion and queues allocation reclamation
after that completion. It does not wait for outstanding device work.

`std::move(values).into_blocking_read_access()` provides the corresponding
host-synchronized form. It waits for the prior writer before exposing the
pointer and retains blocking deallocation semantics. Both forms require
exclusive ownership transfer: an ordinary borrowed access guard must not be
live when the buffer is consumed.

## Several Operands

A typical kernel submission acquires every operand on one chosen stream:

```cpp
auto stream = device_resources().streams().acquire();
auto out = output.write_synchronized_with(stream);
auto a = lhs.read_synchronized_with(stream);
auto b = rhs.read_synchronized_with(stream);

launch_product(out.data(), a.data(), b.data(), stream.native_handle());

AccessCompletion completion(stream);
completion.release(out);
completion.release(a);
completion.release(b);
```

`AccessCompletion` records one event at the operation tail and publishes that
same completion to every participating buffer ledger. Backend operations with
several operands should use it rather than allowing each guard destructor to
record an equivalent event. If the operation already synchronized its stream,
release each guard with `release_after_synchronization()` and record no event.

Explicit `release()` remains an idempotent cleanup operation for a single
guard. Lexical destruction has the same effect, but each independently released
guard records its own completion. Use either form only where there is no
operation-level group to coalesce.

An in-place operation uses one `WriteAccess<T>` for the mutated buffer. Do not
acquire a separate read access to the same buffer.

## Access Rules

The host-side access objects enforce ordinary read/write rules immediately:

| Existing access | New read | New write |
|---|---:|---:|
| none | allowed | allowed |
| one or more readers | allowed | contract violation |
| writer | contract violation | contract violation |

A conflicting acquisition does not queue, block until the other object is
released, or suspend a coroutine. It is a programming error and fails through
Uni20's contract diagnostics.

This is different from `Async<T>` and its `ReadBuffer<T>`/`WriteBuffer<T>`
epochs. The async layer may represent work whose producer has not run yet. CUDA
buffer access only lowers an order that ordinary C++ control flow or the async
layer has already established.

## What Release Means

Releasing an access object independently:

1. records a CUDA event at the retained stream's current tail;
2. publishes that completion to the buffer;
3. returns the live host-access token;
4. leaves the access object inert.

Successful completion publication does not call `cudaStreamSynchronize`. A
later writer can be acquired as soon as all earlier read objects have released,
even when their GPU work is still running. The writer's stream waits on the
published reader completions. If event recording or appending a completion
to the reader ledger fails during cleanup, the implementation synchronizes the retained stream before returning
the live token rather than publishing a false dependency.

`AccessCompletion` has the same failure contract. It attempts to record one
operation-tail event; if that fails, it synchronizes the stream and releases
every participating guard through the already-synchronized path.

Use `buffer.synchronize()` only when the host genuinely needs all currently
published work involving that buffer to finish. No access object may be live
when it is called.

## Host Transfers

Pageable host transfers (`to_host`, `to_device`, and `copy` between host and
CUDA storage) copy on a dedicated transfer stream owned by each device resource
set, `transfer_streams()`, not on the legacy default stream. A transfer has
four steps:

1. It waits on the host for the buffer's current ledger. The transfer stream
   is not held during this wait, so a transfer whose buffer is ready never
   queues behind another buffer's producers.
2. It leases the transfer stream and takes a synchronized read or write access
   on the CUDA buffer.
3. It enqueues `cudaMemcpyAsync` and publishes the recorded completion to the
   buffer's ledger, so later writers and allocation release wait on the copy
   explicitly.
4. It waits on the host for that completion, because a pageable
   `cudaMemcpyAsync` may return before it has read or written the host memory.

The lease is returned only after step 4, so the copies themselves run one at
a time on each device. Because the stream is then drained, the lease returns
through `Stream::release_after_host_wait()` without the host-function round
trip of an ordinary pool return.

The copy step takes no operation-stream lease. Two transfers still take one
elsewhere: `to_device` allocates its result on an operation stream, and a copy
that changes layout stages through a device buffer and a device copy. Those
steps wait like any other allocation or operation when the pool is exhausted.

Pinned host storage and a completion awaiter will provide a genuinely
non-blocking host-transfer path later.

## Blocking Host Access

`blocking_read_access()` and `blocking_write_access()` expose a device pointer
for a synchronous CUDA runtime call made by the caller, for example through
`acquire_cuda_read_access_sync()`. Construction claims the same reader or writer
token described above and waits on the host for the relevant completion ledger.
The guarded CUDA runtime operation must finish before the access object is
released. Release returns the live token but records no event because there is
no outstanding device work to publish.

Synchronous `cudaMemcpy` runs on the default stream and may block or
synchronize for reasons beyond the dependencies recorded in one buffer's
ledger. Treat such a call as a broad blocking boundary rather than rely on
ledger-local concurrency; it is not a CUDA stream-capture path. A pageable
host-to-device `cudaMemcpy` may return after host staging but before its device
DMA completes. Record the default stream's tail and pass the completion to
`BlockingWriteAccess::release_with_completion()` to preserve that dependency.
Other blocking guard uses must finish their device access before release.

### Compute Sanitizer Memcheck

Compute Sanitizer 2025.4 and later track races on stream-ordered allocations
by default (`--track-stream-ordered-races all`). They order an access before a
`cudaFreeAsync` only through explicit stream synchronization or events. Host
transfers publish their completions to the buffer ledger, and allocation
release waits on them, so memcheck does not report them. A synchronous
`cudaMemcpy` from a device buffer through a blocking guard is different. When
the buffer is later released, memcheck reports the copy as
`Use-after-free ... potentially accessed after it is free'd`, although the copy
finished before `cudaMemcpy` returned. See
[issue #358](https://github.com/Uni20-dev/uni20/issues/358).

## Streams On Another Device

An access object may be synchronized with a stream from another device when the
CUDA operation itself permits that combination. This supports a peer copy using
one destination-device stream:

```cpp
auto source_access = source.read_synchronized_with(destination_stream);
auto destination_access =
    destination.write_synchronized_with(destination_stream);

check(cudaMemcpyPeerAsync(
          destination_access.data(), destination.device().ordinal(),
          source_access.data(), source.device().ordinal(),
          source_access.size_bytes(), destination_stream.native_handle()),
      "cudaMemcpyPeerAsync", destination.device().ordinal());
```

Synchronization does not make arbitrary foreign-device pointer access legal.
The kernel or provider API must independently support the devices and pointers
being supplied. A kernel may read or write another device's buffer only when
`cuda::runtime().peer_access(kernel_device, buffer_device)` is true; see
[peer access](runtime.md#peer-access). The same grant makes
`cudaMemcpyPeerAsync` copy directly rather than through host memory.

## Async Integration

CUDA buffer access itself has no awaiter. Once a stream is available, acquiring
access performs only bounded host work: contract checks, completion snapshots,
and CUDA event-wait submission.

Non-blocking CUDA operations await resources that may be temporarily
unavailable, such as streams or provider handles. Tensor kernels use the same
`read_synchronized_with()` and `write_synchronized_with()` API.

## Current Boundary

CUDA buffers support allocation, streams, completion tracking, synchronized
access, and Tensor storage descriptors. They support contiguous transfers
between host and device, within a device, and between peer devices.

CUDA GEMM tries cuBLAS first when enabled. Uni20's CUDA reference kernel
handles supported strides and input conjugations directly on the device when
cuBLAS is disabled or declines the operands. Direct dispatch may block for
resources. Coroutine dispatch awaits them before submission.
See [GEMM provider coverage](kernel_dispatch.md#gemm-provider-coverage).

See [Tensor Operations](../../tensor/operations.md) for CUDA copies,
transforms, reductions, contractions and decompositions. Applications still
select the scheduler explicitly.

For the exact completion-ledger and failure contract, see [CUDA Buffer
Completion Lowering](epoch_design_draft.md). For stream ownership and error
handling, see the [CUDA Runtime Model](runtime.md).
