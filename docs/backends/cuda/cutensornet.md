# cuTensorNet decompositions and handles

Enable `UNI20_ENABLE_CUDA=ON` and `UNI20_BACKEND_CUTENSORNET=ON` to build the
provider. Set `CUQUANTUM_ROOT` to select a cuQuantum installation when several
are available. See [library compatibility](libraries.md) for the versions
tested on Volta.

## Tensor SVD and QR

Select `linalg::CutensornetBackend` for a reduced matrix decomposition or a
decomposition across two ordered groups of tensor axes. The groups must be
nonempty and together contain each input axis exactly once. The provider reads
the input's actual strides. The left factor carries the row axes followed by
the bond, and the right factor carries the bond followed by the column axes.
Real and complex `float` and `double` inputs produce factors on the input device.

```cpp
using namespace uni20;
linalg::CutensornetBackend backend{.algorithm = cutensornet::SvdAlgorithm::gesvdj};
linalg::SvdTruncationPolicy<double> policy{.maximum_discarded_weight = 1e-8};

auto [u, s, vh, info] = linalg::truncated_svd(backend, matrix, policy);
auto factors = linalg::truncated_svd(backend, tensor, std::array{2, 0}, std::array{1}, policy);
auto [q, r] = linalg::qr(backend, tensor, std::array{2, 0}, std::array{1});
```

The exact drivers `gesvd`, `gesvdj` and `gesvdp` compute the complete reduced
spectrum. Uni20 reads that vector on the host and applies the same
`SvdTruncationPolicy` and `SvdTruncationInfo` as the host matrix implementation.
For example, a normalized squared cutoff of 0.1 keeps one value from a spectrum
of (4, 1), since the smaller value carries 1/17 of the total weight.
The discarded weight and boundary singular values include the full tail.
The selector's `algorithm` chooses the driver. Leave `SvdOptions::driver` at
`Default`: the backend declines `SvdDriver::Jacobi`, and Uni20 rejects
`DivideAndConquer` for CUDA input.
Uni20's seeded randomized decomposition is available through `linalg::randomized_truncated_svd`.

The caller leases one handle and one Uni20 stream. Its owner creates the mode
descriptors, configures the operation, attaches explicit host and device scratch,
and executes the decomposition in one hand-off. Each handle caches workspace
sizes by scalar type, extents, strides, mode partition and SVD driver. Device
scratch uses stream-ordered allocation and release on the leased operation
stream when available, or `cudaMalloc` and `cudaFree` otherwise. The owner
synchronizes the stream before releasing host and device scratch. The caller
holds the stream and handle leases until the owner returns.

## Handle lifecycle

Each handle has a dedicated host thread. That thread selects the CUDA device,
creates the native handle, runs its calls and destroys it. A lease can move
between submitting threads. The scheduler owns the calling task and the owner
thread executes the provider call, as described in the
[async execution policy](../../../AGENTS.md#33-asynchronous-execution-model).

A submitting oneTBB worker blocks and holds its arena slot until the owner
finishes. Suspending the task here would let the worker run another task
while the owner is still active, increasing concurrency beyond the scheduler's
budget. The caller receives the result or the original provider exception.
A nested call on the same owner runs inline. A kernel can group several calls in one
`Handle::invoke` to pay for one hand-off. The native handle passed to that
callback is borrowed for its duration.

An owner may call only its own handle. Calling a different handle from an
owner thread throws `std::logic_error` before the call is queued. Coordinate
work that uses several handles on the submitting thread. Code on an owner
thread, including a future device-memory-handler callback, must never wait
for scheduler progress or acquire leases. Either operation could wait for the
task that is blocked in `Handle::invoke`.

```cpp
auto runtime = cuda::initialize({.max_cutensornet_handles_per_device = 2});
auto& pool = cutensornet::handle_pool(runtime.default_device_resources());
auto lease = pool.acquire();
auto bytes = lease.get().tensor_storage_bytes(std::array<std::int64_t, 2>{2, 3}, CUDA_R_64F);
```

Each enrolled device has a pool. Its first lease creates a handle, and another
acquisition creates a handle only when all existing slots are busy and capacity
permits. Idle handles survive until runtime teardown. The default has no
configured maximum. At the maximum, synchronous acquisition blocks. A CUDA
task can instead use `co_await cuda::acquire_resource(pool)` to suspend until
a handle or a reservation to create one becomes available. Calls through the
acquired handle use the same blocking hand-off in both cases.

The descriptor operation queries storage size in bytes for dense column-major
extents. Creating, querying and destroying this descriptor requires neither a
CUDA stream nor a GPU workspace. A callback that submits device work must
retain the handle lease, stream, buffers and any workspace until that work
completes. Returning from the host hand-off only establishes that the vendor
call returned.

Finish submitting tasks and release their leases before the scoped CUDA
runtime is destroyed. The runtime synchronizes its streams and tears down the
per-device provider pools. Each owner drains admitted calls, destroys its handle
on its own thread and joins. A subsequent runtime installation starts with
empty pools.
