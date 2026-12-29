# CUDA Memory Allocation: Pools vs Custom Sub-Allocation

Uni20 uses stream-ordered CUDA allocation on devices with memory pool
support. `cuda::CudaBuffer` orders release after the last writer and
readers. Scratch storage confined to one stream can use
`cuda::StreamAllocation` to queue the free on that stream and make the
storage available to later work there. Devices without pool support use
`cudaMalloc` and `cudaFree`.

The runtime configures pool retention today. Pool priming and the broader
policy for grouping small allocations remain design questions.

Related notes:

- `docs/backends/cuda/runtime.md` — stream ownership and the idle-stream pool.
- `docs/architecture/execution.md` — movement/allocation overhead as the real lever.
- `docs/symmetry/block_coalescing.md` — the single-buffer packing that doubles as allocation.
- `docs/tensor_network/contraction_integration_findings.md` — the execution profile that motivated this.

## Motivating observation

Watching `nvidia-smi` during a large-`m` DMRG run, each two-site solve shows the
same cycle: GPU memory **rises slowly at ~0% SM utilization** (host→device staging
of the A/C environments and center vector, plus allocation), then a **short 100%
compute burst** (the GEMMs / SVD), then a **slow free** as memory is released. The
compute is a small fraction of wall time; the run is **data-movement / allocation
bound, not compute bound**. The allocation half of that is what this note addresses
(staging/residency is the device-first/resident-data story in
`../../architecture/execution.md`).

## Why custom arenas existed historically

Classic `cudaMalloc` / `cudaFree` are **device-synchronizing**: `cudaMalloc`
serializes against prior GPU work and `cudaFree` synchronizes the whole device. In
a hot loop they stall everything, so the classic remedy was to **allocate all GPU
memory once at startup and sub-allocate it yourself** (an arena), eliminating
per-operation allocation entirely.

## What the stream-ordered allocator changed

`cudaMallocAsync` / `cudaFreeAsync` (CUDA 11.2+) are **pool-backed and
stream-ordered**, not device-synchronizing:

- alloc/free order only within a stream — no device-wide sync;
- `cudaFreeAsync` returns memory **to a pool**, not the OS, so the next
  `cudaMallocAsync` reuses it cheaply.

So the driver pool **is** the "own it and sub-allocate" pattern, implemented and
maintained by the driver (and it gets fragmentation, multi-stream, multi-device,
and IPC right, which a naive custom arena does not). The historical reason to
hand-roll an arena — avoiding the sync — is essentially gone.

### Release threshold

CUDA defaults `cudaMemPoolAttrReleaseThreshold` to zero. When a pool
holds more than its threshold, CUDA tries to return unused memory to the
OS at the next stream, event or device synchronization. Repeatedly freeing
and reacquiring workspace across these points can dominate a short round
of computation. See the [CUDA memory pool attributes](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-runtime-api/group__CUDART__MEMORY__POOLS.html).

[Runtime initialization](runtime.md#default-memory-pool-retention) raises
each supported device's default pool threshold to at least 256 MiB by
default. Set `RuntimeConfig::pool_retained_bytes` or, when absent,
`UNI20_CUDA_POOL_RETAINED_BYTES` to choose another byte count. Zero leaves
CUDA's existing setting alone. Shutdown restores the thresholds that
Uni20 raised.

A release threshold does not reserve an initial allocation or bound peak
memory use. It controls reuse of memory that the pool has already acquired.
It is independent of how many bytes are awaiting release on the buffer
reclamation stream.

## Where custom sub-allocation still wins

The sync was one cost; the other is **per-call overhead**. Even `cudaMallocAsync`
is a driver call (~ hundreds of ns to ~ µs) — fine for big/medium buffers, but it is
the *same per-op overhead pathology as the small-block tail*: thousands of tiny
allocations per matvec × that cost is real time. There, sub-allocating from a
buffer you already own is a **pointer bump (~ns)**, which the pool cannot match.

Crucially, that sub-allocation is **the same buffer wanted for coalescing**
(`../../symmetry/block_coalescing.md`): packing the tail's many tiny blocks into one strided
buffer serves *three* things at once — one batched GEMM, one MPI message, and **one
allocation** instead of thousands. "Sub-allocate the tail" is not a separate
allocator; it is the coalescing buffer.

## Allocation policy

The driver pool backs large and medium allocations. For groups of small
blocks, the design calls for sub-allocation from the same coalescing
buffer used for GEMM batching and MPI message aggregation.

Retaining unused memory helps when repeated solves at a fixed `m` need
similar workspace. While the pool holds that memory, other programs on
the GPU cannot use it. On shared devices or when exploring the largest
feasible `m`, use zero to keep the application's existing release policy.

## Open questions

- Whether to prime the pool with an initial allocation, how large it
  should be, and how to tune it with the stream count and release
  threshold for different devices and workloads.
- Which small blocks to pack together so they can share one allocation.
- Whether pool fragmentation at large `m` ever forces the **CUDA VMM API**
  (`cuMemCreate` / `cuMemMap` — reserve a virtual range, map physical pages on
  demand) for a growable, fragmentation-free arena. Treat as a fallback only if the
  pool fragments in practice.
- Allocation lifetime under deferred (buffer-access) sync: the
  token-pins-storage rule (`../../architecture/ordering_and_backend_lowering.md`) must drive
  `cudaFreeAsync` ordering so memory is not recycled before the producing kernel
  completes.
