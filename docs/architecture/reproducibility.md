# Bitwise reproducibility

A caller should be able to repeat a numerical run and obtain the same result bits on a fixed
configuration. A configuration fixes the executable and build flags, loaded numerical libraries,
machine and device types, rank count, storage layouts and provider environment variables such as
`MKL_CBWR`, `OPENBLAS_NUM_THREADS` and `CUBLAS_WORKSPACE_CONFIG`. Start with the same inputs, including
initial output values for updates. Keep scalar precision and the floating-point environment fixed
on every participating thread. Across configurations, use the accuracy contract of the individual
operation. Some operations have a stronger contract, such as Philox words at a fixed address.
[Random number contract](random_number_generation.md)

## Selecting a reproducible run

Use an explicit backend or algorithm on each call and configure the provider at process startup.
Build options determine which providers are available. The diagnostic run context can record these
choices. There is no global reproducibility switch.

An operation that can vary between runs must document the source of variation and a reproducible
route where one is available. This applies to callers of that operation, including higher-level
solvers. A caller can select a different algorithm when a particular implementation has no
suitable route.

### Uni20 reductions and scheduling

| Operation | What fixes the arithmetic order |
| --- | --- |
| Dense CPU reference sum, inner product, norm and contraction | Each output traverses its inputs in a fixed order determined by axes and layout. Select `linalg::CpuReferenceBackend{}` on a supported explicit-selector overload. |
| Dense CUDA reference reductions | Each thread traverses fixed indices. Threads combine in fixed pairs, each block writes its own slot, and a final kernel combines those slots. Host-loop slices also have fixed workspace offsets. For partial sums, one block owns each surviving output and combines its terms in fixed thread pairs. The reference matrix norm uses one block. Block completion order does not affect the result. |
| CUDA reference GEMM, contraction and pointwise operations | Each output has one writer. For the reference product, its thread traverses contracted indices in order. Pure pointwise functions can run in any order over independent outputs. |
| Native host BLAS GEMM | A single large product stays whole with one participant or no scheduler. Above one participant, output extents fix the tile grid. Each tile uses the full contracted extent and one BLAS thread. Whole and tiled calls can differ in the last bits. |
| BlockTensor `inner_product_host` and `norm_host` | Block partials occupy fixed key/ordinal slots and the final fold traverses them in order. The per-block kernels still inherit their selected provider. Compatible packed CUDA buffers can instead use one cuBLAS reduction over the allocation. |

For a host scalar sum over an entire supported CUDA tensor, use `sum_host(input)`. For supported
inner products, norms, GEMM and contractions, an explicit `linalg::CudaReferenceBackend{}` selects
the Uni20 kernel. A tensor-valued CUDA axis sum may require cuTENSOR. A host tensor and an
explicit CPU reference sum provide a fixed-order route for those axes when a transfer is
acceptable. Preserve the block structure when working with symmetry-typed tensors.
[Tensor operations](../tensor/operations.md) and
[contraction backends](../linalg/tensor_contraction.md)

Epochs order accesses registered on each async timeline. For a fixed graph, changing which ready
task runs first leaves those dependencies intact. If a program assigns labels, submits conflicting
updates or appends partials in arrival order, that order can vary between runs. Assign indices
before launching the work and fold results in index order. `DebugScheduler` can replay host
ready-batch ordering. Device placement, stream overlap and provider algorithms require their own
choices. [Async schedulers](../async/schedulers.md)

The contraction planner and host batch crossovers use operand layouts, dimensions, provider
capabilities and settings. A single large product, including one inside a serial or parallel
block contraction, uses the same tiles at every batch concurrency above one. In a scheduled
uniform batch, large entries use tiles only when there are fewer entries than participants.
Increasing concurrency from eight to 32 can therefore change the last bits of an eight-entry
batch if the provider selects different kernels for whole and tiled calls. Neither path
splits the contracted dimension across workers. For supported host operands,
`linalg::PortableGemmBatchBackend{linalg::CpuReferenceBackend{}}` fixes both the batch loop and
the nested product. [Uniform GEMM batches](../linalg/mdspan_dispatch.md)

### Host BLAS and LAPACK

GEMM, GEMV, batches and LAPACK factorizations inherit the linked library's arithmetic. Keep the
provider, driver, effective thread count and instruction-set path fixed. Uni20's native wrappers
normally request one thread. BLIS and MKL synchronous BLAS calls can request a larger budget in an
explicitly exclusive arena. A separately linked LAPACK library controls its internal calls.
[Host BLAS threading][host-blas-threading]

<!-- Doxygen 1.9 resolves a cross-page section by its explicit anchor. -->
<!--!
[host-blas-threading]: #host-blas-threading
-->
[host-blas-threading]: ../../src/uni20/backend/blas/README.md#host-blas-threading

- **oneMKL.** For a covered CPU routine, use the sequential threading layer and a supported
  Conditional Numerical Reproducibility branch, for example `MKL_CBWR=COMPATIBLE` before the first
  oneMKL call. Intel excludes the TBB threading layer from its CNR guarantee. Strict CNR covers a
  limited set of routines and instruction sets. NaN payloads and changes in allocation success are
  outside the usual guarantee.
  [Intel CNR settings](https://www.intel.com/content/www/us/en/docs/onemkl/developer-guide-linux/2025-1/get-started-with-conditional-num-reproducibility.html)
  and
  [reproducibility conditions](https://www.intel.com/content/www/us/en/docs/onemkl/developer-reference-fortran/2026-0/reproducibility-conditions.html)
- **OpenBLAS.** For pthreads builds, set `OPENBLAS_NUM_THREADS=1` before launch. Uni20 sets that
  provider's process-wide count on first use. For an OpenMP build, the application sets
  `OMP_NUM_THREADS=1` before launch.
  [OpenBLAS runtime variables](https://www.openmathlib.org/OpenBLAS/docs/runtime_variables/)
- **BLIS and AOCL.** Keep the default one-thread call budget and leave the BLIS loop counts at
  one. AOCL Dynamic can reduce a larger requested count according to the operation and its
  dimensions. For OpenBLAS, BLIS and AOCL these controls remove a source of variation. Verify the
  particular routine and provider build when result bits are part of an application contract.
  [BLIS threading](https://github.com/flame/blis/blob/master/docs/Multithreading.md) and
  [AOCL Dynamic](https://docs.amd.com/r/en-US/57404-AOCL-user-guide/4.4.2.-AOCL-Dynamic)

### CUDA libraries

#### cuBLAS

Concurrent streams can lead cuBLAS to choose different workspaces and implementations. Uni20
leases each handle exclusively and can bind it to a different stream on the next call. For native
arithmetic on CUDA 12.9.1 and 13.5, keep the toolkit version, GPU architecture and SM count fixed.
Use one active stream on the device or set `CUBLAS_WORKSPACE_CONFIG=:4096:8` before launch. To
limit Uni20's pool to one stream, retain the guard returned by
`cuda::initialize({.streams_per_device = 1})` and account for other CUDA work on the device.
Uni20 retains the default atomics setting. Enabling optional atomic implementations can change
result bits for affected routines.
[NVIDIA cuBLAS reproducibility, CUDA 12.9.1](https://docs.nvidia.com/cuda/archive/12.9.1/cublas/index.html#results-reproducibility)
and [CUDA 13.5](https://docs.nvidia.com/cuda/cublas/#results-reproducibility)

For native FP64 GEMM on CUDA 13.5, set `CUBLAS_EMULATE_DOUBLE_PRECISION=0` before launch.
With fixed-point emulation enabled, an allocation failure can switch the computation to
native arithmetic even on one stream. NVIDIA's remedy is a caller-supplied buffer sized for the
emulated operation and attached with `cublasSetWorkspace`. Uni20 currently uses the provider's
workspace pool. CUDA 13.5 also offers `CUBLAS_GEMM_AUTOTUNE` as a GEMM Ex algorithm that
benchmarks candidates. Uni20's typed GEMM and batched GEMM calls do not request that search.
[NVIDIA floating-point emulation](https://docs.nvidia.com/cuda/cublas/#floating-point-emulation)
and [GEMM algorithm selection](https://docs.nvidia.com/cuda/cublas/#cublasgemmalgo-t)

#### cuSOLVERDn

CUDA 12.9.1 and 13.5 document deterministic results by default for fixed inputs, hardware and
software. Uni20 retains that handle mode and queries workspace for the requested routine. CUDA
13.5 controls solver emulation through the cuSOLVERDn handle's math mode. Its internal cuBLAS
handles are unaffected by the cuBLAS emulation environment variables. Pin the SVD, QR or
eigensolver driver and its parameters. Drivers may return different signs or bases in a repeated
subspace. `svd_gesvdr` uses a provider-owned sketch.
[NVIDIA cuSOLVER deterministic results, CUDA 12.9.1](https://docs.nvidia.com/cuda/archive/12.9.1/cusolver/index.html#deterministic-results),
[CUDA 13.5](https://docs.nvidia.com/cuda/cusolver/#deterministic-results) and
[cuSOLVERDn emulation](https://docs.nvidia.com/cuda/cusolver/#floating-point-emulation)

#### cuTENSOR

Contractions, sums and arithmetic permutations use the default plan preference and estimated
workspace. Descriptors carry modes, strides, types and alignment. Uni20 disables JIT and does not
request incremental autotuning. Cache hits reuse a provider choice. The adapter makes no general
bitwise guarantee for dense plans across fresh runs. Select a supported reference kernel when a
fixed evaluation order is required.
[Uni20 plan ownership](../backends/cuda/cutensor.md) and
[NVIDIA plan cache](https://docs.nvidia.com/cuda/cutensor/latest/plan_cache.html)

#### cuTensorNet

The SVD adapter selects the requested driver explicitly. Treat that library and driver as a
separate provider when verifying a run.
[cuTensorNet decomposition](../backends/cuda/cutensornet.md)

### Randomness, placement and composed algorithms

For random fills and sketches, reuse the seed, explicit child labels and storage mapping. Keep the
transform on the same processor for scaled and normal values. A randomized solver can replay its
sketch yet return different factor bits if its products or decompositions vary. Exact SVD or
eigendecomposition removes the sketch and retains the selected solver's numerical behavior. Krylov
iterations and tensor-network sweeps inherit the behavior of their reductions, products and
factorizations. A small change near a cutoff can alter the next iteration or retained subspace.
[Randomized decompositions](../linalg/randomized_decompositions.md)

Local tensor operations dispatch according to their storage and enrolled device. The proposed
distributed planner adds placement and collective choices. For a reproducible distributed route,
record the placement and rank-to-data mapping and specify a reduction tree. A caller supplying an
MPI reduction today can gather the operands, fold in rank order and broadcast the result. MPI
permits regrouping a floating-point reduction even with the same rank count.
[Distributed dispatch design](distributed_kernel_dispatch.md) and
[MPI reduction order](https://www.mpi-forum.org/docs/mpi-4.1/mpi41-report/node130.htm)

For a two-run test that detects a changed arithmetic order, see
[testing bitwise replay](../development/numerical_testing.md).

## Open questions

Should Uni20 give each cuBLAS handle a fixed workspace so native cuBLAS calls can replay
across concurrent streams without a process-wide workspace setting? `cublasSetStream` resets
the handle to the default workspace pool, so `HandleSlot::bind` would need to call
`cublasSetWorkspace` after each stream binding. Each handle would retain device memory for its
workspace until its last operation completes. The memory cost scales with the handle count.
[NVIDIA workspace lifetime and sizing](https://docs.nvidia.com/cuda/cublas/#cublassetworkspace)
