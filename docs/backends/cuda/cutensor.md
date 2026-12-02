# cuTENSOR binary contraction

Enable `UNI20_ENABLE_CUDA=ON` and `UNI20_BACKEND_CUTENSOR=ON` to add cuTENSOR
to the CUDA selector for `linalg::contract`. cuTENSOR is optional and independent
of cuBLAS and cuSOLVER. Configuration checks the 2.x header version and links a
probe for the binary contraction API. Set `CUTENSOR_ROOT` for an unpacked
installation. CUDA-major-specific library directories support installations
with both CUDA 12 and CUDA 13 packages.

## Operands and dispatch

`CutensorBackend{}` accepts same-type `float`, `double`, `complex<float>`,
and `complex<double>` CUDA buffers on a common device, with raw CUDA pointer
accessors and unique forward-strided mappings. The adapter labels the original
operand axes and uses the requested output strides. The surviving left modes
precede the surviving right modes. Contracted modes may be interleaved in
either input. All three tensors stay in their device buffers.

The native computation uses FP32 or FP64 at the corresponding scalar precision.
An empty output needs no work. A zero coefficient on the product or an empty
summed extent reduces the update to a device fill or scale. A provider
capability decline during planning leaves the output available for the next
backend. A submission failure is terminal.

## Plan ownership and concurrency

Each `cuda::DeviceResources` lazily creates one cuTENSOR handle with its
native LRU plan cache (default capacity 64). All submitting threads using the
same device resources share this handle. Uni20 synchronizes handle creation.
cuTENSOR provides thread-safe cache lookup and insertion. Each call owns its
descriptors, plan reference and any device workspace. Runtime shutdown drains
the streams before destroying the handle and its cache.

Uni20 uses the provider's default exact descriptor matching. The descriptors
include scalar and compute types, extents, element strides, mode labels,
operators and guaranteed pointer alignment. Alignment accounts for both
logical buffer partitions and descriptor offsets. Plan preferences and workspace
limits are supplied to the provider. A repeated layout can therefore reuse a
cached plan with different pointers and coefficients. The provider decides which
plans it retains. JIT is disabled.
[NVIDIA plan cache guide](https://docs.nvidia.com/cuda/cutensor/latest/plan_cache.html)

Synchronous contraction leases a device stream. Async contraction prepares the
same plan, then suspends until a stream is available. Input reads, output writes
and workspace lifetime are ordered by the CUDA buffer completion ledger.

## Selection and measurement

CUDA defaults to direct GEMM, then cuTENSOR, then looped GEMM. In FP64 tests on
GV100 and RTX PRO 4500 Blackwell, direct cuBLAS had lower overhead for small
adjacent products. cuTENSOR was faster for the original-layout bond-32 HOTRG
middle contraction on both devices. The results were close at bond 64.

With benchmarks, cuBLAS and cuTENSOR enabled, build and run the comparison:

```bash
cmake --build build --target uni20_cutensor_benchmarks
build/benchmarks/uni20_cutensor_benchmarks --benchmark_repetitions=3
```

The adjacent cases compare one cuBLAS GEMM with forced cuTENSOR. The HOTRG
cases compare cuTENSOR, one GEMM dispatch per slice, and the configured cuBLAS
`gemm_batch_op` on the same logical contraction. Each timing includes host
dispatch and stream completion after a warm-up. The bond-64 inputs and output
occupy just over 16 GiB in FP64.
