# cuTENSOR contractions, reductions and arithmetic permutations

Enable `UNI20_ENABLE_CUDA=ON` and `UNI20_BACKEND_CUTENSOR=ON` to add cuTENSOR
to the CUDA selectors for contractions, tensor-valued sums and arithmetic permutations.
cuTENSOR is optional and independent of cuBLAS and cuSOLVER. Configuration
checks the 2.x header version and links a probe for the contraction, reduction,
permutation and elementwise binary APIs. Set `CUTENSOR_ROOT` for an unpacked
installation. CUDA-major-specific library directories support installations
with both CUDA 12 and CUDA 13 packages.

## Operands and dispatch

For contractions, `CutensorBackend{}` accepts same-type `float`, `double`, `complex<float>`,
and `complex<double>` CUDA buffers on a common device, with raw CUDA pointer
accessors. Positive-rank operands use unique forward-strided mappings. The adapter labels the original
operand axes and uses the requested output strides. The surviving left modes
precede the surviving right modes. Contracted modes may be interleaved in
either input. Rank-zero contraction operands and full-sum outputs can have
padding before their logical scalar. The provider address and alignment include
both the buffer-view offset and the scalar mapping’s origin. All three
contraction operands stay in their device buffers.

Native cuTENSOR contractions and reductions require **16-byte alignment** of
every operand address. Uni20 checks the start of each view after applying the
packed block offset, the view offset and any scalar origin. For a contraction
this includes both inputs and the destination, which also supplies the old
value when `beta` is nonzero. A reduction checks its input and destination.

A slice can start at an unaligned address even in an aligned allocation.
The default `PackedSparseBlockStorage<CudaStorage>` also packs blocks without
padding. For example, one `double` leaves the next block at byte 8.
`PackedSparseBlockStorage<CudaStorage, 16>` pads block starts to 16 bytes.

Some kernels observed with cuTENSOR 2.2 and 2.8 issue misaligned accesses
even when the descriptor reports the lower alignment
([#425](https://github.com/Uni20-dev/uni20/issues/425)). The adapter returns
`KernelAttempt::unsupported_alignment` before planning or submission, without
staging a copy. The default selector then tries the next CUDA backend.
This check leaves the singleton copy and arithmetic permutations unchanged.

The native computation uses FP32 or FP64 at the corresponding scalar precision.
An empty output needs no work. A zero coefficient on the product or an empty
summed extent reduces the update to a device fill or scale. A provider
capability decline during planning leaves the output available for the next
backend. A submission failure is terminal.

## Tensor sums and permutations

For a CUDA tensor, `sum(input, axes...)` writes the surviving axes in their
original order. `sum(input)` produces a rank-zero tensor. Both allocate on the
input device and accept an explicit output on that device. cuTENSOR reduces
the original strided input, including a borrowed `permute` view. A zero-length
summed axis produces zeros at the logical output positions. A zero-length
surviving axis produces an empty result. When all summed axes have length
one and some axes survive, the adapter copies the surviving view on device,
using the input’s index type for its strides and storage span. This preserves
the source offset and copies each value bit for bit. It avoids a misaligned
vector read in the permutation kernel observed with cuTENSOR 2.2 and 2.8
([#425](https://github.com/Uni20-dev/uni20/issues/425)).
For a rank-zero input, the sum copies the selected scalar bit for bit,
including when either view starts at an offset.

cuTENSOR accumulates at the input's real precision and chooses its own summation
order. For complex inputs, an extra length-two mode keeps the real and imaginary
parts independent throughout the reduction. For a host scalar result,
`sum_host(input)` uses Uni20's deterministic CUDA reduction.

Materializing a raw same-device `permute` view uses `CudaTilingBackend`, which
preserves each element's bytes, including signaling NaNs. The numerical `cutensorPermute`
operation scales its input and can quiet a signaling NaN even at unit scale.
[NVIDIA permutation API](https://docs.nvidia.com/cuda/cutensor/2.2.0/api/cutensor.html#cutensorpermute)

## Arithmetic permutations

An overwrite with `scale` computes `B = alpha * P(A)`. An update with
`axpby` computes `B = alpha * P(A) + beta * B`. `add_scaled` is the
update with unit beta. Both unit-beta forms use the tiled CUDA kernel,
which adds the scaled input directly to each destination element. This keeps
a finite complex component independent of an infinite component in that element.
A zero beta overwrites the destination, including
when its previous elements contain NaNs. With unit alpha and zero beta,
the CUDA copy kernel preserves signed zero, signaling NaN payloads and
both components of complex values.

For real and complex tensors, cuTENSOR can fuse scaling with a change in axis
order when the input has a raw CUDA pointer accessor and the coefficient type
matches the element type. A conjugated input uses the CUDA reference kernel,
which conjugates each load before applying the coefficients. cuTENSOR uses
`cutensorPermute` for overwrite and `cutensorElementwiseBinaryExecute` for
accumulation. The tiled kernel handles real-typed factors on complex tensors
componentwise. It also handles a zero input factor, so the product still
observes nonfinite input values. Matching axis orders and provider planning
declines proceed to the tiled backend for supported same-device views.

For complex inputs with infinities or NaNs, see
[CUDA complex arithmetic semantics](kernel_dispatch.md#complex-arithmetic-semantics)
for the backend guarantees and how to select the reference kernel.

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

Uni20 does not request incremental autotuning. A cache hit alone is no
evidence of timing-dependent selection, and plan reuse gives no general
bitwise guarantee across runs. For supported contractions with a fixed inner
loop, select `linalg::CudaReferenceBackend{}`. For a total sum returning a host
scalar, use `sum_host`. [CUDA provider reproducibility](../../architecture/reproducibility.md)

Synchronous contraction and reduction lease a device stream. Async calls prepare the
same plan, then suspend until a stream is available. Input reads, output writes
and workspace lifetime are ordered by the CUDA buffer completion ledger.

## Selection and measurement

Contraction defaults to direct GEMM, then cuTENSOR, then looped GEMM. In FP64 tests on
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

The `HotrgPermutation` benchmark filter measures the FP64 materializations of
H1, T and H2 at bonds 32 and 64. It compares forced tiled and reference copy,
scale and weighted update. For the arithmetic operations it also measures
forced cuTENSOR. Timings include stream completion after each operation.
