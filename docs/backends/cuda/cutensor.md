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
and `complex<double>` CUDA buffers on a common device. Each input may use a raw
CUDA pointer accessor or a complex conjugating view of one. The output must
use a raw accessor. The adapter passes `CUTENSOR_OP_CONJ` for each conjugated
input and includes both unary operators in the plan key. No input copy or
transpose is needed. This support is specific to contractions.

Positive-rank operands use unique forward-strided mappings. The adapter labels the original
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
backend. For conjugated inputs the default selector can still use packed
cuBLAS after the looped GEMM attempt. The [packing limits](../../linalg/tensor_contraction.md#packed-gemm)
apply before the CUDA reference fallback. A submission failure is terminal.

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

Each `cuda::DeviceResources` creates one cuTENSOR handle on first use. All
submitting threads using those resources share the handle and a Uni20 LRU
cache of prepared plans. Set `UNI20_CUTENSOR_PLAN_CACHE_SIZE` before first
use to a nonnegative decimal number of plan instances per handle. The default
is 32,768 and may be revisited as workloads and provider costs change.
Zero disables Uni20 reuse. NVIDIA's
[native plan cache](https://docs.nvidia.com/cuda/cutensor/latest/plan_cache.html)
keeps its default capacity of 64 in either case.

Entries are allocated on demand. The default fits the largest measured XY
ring working set (17,763 layouts at bond 48) with space for overlapping
submissions. Host memory cost depends on the provider and layout. In a
sweep of two-dimensional FP64 contractions, each retained plan added about
98 KiB of resident memory with cuTENSOR 2.8 and 8 KiB with 2.2.0. At the
default limit that is about 3.1 GiB or 259 MiB per full handle, respectively.
For a process with many devices or a tight host memory budget, choose a
smaller limit and check the hit and eviction counts in the
[grouped dispatch profile](../../architecture/kernel_dispatch.md#profiling-dispatches).

Uni20 matches the operation (contraction, reduction, scaled permutation or
weighted sum), scalar and compute types, operators, algorithm, JIT mode and
workspace policy. For each tensor in order it also matches the rank, extents,
element strides, mode labels and guaranteed alignment. Alignment accounts for
both logical buffer partitions and descriptor offsets. Pointers and scalar
coefficients can change between calls.

A hit supplies the native plan and required workspace size. A miss creates the
descriptors and preference, estimates workspace and asks cuTENSOR for a plan.
The provider selects the kernel and may reuse its own planning work. Uni20
retains only successful plans.

Each contraction or reduction allocates its own workspace on the leased
operation stream. Once the operation is queued, Uni20 queues the free on
that same stream before returning the lease. The next submission on the
stream can reuse the storage without waiting for the buffer reclamation
stream. Devices without stream-ordered allocation use `cudaMalloc` and
`cudaFree`. Input and output buffers keep their usual access tracking.

NVIDIA documents thread-safe access to its native cache. The
[execution API](https://docs.nvidia.com/cuda/cutensor/latest/api/cutensor.html#cutensorcontract)
gives no explicit guarantee for overlapping executions of one plan instance.
Uni20 gives one submission exclusive use across preparation, stream
acquisition and execution. An async task can suspend while waiting for a
stream. If all matching plans are busy, another submission can prepare a
separate instance without waiting.
The cache lock protects lookup and insertion. Planning and execution take
place outside it.

Submission shares the buffer accesses' stream completion with the plan.
An instance can be borrowed again once that completion is ready. Eviction
immediately removes the least recently used instance from lookup. A plan
still held by a submitter or executing on a stream stays alive outside the
capacity until a subsequent lookup observes it is idle or the resources shut
down. Shutdown drains the streams, destroys the plans, then destroys the
handle.

Uni20 warns once per process when more than half of a handle's last
`max(capacity, 8)` successful requests recreated recently evicted plans.
This counts a hit or a successful creation as one request. The minimum
window keeps one isolated recreation from triggering the warning in a
small cache. In a D=32 XY solve a change of charge sector needed up to
15,673 creations in one application at capacity 32,768. Repeated sweeps
at capacity 16,384 recreated over 60% of requests in the larger sectors.
The threshold separates those cases.

Each cache remembers two generations of evicted keys, each limited to the
plan capacity. These keys retain no native plans. A one-time sweep and a
request for an additional instance while a matching plan is busy do not
count as recreations.

Uni20 disables JIT and does not request incremental autotuning. A cache hit
alone is no evidence of timing-dependent selection, and plan reuse gives no
general bitwise guarantee across runs. For supported contractions with a
fixed inner loop, select `linalg::CudaReferenceBackend{}`. For a total sum
returning a host scalar, use `sum_host`.
[CUDA provider reproducibility](../../architecture/reproducibility.md)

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
