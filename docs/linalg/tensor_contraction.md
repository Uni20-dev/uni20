# Tensor Contraction

This document defines the current dense pairwise Tensor contraction contract
and separates it from future backend execution strategies. The November 2025
LaTeX paper in [`../latex/tensor_contraction.tex`](../latex/tensor_contraction.tex)
remains useful algorithmic background, but predates `TensorView`, `mdspec`, and
operation-tag dispatch.

Contraction results can vary between runs when the selected GEMM or cuTENSOR
provider varies its accumulation order. The direct and looped planners select
from the operand mappings and axes. To fix the arithmetic order for supported
operands, pass `linalg::CpuReferenceBackend{}` or `linalg::CudaReferenceBackend{}`
as the first argument to `linalg::contract`. [Bitwise reproducibility](../architecture/reproducibility.md)

## Implemented Contract

The first operation is a fixed-output update:

```cpp
linalg::contract(
    output,
    alpha,
    lhs,
    rhs,
    contracted_axes,
    beta);
```

It computes

```text
output = alpha * contract(lhs, rhs) + beta * output
```

For `N` contracted axis pairs, the output rank is
`rank(lhs) + rank(rhs) - 2*N`. Uncontracted left axes appear first in their
original order, followed by uncontracted right axes in their original order.
The front end rejects out-of-range axes, repeated axes, unequal paired extents,
an incorrectly shaped output, and an obvious same-object output/input alias.
Callers must keep output elements disjoint from both inputs, including
for views of a shared buffer. The [async overload](../../src/uni20/linalg/async/contract.hpp)
also rejects an output that shares an epoch queue with either input.

Callers supplying a normalized `ContractionAxes` must preserve the canonical
partitions returned by `make_contraction_axes`. BlockTensor builds them once
for all dense products of a contraction. Each product can have different
extents, so the front end checks its shape. Debug builds also check the
partitions and the shape preconditions of the contraction planners.

Contraction is bilinear. It does not implicitly conjugate either input. A
caller requests conjugated values through an accessor-bearing view such as
`uni20::conj(lhs)`. Contracting all axes writes a rank-zero output. This
differs from `inner_product`, which conjugates the left input. Contracting
no axes produces an outer product.

The fixed output determines the arithmetic scalar type. The CPU reference
backend accepts inputs convertible to that type and reads them through
their accessors. For a direct host GEMM, [layout repair](../architecture/kernel_dispatch.md#host-matrix-layout-repair)
can gather inputs of another BLAS scalar type into compact storage of the
output type. For example, a marked `float` input and a `double` input
contracted into `double` need at most one conversion per `float` entry
in that GEMM. Small products can use the reference loop without scratch.
This fixed-output API does not infer an output type. The allocating BlockTensor API selects its result scalar
from the input scalar product type.

Both synchronous and async overloads accept an optional trailing `Precision`,
with the same runtime rules as `gemm`. Fixed results use their type's native
precision, independently of input types. For runtime results without an override,
the precisions of the inputs select the operation precision, including that of
the output when `beta != 0`.
Exact tensors are neutral; different finite precisions require an explicit
override. A fixed result type requires its native precision. With inferred
or explicit finite runtime precision, every input, including `alpha` and
`beta`, must be exact, marked or have at least that precision. A
lower-precision input throws `std::invalid_argument`
before preparing the output. The provider converts accepted runtime inputs
and coefficients. An owning output takes the operation precision before the
provider writes. Its values are discarded when `beta == 0` and converted
when `beta != 0`, like any other input. A
structural output view cannot change the precision of its tensor, so it must
already have the operation precision. This preparation is not undone if the
call then fails; see [tensor precision](../tensor/mpreal.md#operations). Async
calls infer precisions after awaiting input epochs.

Direct and looped strategies forward runtime precision to each nested GEMM,
including every loop slice's beta update. With `UNI20_BACKEND_BLAS=ON`,
[packed GEMM](#packed-gemm) does the same. On the host, ordinary finite
`mpreal` matrices use the same in-place product as [GEMM](mplapack_mpfr.md),
including inputs marked with `assume_exact`. This also applies to regular
batches and to individual products of block contractions. Each accumulator
uses the operation precision. A fused multiply-add can change the last bits
compared with MPLAPACK. Explicit BLAS strategies still request the provider,
as does the default for supported finite `complex<mpreal>` layouts.

The CPU reference backend supports finite and exact
products independently of MPLAPACK, including crossed axes and compressed
diagonal inputs. In finite mode it rounds each participating input, coefficient
and old output value to the operation precision before multiplying and
accumulating. Zero `beta` leaves old output values unread. With `beta == 1`,
the kernel adds the converted old output directly, including for diagonal
inputs. Zero `alpha` or an empty contracted extent requires only the output
scaling. Exact mode retains ordinary scalar arithmetic. Direct addition
requires an exact one in this mode because multiplying by an approximate
one gives an approximate result.

## Dispatch Boundary

`contract_op<LhsRank, RhsRank, ContractedRank>` carries normalized
`ContractionAxes`. Tensor storage policy remains visible while the front end
selects a backend. The synchronous overload obtains descriptors with
`mdspec_of()`. For fixed-precision results it dispatches the following call.

```cpp
dispatch_kernel(
    selector,
    operation,
    output_mdspec,
    alpha,
    lhs_mdspec,
    rhs_mdspec,
    beta);
```

For a runtime-precision result, dispatch appends the operation `Precision`
after `beta`. The async overload awaits the operands and coefficients, then
uses the synchronous path for runtime precision and `co_dispatch_kernel`
for fixed precision.

The dispatcher does not acquire data handles. The selected backend acquires
the execution-domain read and write leases and calls an ordinary resolved-view
implementation. No operation-tag redispatch occurs after acquisition.

`CpuReferenceBackend` accepts host-readable inputs and a host-writable output
when the acquired mdspan reference types support the required scalar
conversion, multiplication, accumulation, and assignment expressions. Every
element is evaluated through its accessor. Consequently conjugating and other
compatible semantic accessors are preserved. When two matrices contract
over one axis, the [CPU kernel](../../src/uni20/linalg/cpu/contract.hpp)
can read a generalized diagonal directly from its stored components.

`DirectGemmContractionBackend` builds joint M, N, and K stride groups from
normalized mdspec mappings. When each group collapses to at most one dimension,
it projects the operands to rank-two `layout_stride` mdspecs without copying
or acquiring their handles. The projection retains each descriptor and accessor.
The selected GEMM backend owns acquisition and provider lowering.

For native host BLAS scalars the default strategy tries BLAS, then
[layout repair](../architecture/kernel_dispatch.md#host-matrix-layout-repair),
then the CPU reference GEMM. The same cost threshold as standalone GEMM
applies to copies for unsupported strides or conjugation without transpose.
An extent-one axis never blocks group merging because its reported stride is
unobservable; the merged group retains the non-singleton axis's strides.
Nonmergeable groups cleanly fall through to the next contraction backend.

`LoopedGemmContractionBackend` projects one M group and one N group to matrix
dimensions. It chooses the largest eligible matrix area, breaking ties in
favor of fewer batch submissions. The remaining free indices form a single
`gemm_batch_op` when their output, left and right strides admit a common
linearization. Otherwise each tuple of the remaining outer indices identifies
one regular batch. The contracted dimensions must merge to a
single K group. Each product writes a disjoint slice with the original
`beta`, even when the output matrices interleave in memory. A zero input
batch stride reuses that matrix in every product.

For serial batches of immediate host complex fp32 or fp64 matrices, a BLAS
call per product can cost more than the arithmetic. If all three layouts fit BLAS
and either input needs conjugation without transpose, the default looped
selector uses indexed CPU GEMM below square order 4 with native `R`, or
below order 5 when a copy would be needed. For a rectangular product it
compares `M * N * (K + 2)` with the same expression for the crossover
square. The extra two terms per output element account for work outside
the reduction. The comparison is per slice, even when many slices share
a batch. The cutoffs come from batches of 64 products on one thread with
OpenBLAS 0.3.26.

A conjugate transpose that BLAS can express with `C` stays eligible at
every size. Provider-only requests retain their selected backends.

For immediate host BLAS operands of real or complex fp32, fp64 or binary128,
the planner's unique output mapping establishes independence across all outer
tuples. Let `P` count all products, including the entries of each regular
batch. When `P > 1` and `P * M * N * K` reaches the scheduling threshold,
the selected BLAS kernel divides the products into balanced contiguous ranges.
The threshold is 16,777,216 for fp32 and fp64 and 32,768 for binary128.
This includes products that require layout repair. For example, eight
batches of eight binary128 products of shape 8 × 8 × 8 reach the threshold
together even though each batch alone contains only 4,096 multiply-adds.
The number of ranges is bounded by the available concurrency and, for
layout repair, the number of scratch sets that fit the budget. Two or more
ranges run as one isolated scheduler batch. Native general-stride BLIS
uses the same rule. Parallel traversal varies free indices with smaller
output strides first to group nearby writes, giving priority to indices
that keep a staged input fixed. A large product can itself use tiles when
there are fewer ranges than participants, including when the scratch limit
leaves only one range.

Binary80 and finite MPFR/MPC apply the
[extended GEMM threshold](mdspan_dispatch.md#single-products-and-scheduled-batches)
to each regular batch independently. A product that reaches GEMM through
the packed contraction strategy uses the same single-product tiling rule.

With one participant, no scheduler, or less work, the backend keeps the
regular batch order and the existing [uniform GEMM batch](mdspan_dispatch.md#uniform-gemm-batches)
provider choices. A conventional BLAS batch that already meets the threshold still
[warns once per process](../async/schedulers.md#lightweight-task-batches)
when run without a scheduler.

For example, the column-major HOTRG contraction `ursbk,sbqd -> urkqd`
batches over `k`, shares the right operand, and retains `(u,r)` and `(q,d)`
as the matrix dimensions. BlockTensor contractions can use this lowering
within each dense sector contribution. The symmetry worklist still determines
which block keys contract and which output block receives each contribution.

Immediate mdspans advance through their accessor offset policy. Deferred
descriptors use `offset_by` to preserve storage identity for acquisition.
For immediate BLAS operands the looped backend reuses the matrix layout
across outer tuples and binds each tuple's own data handles. A portable
host BLAS batch also lowers its immediate operands once. Deferred access
guards can expose different mappings and still acquire each slice separately.

Both GEMM planners currently require each projected rank-two operand to have
strictly positive strides. The selected GEMM backend checks the resulting row and column strides. Negative strides need
origin rebasing, while a zero stride ordinarily denotes a broadcast dimension.
A zero-sized `layout_right` input can also report zero for a surviving outer
stride. Consequently a mathematically valid `K == 0` contraction may decline
during projection rather than reaching a GEMM backend. The current host backend
list then falls through to `CpuReferenceBackend`, which applies `C = beta*C`
without reading either input. Native BLIS GEMM accepts independent forward strides on
all three matrices. Conventional BLAS needs a unit-stride axis on each matrix.
When a batch index occupies that axis, the default host looped selector tries
[layout repair](../architecture/kernel_dispatch.md#host-matrix-layout-repair)
before indexed GEMM. Only matrices with unsupported strides or
transforms use compact scratch. Each range reuses its scratch and gathers an input again
only when the matrix origin changes. Parallel ranges visit products sharing
a staged input consecutively. A staged output needs a gather only when beta
is nonzero.

In `CpuReferenceBackend`, `alpha == 0` avoids input element reads and
`beta == 0` avoids reading output elements. Empty contracted extents therefore
produce the correctly scaled zero product without accessing the inputs. A
retained GEMM selector may handle this through its reference GEMM backend; a
provider-only direct backend can instead decline to the outer contraction
fallback.

## Execution Strategies

The mathematical operation and its axis descriptor do not select one physical
algorithm. Backends may implement the following hierarchy:

| Strategy | Intended role | Status |
|---|---|---|
| Generic indexed loop | Correctness path for arbitrary mappings and compatible accessors. | Implemented by `CpuReferenceBackend`. |
| Stride-grouped reference loop | Reduce mapping arithmetic for default-accessor strided views using merged M/N/K groups. | Existing historical code; not yet integrated into dispatch. |
| Direct GEMM | Collapse M, N, and K groups and dispatch one rank-two GEMM through the storage-selected execution backends. | Implemented by `DirectGemmContractionBackend`. |
| Looped GEMM | Batch disjoint rank-two products over residual free indices. | Implemented by `LoopedGemmContractionBackend` for jointly mergeable K. |
| CUDA reference | One thread per output element sums products along the paired axes. | Handles signed affine strides, buffer offsets and conjugated inputs on one device. |
| cuTENSOR | Contract directly from CUDA operand strides and paired mode labels. | Available with `UNI20_BACKEND_CUTENSOR=ON`. |
| Pack-GEMM-unpack | Materialize favorable grouped layouts when packing cost is justified. | Implemented by [packed GEMM](#packed-gemm) with host BLAS or cuBLAS. |

Direct GEMM, looped GEMM, and packing are backend lowerings of `contract_op`; the Tensor
front end must not replace the semantic operation with transpose/reshape/GEMM.
This leaves storage placement, provider capabilities, future automatic
differentiation, and block-sparse scheduling above the correct abstraction.

Direct, looped, and packed implementations are ordinary backends that only
implement `contract_op`. They form an operation-specific selector axis rather
than permanent entries in every storage policy's general backend list.
`backend_selector_default<contract_op<...>, StoragePolicy>` installs the direct
and looped backends with the storage selector for nested GEMM and GEMM-batch dispatch,
then appends the original storage-selector entries as outer contraction
fallbacks. With `UNI20_BACKEND_BLAS=ON`, a host selector containing
`BlasBackend` tries packed GEMM immediately before the CPU reference
contraction. The default CUDA selector tries direct cuBLAS GEMM,
cuTENSOR contraction, looped cuBLAS GEMM, packed cuBLAS, then CUDA reference
contraction. cuTENSOR applies conjugation independently to either input.
The selector includes packed cuBLAS whenever cuBLAS is configured. With
cuTENSOR enabled, it tries packing only if at least one input is conjugated.
Each optional provider enters the selector when configured. The reference
kernel handles nonadjacent contracted axes directly on the input device.

When one operand is a packed CUDA diagonal matrix and one axis is paired,
the [CUDA reference kernel](../../src/uni20/linalg/backends/cuda/contract.hpp)
uses the free diagonal coordinate to select one component and one entry of
the other operand. That operand can have any positive rank and affine strides.
For rectangular diagonals, coordinates beyond the stored components contribute
only `beta * output`. The kernel accepts matching single or double precision
real or complex operands and real factors on complex values of matching precision.
It acquires the rank-one component buffer directly on the operation stream.

Pairing one axis of two packed CUDA diagonal matrices gives an ordinary matrix. A product
term exists only at equal output coordinates within both component ranges.
The kernel writes every other entry as zero when `beta` is zero and otherwise
scales the previous entry by `beta`. It honors conjugation of either diagonal
without expanding the inputs.

With no paired axes, each packed diagonal matrix contributes two output
coordinates. The kernel checks equality within each pair before reading its
component. Off-diagonal entries receive only the `beta` term. With both
axes paired, the reference kernel reduces one component vector against
the other operand's diagonal. Its stride is the sum of the two paired
strides for an affine operand, or one for another packed diagonal.
These operations use the same scalar combinations as row and column
scaling. CUDA contraction requires packed diagonals to have rank two.

For a native [cuTENSOR contraction](../backends/cuda/cutensor.md#operands-and-dispatch),
both inputs and the output must start at 16-byte aligned addresses after
applying block and view offsets and any rank-zero mapping origin.
Otherwise the backend returns `KernelAttempt::unsupported_alignment`
before planning or submission ([#430](https://github.com/Uni20-dev/uni20/pull/430)).
The default selector tries the next CUDA backend. An explicit
`CutensorBackend{}` selects only cuTENSOR.

### Packed GEMM

Host packing requires `UNI20_BACKEND_BLAS=ON`. With that switch enabled,
`PackedGemmContractionBackend<BlasBackend>` accepts `float`, `double` and
`complex<double>`, plus real and complex binary80, binary128 and finite
MPFR/MPC when the corresponding MPLAPACK GEMM adapter is available.
Packed cuBLAS accepts `double` and `complex<double>`. It also accepts
`complex<float>` when at least one input is conjugated, whether or not
cuTENSOR is enabled.

When crossed contracted axes prevent a single K axis, `CpuTilingBackend`
reads ordinary finite real `mpreal` arrays at their original strides.
It partitions the output at the [extended GEMM threshold](mdspan_dispatch.md#single-products-and-scheduled-batches).
Each worker evaluates complete dot products in reference order with the
caller's MPFR exponent range. This path needs no permutation buffers.
Custom accessors retain their existing provider or reference paths.

With `UNI20_BACKEND_BLAS=OFF`, configured binary80 and MPFR/MPC GEMM
adapters remain available to the direct and looped strategies. The CPU
reference handles layouts left over after the in-place real product.

The planner tries the free-axis orders of the destination and the corresponding
input, and the paired contracted-axis orders of both inputs. It chooses the
plan with the fewest temporary elements and prefers a direct output on ties.
Each directly addressable operand keeps its storage. The others use ordinary
permutation copy dispatch. Identical input descriptors with matching strides,
extents, accessor semantics and packed order share one buffer. A conjugating
input is packed with its conjugation applied. A strided destination that GEMM
can address receives the product directly. Otherwise GEMM overwrites a temporary
and a copy or scaled permutation applies the requested update to the output.
With zero beta the operation never reads the old destination. For nonzero
beta the default host path accumulates temporary outputs smaller than 256 KiB
on the calling thread. This avoids scheduling a separate batch of tiles for
each small block. An explicit transform selector override still takes priority.

MPFR/MPC input copies preserve each element's own precision, including exact
rationals and mixtures of stored precisions. The provider converts the values
for GEMM at the operation precision. When scattering a temporary result with
nonzero beta, the update converts beta and the old output to that same
precision. If the converted beta is one, the scatter adds the converted
old output directly. Exact operations bypass this strategy.

Packing normally requires at least **256 scalar multiply-accumulates** and
**four per temporary element**. These bounds come from measurements on
Ryzen/OpenBLAS, AOCL and a GV100. The smallest measured real Gram on Ryzen
needed 256 products and 64 temporary elements.

For host BLAS with `float` or `double`, the planner waives both bounds when
the paired contracted axes form more than one joint K stride group. Neither
a single projection nor batching over free axes can represent this reduction.
On the [XY ring contractions](https://github.com/Uni20-dev/uni20/issues/392),
packing these blocks beats indexed reduction even at low work per temporary
element. A jointly mergeable K retains both bounds for these types.

Host binary80, binary128 and MPFR/MPC skip both work thresholds. The native
measurements do not cover their arithmetic costs. Direct and looped strategies
still have priority.

The default inclusive scratch cap is **256 MiB per call**. It covers
all distinct packed inputs and any packed output. A plan above the limit
returns `scratch_limit_exceeded` before issuing a copy, so the next backend
can handle the original request. CUDA scratch uses the destination's device
resources and its buffers track the final readers and writers.

For MPFR/MPC the planner charges the scalar objects and the significand
storage of each component, rounded up to whole GMP limbs. Copied exact
components count the limbs of the numerator and denominator. Input packs use
the stored precisions, and output packs use the operation precision. The
planner checks each candidate before choosing the one with the fewest
temporary elements that fits. The cap covers these contraction buffers.
Allocator overhead and any private GEMM provider workspace are separate.

To change the cap on one host call while retaining the default priorities:

```cpp
auto operation = contract_op<6, 6, 4>{axes};
auto selector = select_backend(operation, output, lhs, rhs);
std::get<PackedGemmContractionBackend<BlasBackend>>(selector.entries).max_scratch_bytes = 64 * 1024 * 1024;
contract(selector, output, alpha, lhs, rhs, axes, beta);
```

Concurrent calls have independent caps. Chunking, coordinated scratch budgets
and provider-specific crossovers are tracked in [#304](https://github.com/Uni20-dev/uni20/issues/304).

### Grouped host block products

A synchronous [BlockTensor contraction](../symmetry/block_tensor_prototype.md#morphism-operations)
can [share packed inputs](https://github.com/Uni20-dev/uni20/pull/439)
across its worklist. This optimization requires at least two products,
multiple contracted dense axes and a split reduction. It supports the
fixed scalar types of [packed host GEMM](#packed-gemm). MPFR/MPC blocks
use per-product dispatch with the operation precision. The planner chooses
one order for each of M, N and K from the strides of participating blocks.
Each input block keeps its own extents and strides. A block that BLAS
can read in that order stays in place.
The planner checks every projection and the scratch budget before any group
runs. A user contraction selector override, unsupported descriptor or declined
plan retains ordinary per-product dispatch.

An input that needs packing is copied once per operand ordinal when the
working set fits. A single-use block only needs local space. The 256 MiB cap
includes shared packs and all simultaneously active group workspaces. When
space is tight, the planner reserves local space and retains the blocks with
the most reads first. Equal counts keep ordinal order within each operand.
An uncached block may then be packed again. Scratch expires at the end of
the contraction.

Each output group accumulates in worklist order with GEMM beta zero for the
first product and one thereafter. A directly representable output block
receives the products in place. An interleaved block uses a compact workspace
and a single permutation copy back to canonical storage. Scheduler-backed
storage finishes the isolated packing batch before distributing independent
groups over disjoint workspaces. A fixed configuration retains a deterministic
reduction order. Accumulating inside BLAS can round differently from adding
each temporary product in a separate pass.

### CUDA block products by coupled charge

A local BlockTensor worklist can use one ordinary cuBLAS GEMM per coupled
charge. The planner visits the bound products in stable result order.
It adds the charges on the contracted prefix of the right codomain, including
fixed factors and duals. Within each charge it assigns rows, columns and
inner slices by the **full** left-open, right-open and contracted coordinate
tuples respectively. Repeated charges keep distinct slices. Coordinate-only
factors select slices without adding a dense axis.

The planner runs on each call, before acquiring an execution stream. It
requires unique fusion, bosonic braiding, a contracted block coordinate,
one CUDA resource set, forward strided blocks and one common cuBLAS scalar
type. Raw CUDA views and conjugated inputs are supported. A user contraction
selector takes precedence. Before any budget splits, combining products by
charge must save at least 64 products relative to the bound worklist, and
the sum of `M*N*K` over charges must be at most 1.25 times the corresponding
sum over the original block products. A single block, a short list, strongly
sparse inputs and dimensions outside the cuBLAS integer range retain
ordinary dispatch.

Charges are grouped in first-encounter order under the
[CUDA matrix budget](../backends/cuda/runtime.md#block-contraction-packing).
When a charge exceeds the budget, the planner cuts the longer of M and N
at the block boundary nearest its midpoint, using the other axis if needed.
It repeats until each piece fits. Each piece keeps the full K range, so
one GEMM computes every contribution to each of its output blocks. A row
cut repacks B for both pieces and a column cut repacks A. If even a single
bound row and column slice cannot fit together with their inputs, all
outputs of that charge use ordinary dispatch. Other charges keep their plans.

Each group uses one [segmented copy](../backends/cuda/segmented_strided_elementwise.md#implemented-copy)
to pack its inputs and a second copy to scatter only bound outputs through
their actual layouts. Packing treats absent blocks as numerical zeros, so
an infinity or NaN can propagate to other result blocks of the same charge
through products that ordinary dispatch omits. The owner, allowed keys and
placement stay unchanged. Matrix scratch is reused in stream order, with
one completion for the packed work. A fixed configuration uses a fixed
inner order. A single GEMM can round differently from accumulating separate
products.

### Backend selection

An ordered contraction list initially provides priority-based runtime selection
through clean decline. A later cost-based selector may itself be a contraction
backend: it prepares each viable strategy without submitting work, compares
their runtime costs, and executes exactly one prepared plan. This does not
change the user override contract. A
`backend_selector_override<contract_op<...>, StoragePolicy>` specialization
replaces the complete Uni20 contraction list, for example to disable one
strategy as a temporary workaround.

## Forward Work

The next operation-level additions are:

1. A replaceable-output overwrite operation distinct from fixed-output
   contraction.
2. Residual-K accumulation across multiple contracted stride groups.
3. Submit compatible products from distinct BlockTensor worklist entries
   in one provider batch. The [grouped host path](#grouped-host-block-products)
   shares packing and issues one GEMM per product.
