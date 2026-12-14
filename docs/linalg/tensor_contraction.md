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
Less obvious overlapping storage is a caller precondition.

Contraction is bilinear. It does not implicitly conjugate either input. A
caller requests conjugated values through an accessor-bearing view such as
`uni20::conj(lhs)`. Contracting all axes returns a rank-zero tensor but remains
distinct from the conjugate-linear-left `inner_product` operation. Contracting
no axes produces an outer product.

The fixed output determines the arithmetic scalar type. The reference backend
accepts inputs convertible to that type and evaluates their elements through
their accessors. Provider backends may require identical scalar types; a mixed
`float`/`double` contraction into `double` uses reference arithmetic without
implicitly allocating converted input tensors. This fixed-output API does not
infer an output type. The allocating BlockTensor API selects its result scalar
from the input scalar product type.

Both synchronous and async overloads accept an optional trailing `Precision`,
with the same runtime rules as `gemm`. Fixed results use their type's native
precision, independently of input types. For runtime results without an override,
the precisions of the inputs select the operation precision, including that of
the output when `beta != 0`.
Exact tensors are neutral; different finite precisions require an explicit
override. A fixed result type requires its native precision. Runtime inputs and
coefficients are converted inside the selected provider. An owning output takes
the operation precision before the provider writes: its values are discarded
when `beta == 0` and converted when `beta != 0`, like any other input. A
structural output view cannot change the precision of its tensor, so it must
already have the operation precision. This preparation is not undone if the
call then fails; see [tensor precision](../tensor/mpreal.md#operations). Async
calls infer precisions after awaiting input epochs.

Direct and looped GEMM strategies forward runtime precision to every nested
GEMM, including every loop slice's beta update. MPLAPACK MPFR therefore handles
finite `mpreal` and `complex<mpreal>` contractions whenever the layout admits
one of these plans. Exact runtime arithmetic can use CPU reference GEMM or the
general CPU contraction. The CPU reference backend declines finite runtime
precision before mutation: ordinary value arithmetic cannot enforce a requested
precision on mixed stored values. Finite MPFR layouts that neither GEMM strategy
can lower require a further precision-aware backend; they do not silently run
the unconverted reference loop.

## Dispatch Boundary

`contract_op<LhsRank, RhsRank, ContractedRank>` carries normalized
`ContractionAxes`. Tensor storage policy remains visible while the front end
selects a backend. It then materializes each fixed operand exactly once through
`mdspec_of()` and dispatches:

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

The dispatcher does not acquire data handles. The selected backend acquires
the execution-domain read and write leases and calls an ordinary resolved-view
implementation. No operation-tag redispatch occurs after acquisition.

`CpuReferenceBackend` accepts host-readable inputs and a host-writable output
when the acquired mdspan reference types support the required scalar
conversion, multiplication, accumulation, and assignment expressions. Every
element is evaluated through its accessor. Consequently conjugating and other
compatible semantic accessors are preserved.

`DirectGemmContractionBackend` implements the first direct no-copy lowering. It
builds joint M, N, and K stride groups from normalized mdspec mappings. When
each group collapses to at most one dimension, it projects the operands to
rank-two `layout_stride` mdspecs without acquiring their handles and dispatches
`gemm_op` through the execution selector retained by the backend. The selected
GEMM backend therefore owns host or CUDA acquisition and provider lowering.
The projection retains each descriptor, accessor, and mapping, so default and
representable conjugating accessors use the same validation as direct GEMM.
An extent-one axis never blocks group merging because its reported stride is
unobservable; the merged group retains the non-singleton axis's strides.
Nonmergeable groups cleanly fall through to the next contraction backend.

`LoopedGemmContractionBackend` projects one M group and one N group to matrix
dimensions. It chooses the largest eligible matrix area, breaking ties in
favor of fewer batch submissions. The remaining free indices form a single
`gemm_batch_op` when their output, left and right strides admit a common
linearization. Otherwise the backend submits a regular batch for each tuple
of the remaining outer indices. The contracted dimensions must merge to a
single K group. Each product writes a disjoint slice with the original
`beta`, even when the output matrices interleave in memory. A zero input
batch stride reuses that matrix in every product.

For example, the column-major HOTRG contraction `ursbk,sbqd -> urkqd`
batches over `k`, shares the right operand, and retains `(u,r)` and `(q,d)`
as the matrix dimensions. BlockTensor contractions can use this lowering
within each dense sector contribution. The symmetry worklist still determines
which block keys contract and which output block receives each contribution.

Immediate mdspans advance through their accessor offset policy. Deferred
descriptors use `offset_by` to preserve storage identity for acquisition.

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
on each projected product before indexed GEMM. Only the matrices that BLAS
cannot address use compact scratch. A staged output needs a gather only
when beta is nonzero.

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
| Pack-GEMM-unpack | Materialize favorable grouped layouts when packing cost is justified. | Implemented by `PackedGemmContractionBackend` for float, double and complex double with BLAS, and double and complex double with cuBLAS. |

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
fallbacks. A host selector containing BLAS tries packed BLAS immediately before
the CPU reference contraction. The default CUDA order is direct cuBLAS GEMM,
cuTENSOR contraction, looped cuBLAS GEMM, then CUDA reference contraction.
When cuBLAS is enabled and cuTENSOR is absent, packed cuBLAS precedes CUDA reference.
Each optional provider enters the selector when configured. The reference
kernel handles nonadjacent contracted axes directly on the input device.
An explicit `CutensorBackend{}` selects only cuTENSOR. See the
[CUDA contraction backend](../backends/cuda/cutensor.md) for eligibility,
plan reuse, and the benchmark that exercises these choices.

### Packed GEMM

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

Packing normally requires at least **256 scalar multiply-accumulates** and
**four per temporary element**. These bounds come from measurements on
Ryzen/OpenBLAS, AOCL and a GV100. The smallest measured real Gram on Ryzen
needed 256 products and 64 temporary elements.

For host BLAS with `float` or `double`, the planner waives both bounds when
the paired contracted axes form more than one joint K stride group. Neither
a single projection nor batching over free axes can represent this reduction.
On the [XY ring contractions](https://github.com/Uni20-dev/uni20/issues/392),
packing these blocks beats indexed reduction even at low work per temporary
element. A jointly mergeable K retains both bounds.

The default inclusive scratch cap is **256 MiB per call**. It covers
all distinct packed inputs and any packed output. A plan above the limit
returns `scratch_limit_exceeded` before issuing a copy, so the next backend
can handle the original request. CUDA scratch uses the destination's device
resources and its buffers track the final readers and writers.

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

A synchronous block contraction can reuse layout repair across the products
in its worklist. The default host BLAS path checks for multiple contracted
dense axes with a split reduction. It chooses one order for each of M, N and
K from the strides of participating blocks. Each input block keeps its own
extents and strides. A block that BLAS can read in that order stays in place.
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
3. Batch compatible contributions across distinct BlockTensor worklist entries.
