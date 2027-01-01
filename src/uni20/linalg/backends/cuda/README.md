# CUDA linalg kernels

This directory contains generic CUDA runtime implementations of linalg
operation tags. `CudaReferenceBackend` follows provider backends such as cuBLAS
in `CudaStorage`'s ordered selector and handles operations that do not require a
provider library.

`gemm.hpp` and `gemm.cu` implement fixed-output GEMM and overwrite
matrix products over same-device affine views. The reference kernel accepts
signed strides and lowers conjugation independently on either input. It uses
the existing fill and in-place scale kernels for products with zero inner
dimension or zero `alpha`. The async adapters await stream admission for
allocation and execution. See the [GEMM dispatch contract](../../../../../docs/backends/cuda/kernel_dispatch.md#gemm-provider-coverage).

`contract.cu` implements signed-stride pairwise contraction and GEMV.
`matrix.cu` implements structured matrix fills and column scaling, and
`reduction.cu` implements the four matrix norms. See the
[reference operation coverage](../../../../../docs/backends/cuda/kernel_dispatch.md#reference-contraction-and-matrix-operations).

`tiled_permutation.hpp` and `tiled_permutation.cu` implement
`CudaTilingBackend` for same-device raw copies and weighted permutations.
They share the host tiled backend's signed-stride axis selection. The CUDA
kernel stages the widest mismatched input in a padded shared-memory tile.
The same tile loop runs registered unary and binary arithmetic and three-input
multiply-add on forward affine views. A shared fastest axis uses linear traversal.
It preserves object representations for a copy and uses the same stream and
buffer completion ledger as the reference backend.

[`SegmentedCopy`](../../../../../docs/backends/cuda/segmented_strided_elementwise.md#implemented-copy)
copies a list of same-device strided views with a single kernel launch.
It records one completion for all participating logical buffers and supports
different shapes and ranks across the list.

The reference `copy_op` implementation keeps runtime-copy fast paths for compatible raw
contiguous mappings. Other same-device positive-strided mappings, including
padding and differing physical order, use the reference backend's elementwise
CUDA kernel. An identity copy moves each element as unsigned words of its
alignment, so every trivially copyable element is supported: elements of up to
four words through fixed-width kernels, wider ones through a loop over their
words. Conjugating copies use typed `uni20::cfloat` and `uni20::cdouble`
kernels. `CudaStorage` holds only trivially copyable elements, so any other
element type is rejected when the tensor type is formed.

The reference copy declines host-device copies whose operands do not share one
contiguous element order, and strided copies between devices. Two staging
backends in `copy_staging.hpp` follow it and complete those copies by
dispatching each step through a selector they hold:

- `CudaHostStagingBackend` moves one contiguous range: the host operand's order
  when it is contiguous, otherwise the device operand's, otherwise column-major.
  The `HostStorage` copy selector packs or unpacks the host side and the
  `CudaStorage` copy selector changes the device side's layout.
  `cuda_host_transfer_selector()` places it after `CudaReferenceBackend` for
  every copy between host and CUDA storage.
- `CudaPeerStagingBackend` peer-copies the source's storage range into a
  staging buffer on the destination device, then copies from that buffer there.
  `backend_selector_default<copy_op, CudaStorage>` appends it to the storage
  selector, which it retains for its steps.

`staging_backends.hpp` declares both backend values without the copy
implementation, so `cuda_storage.hpp` can name the peer stager in its copy
default.

`elementwise_plan.hpp` lowers the same backend-neutral affine plan used by the
CPU executor to a device POD, preferring 32-bit logical indices and offsets when
every reachable offset fits and using a 64-bit payload otherwise. One launch
covers at most eight compact dimensions; outer dimensions beyond eight become
one launch per outer index. The compiled executor is arity-generic and
separates overwrite operations, which do not read the output, from update
operations, which do.

`reductions.hpp` and `reduction.cu` give `CudaReferenceBackend` full
inner-product and Euclidean-norm reductions to a host scalar for `float`,
`double`, `uni20::cfloat` and `uni20::cdouble`. They follow `CublasBackend` in
the selector and take what it declines: non-contiguous operands, operands whose
layouts differ, and element counts beyond cuBLAS's `int` range. The shared
elementwise plan supplies each element's offsets, with host-loop slices beyond
eight compact dimensions. Each launch writes one partial per block and a single
block combines the partials in index order. The grid depends only on the element
count, so results are bitwise reproducible for the same input, shape and kind of
device. Products and squares accumulate in `double`; the norm keeps the
reference BLAS `dnrm2` small, medium and large sums of squares, so no square
overflows or underflows.

Full tensor-valued `sum`, `norm`, and `inner_product` use the same block partials.
The final block writes the scalar on the input device. An empty input gives zero
and a rank-zero input contributes its one value. A rank-zero sum copies the
scalar bit for bit, using the destination view's logical origin. Async
device-result reductions acquire the execution stream through the scheduler.
This includes copying the input when the reduction axis list is empty and
filling each surviving slice with zero when a reduced extent is zero.
An empty output needs no stream.

For a partial `sum(input, axes...)`, one block computes each output element
directly on the device. Threads traverse the reduced axes in a fixed order and
combine component-wise Neumaier sums in `double` through a fixed tree. The
kernel uses the strides of both views, including padded or permuted layouts
and synthetic diagonals. It needs no intermediate tensor or device workspace.

The same planner drives full `sum_host` for real and complex elements and
`maximum_host` for real elements. The blocks combine their partials in a fixed
order, and only the final reduction result is copied to host memory. The
largest entry uses signed order and propagates NaNs. Both paths accept the
positive-strided mappings of paired-axis diagonal views. The async sum in
`reduction_task.hpp` awaits the execution stream and uses it for workspace
allocation and the scalar transfer.

Copy is the first one-input overwrite instantiation. `conjugate_inplace_op` is
the first zero-input update instantiation: it reads and writes each output
element through one exclusive CUDA access. Real and integer conjugation succeeds
without acquiring a stream or launching because it is semantically the identity.
Complex conjugation supports persistent `uni20::cfloat` and `uni20::cdouble`
storage through CUDA execution proxies.

`at_precision<S>` uses the elementwise copy plan to convert real and
complex single- and double-precision values, including conjugating views.
A new allocation shares the input's device resources. Matching packed
block layouts use a contiguous plan and publish one completion to the
source and destination partitions.

Same-device copy and registered transforms accept read-only
forward affine inputs with repeated offsets. For example, `repeat_first_axis`
broadcasts a gapped source slice with a zero leading stride while retaining
its physical storage span. A unit-scale assignment uses the same byte-copy
path. The writable mapping must be unique. Active negative strides remain
outside the reference elementwise contract.

The CUDA reference backend explicitly registers stateless unary `negate`,
`square`, and `reciprocal` transforms; stateful `scale<Factor>`; and stateless
binary `add`, `subtract`, `multiply`, and `divide` transforms. Binary operations
carry two independently strided input operands. For real FP32 and FP64,
`relative_inverse_sqrt` also retains a tolerance and reads a second operand
for the reference value, which spectral weighting broadcasts from one entry.
Each registered operation and scalar combination is compiled into the library.
Unregistered callable types decline during the type probe.

`assign_transform(out, linalg::multiply_add{}, x, y, z)` computes
`x * y + z` in one overwrite kernel. The four same-type operands may have
independent forward mappings and descriptor offsets. The three inputs may
share an allocation. Disjoint views into the output allocation share its
exclusive access. FP32, FP64 and their complex types are registered.
The operation has no retained state. The four-operand payload carries up to
eight compact axes per launch, using 32- or 64-bit indices as required;
the existing host slice loop handles additional compact axes.

The kernels publish stream completion through the same buffer ledgers as the
runtime copy path.
Distinct-offset views into one CUDA buffer use a single exclusive access and
rely on the C++ copy precondition that the operands do not destructively
overlap. Nontrivial same-offset transformations decline.

For an empty SVD workspace the CUDA reference backend returns empty reduced factors.
A requested full basis on the nonempty side is the identity, written directly on its device.

For forward affine arithmetic, each input of type `cfloat` or `cdouble` may
use the conjugating wrapper around the CUDA pointer accessor. The compiled
kernel observes each input independently, including repeated views of the
same buffer with different conjugations. Scale, add-scaled and axpby retain
their factors. Stores use the writable CUDA pointer accessor's complex proxy.
Blocked matrix execution uses raw inputs.

## Aliases and allocation access

| Operands | CUDA behavior |
|---|---|
| Repeated inputs with any supported offsets | One shared read guard per distinct input buffer. |
| Input and output in one buffer at different offsets | The caller guarantees disjoint views. Both pointers use the output's single write guard. |
| Nonempty transform with a separate input at the output's offset | Declines before acquiring a stream or buffer access, including unit scale and explicit updates with a separate same-offset input. |
| Exact update of the destination | Use `transform_inplace`. Its function receives the previous destination value through the write guard. |
| Exact identity copy | The reference runtime copy accepts identical contiguous order. Tiled copy also recognizes identical affine offsets at every coordinate. Both return without a transfer. |

A single stream completion is published to the guards used by the arithmetic
launch. Empty operations have no elements to alias and need no device work.

## Non-affine matrix transforms

When a raw input or output uses `layout_blocked<R, C>`, the reference CUDA
backend runs registered stateless unary and binary arithmetic by logical
coordinate. Each operand maps the same row and column independently on the
device. Dense, padded forward-affine and differently blocked operands can
participate. The output must be unique. The compact device payload stores
only scalar mapping parameters. Extents, logical count and reachable offsets
select the 32- or 64-bit representation. The affine-only path retains its
output-primary ordering and coalescing. Other custom mappings require an
explicit compiled lowering.

## Related Documentation

- [Linalg backend source map](../)
- [Complex arithmetic semantics](../../../../../docs/backends/cuda/kernel_dispatch.md#complex-arithmetic-semantics)
- [CUDA backend guide](../../../../../docs/backends/cuda/)
- [Tensor scalar and transfer design](../../../../../docs/tensor/scalar_tensors_and_transfer.md)
