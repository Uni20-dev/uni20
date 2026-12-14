# cuTENSOR dispatch

`contract.hpp` maps paired tensor axes to native contraction modes.
`reduction.hpp` maps the surviving axes of a sum to its output modes.
`transform.hpp` maps scaled overwrites and weighted updates across axis orders for real and complex tensors with matching coefficient types.
All three use the original CUDA buffer offsets and strides. The contraction and sum task adapters
acquire a stream asynchronously and order operand and workspace accesses.

Native contractions and reductions decline with `unsupported_alignment` if
any operand address, including the view offset, falls short of 16-byte
alignment. A partial sum that drops only singleton axes uses a device copy
and skips this check. Arithmetic permutations have a separate path.

The [provider](../../../backend/cutensor/) owns the per-device handle and
prepares the native plans.

For scalar eligibility, summation precision and the default selectors, see
the [cuTENSOR guide](../../../../../docs/backends/cuda/cutensor.md).
