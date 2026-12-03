# cuTENSOR dispatch

`contract.hpp` maps paired tensor axes to native contraction modes.
`reduction.hpp` maps the surviving axes of a sum to its output modes.
Both use the original CUDA buffer offsets and strides. Their task adapters
acquire a stream asynchronously and order operand and workspace accesses.
The [provider](../../../backend/cutensor/) owns the per-device handle and
prepares both kinds of plans.

For scalar eligibility, summation precision and the default selectors, see
the [cuTENSOR guide](../../../../../docs/backends/cuda/cutensor.md).
