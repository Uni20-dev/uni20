# cuTENSOR contraction dispatch

`contract.hpp` lowers normalized CUDA buffer descriptors and paired axes
into a native contraction. It orders stream accesses to the input, output
and workspace. `contract_task.hpp` provides coroutine stream admission for
the same operation. Native plan creation belongs to the
[cuTENSOR provider](../../../backend/cutensor/).

The [CUDA contraction guide](../../../../../docs/backends/cuda/cutensor.md)
specifies scalar eligibility, cache matching and the default selector order.
