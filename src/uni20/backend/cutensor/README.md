# cuTENSOR provider

`operations.cpp` owns the cuTENSOR handle in each CUDA device's resources.
It translates tensor layouts into native contraction, reduction, scaled permutation and elementwise binary descriptors, obtains a
plan through the handle's cache, and launches that plan on a leased stream.
The [dispatch adapter](../../linalg/backends/cutensor/) owns operand access.
See the [cuTENSOR guide](../../../../docs/backends/cuda/cutensor.md)
for configuration and cache lifetime.
