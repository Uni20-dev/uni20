# cuTensorNet decomposition dispatch

`decomposition.hpp` implements the cuTensorNet adapters for reduced matrix
SVD and QR and for decompositions across two groups of tensor axes. It maps
the input strides and ordered axes to provider modes and submits the operation
through the input device's cuTensorNet handle pool.

For driver selection, factor layout and Uni20 truncation statistics, see the
[CUDA decomposition guide](../../../../../docs/backends/cuda/cutensornet.md).
