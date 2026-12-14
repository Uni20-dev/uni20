# CUDA Backend Documentation

CUDA tensors support direct and asynchronous operations. The
[operation tables](../../tensor/operations.md) give the supported forms for
copies, elementwise arithmetic, reductions, contractions and dense solvers.
CUDA kernels share per-device streams and completion tracking with cuBLAS,
cuSOLVER, cuTENSOR and cuTensorNet.

For asynchronous CUDA work, install a
[unified host and device scheduler](../../async/schedulers.md#choosing-a-scheduler).
Tensor placement alone does not install one.

## Start Here

- [Getting Started](../../getting_started.md#cuda-configuration-and-runtime-initialization)
  shows CUDA configuration, process-wide initialization, and ordinary CUDA
  Tensor construction.
- [CUDA Buffers](buffers.md) introduces the implemented low-level allocation
  and stream-synchronized access API for kernel and provider authors.
- [Runtime Model](runtime.md) explains device selection, stream ownership,
  completion tokens, and structured errors.
- [Deployment Environment](../../architecture/deployment_environment.md)
  explains the multi-GPU, MPI, accelerator-generation, and host-architecture
  constraints behind the CUDA runtime design.
- [CUDA hello-world example](../../../examples/cuda/) reports the configured
  runtime and exercises the stream/completion foundation.

## Detailed Reference

- [Complex arithmetic semantics](kernel_dispatch.md#complex-arithmetic-semantics) explains which backend to select for infinity recovery.
- [cuTENSOR](cutensor.md) covers dense contraction, tensor-valued sums, arithmetic permutations, plan reuse, and contraction benchmarks.
- [cuTensorNet handles](cutensornet.md) explains owner threads, acquisition and shutdown.
- [CUDA Buffer Completion Lowering](epoch_design_draft.md) defines the exact
  access, completion-ledger, lifetime, and failure contract.
- [Memory Allocation](memory_allocation.md) records the current allocator path
  and future allocation-policy work.

## Active Design

- [CUDA Kernel Dispatch and Device Scheduling](kernel_dispatch.md)
- [Segmented Strided Elementwise Execution](segmented_strided_elementwise.md)
- [Runtime Resolution](runtime_resolution.md)
- [cuSOLVER Architecture](cusolver.md)

## Background

- [Backend Library Compatibility](libraries.md) records provider/version
  constraints.
- [GPU Landscape](landscape.md) surveys tensor-network GPU libraries and
  implementation choices.

## Source Navigation

- [CUDA runtime foundation](../../../src/uni20/backend/cuda/)
- [cuBLAS provider infrastructure](../../../src/uni20/backend/cublas/)
- [Provider-ready cuBLAS operations](../../../src/uni20/linalg/cublas/)
- [cuBLAS operation-tag backend](../../../src/uni20/linalg/backends/cublas/)
- [CUDA task schedulers](../../../src/uni20/async/)
- [cuSOLVER handle pools and error handling](../../../src/uni20/backend/cusolver/)
- [cuSOLVER operation-tag backend](../../../src/uni20/linalg/backends/cusolver/)
- [cuTENSOR dispatch](../../../src/uni20/linalg/backends/cutensor/)
- [cuTensorNet decomposition dispatch](../../../src/uni20/linalg/backends/cutensornet/)
