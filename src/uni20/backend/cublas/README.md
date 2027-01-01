# src/uni20/backend/cublas

This directory contains low-level cuBLAS ownership and checked provider calls.
It sits above the CUDA stream and completion primitives and below linalg Tensor
policy.

## Contents

- `cublas_error.hpp`: structured cuBLAS failures and checked-call helpers.
- `cublas_error_presentation.hpp`: presentation-layer rendering for cuBLAS failures.
- `execution.hpp`: reusable handle slots and dynamic handle-plus-stream leases.
- `task_awaiters.hpp`: non-blocking CUDA-task acquisition of an execution lease.
- `gemm.hpp`: checked column-major `S/D/C/ZGEMM` wrappers.
- `gemm_batch.hpp`, `gemm_batch.cpp` and `gemm_batch_pointers.cu` implement strided
  and pointer-array GEMM on the execution lease's stream.
- `gemm_grouped_batch.hpp` prepares independent mixed-shape groups for the available
  real single- and double-precision grouped routines. Each submission takes
  fresh device pointer arrays in group order on a leased stream.
- `level1.hpp`: checked `S/D/C/Z` dot-product and Euclidean-norm wrappers with
  host scalar results.

## Ownership

An `ExecutionPool` owns expensive cuBLAS handles but does not permanently pair
them with streams. Each operation acquires a handle first, then an actually-idle
stream, and receives one move-only `ExecutionLease`. The handle is conservatively
returned at the submitted stream tail. The stream independently returns to its
pool when its final reference is released and the stream becomes idle.

`cublas::execution_pool(resources)` lazily constructs one pool owned by the CUDA
device resources, defaulting to one handle per stream. An application may call
`cublas::execution_pool(resources, count)` before first provider use to select a
smaller handle count; later configuration must match. Async Tensor matrix products use
`co_await cublas::acquire_execution(pool)` so exhausted resource admission
suspends rather than occupying a scheduler participant. Ordinary
`CublasBackend` calls the blocking `acquire()` path. Checked provider wrappers
consume an already acquired lease and never perform resource admission
themselves.

## Related Documentation

- [Backend source layer](../)
- [CUDA runtime foundation](../../../../docs/backends/cuda/runtime.md)
- [CUDA kernel dispatch and provider scheduling](../../../../docs/backends/cuda/kernel_dispatch.md)
- [Dense BLAS/LAPACK wrapper coverage](../../../../docs/linalg/dense_blas_lapack_coverage.md)
