# src/uni20/linalg/backends/cusolver

This directory implements the blocking exact SVD operation-tag adapter in
`svd.hpp`, using cuSOLVER `gesvd` on CUDA-buffer descriptors. The current slice
supports real `float` and `double`, nonempty matrices with rows >= columns,
column-major provider-compatible storage, and separate factor outputs.
Unsupported shapes, layouts, or overwrite modes are declined before execution.

The same file implements values-only `singular_values_op` for real and complex
`float` and `double`, through `gesvd` with `jobu = jobvt = 'N'` and null U/VT.
It accepts tall column-major workspace or wide row-major workspace read as its
tall transpose, and returns immediately for empty matrices.

The `self_adjoint_eigh.hpp` adapter uses `syevd` for real `float` and
`double` with column-major CUDA work and contiguous eigenvalues on the same
device. It returns eigenvalues in ascending order and can overwrite the work
matrix with the corresponding eigenvectors.

`qr.hpp` dispatches real float and double reduced QR. Full QR extracts the
upper trapezoid between `geqrf` and `orgqr` and copies the reduced Q on their
shared stream. The Q-only kernel forms its basis directly in the workspace.

`linear_solve.hpp` and `lu.hpp` implement one-shot and reusable pivoted LU
solves through Xgetrf and Xgetrs. Both check device matrices for nonfinite
values and test the requested relative pivot threshold. See the
[LU contract](../../../../../docs/linalg/lu.md).

`nonsymmetric_eigen.hpp` uses Xgeev for real and complex float and double.
`tridiagonal_eigen.hpp` uses Xstedc for real float and double. Each adapter
checks the toolkit capability and returns immediately readable eigenvalues
and optional device eigenvectors. A strided matrix that ends at its last logical
element can lack the final padding required by cuSOLVER. These adapters use a
compact device workspace for each affected matrix and copy back requested vectors.
Xstedc acquires its output and allocates all workspace before uploading the host
diagonals. Once the first upload starts, it drains its stream before returning
or propagating an exception, so callers can immediately reuse pinned spans.
See the
[dense provider coverage](../../../../../docs/linalg/dense_blas_lapack_coverage.md).

These operations select the operand device around the provider calls, since
cuSOLVER launches into the calling thread's current device.

Execution acquires buffer access on the cuSOLVER stream and synchronizes before
returning, including checking the device convergence status. This is a blocking
adapter, not a coroutine-native provider task. See the
[cuSOLVER architecture](../../../../../docs/backends/cuda/cusolver.md) for the
execution and ownership model.

## Notes

- Gate operations through `kernel_accepts_types` and `try_kernel` before
  committing to a cuSOLVER path.
- Keep CUDA library ABI details in the
  [cuSOLVER provider layer](../../../backend/cusolver/).

## Related Documentation

- [Linalg backend source map](../)
- [CUDA kernel dispatch and provider scheduling](../../../../../docs/backends/cuda/kernel_dispatch.md)
- [cuSOLVER architecture](../../../../../docs/backends/cuda/cusolver.md)
- [CUDA runtime resolution](../../../../../docs/backends/cuda/runtime_resolution.md)
