# src/uni20/linalg/backends/cusolver

This directory implements the blocking exact SVD operation-tag adapter in
`svd.hpp`, using cuSOLVER `gesvd` on CUDA-buffer descriptors, or `gesvdj` for
`SvdDriver::Jacobi`. It supports
real and complex fp32/fp64, nonempty matrices with rows >= columns,
column-major provider-compatible storage, and separate factor outputs.
Unsupported shapes, layouts, or overwrite modes are declined before execution.

The one-sided `svd_left_op` and `svd_right_op` adapters also keep the requested
factor and singular values on the input device. These adapters and the two-sided
one return `unsupported_instance` for `SvdDriver::DivideAndConquer`, which the
value-producing calls reject first with `std::invalid_argument`, and for
`SvdDriver::Jacobi` with a full left basis larger than the reduced one.
The Jacobi path solves in private device buffers through `jacobi.hpp`, raises
`JacobiNotConvergedError` before writing an output, and forms V† on the device.
For exact SVD, a column-major
view missing its final column padding is staged in compact device storage.

The same file implements values-only `singular_values_op` for real and complex
`float` and `double`, through `gesvd` with `jobu = jobvt = 'N'` and null U/VT.
It accepts tall column-major workspace or wide row-major workspace read as its
tall transpose, and returns immediately for empty matrices.

The full and index-selected eigensystem adapters use `syevd` and `syevdx` for
real symmetric matrices, and `heevd` and `heevdx` for complex Hermitian matrices.
Both return ascending real eigenvalues and column eigenvectors on the input device.

`qr.hpp` dispatches reduced QR and LQ for real and complex float and double. Full QR extracts the
upper trapezoid between `geqrf` and `orgqr`/`ungqr` and copies the reduced Q on their
shared stream. LQ factors a device copy of the plain transpose, then transposes
the upper trapezoid and basis into the two output matrices. The Q-only kernel forms its basis directly in the workspace.

`linear_solve.hpp` and `lu.hpp` implement one-shot and reusable pivoted LU
solves through Xgetrf and Xgetrs. Both check device matrices for nonfinite
values and test the requested relative pivot threshold. Condition estimation uses
ordinary and adjoint Xgetrs solves on a device-resident probe column. See the
[LU contract](../../../../../docs/linalg/lu.md).

`nonsymmetric_eigen.hpp` uses Xgeev for real and complex float and double.
`tridiagonal_eigen.hpp` uses Xstedc for real float and double. Each adapter
checks the toolkit capability and returns immediately readable eigenvalues
and optional device eigenvectors. A strided matrix that ends at its last logical
element can lack the final padding required by cuSOLVER. These adapters use a
compact device workspace for each affected matrix and copy back requested vectors.
Xgeev and Xstedc keep host workspace, diagnostics and caller spans alive until
the solver stream finishes, including on exceptional exits. Xstedc acquires its
output and allocates all workspace before uploading the host diagonals.
See the
[dense provider coverage](../../../../../docs/linalg/dense_blas_lapack_coverage.md).

`least_squares.hpp` applies compact Householder QR to full-column-rank
systems, then solves the triangular system on the same stream. For residual
GEMM, a tightly bounded coefficient matrix is copied into the spent QR
workspace so the BLAS call has full pitched storage. See the
[least-squares contract](../../../../../docs/linalg/least_squares.md).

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
