# Linear Algebra Examples

- `generic_precision_example.cpp` uses the same solve API with `double` and,
  when MPFR is enabled, 128-bit and 256-bit `mpreal`. It also demonstrates
  rejection of an incompatible precision request for a fixed scalar type.
- `dense_decomposition_precision_example.cpp` checks QR, LQ and SVD
  reconstruction and prints self-adjoint and general eigenvalues.
- `least_squares_precision_example.cpp` shows a QR fit and recoverable
  diagonal rejection. `rank_aware_numerics_example.cpp` demonstrates
  SVD least squares and LU condition estimation.
- `lu_log_determinant_example.cpp` reuses one factorization for two solves
  and a signed log determinant. `lu_refinement_example.cpp` compares the
  initial and refined solutions using [three precisions](../../docs/linalg/lu_refinement.md).
- `blas_example.cpp` prints the configured BLAS vendor and version. Its target
  is available only when the BLAS backend target exists.
- `kernel_dispatch_example.cpp` demonstrates compile-time type probing,
  runtime decline, ordered fallback, and successful dispatch.
- `kernel_dispatch_error_example.cpp` demonstrates structured errors for
  exhausted runtime candidates and type-level rejection in recoverable mode.
- `gemm_dispatch_example.cpp` performs Tensor GEMM, displays operands/results,
  reports backend diagnostics, and supports `fp32`, `fp64`, and configured
  `fp128` precision.

See the [examples index](../), [Kernel Dispatch](../../docs/architecture/kernel_dispatch.md),
and [Linear Algebra](../../docs/linalg/).
