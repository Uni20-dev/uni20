# src/uni20/linalg/ops

This directory contains public dense-matrix linalg operation wrappers.
Operation values and diagnostic names are defined centrally in
`../operation_tags.hpp`.

## Contents

- `contract.hpp`: fixed-output pairwise Tensor contraction dispatch.
- `gemm.hpp`: fixed-output Tensor GEMM front end.
- `gemm_batch.hpp`: low-level uniform batch dispatch and portable GEMM fallback.
- `gemv.hpp`: fixed-output Tensor GEMV front end.
- `linear_solve.hpp`: destructive-workspace and preserving-value dense general
  linear solves.
- `lq.hpp`: destructive-workspace and preserving-value reduced real or complex LQ
  factorizations.
- `lu.hpp`: reusable owning LU factors and repeated solves.
- `matrix_exponential.hpp`: fixed-output matrix exponential dispatch.
- `matrix_norm.hpp`: dense maximum-entry, one, infinity, and Frobenius norms.
- `matrix_product.hpp`: fixed-update and resizable-overwrite Tensor matrix
  products over GEMM dispatch.
- `matrix_set.hpp`: structured matrix initialization over accessor-respecting
  CPU kernels.
- `nonsymmetric_eigen.hpp`: fixed-output nonsymmetric eigensystem dispatch.
- `qr.hpp`: destructive-workspace and preserving-value reduced real or complex QR
  factorizations.
- `randomized_nystrom.hpp` computes leading eigenpairs of a real symmetric positive semidefinite matrix.
- `randomized_svd.hpp` computes a fixed-rank Gaussian approximation with optional stabilized power iteration.
- `schur.hpp`: fixed-output Schur decomposition and block-reordering dispatch.
- `self_adjoint_eigh.hpp`: destructive in-place, preserving value, and
  allocation-reusing consuming forms for dense symmetric/Hermitian
  eigensystems.
- `slogdet.hpp`: signed or complex-phase logarithmic determinants from a matrix
  or completed LU factors.
- `svd.hpp`: destructive, preserving, and storage-consuming exact dense SVD
  forms for singular values only, either factor separately, or both factors.
  Left and right singular-vector extents are independently reduced or full.
- `truncated_svd.hpp`: preserving and consuming reduced SVD with rank, cutoff,
  and discarded-weight policy plus stable truncation statistics.
- `tridiagonal_eigen.hpp`: symmetric tridiagonal eigensystem dispatch.

## Notes

- Operation wrappers should validate linalg-level shape requirements before
  dispatching to a backend.
- Value operations should distinguish a preserving `TensorView const&` form
  from consuming overloads constrained to mutable `OwningTensor` rvalues.
  Consuming compatible storage is an optimization permission, not part of the
  result contract; incompatible owners may still require materialization.
- Consuming `eigh` reuses directly addressable column-major and row-major host
  storage. A row-major square matrix is exposed to LAPACK through a
  column-major `{1, LDA}` mapping of the same allocation: the selected triangle
  is exchanged, and complex eigenvectors are conjugated in place after LAPACK.
  The returned mapping preserves a padded `LDA` and the storage container's
  unused tail. Mappings without a unit-stride axis still materialize.
- On the host, exact SVD dispatches through `gesvd` by default. `singular_values`,
  `svd_left`, `svd_right`, and `svd` then request only the provider outputs they
  return. Where the provider supports `SvdDriver::DivideAndConquer`, `svd`,
  `svd_left`, and `svd_right` use `gesdd` with it; a one-sided call then computes
  both factors and returns the requested one. A preserving call materializes
  column-major work storage. A consuming call uses compatible input storage as
  destructive work and, with the default driver, may adopt it as one reduced
  factor through `JOBU='O'` or `JOBVT='O'`; full factors allocate separately.
- On the host, reduced QR and LQ use `geqrf` with `orgqr`/`ungqr`
  and `gelqf` with `orglq`/`unglq`. Preserving `qr` and `lq` calls materialize column-major work;
  `qr_factorization` and `lq_factorization` expose the destructive workspace
  contract directly. [cuSOLVER](../backends/cusolver/) implements CUDA LQ
  through QR of the transpose and supports one- and two-sided exact SVD, with
  `gesvd` by default and `gesvdj` for `SvdDriver::Jacobi`.
- Truncating SVD remains a Tensor policy layer over reduced exact SVD rather
  than a second provider operation. It returns right-sized factors, permits
  rank zero, and reports same-precision scaled squared-norm statistics.
- Bare mdspans call `dispatch_kernel(selector, operation, operands...)`
  directly; do not add operation-specific aliases for generic dispatch.
- Keep backend-specific implementation details in `../backends`.

## Related Documentation

- [Generic precision](../../../../docs/tensor/scalar_policy.md#generic-precision)
- [Dense operation contracts](../../../../docs/linalg/dense_operation_contracts.md)
- [Linalg source map](../)
- [Tensor operations](../../../../docs/tensor/operations.md)
- [Mdspan linear algebra dispatch](../../../../docs/linalg/mdspan_dispatch.md)
- [Kernel dispatch](../../../../docs/architecture/kernel_dispatch.md)

`scale_columns(matrix, factors)` computes `matrix[i,j] *= factors[j]` in place for a rectangular matrix and a disjoint vector. The vector length must equal the number of columns. The host and CUDA reference backends reuse their strided elementwise multiply with a read-only broadcast of the vector.
