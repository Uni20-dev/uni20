# Linear Algebra Documentation

This directory covers dense mdspan lowering, BLAS/LAPACK provider adapters,
optional multiprecision support, and linear-algebra design background.

## Implemented Layers And Forward Work

- [Scalar Configuration](scalar_configuration.md) separates optional scalar
  families from numerical-backend selection.
- [Generic Precision](../tensor/scalar_policy.md#generic-precision) defines the
  shared fixed/runtime precision API used by products, square solves, LU, and
  logarithmic determinants and dense decompositions.
- [Dense Operation Contracts](dense_operation_contracts.md) explains fixed
  outputs, matrix norms, destructive eigensystems, and Schur block reordering.
- [Square Linear Solves](linear_solve.md) describes strict and recoverable
  frontends, pivot policy, workspace ownership, and backend diagnostics.
- [Randomized Dense Decompositions](randomized_decompositions.md) describes fixed-rank Gaussian sketches on host and CUDA.
- [Least Squares](least_squares.md) describes preserving full-rank QR and minimum-norm SVD solves,
  rank/cutoff diagnostics, residual norms and generic precision.
- [Numerical Infrastructure Plan](precision_numerics_plan.md) sequences
  rank-aware solving, conditioning, mixed-precision refinement for dense and
  matrix-free problems, and complex Gamma/Barnes extraction.
- [Reusable LU, Conditioning and Logarithmic Determinants](lu.md) describes
  owning factors, repeated solves, reciprocal condition estimates and signed
  or complex-phase log determinants.
- [Three-Precision LU Refinement](lu_refinement.md) separates factor, working
  and residual arithmetic, with backward-error diagnostics and recoverable stops.
- [Mdspan Linear Algebra Dispatch](mdspan_dispatch.md) tracks implemented
  operation-tag vertical slices and the remaining dense-operation sequence.
- [BLAS/LAPACK Mdspan Wrappers](blas_lapack_wrappers.md) describes the
  provider-ready operand layer below dispatch.
- [Dense BLAS/LAPACK Wrapper Coverage](dense_blas_lapack_coverage.md) inventories
  active dispatched dependencies and the quarantined experimental wrapper
  survey separately from Krylov algorithm behavior.
- [MPLAPACK Binary80](mplapack_binary80.md) covers native extended-precision
  GEMM, square solves, reusable LU and dense decompositions through the standard
  BLAS/LAPACK families.
- [MPLAPACK Binary128](mplapack_binary128.md) is the build and validation guide
  for optional binary128 provider support.
- [MPLAPACK MPFR/MPC](mplapack_mpfr.md) covers explicit-precision matrix products,
  LU solves and dense decompositions through the BLAS/LAPACK families, tensor defaults and per-call provider
  context in async execution. Its [roadmap](mplapack_mpfr.md#integration-roadmap)
  separates completed integration from further routine coverage.
- [Tensor Contraction](tensor_contraction.md) defines the fixed-output dense
  contraction contract and covers direct, looped and packed GEMM, cuTENSOR
  and the host and CUDA reference paths.
- [Uniform GEMM batches](mdspan_dispatch.md#uniform-gemm-batches) can use
  vendor calls or the scheduler for independent host products.
- [Trace as a Dense Reduction](trace_reduction.md) shows how to combine
  `diagonal_view` with host or device sums.
- [Scalar Tensors, Host Scalars, and Storage Transfer](../tensor/scalar_tensors_and_transfer.md)
  explains where reductions store their results and how to transfer them
  between host and device or across devices.

The adapter documents contain both implemented checkpoints and future work.
For the current user-facing Tensor operation matrix, use
[Tensor Operations](../tensor/operations.md); tests remain the implementation
evidence for exact backend coverage.

## Design And Background

- [Tensor-Network Linear Algebra API Survey](tensor_network_api_survey.md) is
  background research, not a Uni20 API contract.

## Source Navigation

- [Dense linalg front ends and dispatch](../../src/uni20/linalg/)
- [Tensor-facing linalg operations](../../src/uni20/linalg/ops/)
- [BLAS descriptor lowering](../../src/uni20/linalg/blas/)
- [Provider-ready cuBLAS operations](../../src/uni20/linalg/cublas/)
- [Operation-tag backends](../../src/uni20/linalg/backends/)
- [cuBLAS operation-tag backend](../../src/uni20/linalg/backends/cublas/)
- [Raw BLAS providers](../../src/uni20/backend/blas/)
- [Raw LAPACK providers](../../src/uni20/backend/lapack/)
- [Linear algebra examples](../../examples/linalg/)
