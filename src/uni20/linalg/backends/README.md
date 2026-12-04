# src/uni20/linalg/backends

This directory contains dense linalg backend front ends. These files translate
Uni20 dense matrix operations into a concrete backend family while staying above
the [raw external-library wrappers](../../backend/).

## Contents

- [`cpu/`](cpu/): CPU dense matrix helpers and CPU matrix exponential implementation.
- [`direct_gemm/`](direct_gemm/): operation-specific tensor contractions that lower to one GEMM dispatch.
- [`packed_gemm/`](packed_gemm/) packs strided operands for one workspace-limited provider GEMM.
- [`looped_gemm/`](looped_gemm/): tensor contractions that loop over one residual M or N group around GEMM dispatch.
- [`blas/`](blas/): operation-tag backend adapters that delegate to mdspan BLAS helpers.
- [`cublas/`](cublas/): provider-ready CUDA operation adapters using acquired cuBLAS execution leases.
- [`cuda/`](cuda/): generic CUDA runtime kernels and transfers used after provider backends decline.
- [`lapack/`](lapack/): LAPACK-backed matrix operation entry points.
- [cuTENSOR](cutensor/) dispatches binary contractions and tensor-valued sums on CUDA buffers.
- [cuTensorNet](cutensornet/) dispatches reduced SVD and QR on CUDA matrices and tensors.
- [`cusolver/`](cusolver/): cuSOLVER-backed matrix operation entry points.
- `packed_matrix.hpp`: precision-aware logical host packing shared by packed
  BLAS/LAPACK specializations. Provider object representation stays in `backend/mplapack/`.

## Notes

- Backend front ends should own linalg-level policy such as result allocation,
  view preparation, and operation selection.
- Raw provider signatures and ABI details belong in the
  [backend source layer](../../backend/).

## Related Documentation

- [Linalg source map](../)
- [Linear algebra documentation](../../../../docs/linalg/)
- [Kernel dispatch](../../../../docs/architecture/kernel_dispatch.md)
