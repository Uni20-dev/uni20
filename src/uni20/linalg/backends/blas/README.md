# src/uni20/linalg/backends/blas

This directory contains operation-tag backend adapters that route dense linalg
operations to BLAS. These adapters sit above the
[BLAS descriptor layer](../../blas/), which owns mdspan-to-BLAS
descriptor construction and direct provider calls.

The native backend adapters cover GEMM, uniform GEMM batches and GEMV.
`gemm_batch.hpp` lowers all three first-slice descriptors once.
`gemm_batch.cpp` checks for disjoint output slices and submits large
[uniform batches][uniform-gemm-batches]
through the installed scheduler. With no scheduler the caller runs the loop.
Each entry uses ordinary single-thread BLAS.
Smaller independent batches can use a strided or grouped CBLAS routine at
the provider's measured crossover. The fallback runs ordinary GEMMs in order.

<!--!
[uniform-gemm-batches]: #uniform-gemm-batches
-->
[uniform-gemm-batches]: ../../../../../docs/linalg/mdspan_dispatch.md#uniform-gemm-batches

The single-product adapters delegate
`try_kernel(BlasBackend, operation, ...)` to the corresponding direct
`uni20::linalg::blas::try_*` wrapper. Direct representability failures return
structured `KernelAttempt` decline reasons; provider failures remain terminal
errors. Tensor contraction is an operation-specific strategy backend above
this layer and delegates its projected rank-two operands through `gemm_op`.

When MPLAPACK MPFR is configured, `gemm.hpp` also includes `mpfr.hpp`, whose
`BlasBackend` specialization accepts logical `mpreal`/`complex<mpreal>` values and
passes an explicit working precision to the provider. This specialization is
available even when native BLAS is disabled. Exact GEMM declines without touching
operands so the CPU reference kernel can perform rational arithmetic.

`binary80.hpp` supplies binary80 real/complex GEMM under the same `BlasBackend`,
including when native BLAS is disabled. Provider representation conversion stays
in the compiled MPLAPACK adapter. For both scalar families, `packed_gemm.hpp`
borrows each compact column-major host matrix with a default accessor and
packs other views through their accessors. Large products pass a synchronous
tile runner to the provider adapter, which converts each operand once.
Uniform batches reach these kernels through the portable batch selector.
Binary128 uses the direct descriptors and batch submission above.

## Related Documentation

- [Linalg backend source map](../)
- [BLAS/LAPACK mdspan wrappers](../../../../../docs/linalg/blas_lapack_wrappers.md)
- [Mdspan linear algebra dispatch](../../../../../docs/linalg/mdspan_dispatch.md)
