# Native BLIS calls

`operations.cpp` adapts Uni20’s column-major BLAS wrappers to the typed BLIS
expert API for upstream BLIS and AOCL-BLAS. Each call initializes its own
runtime and passes the selected thread count. This translation unit owns the
native pointer conversions and the adjustment of negative vector increments.

See the [host BLAS threading policy](../README.md#host-blas-threading).

The [BLAS wrapper documentation](../../../../../docs/linalg/blas_lapack_wrappers.md)
describes the mdspan descriptors lowered to these calls.
