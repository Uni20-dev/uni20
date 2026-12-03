# Native BLIS calls

Uni20 sets the process-wide BLIS thread count to one on first use. One-thread
calls use ordinary BLAS entry points. For an exclusive call with a larger
thread budget, `operations.cpp` passes the selected count to the typed BLIS
expert API in a per-call runtime. This translation unit owns the
native pointer conversions and the adjustment of negative vector increments.

See the [host BLAS threading policy](../README.md#host-blas-threading).

The [BLAS wrapper documentation](../../../../../docs/linalg/blas_lapack_wrappers.md)
describes the mdspan descriptors lowered to these calls.
