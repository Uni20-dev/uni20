# Native BLIS calls

On each calling thread’s first use, Uni20 sets the BLIS loop ways and thread
count to one. One-thread calls with conventional leading dimensions use ordinary BLAS entry points.
General-stride GEMM and unscaled matrix copy use the typed BLIS entry points
with independent row and column strides. For an exclusive
call with a larger thread budget, `operations.cpp` passes the selected count
to the typed BLIS expert API in a per-call runtime. This translation unit owns the
native pointer conversions and the adjustment of negative vector increments.

See the [host BLAS threading policy](../README.md#host-blas-threading).

The [BLAS wrapper documentation](../../../../../docs/linalg/blas_lapack_wrappers.md)
describes the mdspan descriptors lowered to these calls.
