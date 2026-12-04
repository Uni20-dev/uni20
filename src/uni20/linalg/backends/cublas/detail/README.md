# src/uni20/linalg/backends/cublas/detail

This directory contains private CUDA-storage lowering for `CublasBackend`.

`gemm.hpp` recognizes supported CUDA mdspan accessors and layouts, validates
buffer bounds, aliasing, and device placement, and creates the provider-ready
GEMM plan shared by direct and coroutine dispatch. The adapter requests the
cuBLAS execution pool for a nonempty product. A zero inner dimension uses the
stream pool to scale the output when needed. Direct dispatch acquires the
requested lease inline and coroutine dispatch awaits it.

Provider-ready matrix calls remain in [`linalg/cublas/`](../../../cublas/), and
raw cuBLAS API wrappers remain in [`backend/cublas/`](../../../../backend/cublas/).

See [CUDA kernel dispatch and provider scheduling](../../../../../../docs/backends/cuda/kernel_dispatch.md)
for the direct and coroutine execution paths.

Return to the [cuBLAS backend adapter](../).
