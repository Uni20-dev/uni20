# src/uni20/backend/blas/mkl

The MKL extension uses the BLAS target selected during provider discovery.
Its integer interface follows the configured BLAS ABI, and its threading
layer is reported from the linked libraries.

## Contents

- `backend_mkl.hpp`: MKL runtime query and thread-control helpers.
- `reference_blas_mkl_direct.hpp`: direct MKL BLAS declarations/adapters.

## Notes

- Keep MKL threading and link quirks isolated in this directory.
- Do not make generic BLAS callers depend on MKL-only headers.

## Related Documentation

- [BLAS provider source layer](../)
- [BLAS/LAPACK mdspan wrappers](../../../../../docs/linalg/blas_lapack_wrappers.md)

Sequential MKL and TBB-layer MKL are supported. The Polaron Clang 19 CI
profile exercises the TBB layer, including effective serial execution. GNU
and Intel OpenMP layers use the same entry points and remain outside runtime
CI coverage. Applications selecting them own their OpenMP configuration.
