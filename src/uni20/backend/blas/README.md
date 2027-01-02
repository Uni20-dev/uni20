# src/uni20/backend/blas

This directory contains BLAS discovery and backend-library integration. It owns
vendor selection, integer-width configuration, link flags, and the raw BLAS
interface targets used by higher layers. LAPACK provider declarations live in
the sibling [`lapack/`](../lapack/) directory.

## Contents

- `backend_blas.hpp`: aggregate include point for BLAS backend support.
- `blas_int.hpp`: shared checked and non-throwing conversion to the configured
  signed BLAS integer ABI.
- `blas_vendor.*`: detected BLAS vendor reporting.
- `mplapack_binary128.hpp`: binary128 hooks for MPLAPACK-backed scalar support.
- `threading.hpp` and `threading.cpp`: native provider thread budgets and MKL isolation.
- [`blis/`](blis/): typed native BLIS expert calls.
- [`reference/`](reference/): raw configured-provider BLAS declarations
  and interface target.
- [`mkl/`](mkl/): MKL runtime helpers.
- [`openblas/`](openblas/): OpenBLAS runtime helpers.

Vendor extension targets inherit `uni20_interface_blas`. The BLIS extension
exports its native headers for both upstream BLIS and AOCL-BLAS. Header, ABI
and optional-entry-point checks live in `cmake/Uni20BlasExtensions.cmake`.

<a id="host-blas-threading"></a>

## Host BLAS threading

With a detected vendor extension enabled, native BLAS calls request one thread by default. This lets the scheduler run
independent tensor blocks concurrently. The synchronous BLAS wrappers accept
`CallOptions`. Set `exclusive_arena` only when the caller owns the current
oneTBB arena exclusively for this call. An async task or batch runner does
not acquire exclusivity by observing that another worker is idle.

```cpp
arena.execute([&] {
  uni20::linalg::blas::gemm(c, alpha, a, b, beta, {.exclusive_arena = true});
});
```

For BLIS and MKL, the default `parallel_threshold` is 16,777,216 matrix
entries for level 2 or scalar products for level 3. Set it in the same options
object to tune a particular call. At or above that threshold, an exclusive
call may use up to the smaller of the current arena concurrency and the
process-wide oneTBB concurrency limit. Use the default options outside an
explicitly owned arena, including after returning from `arena.execute`.
oneTBB can keep the calling thread attached to an implicit arena at that
point. That attachment provides no guarantee of exclusive use. The threshold is a work estimate. Providers can use fewer threads.
When only the generic BLAS ABI is available, applications configure provider
thread counts at process startup.

For a single host GEMM in real or complex fp32 or fp64, the linalg layer
tiles the output when `M * N * K` reaches 16,777,216 scalar products and
`async::batch_concurrency()` exceeds one. Each tile gets a one-thread BLAS
call over the full K. At fixed concurrency the output dimensions determine
the grid. Changing concurrency can change the last bits.
With one participant, no scheduler, a single tile or `exclusive_arena`,
the provider gets one whole product. The low-level BLAS wrappers do not
schedule work.

Large [uniform GEMM batches][uniform-gemm-batches] distribute independent
products. If there are fewer entries than available participants, each
large entry can also use tiles. Otherwise each entry stays whole. Without
a scheduler the caller runs them serially. Block contractions can use
tiles within a large block even when storage executes blocks serially.
Concurrent calls require a thread-safe BLAS implementation.

<!--!
[uniform-gemm-batches]: #uniform-gemm-batches
-->
[uniform-gemm-batches]: ../../../../docs/linalg/mdspan_dispatch.md#uniform-gemm-batches

- **OpenBLAS** uses a process-wide thread count for its pthreads server. Uni20
  sets it to one on the first BLAS or LAPACK call. Set `OPENBLAS_NUM_THREADS=1`
  before launch to avoid starting extra pool workers.
  OpenMP builds follow the application’s OpenMP settings, so `OMP_NUM_THREADS=1`
  at startup requests serial calls. Uni20 skips the setter for these builds.
  In OpenBLAS 0.3.20 and 0.3.21 it also changes the calling thread’s OpenMP team size.
  OpenBLAS 0.3.32 to 0.3.34 can give wrong results and write outside the output
  when threads call `sgemm` with both operands transposed on a processor with
  AVX-512. Uni20’s GEMM wrapper avoids the affected kernel, and
  `svd_least_squares` solves wide `float` problems in `double`. Direct calls to
  the LAPACK wrappers are not covered: `sormlq` and `sormrq` from the left,
  `sormbr` applying P from the left, `sgels`, `sgelss`, `sgelsd` and `sgelsy`
  can give wrong results when threads call them.
  If OpenBLAS was built with `DYNAMIC_ARCH`, as in Ubuntu’s packages, setting
  `OPENBLAS_CORETYPE=HASWELL` before launch avoids the kernel everywhere. Other
  builds ignore this variable.
- **BLIS and AOCL-BLAS** use ordinary BLAS entry points for one-thread calls,
  including AOCL’s fast paths for small matrices. On each OS thread’s first
  Uni20 BLAS or LAPACK call, Uni20 sets the total BLIS thread count and each
  loop’s thread count (its “ways”) to one. This also covers scheduler workers and
  threads that previously used BLIS directly. The default is visible to other BLIS users on that thread. AOCL
  6.0 also updates the default inherited by new threads. Leave the settings
  at one while using Uni20. An exclusive call with a larger budget passes it
  to a BLIS expert routine in a per-call `rntm_t`.
  A separate LAPACK library controls the BLAS calls it makes internally.
- **MKL** requires `mkl_set_num_threads_local` for the extension and uses
  it on every numerical call. BLAS and LAPACK calls restore the calling thread’s previous
  setting on return. LAPACK uses the default count of one. All linked threading
  layers use the same call path. Applications selecting an OpenMP layer own
  their OpenMP configuration.

MKL calls run inside `oneapi::tbb::this_task_arena::isolate` in the current
arena. A worker waiting for MKL subtasks could otherwise execute an unrelated
coroutine that needs a lease held by the caller. The same isolation surrounds
Uni20’s nested numerical batches. General scheduler batches may enqueue and
wait for other work, and use the ordinary arena scheduling rules. The top-level
drain must also be able to execute all previously submitted activations. Uni20 and MKL load the same
`libtbb.so.12`. Ensure the runtime library search path selects the compatible
oneTBB built or selected by Uni20.

## Notes

- This layer should expose external BLAS availability, not tensor or linalg
  policy.
- Keep LP64/ILP64 handling centralized here so callers do not duplicate BLAS
  integer assumptions.
- The portable GEMM transpose options are `N`, `T`, and `C`. The host
  `cgemm_` and `zgemm_` entry points are tested independently for `R` when
  vendor extensions are enabled. Follow the
  [backend selection rule](../../../../docs/architecture/kernel_dispatch.md#new-backend-or-part-of-an-existing-one)
  when adding a library option.
- [LayoutRepair](../../linalg/backends/blas/layout_repair.hpp) handles
  matrix copies above this layer. It accounts for scratch space and records
  each transfer, including a gather that resolves a conjugating accessor.

## Related Documentation

- [Backend source layer](../)
- [BLAS/LAPACK mdspan wrappers](../../../../docs/linalg/blas_lapack_wrappers.md)
- [Mdspan linear algebra dispatch](../../../../docs/linalg/mdspan_dispatch.md)
- [MPLAPACK binary128](../../../../docs/linalg/mplapack_binary128.md)
