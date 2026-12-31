# About Uni20

**Status:** current capabilities overview, updated 2026-12-14.

Uni20 is a C++23 tensor-network research library built around three ideas:

1. an algorithm written over `T` should lift naturally to `Async<T>`, with
   epochs and coroutines managing lifetime, dependency order, and suspension;
2. each numerical backend should either perform an operation or cleanly
   decline, leaving ordered kernel dispatch to select the next implementation;
3. symmetry and storage metadata remain attached to tensor objects and organize
   block selection, backend lowering, and placement.

The project is still in active design and does not promise a stable public API.
It now has several connected vertical slices, however, rather than only
isolated prototypes. Dense tensor operations run through ordered CPU, BLAS,
LAPACK, MPLAPACK, CUDA, cuBLAS, cuSOLVER, cuTENSOR, and cuTensorNet backends;
the same operation surface can be scheduled over `Async<Tensor>` values; the
first finite U(1) two-site DMRG calculation runs on CPU or with its working
state resident on one CUDA device; and two-dimensional classical models run
through tensor renormalization (dense Ising TRG and HOTRG, and HOTRG over
`BlockTensor` for the XY, clock and Potts models) on CPU or one CUDA device.

## Current Capabilities

The table distinguishes implemented facilities from foundations and planned
work. Backend and scalar coverage varies by operation; the linked subsystem
guides define the exact contracts.

| Area | Current status |
|---|---|
| Dense tensors | Implemented owning `Tensor` types with compile-time rank, runtime extents, column-major, row-major, and strided layouts, generated tensors, lazy conjugation, explicit materialization, reshape, and variadic elementwise overwrite/update operations. |
| Dense backend dispatch | Implemented operation-value dispatch with compile-time type probing, structured runtime decline reasons, ordered fallback, callable-carrying elementwise operations, and optional dispatch diagnostics and profiling. CPU reference, BLAS (including native batched GEMM and BLIS general-stride GEMM), LAPACK, and MPLAPACK paths are active. Host layouts a provider cannot take are repaired explicitly into packed workspaces within a per-call scratch limit, contractions lower to GEMM batches, and independent batch entries and large tiled copies run in parallel through the installed scheduler. |
| Dense linear algebra | Implemented tensor/mdspan front ends include accessor-aware elementwise transforms and copy, diagonal views and traces, reductions and matrix norms, contraction, GEMM, GEMV, matrix initialization and exponential, square solves, reusable LU with condition estimates and log determinants, QR and SVD least squares, QR/LQ, exact, truncating and randomized SVD, self-adjoint and nonsymmetric eigensystems, Schur operations, and tridiagonal eigensystems. Three-precision LU refinement and GMRES refinement build on them. Backend coverage is operation-specific. |
| Async runtime | Implemented `Async<T>`, epoch-ordered read/write buffers, exception and cancellation propagation, host `DebugScheduler`/`TbbScheduler`/`TbbNumaScheduler`, unified host/multi-device `DebugCudaScheduler` and `TbbCudaScheduler`, scheduler-aware waits, synchronous parallel batches through the installed scheduler (serial on the caller, with a one-time warning, when none is installed), task-registry diagnostics, stacktraces where available, and Graphviz DAG snapshots. |
| Async tensor operations | Implemented lifetime-safe aliases; preserving and consuming reshape/materialization; copy, transform, contraction, reduction, matrix product, matrix initialization, matrix exponential, matrix norm, and dense solve wrappers; and preserving or storage-consuming QR, LQ, self-adjoint `eigh`, exact SVD, and truncating SVD with independent async outputs. |
| Krylov algorithms | Implemented matrix-free symmetric/Hermitian Lanczos, nonsymmetric Arnoldi, generalized problems, Krylov exponential action, and an independent Taylor exponential-action reference. Projected dense work lowers through Uni20 linalg dispatch. |
| Scalar support | `float32`, `float64`, real and complex paths are first-class. Configured MPLAPACK builds add binary80 and binary128 dense linear algebra. MPFR/MPC builds add `mpreal` and `complex<mpreal>`, whose precision is fixed per value and per tensor ([arbitrary-precision scalars](tensor/mpreal.md)), with MPLAPACK dense linear algebra. Values are rounded automatically and raised only on request ([precision and rounding](tensor/precision_policy.md)). Native and MPFR special functions cover Gamma, Beta, zeta, Ei, Airy, integer-order Bessel and related functions. |
| Presentation and diagnostics | Implemented semantic reports, terminal/plain/ASCII rendering, width-aware tables, mdspan previews, structured kernel errors, source locations, and optional stacktrace formatting. |
| Reverse-mode AD | Async value-level `Var<T>` and `ReverseValue<T>` foundations are implemented and tested. Tensor linalg differentiation is not yet wired through the operation layer. |
| Symmetry and block sparsity | `BlockTensor` supports U(1), Z(N), ordinary and fermion parity, the trivial symmetry and their products. It checks the symmetry against a compile-time category at construction and retains typed codomain and domain spaces. [Planar operations](symmetry/categories.md#capabilities) require unique fusion and a trivial associator. Crossings, positional leg pairs and tensor-network algorithms require the bosonic Abelian category. It has sparse and complete block patterns, separate and packed host storage, packed CUDA storage with explicit host/CUDA transfers, mapped permutation, repartition, transpose, adjoint and conjugate views, planar bends, traces and adjacent contraction, positional leg-pair contraction and partial trace, structure-preserving linear operations, diagonal-block storage, staged per-charge block SVD and truncation on host and CUDA, and matrix-free Krylov adaptation. Indices are stored codomain first, outputs before inputs, as in TensorKit ([conventions](symmetry/conventions.md)). Fermionic crossings, non-Abelian tensors and MPI placement remain future work. |
| Python | Nanobind smoke bindings and build metadata are implemented. Tensor operations, async values, packaging, and notebook display are future work. |
| CUDA and distributed execution | Scoped process-wide CUDA runtime ownership, canonical per-device resources, typed buffers, completion ledgers, stream and provider-handle pools, a dedicated per-device stream for pageable host transfers, report-and-abort handling of sticky CUDA errors, unified debug/oneTBB host/multi-device task schedulers, and `CudaTensor` are implemented. CUDA reference kernels cover elementwise transforms, reductions, contractions, and dense matrix operations. Providers: cuBLAS, including batched GEMM; cuSOLVER for SVD, symmetric/Hermitian and general eigensystems, QR/LQ, square solves and LU, and least squares; cuTENSOR for contractions, reductions, and permutations, which declines operands below 16-byte alignment; and cuTensorNet for SVD and QR. Single-device resident U(1) DMRG and U(1) and Z(q) HOTRG paths exercise the stack. Multi-GPU placement and MPI communication remain future work. |

## Working Vertical Slices

A synchronous dense tensor operation follows this path:

```text
Tensor operation and output policy
  -> storage-derived backend selector
  -> fixed operands normalized to mdspecs
  -> operation-value dispatch walk
  -> selected backend acquires execution-domain access
  -> BLAS, LAPACK, or CPU-reference kernel
```

An asynchronous operation reuses that path rather than defining a second
backend system:

```text
Async<Tensor> operands
  -> epoch enrollment and scheduled coroutine
  -> await tensor values and async scalar parameters
  -> operation-specific output preparation
  -> fixed operands normalized to mdspecs
  -> the same operation-tag backend dispatch walk
  -> selected backend acquires execution-domain access
```

With the application's `TbbScheduler` installed in `main()`, the async
matrix-product API can schedule an overwrite followed by an update on the
same output timeline.

```cpp
#include <uni20/async/debug_scheduler.hpp>
#include <uni20/linalg/async.hpp>
#include <uni20/tensor/tensor.hpp>

using matrix_type = uni20::DenseMatrix<double>;

uni20::async::Async<matrix_type> lhs = make_lhs();
uni20::async::Async<matrix_type> rhs = make_rhs();
uni20::async::Async<matrix_type> output;
uni20::async::Async<double> update_scale = 0.5;

uni20::linalg::assign_product(output, lhs, rhs);
uni20::linalg::add_product(output, lhs, rhs, update_scale);

auto const& result = output.get_wait();
```

The operation wrapper owns output construction and alias checks. The scheduler
owns dependency ordering. Tensor storage selects the default backend list.
Backend operation entry points see normalized mdspecs, and their leaf kernels
see mdspans resolved under the appropriate execution-domain leases rather than
Tensor or Async objects.

The finite DMRG path composes those lower layers through its explicit U(1)
sector structure:

```text
finite MPS, MPO, and directional environment cache
  -> legal BlockTensor contraction worklists
  -> matrix-free effective-Hamiltonian applications
  -> fixed-work local Lanczos solve
  -> staged per-charge SVD and global state selection
  -> directional two-site replacement and environment refresh
```

The host path uses block-level oneTBB scheduling around single-threaded dense
providers. The CUDA path retains MPS sites, environments, centers, Krylov
vectors, and SVD factors in packed device storage while lowering dense block
work through CUDA, cuBLAS, and cuSOLVER. Compact MPO coefficients and singular
value selection metadata remain on the host.

## Examples That Exercise Real Paths

These programs are built from `examples/CMakeLists.txt` and are also used as
testable integration slices:

- `async_tensor_matrix_product_example`: small end-to-end
  `Async<DenseMatrix>` overwrite and update through backend dispatch.
- `async_tbb_matrix_product_batch_example`: configurable parallel matrix
  products with matrix size, product count, thread count, backend choice,
  `fp32`, `fp64`, optional `fp128`, validation, and presentation-layer timing
  reports.
- `gemm_dispatch_example`: matrix inputs/results plus the ordered backend walk
  and runtime decline diagnostics.
- `kernel_dispatch_error_example`: structured failure reporting for exhausted
  runtime candidates and type-level rejection at a dynamic boundary.
- `krylov_matrix_market_example` and
  `krylov_nonsymmetric_matrix_market_example`: native Lanczos/Arnoldi solves on
  Matrix Market fixtures.
- `krylov_exponential_matrix_market_probe_example`: adaptive Krylov exponential
  action and estimator diagnostics.
- `async_diagnostics_guide_example` and
  `async_coroutine_failure_example`: task provenance, exception propagation,
  terminal reports, stacktrace capability, and optional Graphviz output.
- `cuda_hello_world_example`: CUDA build/runtime discovery, visible-device
  capabilities, scoped process-wide initialization, and per-device resource
  smoke checks.
- `block_tensor_example`, `block_tensor_product_state_example`, and
  `block_tensor_aklt_example`: construction and contraction organized by
  conserved-charge sectors.
- `block_tensor_svd_truncation_example` and
  `block_tensor_svd_nullspace_example`: staged sector-preserving decomposition,
  selection, and independent materialization of kept or null-space factors.
- `spin_half_heisenberg_dmrg_example`: finite U(1) two-site DMRG on CPU or a
  single resident CUDA device, including exact small-chain checks and larger
  reproducible benchmark controls.
- `ising_trg_example` and `ising_hotrg_example`: dense TRG and HOTRG for the
  two-dimensional Ising model on CPU or CUDA (fp32 or fp64). The TRG flow is
  checked against Onsager's free energy and exactly solved strips.
- `xy_hotrg_example`: U(1) `BlockTensor` HOTRG for the two-dimensional XY model
  on CPU or one CUDA device, with phase profiling and a CPU/CUDA comparison test.
- `clock_potts_hotrg_example`: Z(q) `BlockTensor` HOTRG for the two-dimensional
  q-state clock and Potts models on CPU or, with Z(q) symmetry, on one CUDA
  device, on the engine of the XY example, with ring levels by charge and checks
  against enumerated tori and Onsager's free energy. `--check` also replays the
  isometries of a block flow with an energy impurity and compares the energy per
  site with Onsager's. Without symmetry the program takes an external field and
  gives the magnetization and the energy per site, checked against exact Ising
  results and enumerated tori.
- `lu_refinement_example`, `gmres_refinement_example`, and
  `least_squares_precision_example`: mixed- and extended-precision dense solves.
- `mpreal_example` and `mpcomplex_example`: arbitrary-precision scalars.

## Design Boundaries

Uni20 is a C++-first development library, not a released NumPy replacement or
a complete tensor-network application suite. In particular:

- APIs may be renamed or reshaped when a clearer design emerges.
- Current tensor rank is compile-time because the implementation is mdspan-based;
  dynamic-rank tensors require a distinct descriptor design.
- Core execution interfaces target scheduled, multi-process HPC systems with
  x86-64 or AArch64 hosts and potentially many GPUs per node; workstation
  topology and device numbering are not architectural limits.
- Async wrappers are added operation by operation because output construction,
  mutation, consumption, and multi-output failure routing have different
  contracts.
- Host/device movement is explicit, while symmetry-aware backend lowering
  carries tensor spaces and block keys into its operation worklists.
- Python validates only the extension and build-information boundary today.
- The pure-Uni20 U(1) finite two-site DMRG path is implemented for host and
  single-device resident-CUDA execution. Multi-GPU placement, MPI-distributed
  block ownership, broader symmetry categories, general initial-state
  canonicalization, and later DMRG algorithm families remain research work.

## Where to Continue

- [Getting Started](getting_started.md): configure, build, and test Uni20.
- [Architecture Overview](architecture/overview.md): implemented layers and
  planned extensions.
- [Deployment Environment](architecture/deployment_environment.md): target HPC
  system shape and the resulting portability constraints.
- [Tensor Operations](tensor/operations.md): canonical ownership, output,
  layout, and async support matrix.
- [Kernel Dispatch](architecture/kernel_dispatch.md): backend capability and decline model.
- [Async Documentation](async/): runtime semantics and kernel-authoring
  guides.
- [Krylov Algorithms](krylov/algorithms.md): solver behavior and supported
  scalar types.
- [Roadmap](roadmap.md): current priorities and work that remains.
