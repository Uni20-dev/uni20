# Uni20 Documentation

This index routes readers to subsystem-owned documentation. Each subsystem
`README.md` identifies its canonical guides, active designs, and background
material.

## Start Here

- [About Uni20](about.md): implemented capabilities, runnable vertical slices,
  and current boundaries.
- [Getting Started](getting_started.md): prerequisites, configuration, build,
  CUDA runtime initialization, tests, benchmarks, and Python smoke bindings.
- [Precision and Rounding](tensor/precision_policy.md): which conversions between
  precisions are automatic, and which ones a program must request.
- [Architecture Overview](architecture/overview.md): implemented layers and
  planned extensions.
- [Roadmap](roadmap.md): completed foundations, current priorities, and later
  work.
- [Contributor Guide](CONTRIBUTING.md): development workflow, evidence, and
  review expectations.
- [Source Tree Map](../src/uni20/): module ownership and local source
  navigation.
- [Examples Index](../examples/): runnable demonstrations, probes,
  diagnostics, and retained experiments.

## Document Status

- **Current guide:** defines intended behavior for an implemented area and must
  change with the code.
- **Design note:** records active intended design and may include interfaces
  that are not implemented.
- **Background:** preserves surveys, experiments, integration findings, or
  historical reasoning and does not define current behavior.

Tests encode selected contracts and source records the current implementation.
If either conflicts with a canonical guide, report and resolve the discrepancy
rather than silently choosing one source.

## Subsystems

| Area | Entry point | Scope |
|---|---|---|
| Architecture | [Architecture docs](architecture/) | Layering, backend selection, kernel dispatch, ordering, storage location, and heterogeneous execution design |
| Tensor | [Tensor docs](tensor/) | Dense Tensor values and views, scalar policy, creation, reshape, materialization, and operation semantics |
| Linear algebra | [Linear algebra docs](linalg/) | Mdspan lowering, BLAS/LAPACK adapters, dense operation dispatch, solves, LU, least squares, precision refinement, and MPLAPACK |
| Async and AD | [Async docs](async/) | `Async<T>`, epochs, buffers, schedulers, exceptions, DAG diagnostics, Tensor kernels, and value-level reverse AD |
| Krylov | [Krylov docs](krylov/) | Solvers, defaults, convergence, exponential estimators, precision validation, and fixtures |
| Symmetry | [Symmetry docs](symmetry/) | Quantum numbers, spaces, BlockTensor categories, storage and views, planar and leg-pair operations, and staged SVD |
| Tensor networks | [Tensor-network docs](tensor_network/) | Sparse operators, finite MPS/MPO, CPU/CUDA DMRG, performance baselines, and integration findings |
| Backends | [Backend docs](backends/) | CUDA runtime and the cuBLAS, cuSOLVER, cuTENSOR, and cuTensorNet providers, MPI architecture, platform constraints, and background surveys |
| Diagnostics | [Diagnostics docs](diagnostics/) | Presentation, display, trace diagnostics, logging plans, and Graphviz |
| Python | [Python docs](python/) | Current smoke bindings, binding constraints, and future dtype/presentation policy |
| Development | [Developer docs](development/) | Testing, review, Doxygen, build information, and agent-assisted workflow |
| AI guidance | [AI guidance](ai_guidance/) | Repository-review conventions and Custom GPT configuration |
| Design papers | [Long-form papers](latex/) | The mathematical reference for `BlockTensor`, and historical background papers |

## Current Vertical Slices

- [Dense HOTRG and Precision Validation](tensor_network/dense_hotrg.md)
- [Mdspec](tensor/mdspec.md),
  [Tensor Operations](tensor/operations.md), and
  [Generated Tensors and Reshape](tensor/creation_and_reshape.md)
- [Kernel Dispatch](architecture/kernel_dispatch.md) and
  [Mdspan Linear Algebra Dispatch](linalg/mdspan_dispatch.md)
- [Async Tensor Kernel Authoring](async/kernel_authoring.md) and
  [Async Storage](async/storage.md)
- [Krylov Algorithms](krylov/algorithms.md) and
  [Precision Validation](krylov/precision_validation.md)
- [Presentation Formatting](diagnostics/presentation.md) and
  [Task Registry Diagnostics](async/task_registry_debug.md)
- [CUDA Runtime Foundation](backends/cuda/runtime.md),
  [CUDA Buffers](backends/cuda/buffers.md), and the
  [CUDA hello-world example](../examples/cuda/)
- [BlockTensor Design](symmetry/block_tensor.md),
  [Two-Site DMRG](tensor_network/two_site_dmrg_vertical_slice.md), and
  [DMRG Performance Baselines](tensor_network/dmrg_performance_baselines.md)

## Generated API Documentation

[Doxygen policy and build instructions](development/doxygen.md) describe the
generated API site. `mainpage.md`, `Doxyfile.in`, and `doxygen-custom.css` stay
at the documentation root because they are build inputs rather than subsystem
guides.
