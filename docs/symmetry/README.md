# Symmetry And Block-Sparse Documentation

This directory owns quantum-number semantics and the design of the
symmetry-aware block-sparse Tensor path.

## Implemented Foundation

- [Quantum Numbers and Symmetry](qnum.md) covers `uni20::symmetry`, the
  trivial symmetry, U(1), Z(N), ordinary and fermion parity and product charge
  encoding.
- [BlockTensor boundary and index conventions](conventions.md) specifies the
  codomain-first order, composition, counted bends and planar trace.
- [BlockTensor categories](categories.md) describes fusion and braiding styles,
  runtime admission and the operations available for each category.
- [Bosonic Abelian BlockTensor Prototype](block_tensor_prototype.md) describes
  the implemented key-coordinate and dense-axis model, sparse and complete
  block patterns, host and packed CUDA storage, borrowed views, diagonal
  storage, contractions and staged per-charge SVD. See also
  [working precision](block_tensor_prototype.md#working-precision) and
  [positional contraction and partial trace](block_tensor.md#positional-contraction-and-partial-trace).
- [Packed block transfers](block_tensor.md#explicit-host-and-cuda-transfers)
  copy stored blocks between host and CUDA with `to_device` and `to_host`.
  The result preserves the boundary spaces, keys and block execution policy.

## Active Design

- [The Mathematics of BlockTensor](https://github.com/Uni20-dev/uni20/blob/main/docs/latex/block-tensor-mathematics.pdf) is the
  long-form reference for those conventions: spaces, maps, operations, diagram
  renderings and tensor-network objects.
- [Spaces, Duals, and Tensor Morphisms](spaces_duals_and_morphisms.md) is the
  canonical boundary, space-identity, wire-bending, and contraction model.
- [BlockTensor](block_tensor.md) is the central symmetry-typed container design.
- [Block-Sparse Tensor and Layout](block_sparse_tensor.md) develops the storage
  and layout model refined by `BlockTensor`.
- [Block Coalescing](block_coalescing.md) covers GEMM grouping and placement
  interactions.
- [Fusion Trees and Block Storage](fusion_trees_and_storage.md) separates the
  shared fusion structure from storage policies, and proposes the face-off that
  decides per-block prefactors and coalescing for non-Abelian storage.
- [Axis Labels, Contraction, and Braiding](axis_labels_and_braiding.md) defines
  the intended user-facing axis and permutation policy.
- [Raw Primitives and Symmetric Lowering](raw_primitives_and_lowering.md)
  identifies the primitive operations needed below symmetry-aware algorithms.

Planar operations support fermion parity. Krylov vector algebra and
[self-adjoint eigendecomposition](block_tensor.md#self-adjoint-block-eigendecomposition)
run on the host and on a single CUDA device.
Crossings and tensor-network algorithms such as finite U(1) two-site DMRG
still require the bosonic Abelian category.
Broader symmetry categories, multi-device and MPI-distributed block placement,
and wider specialized operation coverage remain active work.

## Source Navigation

- [Implemented symmetry foundations](../../src/uni20/symmetry/)
- [Low-level tensor kernels](../../src/uni20/kernel/)
- [Dense tensor operations](../tensor/operations.md)
- [CPU reference linalg kernels](../../src/uni20/linalg/backends/cpu/)
