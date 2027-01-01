# src/uni20/symmetry

This directory contains quantum-number and block-sparse symmetry infrastructure.
These types define which sectors and blocks exist; losing this metadata changes
the mathematical problem and is treated as a correctness bug.

The [boundary convention](../../../docs/symmetry/conventions.md) specifies the
type, key and dense-axis order.

## Contents

- `qnum.hpp` defines `uni20::symmetry::QNum` and `QNumList`. Spaces and
  `BlockTensor` live in `uni20`. See the [namespace guide](../../../docs/symmetry/qnum.md#namespace).
- `category.hpp` defines fusion and braiding styles and the default
  [bosonic Abelian category](../../../docs/symmetry/categories.md).
- `charge_packing.hpp` and `charge_packing.cpp` provide finite charge counts and
  consecutive product codes ordered by scaled box shells. The bounded Cantor
  implementation is retained for comparison. See [Encoding and Ordering](../../../docs/symmetry/qnum.md#encoding-and-ordering).
- `qnum_presentation.hpp`: pretty charge labels for UTF-8 and ASCII reports.
- `block_sector.hpp` defines the `(QNum, dimension)` value returned by
  `BlockSpace` and `IrregularSpace`. Both spaces store a `QNumList` and a
  parallel vector of dimensions.
- `indexed_value_iterator.hpp` provides random access by value to the
  underlying list and block spaces.
- `space.hpp`: common `Space` and `SymmetrySpace` concepts.
- `dual_space.hpp`: generic `Dual<S>` basis adaptor and `DualSpace` concept.
- `irregular_space.hpp`: immutable ordered segmented spaces with repeated
  sectors.
- `local_space.hpp`: immutable ordered local-state spaces.
- `qnum_space.hpp`: single-irrep tensor spaces.
- `dense_space.hpp`: symmetry-neutral dense tensor spaces.
- `morphism_boundary.hpp`: ordered `Domain<...>` and `Codomain<...>` space
  values.
- `block_key.hpp`: opaque logical block coordinates.
- `block_tensor_space_traits.hpp`: independent block-key-coordinate and
  dense-axis classification for concrete space kinds.
- `block_tensor_storage.hpp`: serial and scheduler-batched separate and packed
  storage, generalized-diagonal storage, and per-block async storage.
- `block_tensor_concepts.hpp`: common readable, mutable, immediate, borrowed,
  and async BlockTensor view vocabulary.
- `block_tensor.hpp`: fixed-order `BlockTensor` with no container-level order
  cap, for `LocalSpace`, `QNumSpace`, `BlockSpace`, `IrregularSpace`, and their
  explicit duals.
- `block_tensor_transfer.hpp` copies packed sparse or complete tensors between
  host and CUDA allocations, preserving the stored keys and omitting padding.
- `block_tensor_precision.hpp`: logical operation precision queries and selection
  for block contractions, and giving a block result that precision before it is written.
- `block_tensor_mapped_view.hpp`: owned logical-to-physical key and dense-axis
  descriptor metadata for composable zero-copy borrowed views.
- `block_tensor_permute.hpp`: zero-copy bosonic permutations within domain and
  codomain.
- `block_tensor_adjoint.hpp`: lazy planar adjoint and numerical conjugation views.
- `block_tensor_repartition.hpp`: zero-copy planar views that move the cut
  between codomain and domain: counted bends at either end, `repartition<N>`
  and `transpose`, with transformed logical keys and strided dense blocks.
- `block_tensor_trace.hpp`: planar trace of the two legs at one end of the
  boundary.
- `block_tensor_join.hpp` provides [joining and splitting two legs](../../../docs/symmetry/block_tensor.md#joining-and-splitting-two-legs)
  by exact copies. Regular joins use block SVD order. Joins with an irregular
  leg keep one block per pair in lexicographic key order.
  [`regularize_leg`](../../../docs/symmetry/block_tensor.md#regularizing-one-leg)
  explicitly packs blocks with the same charge into a single sector.
- `block_tensor_pieces.hpp` provides [contraction in pieces](../../../docs/symmetry/block_tensor.md#contraction-in-pieces)
  along the last input, with a regular leg in the result.
- `block_tensor_pairs.hpp` provides [positional contraction and partial
  trace](../../../docs/symmetry/block_tensor.md#positional-contraction-and-partial-trace)
  for bosonic Abelian tensors.
- `block_tensor_linear.hpp`: structure-preserving copy, zero, scaling,
  addition, AXPY, inner-product, and norm operations.
- `block_sector_matrix.hpp` groups boundary fragments by charge and maps
  blocks into sector matrices.
- `block_tensor_eigh.hpp` provides [self-adjoint eigendecompositions](../../../docs/symmetry/block_tensor.md#self-adjoint-block-eigendecomposition).
  `linalg::eigh` and `linalg::truncated_eigh` return a signed diagonal and
  isometry on the input device. The staged calls support selection by charge.
- `block_tensor_svd.hpp` stages per-sector SVD, global state selection and
  factor materialization. The host uses the configured SVD provider. CUDA
  supports packed sparse and complete real `float` and `double` inputs.
- `block_tensor_contract.hpp`: returning and fixed-output adjacent pairwise
  sparse contraction over exactly equal boundary spaces, the other-hand
  pairing, `tensor_product`, and `operator*` for composition.
- `symmetry.hpp`, `symmetryimpl.hpp`, `symmetryfactor.hpp`: symmetry
  declarations, implementations, and factor helpers.
- `u1.hpp`: U(1) symmetry support.
- `parity.hpp` provides ordinary parity and fermion parity.
- `su2.hpp` provides SU(2) spins when MPFR is enabled.
- `exact_symbol.hpp` and `symbols.cpp` supply exact symmetry coefficients,
  precision conversion, fusion and the per-symmetry cache.
- `zn.hpp`: Z(N) symmetry support: the `ZN` value type and the cyclic factor,
  with integer and half-integer charges modulo N.
- `block_space.hpp`: immutable coalesced block spaces and explicit
  local-to-block regularization.

## Notes

- Symmetry-aware tensor paths must preserve quantum-number, block, and leg
  orientation metadata.
- Dense projections are allowed only as explicitly named diagnostics or
  reference conversions. They must not silently feed back into a symmetry-aware
  computation.

## Related Documentation

- [Source tree map](../)
- [Symmetry and block-sparse documentation](../../../docs/symmetry/)
- [Quantum numbers and symmetry](../../../docs/symmetry/qnum.md)
- [Raw primitives and symmetric lowering](../../../docs/symmetry/raw_primitives_and_lowering.md)
