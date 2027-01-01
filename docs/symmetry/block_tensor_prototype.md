# Bosonic Abelian BlockTensor Prototype

Signatures, key coordinates and contraction examples on this page use the implemented [codomain-first convention](conventions.md).

**Status:** active design contract with immediate host storage, packed CUDA
storage, and the first async sparse host slice implemented. It defines the
remaining bosonic abelian vertical slice. The broader
[BlockTensor design](block_tensor.md) records later CUDA, MPI, recoupling, and
view requirements.

## 1. Purpose

The prototype provides the symmetry-preserving block container needed by a
U(1) two-site DMRG implementation. It must represent:

- MPS A-matrices with every symmetry-legal block allocated;
- sparse four-leg MPO site tensors;
- possibly sparse three-leg environment tensors;
- irreducible operators with an explicit transform irrep;
- additional dense bundle axes without erasing symmetry metadata.

It is a general fixed-order tensor morphism, not an MPS-specific container.
The MPS and MPO names are aliases over the same `BlockTensor` mechanism.

The [built-in bosonic factors](categories.md#admission) are U(1), Z(N)
and parity. The default category also admits their direct products and
the trivial symmetry.

### Implemented first slice

The current code establishes the storage and boundary seam needed by later
operations:

- arbitrary compile-time tensor order, including the tensor-unit scalar;
- `LocalSpace`, `QNumSpace`, `BlockSpace`, `IrregularSpace`, and their `Dual<S>`
  adaptors in arbitrary domain/codomain positions;
- independent compile-time classification of block-key coordinates and dense
  numerical axes for all five concrete space kinds;
- explicit sparse key construction with legality, ordering, and duplicate
  validation;
- `SeparateSparseBlockStorage`, with one independently owning column-major
  dense `Tensor` per block;
- `ParallelSeparateSparseBlockStorage`, with the same separate ownership and
  synchronous scheduler-batch execution across independent output blocks;
- `PackedSparseBlockStorage`, with canonical offsets into one contiguous leaf
  allocation;
- `ParallelPackedSparseBlockStorage`, with the same packed representation and
  synchronous scheduler-batch execution across disjoint output blocks;
- `PackedCompleteBlockStorage` and `ParallelPackedCompleteBlockStorage`, which
  canonically allocate every symmetry-legal block in one packed allocation;
- `PackedDiagonalBlockStorage`, with a packed host or CUDA allocation containing
  only the generalized diagonal of each explicitly stored logical block;
- `AsyncSeparateSparseBlockStorage`, with one independently scheduled
  `Async<Tensor>` per stored block;
- mutable and const `TensorView` access to stored blocks, using mdspan for
  immediate storage and descriptor-backed mdspec for async storage;
- delegation of the dense leaf backend list through each block storage policy;
- a generic `Dual<S>` value adaptor whose quantum-number observations are dual;
- zero-copy bosonic compile-time permutations within each morphism side;
- zero-copy bosonic `repartition` and `transpose` views with transformed
  canonical keys and strided dense-block axis permutations;
- synchronous adjacent pairwise contraction through ordinary tensor-level
  kernel dispatch into selectable local sparse output storage;
- synchronous adjacent grouped contraction over one or more paired boundary
  factors, including simultaneous dense-axis lowering;
- scheduler-batch contraction grouped by independently writable output block;
- structure-preserving copy, zero, scaling, addition, AXPY, inner-product, and
  norm operations over immediate, mapped, and per-block async values; and
- the first storage-selected async lowering for rank-two dense block GEMMs.

Most structural operations have a local-storage path. Fixed packed CUDA
BlockTensors support resident vector operations, dense-kernel lowering,
pairwise contraction, per-charge SVD, and selected-factor materialization.
Mapped permutation and repartition views retain an lvalue source reference and
therefore cannot outlive their source tensor. They preserve immediate data
handles or async block epoch identity while changing only logical and mapping
metadata. Payload element writes remain valid, but assigning or structurally
modifying a source invalidates every view transitively built from it. The slice
does not yet provide the full numerical block-operation surface, packed async
host hazards, or multi-device factorization.

### Working precision

Host block constructors accept a trailing `Precision`, including sparse,
complete, diagonal, and per-block async storage:

```cpp
Matrix a(symmetry, codomain, domain, stored_keys, p);                // zeros at p
Matrix scratch(uninitialized, symmetry, codomain, domain, stored_keys, p);
a.block(key)[0, 0] = mpreal{1} / mpreal{3};                          // rounded once into p
```

For `mpreal` and `complex<mpreal>`, the logical tensor has one optional precision,
and every stored element has it, as for a
[dense tensor](../tensor/mpreal.md#tensor-precision): an element keeps it on
assignment, rounds an exact value into it, and rejects a value of another finite
precision. Zeros are constructed at that precision; uninitialized elements are
unset and keep it. Copying and moving owners preserve it, including empty
tensors. `allocate_like()` uses it for new zeros. Fixed scalars accept their
native precision and store no precision metadata.

`precision_of(tensor)` reads this precision without inspecting elements. There
is no setter: an operation gives its result the operation precision before any
block is written, and a tensor at another precision is built, not relabelled.
Block descriptors, permutations, and repartitions follow the ultimate owner's
precision, including through temporary mapped views. These structural views
cannot change it, so an operation whose output is a view of a tensor at another
precision throws `std::invalid_argument` before it writes. The ultimate owner
must outlive its views; replacing or moving that owner invalidates them.

`at_precision(x, p)` makes an owning copy at `p` on the source device.
It keeps the symmetry, ordered spaces, storage policy and stored keys, even
when there are no keys. A diagonal stays compressed. For immediate host
blocks, conversion reads the logical values and spaces of conjugated or
permuted views. For async blocks, pass the owner or its `assume_exact` mark.

A source with fewer bits requires `assume_exact(x)`. This read-only view
borrows the original blocks and marks them on access. Keep the source alive.
The mark treats the stored digits as given and cannot recover digits already
lost. Use the typed form to change scalar type, just as for dense tensors.

```cpp
auto p = Precision::bits(256);
auto state = at_precision<mpreal>(assume_exact(stored_double), p);
auto raised = at_precision(assume_exact(state), Precision::bits(512));
auto rounded = at_precision<double>(raised);
```

For a complex source choose a complex target such as `complex<mpreal>`.
With `AsyncSeparateSparseBlockStorage`, `assume_exact` borrows each block's
read queue. `at_precision` returns the structure immediately and schedules one
conversion per stored block. A declared precision is checked at submission.
For unlabelled blocks, a precision error reaches the reader of the result.
Neither operation waits for a pending writer.

For `float` blocks `a` and `double` blocks `b`, choose the result as follows.

| Wanted result | Allocating form | Existing output |
|---|---|---|
| `double` from the stored `float` digits | `contract(assume_exact(a), b)` | `contract(double_out, assume_exact(a), b)` |
| `float` with `b` rounded | `contract(a, at_precision<float>(b))` | `contract(float_out, a, b)` |

On CUDA the four forms above also support complex values and real with
complex operands. Each operand that needs another scalar type is converted
once in its own device context before the contraction. Matching packed
layouts use one conversion launch for the allocation. Mapped views and
different padding offsets use the logical blocks. Diagonals convert only
their stored entries. No values pass through host memory.

For native floating-point host blocks, allocating `contract`, `add` and
`inner_product` use the wider real component type. If either operand is
complex, the result is complex. For example, `contract(assume_exact(a), b)`
gives `complex<double>` for both `float` with `complex<double>` and
`complex<float>` with `double`. To compute at the lower precision with a
complex `b`, use `contract(a, at_precision<complex<float>>(b))`.

To request a working precision, pass `p` as the last argument to either form.

```cpp
auto result = contract<left_axis, right_axis>(left, right, p);
contract_adjacent<2>(output, left, right, p);
```

The operation resolves precision once before numerical mutation. Runtime input
precisions must agree, with exact and marked inputs neutral. Missing or
differing finite defaults require an override. A marked input needs a finite
precision from another operand or an explicit request. An override cannot
raise an unmarked input. For fixed scalars, an existing output sets the
result type directly.
Each input must supply at least that many bits or carry the mark.
A complex input requires a complex output.
Every dense contribution receives the same resolved
precision, including accumulation and zeros for legal output-only blocks.
An owning result takes that precision before any block is written. A mapped
output cannot change the precision of its owner, so it must already have the
operation precision. Exact mode retains ordinary scalar arithmetic semantics and
needs exact operands: an approximation cannot be stored in an exact result.

The other-hand pairing `contract_adjacent<N, BoundaryEnd::Left>(left, right, p)`,
`tensor_product(left, right, p)` and the planar trace `trace<End>(tensor, p)`
take the same optional precision and resolve it in the same way. The trace
uses elementwise sums and copies, which work in the arithmetic of the values
they are given. It therefore converts the joined diagonal of each contributing
block of runtime scalars to a finite operation precision before summing it.
With a request other than the tensor's precision, each contribution is thus
rounded before it is added, and every value and zero of the result has the
operation precision. The finite trace needs no MPLAPACK backend.

With per-block async storage, the logical default is immediate metadata like the
boundary and stored keys. Submission captures the operation precision; changing
a logical default afterwards does not retune submitted work. Dense operands are
still read within their scheduled epochs. Finite MPFR/MPC block contributions
can use CPU reference contraction even without MPLAPACK. This includes crossed
axes and compressed diagonal blocks. Each participating value is converted
to the operation precision before multiplication.

### Tensor order and operation support

`BlockTensor` has no container-level order cap. The domain and codomain fix its
order at compile time; block keys and dense-block mappings retain their own
independently determined coordinate counts and ranks. Pairwise and grouped
contraction likewise impose no result-order cap. For example, contracting two
order-four site tensors on one leg produces an order-six tensor.

Block SVD has no factor-order cap: a domain of size `d` and codomain of size `c`
produce a right-adjoint factor of order `d + 1` and a left factor of order
`c + 1`. Selection rules, charge sectors, and space orientation remain explicit
at every order.

This does not extend the capabilities of an individual numerical backend or
storage policy. The async contraction path still requires its supported
rank-two dense-block GEMM geometry. With cuSOLVER, CUDA block SVD accepts packed
sparse and complete tensors of real or complex `float` or `double`. It combines each
contiguous column-major group of dense axes on a boundary into one
matrix axis. Fixed charges and other coordinate-only factors retain their
role in sector grouping. CUDA strided elementwise execution accepts at most
eight compact iteration dimensions after merging. These requirements do
not bound the number of tensor legs.

### Block SVD

The [host `block_svd` overload](../../src/uni20/symmetry/block_tensor_svd.hpp)
requires an `ImmediateBlockTensorView` that satisfies `PlanarBlockTensor`.
Its real or complex scalar must satisfy `detail::HostSectorSvdScalar`, which
checks the configured dense SVD kernels for column-major sector matrices.

The [staged algorithm](block_tensor.md#9-block-svd-decomposition-selection-and-materialization)
assembles and factorizes one matrix per conserved charge, selects
metadata-bearing singular triplets and then allocates the output tensors.
One decomposition can independently materialize kept, discarded, or
paired-null triplets, together with side-specific full null spaces. Missing
stored blocks remain explicit zero submatrices in the sector assembly metadata.
Convenience helpers may compose those stages, but must not construct a full
`BlockTensor` and subsequently mutate its block structure to truncate it.
A two-site center has three outputs and one input. A right-end bend of its last
physical output gives the matrix boundary `(l,p₁) ← (r,dual(p₂))`. `block_svd`
accepts this view directly. Its left singular vectors give the left-canonical site.

## 2. Initial Type Shape

The initial owning type is:

```cpp
template<
    class T,
    class CodomainType,
    class DomainType,
    BlockTensorStorage Storage,
    class CategoryType = symmetry::BosonicAbelian>
class BlockTensor;
```

This document describes the default `symmetry::BosonicAbelian` category.
See [BlockTensor categories](categories.md) for admission at construction
and the compile-time limits on other categories.

There is no additional `MorphismSpec` wrapper. `DomainType` and
`CodomainType` are already distinct types and values. A tensor stores concrete
instances of both.

The complete host prototype will allow each boundary to contain any fixed
number and ordering of:

- `LocalSpace`;
- `BlockSpace`;
- `IrregularSpace`;
- `QNumSpace`;
- `DenseSpace`.

The tensor order is known at compile time:

```cpp
DomainType::size() + CodomainType::size()
```

Concrete sector dimensions, local states, dense extents, and labels remain
runtime values.

### Irregular legs

The current owner accepts any number of `LocalSpace`, `QNumSpace`, `BlockSpace`
and [`IrregularSpace`](spaces_duals_and_morphisms.md#irregularspace) factors
and their explicit duals in any order. An irregular leg keeps its ordered
blocks on the host and on CUDA. No operation merges them implicitly.

For example, suppose two blocks of charge 1 have dimensions 2 and 3. A
complete map from this leg to itself stores four blocks of shapes 2 × 2,
2 × 3, 3 × 2 and 3 × 3. Sparse storage may omit either cross term. A
contraction pairs equal block indices on the contracted leg. A trace reads
only the two square diagonal blocks. Matching legs must have identical
ordered charges, dimensions and labels, even if their total dimensions agree.

For unique fusion, the usual storage and backend requirements apply to copies,
precision conversion, transfers, permutations, planar views and contractions,
trace, linear operations and Krylov vectors. A Krylov vector also keeps its
exact stored key set. `block_svd`, `block_eigh` and their truncated forms
assemble one matrix per charge. The singular and eigenvectors keep the
original external legs and use a new `BlockSpace` bond. The MPS and MPO aliases
still use `BlockSpace` bonds.

[`join_legs`](block_tensor.md#joining-and-splitting-two-legs) with an
irregular leg produces an unlabelled irregular leg with one block per pair
in key order. [`regularize_leg(space)`](block_tensor.md#regularizing-one-leg)
explicitly packs the leg using the ranges from `regularize(space)` and keeps
the label. Its adjoint restores the original segmentation.

## 3. Explicit Symmetry Context

A `BlockTensor` stores an explicit `symmetry::Symmetry`, even when both
boundaries are empty. Construction checks that every boundary factor
carries that symmetry and that the [category admits it](categories.md#admission).

## 4. Domain, Codomain, and Duality

Domain versus codomain determines the first sign with which a charge
contributes:

```text
sum(domain charges) = sum(codomain charges).
```

This gives the required rules directly:

```text
A-matrix:
    q_left + q_physical = q_right

MPO site:
    q_left_auxiliary + q_bra = q_ket + q_right_auxiliary

environment:
    q_bra_bond = q_ket_bond + q_mpo_auxiliary
```

The prototype does not encode these signs into block keys. Orientation is
derived from boundary membership, while `Dual<S>` toggles the charge
contribution independently. `Dual<S>` preserves the underlying basis
occurrence order and dimensions; operations which observe a charge obtain
`dual(q)`. The `DualSpace` concept makes explicit duality discoverable.

`repartition<Side, End, Count>(tensor)` bends `Count` legs (one by default)
around the chosen end and toggles their duality. The bosonic
[`transpose(tensor)`](conventions.md#drawing-cyclic-order-and-bends)
bends every leg, exchanging the two sides and reversing the order on each
without conjugating the values. Both operations borrow the numerical
payload. A view may sort a transformed logical key index and may expose a
moved dense axis through `layout_stride`. A mapped view owns its boundary, key,
and dense-block descriptor metadata, so temporary mapped views can be composed
without retaining intermediate view objects. It also retains the ultimate
source leaf-allocation context independently of the block descriptors. An empty
mapped CUDA tensor therefore still identifies its device resources for result
allocation and provider planning. Owning tensor rvalues remain rejected because
destroying the owner would invalidate the numerical payload and allocation
context.

`permute<Axis...>(tensor)` uses flattened codomain-then-domain positions and
gives the source factor at every output position. The first bosonic operation
permutes within domain and codomain only. Moving a factor across the boundary
is not a permutation: use `repartition`. A non-edge factor can therefore be
moved to an edge with `permute` and then bent explicitly with `repartition`.
`as_block_tensor_view(tensor)` is the identity form: it copies the source
boundary, key, and block-descriptor metadata into a value-retained borrowed
view without changing axis order or copying numerical payload.

`adjoint(t)` exchanges the domain and codomain, preserving order and explicit
duality within each side. The mapped key and dense axes follow the new boundary.
`conj(t)` keeps the original boundary and key order. Both operations borrow the
numerical blocks. Complex values are conjugated on access, and a second
conjugation cancels the first. A real adjoint can retain writable access from a
mutable source. Numerical conjugation and complex adjoints expose read-only
blocks. Both views can serve as inputs to host block contraction.

For bosonic U(1), the per-block bend factor is one. Non-abelian, fermionic, or
braided extensions may add pivotal, `1j`, recoupling, or exchange factors to
the transformed block metadata and kernel lowering. They must not silently
fold those factors into the stored tensor elements.

## 5. Block Coordinates and Dense Axes

Logical boundary legs, block-selection coordinates, and numerical dense axes
are distinct. A space contributes a key coordinate only when a block must
select among several structural choices. It contributes a dense axis only when
the selected choice contains numerical multiplicity:

| Space | Block-key coordinate | Dense-block axis | Charge contribution |
|---|---|---|---|
| `BlockSpace` | canonical sector index | sector dimension | sector `QNum` |
| `IrregularSpace` | stored block index | block dimension | block `QNum` |
| `LocalSpace` | ordered state index | none | selected state `QNum` |
| `QNumSpace` | none | none | fixed stored `QNum` |
| `DenseSpace` | none | full dense extent | identity |

An `IrregularSpace` key uses the block index, not only its `QNum`, because
repeated and out-of-order blocks are distinct structural occurrences.
Likewise, repeated charges in a `LocalSpace` remain distinct state indices.

`BlockKey` is an opaque value with deterministic lexicographic ordering. Its
initial representation may contain a fixed-size array of the selected factor
indices, but callers must not depend on that representation. A later coupling
or fusion descriptor must be addable without changing operation-level code.

Coordinates are ordered first by the codomain factors from left to right, then
by the domain factors from left to right, skipping factors that do not have a
block coordinate. Lexicographic key ordering compares those coordinates in that
order. A future coupling descriptor follows the factor coordinates and
participates only after they compare equal. This order is part of the logical
key contract even when storage uses a different lookup or memory arrangement.

Dense-block axes follow the same boundary order while independently skipping
factors without numerical multiplicity. Thus an MPS block for
`(BlockSpace × LocalSpace) ← BlockSpace` is a matrix with left-bond rows and
right-bond columns, while a four-`LocalSpace`
MPO block is a rank-zero mdspan backed by one scalar. The dense mdspan extents
are derived entirely from the key and boundary spaces. Block records do not
independently own a second, potentially inconsistent copy of those extents.

## 6. Legal, Stored, and Resident Blocks

These are separate states:

- **Legal:** the key is in range and satisfies the symmetry selection rule.
- **Stored:** the tensor has a numerical block for that legal key.
- **Resident:** the stored block is available at a particular execution
  location.

Using an illegal key in an operation which requires legality is a contract
error. A legal but unstored block has the exact mathematical value zero. A
stored but non-resident block is not zero; later distributed storage must
obtain it from its recorded location.

Sparse contraction derives charge conservation from its inputs and the
matched bond. It can store a legal key even when the sum on either result
boundary exceeds the inline `QNum` range. For example, contracting two
one-block tensors over a neutral bond can leave two charges `q` on each
side. The result needs no packed value of `q + q`. The public key-list
constructor and `is_legal(key)` compute those sums explicitly and throw
`std::overflow_error` if a sum does not fit. Stored-key lookup needs only
the coordinates.

For representable charges, the key queries behave as follows.

- `is_legal(key)` returns `false` for an out-of-range or charge-forbidden key;
- `contains(key)` returns `false` for either an illegal key or a legal unstored
  key;
- `find_block(key)` returns no block in either case.

Operations which require a legal or stored key retain explicit preconditions.
In particular, sparse-builder insertion rejects an illegal key and
`block(key)` requires that the key is stored. This separation lets callers
probe untrusted or generated keys without weakening construction and direct
access contracts.

This distinction permits the same mathematical boundary to support both MPS
and environment representations:

- an A-matrix storage normally stores every legal block;
- an MPO site stores a sparse subset of legal scalar blocks;
- an environment stores the subset produced by its MPO and MPS connectivity.

Completeness is a guarantee of the storage implementation, not another
top-level `BlockTensor` template parameter.

## 7. Storage Concepts

Every storage implementation models `BlockTensorStorage`. A positive
refinement advertises complete global coverage:

```cpp
template<class Storage>
concept CompleteBlockStorage =
    BlockTensorStorage<Storage> &&
    Storage::stores_all_legal_blocks;

template<class Storage>
concept SparseBlockStorage =
    BlockTensorStorage<Storage> &&
    !Storage::stores_all_legal_blocks;
```

Ordinary `BlockTensorStorage` permits legal blocks to be absent. A separate
public pattern tag such as `SparseBlocks` or `CompleteBlocks` is unnecessary.
Concrete storage types expose the trait as part of their contract.

`BlockTensorStorageFor<Storage, T, KeyCount, DenseOrder>` requires mutable and
const block values satisfying `MutableRankedTensorView` and `RankedTensorView`.
Each view exposes its immediate or descriptor-backed mdspec without itself
modeling `MdspecLike`. The positive execution and placement refinements are:

```cpp
LocalBlockStorageFor<Storage, T, KeyCount, DenseOrder>
ImmediateLocalBlockStorageFor<Storage, T, KeyCount, DenseOrder>
AsyncLocalBlockStorageFor<Storage, T, KeyCount, DenseOrder>
DistributedBlockStorageFor<Storage, T, KeyCount, DenseOrder>
```

The local refinement excludes distributed ownership without constraining the
leaf memory domain or acquisition model. The immediate refinement additionally
requires actual mdspans. The async refinement requires one
`Async<Tensor>`-like value per block in this first implementation. The
distributed refinement is the compile-time seam for a later placement-aware
policy. Completeness, sparse layout, execution mode, leaf memory kind, and
distribution remain separate properties even when one concrete `Storage` type
combines them.

The base concept requires the semantic capabilities used by `BlockTensor`, not
one prescribed container representation. A conforming storage provides:

- its scalar value type and an exact match with the owning tensor's `T`;
- `stores_all_legal_blocks` as a compile-time boolean;
- a block execution policy selecting serial or scheduler-batch work grouping;
- ownership of every buffer referenced by its stored-block records;
- canonical iteration over stable `(BlockKey, block binding)` records;
- lookup by `BlockKey` without inserting or changing structure;
- const and mutable dense-block TensorViews with the correct value semantics;
- retainable read and write access to the buffers needed by submitted work.

Public sparse constructors sort caller-supplied keys and reject duplicates,
out-of-range coordinates and forbidden charges. Complete constructors test
the selection rule once per candidate in lexicographic order. Contraction
and trace worklists produce sorted, unique result keys, and addition takes
the ordered union of two valid key sets. These operations can allocate
sparse results directly from their canonical keys. Transfers preserve the
source key sequence, including for complete storage.

Every new layout checks that each block extent fits the index type
and that the product fits in `std::size_t`. Packed storage uses that product
when computing offsets and checks for overflow in alignment and the total
size. Storage must preserve the keys and extents exactly.

The concrete record, lookup container, mapping type, buffer
partition, and access-token types are associated implementation details and may
differ between host, CUDA, and distributed policies. The first implementation
must express these requirements as checked concepts or equivalent compile-time
diagnostics; it must not rely only on prose or naming convention.

`stores_all_legal_blocks` always describes the global mathematical block set.
A future distributed complete storage may keep only some blocks on each MPI
process while its replicated global layout accounts for every legal block.

The storage implementation owns three related mechanisms:

```text
stored key set
    canonical complete enumeration or canonical sparse subset

layout
    block key -> buffer, offset, mapping, location

buffers
    allocations, ownership, access state, and lifetime
```

They are constructed together, but their meanings remain distinct.
Completeness may enable one packed allocation; it does not require one.

## 8. Initial Host Storage

The implemented slice provides six sparse host policies and two packed-complete
host policies. All use:

- canonical block-key ordering;
- numerical zero in every stored block after ordinary construction;
- explicit `uninitialized` construction for outputs and scratch space, whose
  numerical elements must each be written before being read;
- stable block bindings after construction.

`SeparateSparseBlockStorage` owns one column-major dense `Tensor` for each
stored key. `PackedSparseBlockStorage` owns one contiguous allocation and one
canonical offset per stored key. Both accept an explicit key set, reject
illegal keys, sort it canonically, and reject duplicate keys before allocation.
The packed policy is the likely default for sparse scalar-block MPO sites; the
separate policy is the simplest baseline for early block operations and
comparison tests.

`PackedDiagonalBlockStorage` also accepts an explicit sparse key set, but it
stores only entries for which every dense index within a block is equal. A
rank-N block with extents `(d0, ..., dN-1)` therefore owns
`min(d0, ..., dN-1)` values; rank-zero blocks own one value. The accessor
presents the full logical block, returning exact zero for structural
off-diagonal entries. This representation covers ordinary rectangular
diagonal morphisms and higher-rank copy tensors without allocating structural
zeros. It does not infer which logical blocks exist: the BlockTensor key set
continues to carry that symmetry structure explicitly. `diagonal_values(key)`
returns a span on the host and a deferred rank-one tensor view on CUDA.
The CUDA view shares the block's completion tracking. Each logical rank-N
block models `DiagonalMdspecLike`, and
`diagonal_components(block.mdspec())` exposes the rank-one strided physical
values to specialized dense kernels. Through the full mutable block view,
assigning zero to an off-diagonal element is permitted, while assigning a
nonzero value violates the storage precondition.

`ParallelSeparateSparseBlockStorage` uses the same independently owning block
representation as `SeparateSparseBlockStorage`, but selects synchronous
scheduler-batch execution for block operations. Pairwise contraction groups
the worklist by result key and executes one batch item per result block.
Every contribution to that block stays in the same item and retains canonical
accumulation order, so no two items write the same dense block. The active
scheduler controls serial debug ordering or TBB parallelism, and the result is
fully computed when `contract` returns.

`ParallelPackedSparseBlockStorage` applies the same synchronous execution
contract to `PackedSparseBlockStorage`. The packed allocation and its offsets
remain fixed during a batch, and distinct output-block items write disjoint
element ranges. It is useful for temporary vectors that need both canonical
packed allocation and block-level scheduling. Host storage exposes ordinary
offset mdspans. `CudaStorage` creates one physical allocation partitioned into
one logical `CudaBuffer` per block. Those logical buffers share allocation
lifetime but retain independent completion ledgers, so different scheduler
items may submit work for disjoint blocks on different CUDA streams.

`PackedCompleteBlockStorage` uses the same contiguous representation but does
not accept an explicit stored-key set. Its owning `BlockTensor` enumerates every
symmetry-legal key in canonical order and constructs the packed offsets once.
`ParallelPackedCompleteBlockStorage` adds the same synchronous disjoint-block
batch execution policy. For CUDA leaf storage it uses the same independently
synchronized logical block partition as the parallel sparse policy. These
policies provide the compile-time
`CompleteBlockStorage` guarantee used by transient DMRG centers and their
Krylov vectors; sparse MPO and environment storage remains independent.

**Zero padding is a storage invariant.** For packed sparse and complete
storage, `BlockAlignment` specifies the byte alignment of each block start.
The element range `[block_ends()[i], offsets()[i + 1])` lies outside the
block payload. Construction zeros every such gap, even with `uninitialized`.
Block views exclude the gaps. Whole-buffer kernels may read them, so raw
writes through `storage().buffer()` must preserve zero padding. Either sign
of zero is valid for each real or imaginary component.

On CUDA, `set_zero` can clear the whole allocation. With padding, `scale`,
`assign_scale` and `axpy` use the blockwise path for non-finite factors
because multiplying zero by infinity or NaN produces NaN. Debug builds
check the gaps on the device before allocation-wide `norm_host` and
`inner_product_host` calls. Only the check flag is copied back for each
padded input.

For packed CUDA storage, compatible fixed linear operations use one aggregate
buffer access and one elementwise kernel rather than dispatching one kernel per
block. Exact-layout inner products and norms use one cuBLAS level-one call.
Inputs with different key patterns or physical offsets, mapped BlockTensor
views, unsupported scalar operations, and allocations larger than the cuBLAS
level-one integer ABI retain the ordinary blockwise path.
The aggregate access publishes one shared completion to every logical block
ledger, so subsequent independent block scheduling remains valid.

`AsyncSeparateSparseBlockStorage` owns one `Async<ColumnMajorTensor<...>>` per
stored key. Its `block(key)` result is a TensorView whose borrowed data
descriptor identifies that exact async value. The view does not keep the owning
`BlockTensor` alive. Submitted operations obtain `ReadBuffer` and `WriteBuffer`
capabilities from the async value; those capabilities retain the storage,
selected epoch, and failure propagation state. This literal per-block
`Async<Tensor>` representation is useful when individual numerical values must
remain pending. It is distinct from the lower-overhead synchronous batch policy.

A sparse value may happen to store all legal keys, but that runtime fact does
not give its policy the compile-time complete-storage guarantee.

`legal_block_keys()` returns those keys in canonical order for structural
planning or explicit sparse materialization. Like
`legal_block_count()`, it scans the full Cartesian product of key-bearing
boundary factors and is not intended as a repeated hot-path query. A
charge-indexed implementation may replace this scan without changing the
observable key order.

A zero extent does not remove a structurally legal key. For example,
`DenseSpace(0)` contributes no key coordinate but produces a zero-element
dense axis in each otherwise legal block. Complete storage retains the block
record and a valid zero-size dense descriptor, although several such records
may share the same packed offset and consume no scalar storage.

By contrast, an empty `BlockSpace`, `IrregularSpace`, or `LocalSpace` has no
coordinates. A boundary containing such a factor has an empty Cartesian key
space and therefore no legal or stored blocks. Empty domain and codomain values
represent the tensor unit and produce one coordinate-free key; its block is a
rank-zero scalar.

The complete and sparse forms may share implementation helpers. They remain
distinct concrete storage contracts so `CompleteBlockStorage` can provide a
compile-time guarantee to algorithms and to the `AMatrix` alias.

The layout must not assume that a future complete storage has only one buffer.
A CPU/GPU placement may partition all legal blocks among a host allocation and
one or more allocations per device.

## 9. Construction and Structural Mutation

Block structure is fixed after construction:

- boundary factor types and order do not change;
- space sectors, states, and extents do not change;
- the stored key set and buffer bindings do not change;
- numerical block values remain mutable;
- leg labels may be changed explicitly without changing structure.

A later sparse builder will collect keys and optional initial values before
allocating:

```cpp
auto builder = make_block_tensor_builder<T>(symmetry, codomain, domain);
builder.add_block(key);
auto tensor = std::move(builder).build(storage_configuration);
```

Complete construction derives the key set from the boundary and selection
rule. Operations which change sectors, truncate bonds, or change the stored
pattern construct or replace a tensor rather than inserting blocks into a live
layout.

For the implemented slice, the sparse constructor accepts the complete stored
key list directly and performs the same validation before allocating:

```cpp
using Matrix = BlockTensor<double, Codomain<BlockSpace>, Domain<BlockSpace>,
                           PackedSparseBlockStorage<>>;
Matrix zero(symmetry, Codomain{rows}, Domain{columns}, keys);
Matrix output(uninitialized, symmetry, Codomain{rows}, Domain{columns}, keys);
auto another_zero = zero.allocate_like();
auto scratch = zero.allocate_like(uninitialized);
```

The tag is first for all sparse and complete constructor forms, including
constructors with an explicit leaf allocation context. It does not change the
stored keys, selection rule, placement, or tensor type. `allocate_like` is
available for packed dense storage and preserves its validated layout and leaf
allocation context; its ordinary form creates zeros and its tagged form leaves
payload values unspecified. Copies and numerical result operations request
uninitialized allocation internally and supply their own values.

The optional sNaN fill and initialization-tool annotations follow the same
[configuration and element policy as dense tensors](../tensor/scalar_policy.md).
Diagnostic filling never poisons structural zeros or packed alignment padding.
Compressed diagonal storage initializes only its physical diagonal components;
its off-diagonal zeros remain accessor semantics. Async separate storage
constructs each block value with the selected policy, and CUDA initialization
publishes completion through the existing buffer access tracking.

This rule keeps block descriptors stable and avoids structural mutation while
async work may still retain buffer access.

## 10. Block Access

The owning tensor exposes boundary and stored-block structure without
pretending to be one dense tensor:

```cpp
tensor.symmetry();
tensor.domain();
tensor.codomain();
tensor.order();
tensor.stored_block_count();

tensor.is_legal(key);
tensor.contains(key);
tensor.find_block(key);
tensor.block(key);       // precondition: stored
tensor.block_by_ordinal(ordinal);

tensor.async_block(key); // only AsyncLocalBlockStorageFor
tensor.async_block_by_ordinal(ordinal);
```

`BlockTensorView` is the common algorithm contract for this structure. It
requires immutable boundary metadata, a canonical sorted stored-key sequence,
stable ordinal lookup, and a dense `TensorView` for each stored block. Owning
`BlockTensor` and mapped permutation or repartition views model the same
concept; mutability, immediate access, and per-block async access are separate
refinements. `BorrowedBlockTensorView` separately states that block descriptors
materialized from a temporary view remain valid after that view is destroyed;
the ultimate numerical payload owner must still outlive them.

Const access yields read-only block value semantics. Mutable access is
available only from a mutable tensor.

`BlockTensor` does not model dense `TensorView` or `MdspecLike`. Each returned
block models `TensorView`, but not `MdspecLike`; its `.mdspec()` exposes the
normalized dense descriptor. A host block's mdspec may already be an mdspan.
CUDA and other deferred storage use descriptor-backed mdspec metadata.

Canonical block ordinals are stable for the lifetime of the tensor because
block structure is immutable. Worklists retain `BlockKey` values for logical
identity. Pairwise matching also records the ordinals of the two input blocks
in the operands' own key order, including for mapped views.

Generic algorithms iterate stored blocks or use `find_block`. Algorithms
constrained to `CompleteBlockStorage` may use legal-key iteration and direct
block access without presence probes.

### Implemented linear operations

The first structure-preserving numerical surface is:

```cpp
set_zero(tensor);
scale(tensor, factor);

copy(output, input);
assign_scale(output, factor, input);
add(output, lhs, rhs);
add_inplace(output, input);
axpy(output, factor, input);

auto sum = add(lhs, rhs);
auto value = inner_product(lhs, rhs);
auto magnitude = norm(tensor);
```

For immediate host tensors an existing output sets the working precision.
Wider inputs are rounded, and narrower inputs need `assume_exact`. In-place
operations read the output at its own precision. Allocating `add`,
`inner_product` and `inner_product_host` infer the precision from unmarked
inputs. For example, `inner_product(assume_exact(a), b)` returns a `double`
scalar tensor for `float` blocks `a` and `double` blocks `b`. With two marked
runtime inputs, convert one first with `at_precision(assume_exact(a), p)`
to supply a finite precision. Exact fractions in ordinary linear operations
retain their scalar arithmetic rules. When all inputs are unmarked and have
the working type and precision, the operation reads their blocks directly.

`norm` keeps the source tensor's declared precision through `assume_exact`
and mapped views, including when all entries are zero or no blocks are stored.
For example, `norm(adjoint(assume_exact(a)))` and `norm(assume_exact(adjoint(a)))`
both have the precision of `a`. An unlabelled source gives an unlabelled result.

For native floating-point blocks, `scale`, `assign_scale` and `axpy`
convert the factor once using the [output precision](../tensor/scalar_policy.md#fixed-precision-inputs-and-decimal-literals).
For example, a `double` block accepts `0.1_mp` or `assume_exact(0.1f)`
and rejects plain `0.1f`. A real factor stays real for complex blocks.

`set_zero` is an overwrite operation implemented with constant fill. It does
not multiply the existing values by zero, because newly allocated storage may
be uninitialized and IEEE NaNs would survive multiplication by zero.

These operations work with owning tensors and borrowed `BlockTensorView`
values. The storage policy determines whether blocks use immediate host
access, deferred device access or independent async timelines. A returned
sum preserves the input execution mode. For matching packed CUDA storage,
`add(lhs, rhs)` uses the left operand's resources and keeps diagonals compressed.
CUDA linear operations accept `assume_exact` at matching scalar types.
For different types, convert first, for example
`add(at_precision<double>(assume_exact(a)), b)`.
Transfers between host and device are explicit.

All operands must have exactly equal symmetry, domain, and codomain values.
Boundary labels and explicit duality therefore participate in compatibility.
Legal but unstored blocks represent exact zero, which fixes the structural
rules:

- zero and in-place scaling retain the existing stored-key pattern;
- a returned sum stores the union of the input key sets;
- a returned sum, norm or inner product of `mpreal` tensors has their common
  precision, and none if an input has none;
- a fixed output must already contain every key needed by the operation;
- extra blocks in an overwritten fixed output are set to zero;
- in-place addition and AXPY leave output-only blocks unchanged; and
- inner products use the intersection of the two stored-key sets.

`DiagonalBlockTensorView` identifies values whose stored numerical blocks are
generalized diagonals. A diagonal fixed or selected output accepts only
diagonal inputs; dense outputs may consume diagonal inputs. Accepted diagonal
updates operate on `diagonal_components(...)` directly rather than iterating
or assigning structural off-diagonal zeros. Norms likewise reduce only the
stored components. Inner products project any strided dense counterpart onto
its diagonal, preserving the compressed operand's structural zeros.

For a dense CUDA destination, copying or assigning a scaled diagonal first
zeros the block and then writes the stored components. Diagonal AXPY updates
only the destination diagonal. The same rules apply on the host for nonfinite
factors. Finite host scaling and AXPY retain their single-kernel dense paths.

Fixed-output structural requirements are checked before any numerical block is
modified. Block structure remains immutable. An unrestricted elementwise
transform is intentionally absent because a function for which `f(0) != 0`
would require materializing every legal but unstored block.

Immediate parallel storage executes independent block operations through the
scheduler batch interface. Per-block async storage schedules mutations on the
corresponding block epoch. The current `inner_product_host` and `norm_host`
reductions are explicitly blocking synchronization points; their rank-zero
Tensor wrappers are `inner_product` and `norm`.

`krylov::BlockTensorVectorOps<Tensor>` uses this surface to define a Krylov
vector space from one owning prototype. Membership requires the exact frozen
symmetry, boundary values, and stored-key pattern. Consequently,
the adapter's `allocate_like` explicitly requests uninitialized values while
preserving block metadata. Packed dense policies preserve the validated layout;
other sparse policies reproduce the frozen key set, while other complete
policies rederive the same canonical legal-key set from the frozen boundaries.
Krylov algorithms must overwrite this output through copy, matvec, or
`set_zero` before reading it. A matrix-free `matvec` cannot silently widen the vector
space or flatten it into a dense tensor.
`krylov::BlockTensorMatrixFreeOps<Tensor, Operator>` adds an owned output-first
operation callable. `vector_dimension` validates membership at entry to
the Krylov space. Debug builds repeat this check during vector operations
and before each matrix-free apply.

### Morphism operations

The first `permute<Axis...>` and `repartition<Side, End>` operations return
zero-copy borrowed views. Both transform boundary values, canonical logical
keys, and dense mdspec axis order while retaining every immediate payload
address or async block epoch identity. Their owned descriptor metadata permits
direct composition through temporary mapped views; the ultimate tensor owner
must still outlive the result.
Permutation is currently the bosonic symmetric-category operation with unit
exchange factor. Non-bosonic exchange remains an explicit future braid.

The first pairwise contraction is:

```cpp
auto result = contract<left_axis, right_axis>(left, right);
contract<left_axis, right_axis>(output, left, right);
```

It contracts only the last domain factor of `left` with the first
codomain factor of `right`; the explicit axes must name those adjacent factors.
The two space values must be exactly equal, including labels and explicit
duality. The result boundary is:

```text
codomain = left.codomain + right.codomain_without_first
domain   = left.domain_without_last + right.domain
```

For a coordinate-bearing contracted space, only blocks with the same basis or
sector coordinate are paired. The dense strided kernel contracts the degeneracy
axis of a `BlockSpace` or `IrregularSpace`. `LocalSpace` and `QNumSpace`
add no artificial dense axis. Their contributing scalar or external-axis
blocks are multiplied and accumulated directly. With sparse output storage, the operation builds blocks
only from stored contributing pairs. With complete output storage, it allocates
every legal result block and sets legal blocks without contributions to zero
at the operation precision. Neither path materializes a whole-tensor dense bridge.
`PackedSparseBlockStorage<>` is the default host output; callers may select a
different immediate host output policy as the third template argument. The
packed-complete policies use this path for transient complete centers. Parallel
policies group all contributions to one output block into one synchronous batch
item and return only after every output block is complete.

The fixed-output form preserves the output's existing structure, which is the
required convention for Krylov `matvec`. It validates the exact result symmetry
and boundaries and verifies that the output stores every worklist result key
before modifying numerical data. The first contribution overwrites each
produced block, later contributions accumulate, and output-only blocks become
zero. Therefore an exact-pattern output incurs no preliminary whole-vector
zero pass. Output storage must not overlap either input; direct same-object
aliases are rejected.

An immediate-host grouped form contracts a planar adjacent factor group:

```cpp
auto result = contract_adjacent<count>(left, right);
contract_adjacent<count>(output, left, right);
```

It contracts the last `count` domain factors of `left` with the first
`count` codomain factors of `right`. Every paired space value must be exactly
equal. All paired block coordinates are matched together and all paired dense
degeneracy axes are contracted together. The host BLAS path can
[share packed inputs across products](../linalg/tensor_contraction.md#grouped-host-block-products).
Other cases use ordinary dense contraction dispatch for each pair. The
single-factor `contract<left_axis, right_axis>` interface remains the explicit
axis form and has the same sparse semantics.

For arbitrary pairs, [`contract_pairs` and `partial_trace`](block_tensor.md#positional-contraction-and-partial-trace)
use zero-based positions in the original codomain-then-domain order. Their
local synchronous operands must satisfy `BosonicAbelianBlockTensor`. A
positional contraction delegates to the grouped form after permutation
and counted bends. A positional trace closes the selected output/input
pairs through successive planar traces.

An owning synchronous contraction result uses packed sparse storage over the
left input's leaf storage by default. If that leaf exposes an allocation
context, the result is constructed in the same context. For CUDA this preserves
the selected device and resource installation rather than allocating from the
process-wide default device. Explicit `OutputStorage` selection remains
available and uses the source context when that storage accepts it.

When both inputs use `AsyncSeparateSparseBlockStorage`, the same `contract`
front end retains the left input's async storage policy by default and returns
its `BlockTensor` structure immediately. The precision rules above apply to
contractions and linear operations. The async contraction accepts rank-two
dense blocks with a `BlockSpace` degeneracy contraction and natural GEMM
output axis order. It schedules `assign_product` for the first
contribution to an output block and `add_product` for later contributions.
Different output blocks have independent epoch queues; contributions to one
output block serialize on that block's writer timeline. The selected output
storage supplies the backend list. Runtime-precision blocks use its leaf
GEMM selector, including the in-place product for ordinary `mpreal` and
`complex<mpreal>` blocks at finite precision. Submission requires an active
async scheduler. Other dense orders, coordinate-only contracted legs, mapped input
views, nontrivial output permutations, packed async storage, device-only blocks,
and custom accessors remain outside this first async overload.

## 11. Async and Kernel Lowering

`Async<BlockTensor<...>>` and storage-level asynchronous blocks solve different
problems. The outer wrapper is optional and is needed only when tensor structure
itself is pending, for example after dynamic truncation or async loading. CPU
block parallelism, CUDA submission, and MPI distribution do not require an
outer async wrapper when the boundary and stored key set are already known.

Storage controls physical layout, complete-versus-sparse guarantees, dense leaf
storage, execution context, and placement. The planned controlled families are:

- serial CPU storage with immediate host mdspans and reliable inline kernels;
- parallel CPU storage with immediate blocks and synchronous scheduler batches
  grouped by independently writable output;
- per-block async storage for values that need independent epoch timelines;
- CUDA storage with packed block data, CUDA mdspec lowering, one shared physical
  allocation, and device completion tracked independently for each logical
  block buffer; and
- `MpiBlockStorage<LocalStorage>`, with globally replicated logical placement
  metadata and each mutable dense block wholly owned by one MPI process.

MPI storage delegates local work to its node-local serial, parallel CPU, or
CUDA storage. A dense leaf kernel sees only local resolved blocks; it never sees
a remote or distributed dense operand. MPI therefore does not imply
`Async<BlockTensor>`.

Storage buffers use retainable ownership and access state so scheduled work
outlives borrowed block descriptors safely. Packed CUDA storage validates its
disjoint static partition at construction. Child buffer descriptors retain the
shared allocation while preventing a whole-allocation access ledger from
bypassing their per-block completion domains. A future packed async host policy
may use an analogous subrange or coalesced-group hazard representation without
changing logical boundaries.

Numerical lowering follows:

```text
BlockTensor operation
    -> validated block worklist
    -> storage binding and placement records
    -> block TensorViews carrying dense backend policy
    -> fixed block mdspec operands plus retained owner/epoch capabilities
    -> backend-domain leases
    -> mdspan dense kernels
```

BlockTensor-level operations select legal block combinations. Dense kernels do
not decide quantum-number compatibility and must never receive a silent dense
projection of the entire symmetry-aware tensor.

Pairwise contraction stably sorts the products by result key once per call.
Within each group, products retain their original left-major, right-minor
order. The first product initializes the block and the rest accumulate into
it. Scanning the groups gives the unique sparse result keys and their
ordinals. For complete or fixed storage, a forward scan of the stored keys
accounts for additional blocks, which receive zero. A repartitioned result
also needs its distinct keys ordered in the owning tensor's boundary order.
The worklist lasts only for this call.

## 12. Initial Tensor-Network Aliases

The implemented aliases in `src/uni20/tensor_network/site_types.hpp` are:

```cpp
MpsSite<Scalar, LeftBond, Physical, RightBond, Storage>
MpoSite<Scalar, LeftAuxiliary, OutputPhysical,
        InputPhysical, RightAuxiliary, Storage>
MpoEnvironment<Scalar, BraBond, Auxiliary, KetBond, Storage>
TwoSiteCenter<Scalar, LeftBond, LeftPhysical,
              RightPhysical, RightBond, Storage>
TwoSiteLocalOperator<Scalar, LeftPhysical, RightPhysical, Storage>
ScalarEnvironment<Scalar, Storage>
```

`MpsSite` has boundary `(left bond, physical) ← right bond`.
The two-site center has three outputs `(left bond, p₁, p₂)` and the right
bond as input. For either tensor the dense rows are left-bond states and
the columns are right-bond states. An `MpoEnvironment` has boundary
`(bra bond, dual(auxiliary)) ← ket bond` and dense axes `(bra bond, ket bond)`.

The `MpoSite` codomain order is `(left auxiliary, bra)` and its domain order is
`(ket, right auxiliary)`. All four factors are `LocalSpace`, so each stored MPO
block is scalar and the stored block pattern is inherently sparse.

An `MPO` is a chain of `MpoSite` values. It validates exact equality of each
site's right auxiliary space with the next site's left auxiliary space. The
chain is a separate owner and is not another spelling of one `BlockTensor`.

`LocalTwoSiteEffectiveHamiltonian` permutes the center's
two physical outputs to the front and applies the local operator with
`contract_adjacent<2>(op, physical_first)`. It restores canonical output
order by permutation. It supplies the output-first callable required by
`krylov::BlockTensorMatrixFreeOps`. The general `TwoSiteEffectiveHamiltonian`
joins two `MpoSite` values and two `MpoEnvironment` values into a fixed-center
R/A/B/C coefficient plan. It snapshots and coalesces the sparse
`f(r,a,b,c)` entries. The current backend prepares its right-first `(B,C)`
grouping, output order, and intermediate workspace once when the effective
Hamiltonian is constructed. Immediate host and packed CUDA centers retain
their respective leaf storage in that workspace. Repeated Krylov applications
reuse that state and batch independent output blocks through dispatched dense
contractions; the path neither flattens the center nor constructs a high-rank
BlockTensor intermediate. The logical plan retains canonical block keys rather
than storage
ordinals; backend preparation binds those keys to the concrete operands. Each
application overwrites every stored output block, filling blocks without a
contributing term with zero to preserve the implicit-zero sector semantics.

`make_identity_mpo_environment`, `extend_left_environment`, and
`extend_right_environment` provide the first environment-construction
primitives. They join only stored environment, MPS, and MPO keys, allocate the
reachable output pattern, and lower each dense contribution through ordinary
tensor contraction dispatch. The bra MPS site is conjugated lazily. Primary
overloads permit distinct bra and ket sites; convenience overloads use one MPS
site for both. An explicit-context identity constructor supports
descriptor-backed storage. Derived environments inherit the prior environment's
allocation context whenever the result storage accepts it, so an enrolled
non-default CUDA device is not replaced by the runtime default.

## 13. Deferred Extensions

The first prototype deliberately defers:

- non-abelian fusion multiplicities and coupling descriptors;
- recoupling, braiding, and category-dependent block factors;
- scaled views and non-bosonic boundary transformations;
- mixed CPU/GPU, packed async, multi-device CUDA, and MPI storage;
- replicated immutable block tensors;
- coalescing and placement across devices or MPI ranks;
- asynchronous and distributed block SVD, and CUDA block SVD for scalar types
  wider than real or complex `double`;
- runtime-order Python-facing tensors.

The opaque block key, explicit boundary orientation, storage concepts, and
mdspec block interface are required now specifically so these features remain
additive.

## 14. Required Prototype Tests

The implemented immediate tests exercise the tensor-unit scalar, rank-one identity-sector
selection, `BlockSpace` and `IrregularSpace` block extents, `LocalSpace` coordinate-only states,
coordinate-free charged `QNumSpace` factors, explicit dual spaces, MPS matrix
blocks, rank-zero MPO blocks, canonical sparse keys, repeated local charges,
legal-but-unstored blocks, mutable and const access, empty boundary factors,
packed offsets, dense-block extent validation, and construction failures.
Repartition tests additionally prove transformed-key sorting, direct
transformed selection rules, unchanged payload addresses, dense-axis stride
permutations, const propagation, and left/right bend involution. Permutation
tests cover boundary types and labels, key resorting, dense strides, inverse
permutations, and the tensor unit. Pairwise contraction tests cover both input
storage policies, packed and separate output, dense matrix multiplication,
adjacent two-factor contraction with two dense degeneracy axes,
cross-sector sparsity, repeated local-state accumulation into a rank-zero
result, exact-space rejection, planar external-boundary order, and synchronous
scheduler batching grouped by output block under both a recording debug
scheduler and a TBB scheduler.
Linear-operation tests cover sparse zero semantics, union-pattern result
construction, fixed-output containment checks before mutation, exact boundary
compatibility, complex conjugate-linear inner products, stable multi-block
norms, mapped views, all immediate storage policies, and per-block async
updates and reductions.
Block-SVD tests cover global selection across charge sectors, repeatable kept
and complement materialization, paired and side-specific null spaces,
reconstruction for real and complex scalars, repeated-charge boundary
fragments, fixed-charge and dual fixed-charge factors without key coordinates,
implicit zero blocks, and empty selections.
Higher-order regressions in `tests/symmetry/test_block_tensor_high_order.cpp`
cover order-six contractions with nontrivial U(1) sectors and unequal dense
extents, fixed complete outputs, permutation and repartition views, and copies
from strided views with separate and packed storage. Mixed-space grouped
contractions distinguish tensor order, key-coordinate count, and dense rank;
`4+2` and `2+4` SVDs reconstruct multiple charge fragments through order-five
factors. Async matrix-block contraction is exercised at tensor order six, and
order-nine construction guards against substituting a new small cap. The CUDA
block-tensor tests cover six-axis strided materialization and per-charge SVD of
order-six tensors with matrix blocks and an order-five CUDA-resident factor.
The Krylov adapter tests freeze a two-sector U(1) vector structure, reject
boundary or stored-pattern changes, and run that BlockTensor through the native
symmetric Lanczos solver without dense projection. Its matrix-free operation
uses fixed-output BlockTensor contraction with a block-diagonal U(1) operator.
The first DMRG-shaped integration test applies a U(1) two-site Heisenberg
operator, obtains the singlet through native BlockTensor Lanczos, repartitions
the center to 2/2, materializes its staged block SVD, and reconstructs the
center without losing either charge sector.
The general effective-Hamiltonian test factors the same interaction into
neutral and charge-changing MPO channels, compiles environment/MPO paths into
the fixed center pattern, rejects a non-closed pattern, and verifies
nontrivial dense environment multiplication with scheduler-batched output.
Environment tests construct multi-sector identity boundaries, update a U(1)
Heisenberg product state from both directions, verify complex bra conjugation,
accumulate repeated physical paths, and exercise nontrivial dense bond sizes.
Contraction tests also cover fixed-output structure preflight, output-only zero
blocks, direct alias rejection, async output epoch ordering, and complete
packed output allocation with zero-valued legal blocks that have no contribution.
Async-storage tests additionally cover mdspec const/mutable semantics, stable
epoch identity through permutation, numerical block GEMM, one blocked sector
not preventing an independent sector from completing, and failure propagation
only to a dependent output block.

The completed host prototype must additionally test:

- arbitrary mixtures and orderings of all five supported space types;
- explicit symmetry preservation for empty and dense-only boundaries;
- an empty block, irregular, or local factor producing no legal keys;
- a zero-extent dense factor retaining legal zero-size block records without
  allocating scalar elements;
- rejection of mismatched or unsupported symmetries;
- U(1) and direct-product-U(1) legality from domain/codomain orientation;
- repeated `LocalSpace` charges and repeated `IrregularSpace` blocks remaining
  distinct keys;
- `DenseSpace` contributing no key coordinate and one neutral dense axis with
  its full extent;
- deterministic block-key ordering;
- sparse storage treating missing legal blocks as zero;
- probes returning false or no block for illegal and legal-unstored keys;
- illegal sparse-builder keys and direct access to unstored keys being rejected;
- block extents matching boundary-derived dimensions;
- const and mutable block access;
- label changes preserving storage and changing exact boundary equality;
- A-matrix, MPO-site, and environment aliases satisfying their storage
  requirements.

No test may validate the prototype by flattening symmetry-aware state and then
feeding that dense representation back into the tensor-network path.

## 15. Durable Prototype Invariants

- Domain and codomain orientation determines bosonic abelian charge signs.
- Boundary order, block-key coordinate count, and dense-block order are
  independent compile-time properties.
- All symmetry-bearing spaces agree with the tensor's explicit `Symmetry`.
- Dense axes never erase or invent a symmetry charge.
- Illegal, unstored, and non-resident blocks are distinct conditions.
- Missing legal blocks mean exact zero only for storage which permits them.
- Complete storage is complete globally, not necessarily at each location.
- Block structure and bindings are stable after construction.
- Individual blocks lower through mdspec, retained epoch/owner capabilities,
  and execution-domain leases.
- Whole-tensor dense materialization is never an implicit symmetry fallback.
- `Dual<S>` preserves basis occurrences and dimensions while dualizing observed
  charges.
- Bosonic repartition changes boundary, key, and mdspec mapping metadata without
  changing numerical payload storage or async block epoch identity.
- Bosonic permutation is zero-copy within each morphism side; crossing sides is
  an explicit bend.
- Pairwise contraction matches logical block coordinates before invoking dense
  kernels and preserves every uncontracted boundary occurrence.
