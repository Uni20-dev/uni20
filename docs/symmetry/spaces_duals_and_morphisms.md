# Spaces, Duals, and Tensor Morphisms

The index and composition examples use the implemented [codomain-first convention](conventions.md).

**Status:** canonical design for symmetry-aware tensor spaces and
`BlockTensor`. `BlockSpace`, `IrregularSpace`, `LocalSpace`, `QNumSpace`,
`DenseSpace`, `Space`, `SymmetrySpace`, `Dual<S>`, `Domain`, and `Codomain`
are implemented. Tensors with [unique fusion](categories.md#capabilities)
support [counted bends and transpose](conventions.md#drawing-cyclic-order-and-bends)
as borrowed views for any braiding style.

This note defines how Uni20 represents the mathematical boundary of a
symmetry-aware tensor. It refines the categorical model in
[BlockTensor](block_tensor.md) and
[Axis Labels, Contraction, and Braiding](axis_labels_and_braiding.md). The
mathematics is set out in the long-form reference,
[The Mathematics of BlockTensor](https://github.com/Uni20-dev/uni20/blob/main/docs/latex/block-tensor-mathematics.pdf).

The central decisions are:

> Concrete space values model the `Space` concept directly.

and:

> `Space` versus `Dual<Space>` and `Domain` versus `Codomain` are independent
> distinctions.

`Space<LocalSpace>` wrappers and the proposed
`CoBlockSpace`/`CoLocalSpace`/`CoQNumSpace` family are not part of the intended
design.

## 1. Scope

The full morphism model applies to symmetry-aware tensor-network objects such
as `BlockTensor`. The concrete space vocabulary is also useful outside that
layer: `DenseSpace` describes a symmetry-neutral bundled axis, while the other
implemented spaces retain explicit symmetry metadata.

Bosonic abelian symmetries use the same boundary model as non-abelian,
fermionic, and braided categories. U(1) is a cheap specialization of the
contract, not a separate algebra that must later be replaced.

Four structures remain distinct:

| Structure | Meaning | Example |
|---|---|---|
| Symmetry or category | Fusion, duality, and eventually braid/recoupling rules | bosonic U(1) |
| Space value | Immutable axis structure plus a mutable semantic label | the MPS bond at cut 7 |
| Object duality | `X` versus `Dual<X>` | a bond object and its categorical dual |
| Morphism side | membership in `Domain<...>` or `Codomain<...>` | input and output boundary factors |

A **leg occurrence** is one ordered use of a space in a tensor boundary.
Several occurrences may carry equal space values. Axis positions determine
ordering; labels express intended compatibility between legs.

## 2. Implemented Space Values

`Space` is a concept, not a wrapper or base class. The implemented models are:

| Type | Structure |
|---|---|
| `BlockSpace` | canonical unique `(QNum, dimension)` sectors |
| `IrregularSpace` | ordered `(QNum, dimension)` blocks, including repeats |
| `LocalSpace` | ordered explicit local-state `QNum`s, including repeats |
| `QNumSpace` | one irrep label |
| `DenseSpace` | symmetry-neutral dense extent |

`BlockSpace`, `IrregularSpace`, `LocalSpace`, and `QNumSpace` also model
`SymmetrySpace` because they expose an explicit `Symmetry`. `DenseSpace`
deliberately does not: it is a plain dense axis which contributes no quantum
number to a selection rule.

Examples:

```cpp
using namespace uni20;
using namespace uni20::symmetry; // Symmetry, make_qnum, ...

Symmetry const u1{"N:U(1)"};

BlockSpace bond(
    u1,
    {
        {make_qnum(u1, {{"N", -1}}), 4},
        {make_qnum(u1, {{"N", 0}}), 8},
        {make_qnum(u1, {{"N", 1}}), 4},
    },
    "bond-7");

IrregularSpace projected_bond(
    u1,
    {
        {make_qnum(u1, {{"N", 1}}), 2},
        {make_qnum(u1, {{"N", 0}}), 8},
        {make_qnum(u1, {{"N", 1}}), 2},
    },
    "projected-bond");

LocalSpace site(
    u1,
    {
        make_qnum(u1, {{"N", 0}}),
        make_qnum(u1, {{"N", 1}}),
    },
    "fermion");

QNumSpace total_charge(make_qnum(u1, {{"N", 0}}), "total");
DenseSpace batch(32, "sample");
```

The structural part of every space is immutable after construction. This
ensures that a tensor leg cannot silently change dimension, sectors, or local
state ordering while storage and block maps still depend on it.

### Labels and equality

Every space has a `std::string` label. The empty string is a valid unlabelled
value. Labels need not be globally unique, generated, interned, or stable
across processes.

Exact equality includes both structure and label:

```text
same symmetry/structure + same label       -> equal spaces
same symmetry/structure + different label  -> unequal spaces
```

The label may be replaced with `set_label(...)` without changing structural
metadata. This supports workflows which construct an MPS and subsequently
assign bond labels across adjacent tensors. A network-level operation that
labels a bond must update the two endpoint leg occurrences together.

Structural compatibility is a separate question. A future helper such as
`isomorphic_space(a, b)` may deliberately ignore labels while comparing
symmetry, sectors, multiplicities, local-state order, or dense extent as
appropriate. An operation must choose exact equality or structural
compatibility explicitly; it must not silently discard labels.

There is no `SpaceId`. A process-global or distributed unique identifier would
add construction, serialization, and MPI-coordination requirements without
providing semantics beyond the labels and structure already needed by tensor
operations.

## 3. Space-Specific Invariants

For `BlockSpace`, `IrregularSpace` and `LocalSpace`, a valid symmetry and
valid charges belonging to it are C++ caller preconditions. Constructors
and membership queries check them only in Debug builds. Python bindings
must validate user input at the Python boundary. In all builds, block
dimensions must be positive and `BlockSpace` rejects duplicate charges.

### BlockSpace

`BlockSpace` requires an explicit valid `Symmetry`, including when it contains
no sectors. Construction accepts an initializer list or input range of
`BlockSector` values. Every dimension is positive, every `QNum` belongs to the
declared symmetry, and each `QNum` occurs once. Sectors are stored in canonical
packed-quantum-number order.

### IrregularSpace

`IrregularSpace` also requires an explicit valid `Symmetry`, including when
empty, but preserves its supplied block order and permits repeated `QNum`
sectors. Every block still has positive dimension.

This representation is useful after symmetry projection. Distinct sectors in a
larger symmetry may collapse to the same `QNum` when one component is removed.
The tensor can retain its existing block-sparse segmentation without
immediately repacking data. A [BlockTensor with irregular legs](block_tensor_prototype.md#irregular-legs)
uses these positions in sparse and complete storage, including under `Dual`.
Copies, contractions, traces, changes of boundary, linear operations and
decompositions never merge the blocks of a leg implicitly. Matching legs
require identical labels and the same ordered sequence of charges and
dimensions. Reordering blocks changes the basis.

`regularize(IrregularSpace)` explicitly produces a canonical `BlockSpace`.
For every original block it records the destination block index and half-open
degeneracy range. The label is preserved. Apply
[`regularize_leg(space)`](block_tensor.md#regularizing-one-leg) to copy
tensor entries into those ranges, or its adjoint to split them again.
Joining an irregular leg with another leg gives an unlabelled
`IrregularSpace` with a separate block for each pair in key order.

### LocalSpace

`LocalSpace` requires an explicit valid `Symmetry` and preserves the exact
ordered list of local-state `QNum`s. Repeated quantum numbers are meaningful:
for a physical site, two different basis states may transform in the same
sector.

`regularize(LocalSpace)` explicitly coalesces equal charges into a
`BlockSpace` and returns the block index and within-block offset of every local
state. The label is preserved.

### QNumSpace

`QNumSpace` carries exactly one valid `QNum`; its symmetry follows from that
value. It is useful for one-irrep legs and fixed total-charge boundaries.

### DenseSpace

`DenseSpace` carries an extent and label only. It is useful for batching or
bundling structurally identical symmetric tensors without introducing a
fictitious symmetry charge. A zero extent is valid.

## 4. Object Duality and Morphism Side

A symmetry-aware tensor is a morphism

```text
A : W_0 tensor ... tensor W_(n-1)
      ->
    V_0 tensor ... tensor V_(m-1)
```

An MPS site instantiates these ordered boundaries as follows.

```cpp
auto codomain = Codomain{left_bond, physical};
auto domain = Domain{right_bond};
```

`Domain<Spaces...>` and `Codomain<Spaces...>` are distinct heterogeneous value
types. Each stores its concrete spaces in boundary order. The factor count and
factor types are compile-time properties; the space values, including sector
structure and labels, are runtime metadata. `space<I>()` and `spaces()` expose
that structure read-only. A leg label may be changed explicitly:

```cpp
codomain.set_label<0>("bond-7");
domain.set_label<0>("bond-8");
```

This is the only boundary mutation currently provided. It cannot replace a
space or change its structural metadata. Exact boundary equality compares the
ordered space values and therefore includes labels. Empty `Domain<>` and
`Codomain<>` values represent the tensor unit.

`Dual<S>` is a generic value adaptor over any concrete `Space`. `Domain` and
`Codomain` identify which side of the map contains an object; `Dual<S>` records
object duality independently. The `DualSpace` concept makes that status
discoverable without parallel type families such as `DualBlockSpace`,
`DualLocalSpace`, and `DualQNumSpace`.

The adaptor preserves the underlying basis occurrence order, dimensions, and
label. An operation which observes a quantum number through `Dual<S>` obtains
`dual(q)`. In particular, dualizing a canonical `BlockSpace` does not rebuild
or re-sort it: sector coordinate `i` still denotes the same basis occurrence
and degeneracy range, but its observed charge is dual. This is required for
zero-copy boundary transformations because storage bindings remain attached
to basis occurrences rather than to a newly canonicalized charge list.

Duality is involutive:

```text
dual(dual(X)) = X.
```

The category owns how sectors transform. For bosonic U(1), `dual(q) = -q`.
A general category may also require evaluation, coevaluation, pivotal,
normalization, or braid data.

### All-out boundary form

Selection rules are easiest to state after orienting every boundary leg
outward:

- `Codomain<X>` contributes `X`;
- `Domain<X>` contributes `Dual<X>`.

If `X` is already dual, duality is involutive. Effective outward duality is the
exclusive-or of morphism side and explicit duality.

Dualizing a tensor product reverses order. One canonical all-out ordering for
`A : W_0 tensor ... tensor W_(n-1) -> V_0 tensor ... tensor V_(m-1)` is:

```text
V_0 tensor ... tensor V_(m-1)
    tensor Dual<W_(n-1)> tensor ... tensor Dual<W_0>.
```

For bosonic U(1), a block is legal when:

```text
sum(codomain charges) - sum(domain charges) = 0.
```

For an MPS site `A : (left_bond, physical) ← right_bond`, the condition becomes

```text
q_right = q_left + q_physical.
```

For the built-in factors, `BlockTensor::is_legal` checks the coordinates
and compares the sums of the codomain and domain charges. Construction
also checks [category admission](categories.md#admission).

## 5. Repartition Is Wire Bending

Moving a leg across the domain/codomain boundary is an explicit categorical
operation named `repartition`. It toggles object duality.
`repartition<Side, End, Count>` moves a group of legs at either end.
`repartition<N>` moves the right end of the cut to leave N outputs.
The single-leg cases obey the following identities.

```text
Hom(X tensor A, B)  ~= Hom(A, Dual<X> tensor B)
Hom(A tensor X, B)  ~= Hom(A, B tensor Dual<X>)
Hom(A, X tensor B)  ~= Hom(Dual<X> tensor A, B)
Hom(A, B tensor X)  ~= Hom(A tensor Dual<X>, B).
```

Moving several adjacent factors may reverse order:

```text
Dual<X tensor Y> ~= Dual<Y> tensor Dual<X>.
```

In bosonic U(1), bending is a checked metadata, key-order, and dense-axis-order
operation with unit numerical factor. The numerical payload does not move.
Canonical transformed keys may require a new sorted logical index which maps
to unchanged physical block bindings. A moved dense axis is exposed through a
permuted strided mdspan over the same allocation.

Other categories may attach pivotal maps, twists, phases, `1j` factors, or
recoupling transformations. Those belong in logical block metadata and kernel
lowering. They do not justify rewriting the stored tensor elements. Braiding
uses the same zero-copy key/axis-permutation mechanism plus its category-defined
exchange factor.

`repartition` is distinct from:

- `set_label`, which changes semantic leg compatibility but not structure;
- `conj`, which changes numerical value semantics but does not move legs;
- `adjoint`, which reverses the morphism;
- `braid`, which exchanges strands;
- an arbitrary axis permutation, which may require recoupling or braiding.

## 6. Composition and Partial Contraction

Full contraction is morphism composition. If:

```text
A : X -> Y
B : Y -> Z
```

then:

```text
contract(B, A) = B * A : X -> Z.
```

Partial contraction is tensor product with identities followed by composition.
The implementation need not materialize identity tensors: a checked planner
proves the composition, preserves the external boundary, and lowers it to
block worklists and dense kernels.

The adjacent pair in `contract<left_axis, right_axis>(left, right)` joins the
last input of `left` to the first output of `right`. Their space values must
match exactly. The outputs are those of `left` followed by the remaining
outputs of `right`. The inputs are the remaining inputs of `left` followed by
those of `right`. Grouped contraction extends this rule to adjacent pairs in
the same order.
Stored blocks are paired by the contracted basis occurrence before dense block
kernels run. Missing sparse blocks remain exact zero; no symmetry metadata is
flattened or reconstructed from dense indices.

Before contracting two leg occurrences, the planner validates the relationship
required by the operation. Ordinary composition normally requires exact space
equality, including labels. A structural conversion or explicit isomorphism
may instead request structural compatibility. Axis positions and explicit
contraction pairs determine which occurrences are joined; labels never replace
that ordering information.

For bosonic Abelian tensors, [positional contraction and partial
trace](block_tensor.md#positional-contraction-and-partial-trace) select
original leg positions with `AxisPair`. Opposite-side contractions require
equal spaces. Same-side contractions require dual spaces.

More general networks use the same primitives:

- associating and recoupling tensor products;
- explicit `repartition` operations;
- the implemented zero-copy `permute<Axis...>` within each side in the bosonic
  symmetric category, or explicit braids otherwise;
- tensor products with implicit identities;
- composition;
- categorical trace for closed boundaries.

## 7. Consequences for BlockTensor

The owning type is
`BlockTensor<T, CodomainType, DomainType, Storage, CategoryType>`.
The [category](categories.md) defaults to `symmetry::BosonicAbelian`.

Illustrative U(1) spellings are:

```cpp
template<class T, CompleteBlockStorage Storage>
using AMatrix = BlockTensor<
    T,
    Codomain<BlockSpace, LocalSpace>,
    Domain<BlockSpace>,
    Storage>;

template<class T, SparseBlockStorage Storage>
using MpoSite = BlockTensor<
    T,
    Codomain<LocalSpace, LocalSpace>,
    Domain<LocalSpace, LocalSpace>,
    Storage>;
```

These aliases name space kinds and storage requirements. Each tensor value
carries concrete space values for its ordered domain and codomain leg
occurrences. The same static type can describe every site while runtime labels
distinguish intended bonds, physical legs, impurities, or alternating site
types.

The current owner accepts `BlockSpace`, `IrregularSpace`, `LocalSpace`,
`QNumSpace` and their duals. [BlockKey](../../src/uni20/symmetry/block_key.hpp)
stores one coordinate per `BlockSpace`, `IrregularSpace` or `LocalSpace`
occurrence, including duals.
A fixed `QNumSpace` contributes its charge without a coordinate. Coordinates
follow the outputs from left to right, then the inputs from left to right.
Keys compare lexicographically. There is no coupling descriptor in the
current key. Fusion multiplicities would require additional channel data.

## 8. Decompositions Create Bond Spaces

For an SVD of `A : X -> Y`, Uni20 creates a bond space `B` and returns factors
whose corresponding bond occurrences carry equal copies of `B`:

```text
U  : B -> Y
S  : B -> B
V† : X -> B
A = U * S * V†
```

This equality uses the full nonzero spectrum. For a partial selection the
product gives the retained contribution and the selected states determine
the dimensions of the labelled bond space. The same rule
applies to QR, LQ, polar decomposition, and DMRG bond truncation.

Unlike a global identity token, the value contract is naturally copyable,
serializable, and reconstructible on MPI ranks. A network may subsequently
rename the bond by updating all of its endpoint occurrences.

## 9. Initial Implementation Boundary

[Explicit host and CUDA transfers](block_tensor.md#explicit-host-and-cuda-transfers)
preserve the boundary and stored keys of packed tensors.
The [local storage policies](block_tensor_prototype.md#7-storage-concepts)
include separate host blocks, packed host and CUDA blocks, and per-block
async host storage. Distributed placement remains
a design goal.

Dense materialization is not a fallback for this path. A diagnostic projection
must be explicitly named as leaving the symmetry-aware execution model and
must not feed data back into U(1) DMRG state.

## 10. Durable Invariants

- Concrete space types model `Space`; there is no `Space<...>` wrapper.
- Structural space metadata is immutable; the string label is mutable.
- Exact space equality includes the label.
- `BlockSpace` is canonical; `IrregularSpace` preserves ordered segmentation.
- `DenseSpace` is symmetry-neutral.
- A tensor boundary is an ordered `Domain` and ordered `Codomain`.
- `Space`/`Dual<Space>` is independent of `Domain`/`Codomain`.
- `Dual<S>` preserves basis occurrence indices while dualizing observed charges.
- Repartitioning toggles explicit duality and reverses the order of a group
  of legs bent around the same end.
- Labels validate intended leg compatibility but never determine axis order.
- Block selection enforces charge conservation on the oriented boundary.
- Global planarity belongs to a network or contraction planner.
- Storage placement never erases boundary, space, sector, label, or coupling
  metadata.
- Logical key and dense-axis order may change without changing physical payload
  placement.
