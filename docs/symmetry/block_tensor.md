# BlockTensor: Symmetric Block-Sparse Tensor Design

The type signatures, indices, and operand order below follow the implemented [BlockTensor convention](conventions.md).

The [Bosonic Abelian BlockTensor Prototype](block_tensor_prototype.md)
describes the implemented API, including immediate and per-block async
host storage and packed storage on one CUDA device. This design also covers
proposed extensions for mixed placement, MPI replication and distribution,
fusion trees and braiding.

Related notes:

- `docs/symmetry/spaces_duals_and_morphisms.md` — the canonical space,
  duality, domain/codomain, and contraction model.
- `docs/symmetry/block_sparse_tensor.md` — the two-level tensor + layout linchpin (this note refines it).
- `docs/symmetry/axis_labels_and_braiding.md` — user-facing axis-label policy and explicit braid semantics.
- `docs/architecture/storage_kind_and_location.md` — memory kind (compile-time) vs location (runtime).
- `docs/architecture/ordering_and_backend_lowering.md` — Async owns ordering; CUDA/MPI as lowerings; two-clocks lifetime.
- `docs/symmetry/block_coalescing.md` — single-axis GEMM grouping (the LocalSpace coalescing axis).
- `docs/architecture/execution.md` — mechanism vs policy; the planner owns placement.
- `docs/architecture/backend_dispatch.md` — rationale for type eligibility,
  runtime attempts, and clean decline.
- `docs/symmetry/qnum.md` — `Symmetry`, `QNum`, `QNumList`, `BlockSpace` (the symmetry foundation this builds on).
- `docs/architecture/kernel_dispatch.md` — the `backend_list` walk and the async/scheduler seam this tensor feeds.
- `docs/backends/mpi/persistent_dispatch.md` — persistent immutable objects; the replication model behind `ReplicatedBlockTensor`.

## Summary

`BlockTensor` is a general tensor of arbitrary order (number of legs) whose legs
are **typed** by symmetry role, whose populated sectors are **dense blocks** that are `layout_stride` views
into a small set of shared **buffers**, and whose every block carries a **scalar
coupling factor** in addition to its `(buffer, offset, strides, location)`. The
tensor is **policy-free mechanism**: a block lives fully on one device but may be
placed on any device / MPI rank, and *which* device is a runtime value in the layout.
Storage is split across **two policies** (§1): a compile-time leaf `TensorStorage`
(memory kind, `Cpu`/`Cuda`) on the dense blocks, and the container's
`BlockTensorStorage` (the `Storage` parameter), which fixes the form of the
per-block metadata record — including, for `Mpi<…>` policies, distribution.
**Location** values and the per-block scalar are runtime. Boundary-preserving
transforms are **views** when their categorical lowering permits it: a
compile-time morphism-boundary transform plus lazy per-block op-state and
scalars that lower directly to the BLAS `op` (`N`/`T`/`C`/`R`) and `alpha`.
The per-block scalar is the
multiplicity-free abelian shadow of fusion-tree recoupling, so the same slot that
carries a category-defined bend or adjoint phase today carries a recoupling
transform later.

## 1. Scope and the two-policy storage split

Storage is governed by **two policies**, one per level of the two-level model (§2).
(This replaces an earlier conception that held distribution entirely outside the
type — that conception conflated the storage of an individual dense tensor with
the storage of the block-sparse container.)

- **`TensorStorage`** — the storage policy of a dense block (and of the ordinary
  dense `Tensor`): which memory the data lives in, `Cpu` / `Cuda`. A
  **compile-time** memory kind; it selects legal kernels through
  `kernel_accepts_types`. MPI is
  *not* a `TensorStorage`: a dense tensor striped across MPI ranks is conceivable
  but off-roadmap — dense blocks are sized to be resident on a single node.
- **`BlockTensorStorage`** — the storage policy of the container (the `Storage`
  parameter, §4–§5). It specifies the **form of the per-block metadata record**
  (§6) and, through it, the blocks' `TensorStorage`. `HostOnly` records
  `(buffer, offset, strides)`; `Mpi<Host>` adds the owning MPI rank; `Mpi<Cuda>`
  adds `(MPI rank, device ordinal)` and stores its blocks with
  `TensorStorage == Cuda`.

So **distribution is part of the container's type**, as a compile-time
*capability* of the `BlockTensorStorage` policy, while **placement is runtime**:
under `Mpi<Cuda>` every block lives at some `(MPI rank, device)`, and those are
runtime values in the per-block record. Dispatch keys on the capability
(`is_distributed_v` and friends are compile-time traits of the policy); the
planner and the MPI layer consume the values.

Symmetry safety does **not** depend on the memory kind being compile-time: it lives
in the **leg kinds** (§3), which are always compile-time, so a block moving
CPU↔GPU can never drop its `QNum`. This is what allows a policy like
`HostOrDevice` (§5) to make the kind a runtime per-buffer tag (behind a finite,
closed `Host`/`Device` switch) without losing the `AGENTS.md` §3.5 /
`../architecture/storage_kind_and_location.md` symmetry guarantees.

## 2. Two-level model and the buffer foundation

- **Dense block (leaf).** A lightweight `TensorView` whose mdspec records
  extents, mapping, accessor semantics, and immediate or deferred data identity.
  A block never spans devices (no intra-block slicing across devices). The
  selected backend acquires the execution-domain lease and resolves an mdspan.
- **Block-sparse container (`BlockTensor`).** A structured collection of block
  *views* plus the symmetry metadata (which sectors exist) and the layout (where
  each block lives, how it is stored, and its coupling factor). The container is the
  tensor; the blocks are its populated sectors.

Storage is owned by **buffers** the async runtime hazard-tracks; blocks are
`layout_stride` views into those buffers. This is the `block_sparse_tensor.md`
storage model and carries its three consequences: dual views over one buffer
(individual blocks *and* a wider coalesced operand), buffer-with-subviews hazard
granularity, and **token-pins-storage lifetime** (buffer lifetime released on
completion-token completion, not coroutine return — mandatory for deferred-sync
device execution, per the two-clocks rule in `../architecture/ordering_and_backend_lowering.md`).
The "completion token" is concrete, not an abstraction: the CUDA event recorded at
submission (or the MPI request). Managing it is the `BlockTensorStorage` policy's
job — an async-capable policy frees a device buffer only after the event signals
the buffer is no longer in use, and then frees asynchronously.

`BlockTensor` sits directly on the buffer-with-subviews foundation, not on the
user-facing dense `Tensor` owner. Block access materializes a TensorView over a
storage record so ordinary dense dispatch can retain leaf backend policy until
mdspec normalization. Dense `Tensor` is a sibling owner over the same buffer
kind, not a required part of the container representation.

## 3. Morphism boundary and space kinds

**Terminology.** An individual ordered index occurrence is a **leg**; the total
leg count is the tensor's **order**. The word "rank" is avoided on the tensor
side — it survives only in mdspan's own `rank()` (which means the order) — and
**"MPI rank" is always written qualified**, never bare.

`BlockTensor` is a morphism with an ordered `Domain<...>` and ordered
`Codomain<...>`. These boundary value templates are implemented for concrete
`Space` factors. They preserve factor types and order, expose structural space
values read-only, and permit explicit per-leg label changes. Empty boundaries
represent the tensor unit.

Membership in either boundary is independent of whether the object is
represented as a concrete space or `Dual<S>`. The generic `Dual<S>` adaptor
preserves basis occurrences and dimensions while dualizing quantum-number
observations; `DualSpace` exposes that status to generic code. The obsolete
`CoBlockSpace`, `CoLocalSpace`, and `CoQNumSpace`
proposal conflated these two axes and is not part of this design. See
[Spaces, Duals, and Tensor Morphisms](spaces_duals_and_morphisms.md) for the
canonical rules, including wire bending and all-out boundary orientation.

Each concrete space models `Space` directly:

| Space decomposition | Sectors | Degeneracy | Grounded on | Example use |
|---|---|---|---|---|
| `BlockSpace` | many `(QNum, dim)` | dim ≥ 1, varies | implemented `BlockSpace` | MPS virtual bond |
| `IrregularSpace` | ordered `(QNum, dim)`, repeats allowed | dim ≥ 1, varies | implemented `IrregularSpace` | symmetry-projected bond before repacking |
| `LocalSpace` | ordered QNums (repeats allowed) | 1 per explicit state | implemented `LocalSpace` | physical site index |
| `QNumSpace` | exactly one QNum | 1 | implemented `QNumSpace` | irrep label of an irreducible operator |
| `DenseSpace` | — | dense extent | implemented `DenseSpace` | plain dense or bundled axis |

The structural portion of a space is immutable, while its string leg label may
be changed. Exact equality includes both structure and label. Worked tensor
aliases are:

```cpp
// MPS site: (left_bond, physical) <- right_bond
template<class T, CompleteBlockStorage Storage>
using AMatrix = BlockTensor<
    T,
    Codomain<BlockSpace, LocalSpace>,
    Domain<BlockSpace>,
    Storage>;

// MPO site: (left auxiliary, bra) <- (ket, right auxiliary)
template<class T, SparseBlockStorage Storage>
using MpoSite = BlockTensor<
    T,
    Codomain<LocalSpace, LocalSpace>,
    Domain<LocalSpace, LocalSpace>,
    Storage>;

// Irreducible tensor operator carrying one explicit operator irrep
template<class T, BlockTensorStorage Storage>
using IrreducibleOperator = BlockTensor<
    T,
    Codomain<BlockSpace>,
    Domain<BlockSpace, QNumSpace>,
    Storage>;
```

The alias fixes space kinds and boundary order. Each tensor value carries the
actual space values, so the same `AMatrix` type describes every site while
adjacent tensors carry equal copies of the intended labeled bond space.

Boundary legs have two independent storage properties:

| Space | Block-key coordinate | Dense-block axis |
|---|---|---|
| `BlockSpace` | sector index | sector degeneracy |
| `IrregularSpace` | stored block index | block dimension |
| `LocalSpace` | state index | none |
| `QNumSpace` | none | none |
| `DenseSpace` | none | dense extent |

`LocalSpace` is the natural **coalescing axis** (`block_coalescing.md`): small,
regular, and interleavable. An individual logical block omits that trivial
dense axis; a coalesced internal view introduces or widens the corresponding
axis across several LocalSpace-key values. Coalescing remains a per-device
layout detail and never changes the logical leg structure.

`QNumSpace` stores an **irrep `QNum`**, not a one-dimensional dense space. In
the abelian case the irrep is a 1-D charge shift, but for a non-abelian
irreducible operator the single
`QNum` names an irrep of dimension > 1 whose internal structure is a fusion concern
(Wigner–Eckart: the stored data is the reduced matrix element on the `BlockSpace`
legs; the `QNumSpace` leg contributes via coupling). Degeneracy is 1; irrep
dimension is fusion's job (§8). A `QNumSpace` has neither a selectable block-key
coordinate nor a dense-block axis; its fixed charge remains in the boundary
metadata and selection rule.

The **`DenseSpace` leg** is an ordinary index with no symmetry attached — the degenerate
case, but a load-bearing one. Its motivating use is *an array of tensors of the same
shape*: block-Lanczos vectors, a bundled MPS, or a set of tangent vectors. The
conventional `std::vector<BlockTensor<…>>` is poor here — it replicates the
(identical) layout metadata once per element and leaves the per-element buffers
uncoalesced. A `DenseSpace` leg instead adds one ordinary index to a *single* tensor:
the layout metadata is shared across the bundle, and the storage can coalesce across
it. So `DenseSpace` is both the dense-tensor degenerate case and the right tool for
batched/bundled symmetric tensors.

## 4. The BlockTensor template and its type family

```cpp
template <
    class T,
    class CodomainType,
    class DomainType,
    BlockTensorStorage Storage,
    class CategoryType = symmetry::BosonicAbelian>
class BlockTensor;
```

- `T` — element scalar type (real or complex).
- `DomainType` and `CodomainType` — ordered boundary space kinds. The tensor's
  order and kinds are **always compile-time** — the order is
  part of the mdspan type (its `rank()`), so there is no real choice here. The
  concrete space values are runtime metadata. A runtime-order tensor for
  the Python surface is a later, *different class* behind the same dispatch
  (plausibly a variant over a small maximum order, or an mdspan extension with
  runtime rank), not a mode of `BlockTensor`.
- `Storage` — the container storage policy (`BlockTensorStorage`, §1/§5),
  whose concrete initial implementations are defined by the prototype design.
- `CategoryType` — a tag with the fusion and braiding styles the tensor
  admits. The default `symmetry::BosonicAbelian` selects unique fusion and
  bosonic braiding. Construction checks the runtime symmetry once, alongside
  the boundary symmetry check. See [BlockTensor categories](categories.md).

Owners and mapped views expose `category_type` through `BlockTensorView`.
`block_tensor_category_t<T>` reads that type from either. Views inherit
their source's category. Operations require matching categories and preserve
the category in their results.

The type family shares `DomainType`/`CodomainType`/`Storage`/`CategoryType`, varying
on ownership and view-state. Algorithms describe their operands through the
`BlockTensorView` concept rather than requiring one concrete owner or view type:

- **`BlockTensor`** — owning; holds the buffers and models `BlockTensorView`.
- **mapped BlockTensor views** — non-owning; carry transformed boundaries,
  keys, and dense-block mdspecs over another tensor's buffers. They also model
  `BlockTensorView`.
- **`ImmediateBlockTensorView`**, **`MutableBlockTensorView`**,
  **`BorrowedBlockTensorView`**, and the async refinements — orthogonal
  capability concepts used by operations that require a particular access or
  lifetime model.
- **`ReplicatedBlockTensor`** — implicitly **const**; its blocks are **not
  necessarily uniquely stored**. This does *not* mean every block is copied to
  every MPI rank / device: each block has a canonical location (optionally assigned
  via a `BlockSpace → device / MPI rank` layout at commit), and a device or node that needs a
  non-resident block pulls it from the canonical location on demand and may cache
  it. Intended for environment/MPO tensors whose blocks may be needed in more than
  one place. Constructed by `std::move`-ing a finished `BlockTensor` into it — the
  commit point after which blocks are immutable — so replicas need no coherence
  protocol: the immutable-⇒-free-replication invariant of the persistent-object
  model (`../backends/mpi/persistent_dispatch.md`). It takes the **same**
  boundary and storage types as its source, and its implementation may
  resemble `BlockTensor`, but it is a separate class: mutable-vs-immutable is
  the load-bearing distinction, and the type is what enforces it.

Mutability invariant: a **mutable** block has a location-set of size 1 (exactly one
device); a block may acquire a location-set > 1 (replicated) only once committed
immutable via `ReplicatedBlockTensor`. Taking a write handle requires a singleton
location.

## 5. Storage: the BlockTensorStorage policy

`Storage` is the **container-level** policy (§1). At compile time it fixes (a) the
form of the per-block metadata record (§6), (b) the `TensorStorage` of the dense
blocks, and (c) whether and how the per-block data is wrapped for the async
runtime. The [implemented storage policies](block_tensor_prototype.md#7-storage-concepts)
include separate host blocks and packed host or CUDA blocks. The following
policy names describe proposed placement options.

- **`HostOnly`** — blocks live only in host-addressable memory; the record is
  `(buffer, offset, strides)` with no location fields. The lean default (no device
  types compiled in), and a meaningful *semantic* statement for tensors that
  should never go to device — e.g. a Hamiltonian MPO that is replicated to all
  MPI ranks and never resident on CUDA.
- **`HostOrDevice`** — buffers are a small **closed variant** (`HostBuffer |
  DeviceBuffer`); admits heterogeneous residence (the "tail on CPU" case). Kernel
  dispatch switches on each buffer's kind at block / coalesced-group granularity — a
  finite, closed switch whose arms call fully-typed kernels (`contract_blocks<T,
  CpuBackend>` / `<T, CudaBackend>`), preserving
  `kernel_accepts_types` / `try_kernel` per arm.
- **`Mpi<X>`** — blocks distributed over MPI ranks; `X` is the **node-local**
  policy (`Host`, `Cuda`, `HostOrDevice`). The record adds the owning MPI rank — plus
  the device ordinal when `X` involves a device — and the blocks' leaf
  `TensorStorage` derives from the innermost kind: an `Mpi<Cuda>` tensor stores
  its blocks on the MPI processes with `TensorStorage == Cuda`.

Dispatch reads all of this as **traits** of the policy (`is_distributed_v`, the
record type, the leaf storage type), never by matching the template structure of
the policy's name — so new policies stay additive. And because the first
distributed workload is a replicated host MPO contracted against a distributed
state, **mixed-policy operands are the normal case, not a corner**: the MPI
dispatch predicate is "at least one operand distributed, the rest
distributed-or-replicated", not `is_distributed` on every operand.

**Outer and per-block async are separate layers.** `Async<BlockTensor>` is an
optional owner-level value for cases where tensor structure is itself pending.
It is not required for CPU block parallelism, CUDA execution, or MPI
distribution when boundary and block structure are already immediate. The
container policy decides whether each block is immediate, represented by an
`Async<Tensor>`, or managed by a compact `AsyncArray`-like hazard table. CUDA
and MPI policies likewise select their local scheduling and completion
mechanisms. MPI remains a container-storage capability, not an implication that
the whole `BlockTensor` is an async value.

Distribution is never a *leaf* storage kind: a dense tensor striped over MPI ranks
is conceivable but off-roadmap — dense blocks are sized to be resident on one node.
**MPI is a `BlockTensorStorage` capability; CUDA vs CPU is the memory kind.**

The proposed first MPI use is immutable host replication of MPO and
environment tensors via `ReplicatedBlockTensor`. Mutable distributed
blocks would follow.

### Explicit host and CUDA transfers

In CUDA builds, include `<uni20/symmetry/block_tensor_transfer.hpp>` and use
`auto device = uni20::to_device(host, resources)` with a
`uni20::cuda::DeviceResources&`. Use `auto host_copy = uni20::to_host(device)`
for a readable host value. Both operations create independent owners. The
resources must outlive the device tensor, even if it has no stored blocks.

Transfers accept packed sparse, complete and diagonal block tensors with trivially
copyable elements. They preserve the ordered spaces, symmetry, stored keys
and block execution policy. They copy each logical block through its own
storage partition and use unpadded destination storage. Missing blocks stay
absent. For `PackedDiagonalBlockStorage` the transfer copies only the stored
components, including for rectangular blocks. A transfer never forms a dense
tensor across charge sectors.

## 6. The layout: per-block record

The layout maps each populated block to a record consumed by tensor storage,
dispatch, scheduling, MPI, and the placement planner (it is the single object that
threads all of them — `block_sparse_tensor.md`):

```
block (sector tuple, +coupling key) → (buffer, offset, strides, location, coupling_factor)
```

- `(buffer, offset, strides)` — the `layout_stride` view into shared storage.
- `location` — placement fields whose presence is policy-typed (§1): absent for
  single-node `HostOnly`, owning MPI rank for `Mpi<Host>`, `(MPI rank, device
  ordinal)` for `Mpi<Cuda>`. Runtime values, per block; the planner's *output*.
- `coupling_factor` — a scalar in `T`'s field (§7, §8). Not implemented: today's
  record has no coupling factor. It is under study as a stored prefactor of the
  element type ([Fusion Trees and Block Storage](fusion_trees_and_storage.md)).

Rebalancing the device split after construction is "rewrite the location/buffer map
+ schedule explicit transfers" — a cross-location move is always an explicit
scheduled async operation (`../architecture/storage_kind_and_location.md`), never implicit. This is
why **> 1 buffer per device must be allowed**: rebalancing and grouping route blocks
into target buffers.

**LocalSpace interleave.** The memory plan should, by default, store blocks that
share `BlockSpace` sectors but differ in `LocalSpace` value interleaved/contiguous,
so the per-device `LocalSpace` coalescing (`block_coalescing.md`) is zero-copy when
chosen. The arrangement must *allow* this from the start (the interleave-vs-pack
tradeoff); it stays an internal perf detail.

**Global structure vs local residency (distributed case).** Block *structure* is
replicated on every MPI rank; block *storage* is local. Replicated everywhere — so block
identity is globally deterministic and tags agree without communication
(`../architecture/ordering_and_backend_lowering.md`) — are the morphism
boundary, concrete space values and labels, structural sector dimensions, the
fusion/coupling layout, and the
**location map** (block → owning `(MPI rank, device)`). Local to each node is only the
buffer binding `(buffer, offset, strides)`, materialized for blocks actually resident
there (owned, or cached read-only replicas). A block "not present on this node"
therefore needs no explicit absent-label: it is simply omitted from the local sparse
buffer map, while the global location map still records where it lives — which is
what lets a node know to fetch it. So a per-node `BlockTensor` carries storage and
per-block records only for present blocks, over a globally-replicated shape.

## 7. Views: transpose, conjugate, scale

Numerical conjugation, compatible boundary transformations, adjoint, and scaling
can be **views** of the same underlying buffers when the category's lowering
permits it. Such a view combines a compile-time morphism-boundary transform,
lazy runtime op-state, and per-block scalars rather than copying data.

We are **inspired by** the C++26 `std::linalg` view adaptors (`transposed`,
`conjugated`, `conjugate_transposed`, `scaled`) but do **not** use them: they are
designed for the general user and do not give enough control over the backend BLAS
library. We roll our own view adaptors so we own the lowering.

- **Compile-time part.** Numerical `conj` preserves the morphism boundary.
  `repartition` bends selected legs across the domain/codomain boundary and
  toggles their explicit space/`Dual<S>` status. `adjoint` reverses the
  morphism according to the category. Permutations and transposes update the
  ordered boundary through the recoupling/braiding rules rather than raw
  `LegList` manipulation.
- **Runtime part.** A lazy per-operand **op-state** and the per-block scalars. The
  op-state defers the actual data transpose/conjugate to the kernel.

For bosonic U(1), `adjoint(A)` presents `A : X -> Y` as a borrowed morphism
from `Y` to `X`. The diagram reflects across a horizontal line and its wire
arrows reverse. A planar transpose instead rotates the diagram 180°. The adjoint preserves order
and explicit duality within each side.
Each source block passes through the recoupling hook with its original
key. Its unit factor preserves the mapped block descriptor. Complex values are
conjugated through the dense accessor. Numerical `conj(A)` retains the original
boundary and keys and changes only the values on read. Composed views retain the
owner's payload, placement and precision bindings. The adjoint of a rectangular
compressed diagonal exchanges its extents. For complex blocks, both views
expose the same stored diagonal through a read-only, conjugated component span.
Scaling and contraction can therefore skip the structural zeros.

Planar repartition moves the cut between the codomain and the
domain. `repartition<Side, End, Count>` bends `Count` legs around the left or
the right end, `repartition<N>` bends at the right end until the codomain has
`N` legs, and `transpose` bends every leg. Each is a single view, whatever the
number of legs that move. The view owns a transformed canonical key index which maps to the
source tensor's unchanged physical block bindings. The view stores direct
dense-block descriptors rather than a reference to an intermediate mapped view,
so mapped permutations and repartitions compose without copying payload. A
mappable storage's leaf-allocation context is retained separately from those
descriptors, so an empty mapped view still carries CUDA device or future
placement identity needed to allocate compatible results. A
moved dense axis is a `layout_stride` permutation over the same data handle. Its
numerical factor is one; later categorical factors belong beside that
key/binding metadata rather than in rewritten payload values. Existing payload
elements may be mutated through a writable view, but replacing or structurally
modifying the ultimate payload owner invalidates every borrowed view over that
payload.

The same mapped-view implementation now provides `permute<Axis...>` for
bosonic factor exchanges within domain and codomain. Axis positions are
flattened codomain-then-domain positions, labels move with their factors, and
cross-boundary movement remains an explicit `repartition`. A permutation may
resort its logical key index and expose permuted `layout_stride` blocks, but it
does not move payload.

For synchronous host contraction, either operand may be a permutation, a
repartition, or a composition of these views. The returning and fixed-output
forms of `contract` and `contract_adjacent<N>` use those block descriptors
directly. This includes packed and separate blocks and scheduler-batched output.
Forming the view allocates host metadata for its key index and block descriptors
and shares the owner's numerical payload. When several contracted axes split
across strides, [grouped host packing](../linalg/tensor_contraction.md#grouped-host-block-products)
can share a packed block across products and scatter a completed output block
once. The owning layout and the order of contributions to each block stay
the same. On CUDA, [packing by coupled charge](../linalg/tensor_contraction.md#cuda-block-products-by-coupled-charge)
can combine many products into one GEMM per charge or, under a tight memory
budget, per piece of a charge. The full coordinate tuples still distinguish
all row, column and contracted slices.

The planar operations that compute a new tensor follow the same rule.

- `contract_adjacent<N, BoundaryEnd::Left>(L, R)`, the other-hand pairing, joins
  the first `N` inputs of `L` to the last `N` outputs of `R`. It reads both
  operands through repartition views and writes the result through a
  repartition view of the result, so it copies no tensor.
- `tensor_product(L, R)` is `contract_adjacent<0>(L, R)`.
- `L * R` is `contract(L, R)`.
- `trace<End>(t)` joins the two legs at one end of the boundary. A source block
  contributes when both joined legs select the same sector. Its two joined
  dense axes are summed along their diagonal through a strided diagonal view,
  and blocks that differ only in the joined sector add into one result block.
  It resolves one operation precision as a contraction does, and converts
  runtime scalars to it before they are summed. Compressed diagonal blocks are
  not accepted.

CUDA contractions accept packed diagonal **matrices**, including rectangular
ones, on either side of an affine block or another diagonal matrix. The
number of paired dense axes determines how the kernel reads the components.

| Paired dense axes | Operation on a diagonal matrix |
|---|---|
| 0 | A tensor product contributes only where the matrix's two output indices agree. Two diagonal matrices impose this condition independently. |
| 1 | A component scales a row or column of the other operand. |
| 2 | The sum visits only the stored components and the matching diagonal entries of the other operand. |

These cases include `tensor_product(s, u)` and
`contract_pairs<AxisPair{0, 1}, AxisPair{1, 0}>(s, s)` for the CUDA SVD
factors. The latter sums the squared singular values across sectors. It
pairs two operands, so the single-tensor trace restriction does not apply.

The CUDA [contraction kernel](../linalg/tensor_contraction.md) accepts
matching single or double precision real or complex values, and a real
diagonal with a complex operand of the same precision. Other scalar
combinations and compressed blocks with dense rank other than two are
excluded by the contraction constraints. For other ranks, explicitly
`copy` the diagonal into full blocks on the same device before contracting.

For [unique fusion with a trivial associator](categories.md#capabilities),
every planar contribution has coefficient one. The boundaries, the index sums and the pictures are in
[conventions.md](conventions.md) and in the mathematical reference
(`docs/latex/block-tensor-mathematics.tex`).

An identity dense-axis mapping retains the original block descriptor and
accessor, including compressed diagonal representation. `as_block_tensor_view`
therefore provides an owned metadata descriptor for diagonal as well as ordinary
blocks, without converting either representation to dense storage.

The op-state lowers to the backend BLAS `op` after composing the storage
order, accessor and output transpose. Host complex GEMM can use `R` when
the [linked entry point passes its numerical probe](../linalg/blas_lapack_wrappers.md).
Otherwise typed BLIS or [layout repair](../architecture/kernel_dispatch.md#host-matrix-layout-repair)
can apply conjugation to each participating matrix. Block keys and placement
remain unchanged.

| op | meaning |
|---|---|
| `N` | normal |
| `T` | transpose |
| `C` | conjugate-transpose |
| `R` | conjugate only (no transpose) — provider extension or prepared fallback |

The per-block scalar lowers to the GEMM **`alpha`** — and it is genuinely
**per-block**, not one uniform alpha as in stdBLAS `scaled`, because the phases are
`QNum`-dependent. Category-defined adjoint, repartition, and recoupling factors
are read through these scalars when they reduce to blockwise phases; a
normalization-convention change is just a different set of per-block scalars
over the same data.

**GEMM lowering.** A contraction `A ⊗ B → C` lowers to per-block GEMMs with `op`
from each operand's op-state and `alpha = s_A · s_B / s_C`. A freshly produced output
block takes `s_C = 1` and folds the rest into its data; accumulation into an existing
`C` with a fixed convention uses the full ratio.

The first synchronous host `contract<left_axis, right_axis>` path implements
one adjacent pair: the last input of the left operand and the first output
of the right operand. It requires exact space equality,
matches logical sector or local-state coordinates, constructs only sparse
result blocks with stored contributions, and invokes ordinary dense kernel
dispatch for each dense block product. The returned block
TensorViews retain leaf backend selection until fixed operands are normalized
to mdspecs at the ordinary dense operation boundary. `BlockSpace` contracts one degeneracy
axis; coordinate-only spaces produce an outer product or scalar accumulation
without stored dimension-one axes. This first BlockTensor overload requires
immediate host blocks with the default mdspan accessor even though the dense
operation itself uses normal backend dispatch.

`ParallelSeparateSparseBlockStorage` is the first lightweight parallel CPU
policy. It uses the same immediate dense blocks as separate serial storage, but
groups every contribution to one result block into one synchronous scheduler
batch item. Distinct result blocks may execute concurrently; accumulation
within a block remains ordered. Batch items usually invoke immediate dense
operations and do not create coroutine frames. Nested scheduling and
`get_wait()` remain supported for composability but are not the normal lowering.

`ParallelPackedSparseBlockStorage` selects the same execution policy while
retaining one packed allocation. The storage structure is immutable during a
batch, and the one-item-per-output-block contract makes concurrent output ranges
disjoint. Persistent and temporary tensors may therefore choose packed or
separate allocation independently of whether their operations use scheduler
batches.

For `inner_product_host` and `norm_host`, the parallel policy computes indexed
block partials and then folds them in key or storage-ordinal order. Worker
completion order cannot change that fold. Individual block kernels inherit
their numerical provider. Compatible packed CUDA operands can use a single
cuBLAS reduction directly, so concurrent streams can affect the result.
[CUDA provider replay settings](../architecture/reproducibility.md)

The first per-block async lowering uses `AsyncSeparateSparseBlockStorage`. The
planner records the input ordinals alongside the logical keys and groups
products stably by result key to assign output ordinals. Rank-two dense blocks lower
through the existing async matrix-product dispatch. Distinct output blocks have
independent timelines; repeated contributions to one output block use its
ordered writer epochs. The operation returns an immediate `BlockTensor` whose
individual block values may remain pending and whose default storage policy is
inherited from the left input. The selected output policy supplies the backend
list, and submission requires an active async scheduler. This first lowering
does not consume mapped input views. It does not require or return
`Async<BlockTensor>`.

**Determinism.** The scalars are deterministically recomputable on every MPI rank from
the block's `QNum`s and the view's op-state, so they do not threaten the
deterministic per-edge tag agreement that SPMD MPI requires
(`../architecture/ordering_and_backend_lowering.md`).

**Read/write.** Scaled and conjugated views are **input-only** (read-only): writing
through them is ill-defined without un-scaling on store. A transposed view (pure
stride flip, no scaling) may be assignable.

### Joining and splitting two legs

Include `<uni20/symmetry/block_tensor_join.hpp>`. For two legs of the same
symmetry, `join_legs(a, b)` describes the map from the ordered pair
`(a, b)` to a single leg `w`. It requires unique fusion and a trivial
associator. No braiding is needed.

```cpp
auto u = join_legs(a, b);
auto const& w = u.joined_space();
auto joined = contract(t, adjoint(u)); // (v) <- (a, b) becomes (v) <- (w)
auto back = contract(joined, u);       // (v) <- (a, b)
```

On the output side, `contract(u, t)` joins the two outputs and
`contract(adjoint(u), joined)` splits the single output. With extra legs,
use `contract_adjacent<2>` to join or `contract_adjacent<1>` to split.
The map acts on the last inputs when placed on the right and the first
outputs when placed on the left. The spaces must match exactly, including
labels and explicit duals. Permute other legs into position first. Such a
permutation can introduce a crossing.

The joined leg has an empty label. Duals contribute their dual charges
and keep the original basis order. The result depends on the pair.

| Input legs | Joined space | Position of a pair |
|---|---|---|
| Two fixed `QNumSpace` legs | `QNumSpace` | Summed charge, no key |
| Either leg is an `IrregularSpace` or its dual | `IrregularSpace` | One block per pair in lexicographic key order |
| All other pairs | `BlockSpace` | Group by total charge, then by key within that charge |

An irregular join never merges pairs, even for repeated `LocalSpace`
charges. A fixed charge shifts the other leg's charges without changing
its segmentation. With two coordinate-bearing legs, pair `(i,j)` occupies
block `i * b.size() + j`. Each irregular product block starts at offset zero.
The regular `BlockSpace` join places pairs in block SVD order. Distinct
occurrences of a local charge occupy distinct positions.
Within a pair of multiplicities `m` and `n`, entry `(i, j)` goes to
`offset + i + m * j`, so the first leg varies fastest. A fixed charge or a
single local occurrence contributes multiplicity one. For example, if
two pairs contribute sizes 2 × 3 and 1 × 2 to one charge, their offsets
are 0 and 6. The joined multiplicity is 8.

The map and its adjoint share immutable spaces and positions. They have no
elements, scalar type or storage policy. Each application owns its result
and copies values without arithmetic, preserving the tensor's scalar type,
precision, signed zeros and NaN payloads. By default it packs sparse blocks
in the tensor's leaf storage. Use `contract<OutputStorage>` or
`contract_adjacent<N, OutputStorage>` to choose another local block policy
with the same leaf storage. Parallel output policies submit a synchronous
scheduler batch with one work item per target block that receives data.
All fragments going to that block are copied by the same work item.
CUDA uses strided copies on the same device.
Async storage and compressed diagonal blocks are unsupported.

Joining leaves zeros at every position whose source block is missing,
at the tensor's precision. Splitting stores **every** piece of each stored
joined block, including zero pieces. A round trip can therefore add stored
keys while preserving all values. Complete output storage also includes
every other legal block as a zero.

For a small reference calculation, `materialize_join<double>(u)` builds
the forward map explicitly as a host `BlockTensor` of zeros and ones.
This defaults to `BosonicAbelian`. For any other unique-fusion category
`C`, use `materialize_join<double, C>(u)`.
Pass a precision for a runtime scalar, as in `materialize_join<mpreal>(u, p)`.
The stored map can be much larger than the tensor it acts on. Only the
materialized tensor supports ordinary tensor operations such as `norm_host`
and `linalg::svd`.

### Regularizing one leg

`regularize_leg(x)` maps an `IrregularSpace` to the `BlockSpace` from
[`regularize(x)`](qnum.md#irregularspace). It keeps the label. For
`dual(x)` it returns a map to `dual(regularize(x).regular)` with the same
positions. Like a join, it requires unique fusion, has no numerical
elements and can be stored explicitly with `materialize_join`.

```cpp
auto r = regularize_leg(x);
auto const& regular = r.joined_space();
auto rows = contract(r, t);              // (x) ← (v) becomes (regular) ← (v)
auto restored = contract(adjoint(r), rows);
auto columns = contract(s, adjoint(r));  // (v) ← (x) becomes (v) ← (regular)
auto back = contract(columns, r);
```

Use `contract_adjacent<1>` for the first output or last input when other
legs remain on that side. The same storage and precision rules apply as
for joining. Packing fills missing pieces with zeros. The adjoint restores
the original ordered basis, including its label, and stores all pieces of
each stored sector. A sparse tensor can therefore gain explicit zero blocks.
An irregular join and split alone preserve the exact sparse key set.

If two `BlockSpace` legs are represented as irregular spaces in their
original order, joining them and then regularizing gives the same space,
offsets and elements as joining the regular legs directly.

Dropping a charge before joining can change the block order. For example,
let the two legs have spin labels `(0,1)` and `(0,3)` at fixed particle
numbers. The regular join orders the four sums as `0,1,3,4`. Relabelling
that result keeps this order. Relabelling both legs first and joining
them as irregular spaces gives pair order `(0,0),(0,1),(1,0),(1,1)`,
corresponding to sums `0,3,1,4`. The entries agree at corresponding pairs.
When several pairs already shared a charge before projection, compare
each pair with its own range in the old sector. These correspondences use
the original join map. Equality of the projected charges alone cannot
identify the basis.

### Contraction in pieces

Include `<uni20/symmetry/block_tensor_pieces.hpp>` to bound the size of
intermediates that retain the last input of a block tensor. For example,
the [HOTRG update](../tensor_network/abelian_hotrg.md#update-in-pieces)
can keep at most eight states of that leg in each intermediate.

```cpp
auto top = repartition<MorphismSide::Domain, BoundaryEnd::Left>(
    repartition<MorphismSide::Codomain, BoundaryEnd::Right>(upper));
auto bottom = repartition<MorphismSide::Domain, BoundaryEnd::Left, 2>(lower);
auto next = contract_in_pieces(w, 8, [&](auto const& piece) {
  auto right = repartition<MorphismSide::Codomain, BoundaryEnd::Right>(piece);
  auto x = contract_adjacent<1, BoundaryEnd::Left>(top, right);
  auto y = contract_adjacent<2>(x, bottom);
  return contract_adjacent<2>(adjoint(w), repartition<MorphismSide::Codomain, BoundaryEnd::Left>(y));
});
```

These bends are views. The HOTRG example copies `top` and `bottom` into
the new order once per update and `right` once per piece.

`contract_in_pieces(input, width, f)` splits each sector of the last
`BlockSpace` input into consecutive groups of at most `width` states.
All calls to `f` see the same `IrregularSpace`. Each call receives a
tensor holding only the stored blocks of its group, copied at the input
precision on the same host or CUDA device. Empty sectors cost no calls.
For an input without stored blocks, `f` runs once on an empty tensor to
determine the result spaces and precision.

Return an owning sparse tensor with the same last input and with stored
blocks confined to the current group. Each call must give the same spaces
and precision, and groups of one charge must return the same other key
coordinates. The library collects the results, uses `regularize_leg` to
map their keys and offsets back to the original leg, and writes each
group directly into the final blocks. It releases each result after copying
it. Only the union of returned keys is stored. A nonpositive width,
inconsistent results or a partially populated output block raise
`std::invalid_argument`.

### Positional contraction and partial trace

Include `<uni20/symmetry/block_tensor_pairs.hpp>` to request arbitrary
pairings. Both calls require [the bosonic Abelian category](categories.md)
and local synchronous block storage, including packed CUDA storage. The
constraint applies even when a particular pair list could be drawn without
crossings. `contract` and `trace<End>` retain their planar meanings.

Positions start at zero in the original tensor, with all codomain legs before
all domain legs. Empty lists, out-of-range positions, repeated legs and
incompatible space types fail at compile time. Space values, including labels,
must match before computation. Labels may repeat.

```cpp
using P = uni20::AxisPair;
// t : (l,d) <- (u,r). Close l with r, leaving d <- u.
auto strip = uni20::partial_trace<P{0, 3}>(t);
auto torus = uni20::partial_trace<P{0, 3}, P{1, 2}>(t);

// Gram of the fused right legs of two stacked vertices.
auto upper = uni20::contract_pairs<P{2, 0}, P{0, 2}>(uni20::adjoint(t), t);
auto lower = uni20::contract(uni20::adjoint(t), t);
auto gram = uni20::contract_pairs<P{1, 2}, P{2, 0}>(upper, lower);
```

In `contract_pairs`, a pair names a left leg and a right leg. Opposite sides
require equal spaces. Two outputs or two inputs require explicit dual spaces.
On each side the result keeps the surviving left legs followed by the
surviving right legs, in their original order, regardless of pair order.
The planner moves selected left outputs and right inputs to the right edge,
bends each group in one repartition and aligns the joined legs in pair order.
The resulting borrowed views feed `contract_adjacent<N>`. They share the
input payload and may allocate host metadata. Dense kernels retain their
usual packing choices.

`contract_pairs<Pairs...>(out, left, right)` uses the same plan. The fixed
output must have the exact result boundary and store every contributing key.
Extra stored blocks become zero. Its payload must be disjoint from both
inputs.

In `partial_trace`, each pair names an output and an equal input. A
permutation brings the selected legs to matching suffixes, then right-end
traces close them in the listed order. Each step owns its result and retains
the order of the surviving legs. Coordinates must match by occurrence even
when several states have the same charge. The sum uses a diagonal view for
dense axes. Coordinate-only pairs consume no dense axes. A key with no
contributing block is absent. As for planar trace, compressed diagonal
storage is excluded.

Both calls accept an optional trailing `Precision`. All steps of a trace
use one operation precision. Returning overloads inherit the first operand's
leaf storage and allocation context. On CUDA the reductions, intermediate
blocks and final scalar stay on the device. For a lazy conjugating view the
device reduces the underlying values and conjugates the result in place.

## 8. Forward-compatibility seams

The progression is multiplicity-free abelian (coupling multiplicity μ ∈ {0,1}) →
three-leg **outer multiplicity** (μ a scalar count) → N-leg **fusion trees**
(intermediate labels + per-vertex μ) → **braided** (R/F moves). Each step *adds* to
the block's coupling data. Six seams keep all four cases additive rather than a
rewrite:

1. **Block key is an opaque, extensible structure** — not a flat `QNum` tuple. Now:
   `key = (index per coordinate-bearing leg)`, with outputs before inputs. A `CouplingDescriptor` slot is *empty* for
   abelian, a single μ index for three-leg multiplicity, a fusion tree beyond three
   legs. The
   container's block map keys on `(sector tuple, coupling)`, so multiplicity adds
   *blocks* without a structural change. Do not bake "one block per sector tuple."
2. **Selection rule = a `Symmetry` fusion query**, not a hardcoded charge sum.
   Take the charges in all-out cyclic order and evaluate
   `dim Hom(q_0 ⊗ … ⊗ q_{n-1} → 1)`. Abelian returns 0 or 1 (and
   *is* the charge-balance check); non-abelian returns the coupling multiplicity. The
   rule lives on the existing `Symmetry` handle.
3. **Permute / transpose / adjoint route through a recoupling hook** — even when it
   is the identity for abelian. Never raw axis reorder, so braiding R-moves / F-moves
   slot in later as a drop-in `Symmetry::recouple(...)`.
4. **Block data shape leaves room for a coupling/fusion extent** distinct from the
   degeneracy extents. A block is logically `degeneracy dims × fusion-multiplicity`;
   the abelian fusion extent is 1 and collapses to a plain dense block, but the shape
   descriptor must not *assume* it absent.
5. **Morphism side and object duality are explicit and independent** (§3) —
   ordered `Domain`/`Codomain` boundaries and concrete spaces/`Dual<S>` provide exactly
   the information that fusion, wire bending, and adjoint operations need.
6. **`QNumSpace` stores an irrep, not a 1-D dense space** (§3) — so a non-abelian irrep's
   internal dimension is a fusion concern, not a baked-in degeneracy of 1.

**The per-block scalar is the abelian shadow of seams #1/#4.** In the
multiplicity-free abelian case there is no fusion-multiplicity dimension to act on,
so the entire recoupling/F-move effect collapses to one scalar per block — exactly
the §7 coupling factor. Later, with μ > 1, it generalizes to a small `μ×μ` recoupling
matrix on the fusion-multiplicity extent; the scalar is the 1×1 case. So
`block.coupling_factor()` returns a scalar today and can return/apply a small matrix
later. (Superseded by the reference's proposal for #349: a vertex label is a key
coordinate, so a block keeps one scalar and mixing in the vertex labels is a
transform. See [Fusion Trees and Block Storage](fusion_trees_and_storage.md).)
Adjoint, repartition, recoupling, and normalization views may therefore
present different coupling factors over the same buffer; numerical conjugation
remains a separate accessor/op-state transformation.

The category separates two questions. Fusion determines what a block key
must represent. Braiding determines which crossings are available. A
nontrivial associator would require the lowering to apply recoupling factors
even under unique fusion. Until that lowering exists, construction requires a
trivial associator for every category.

## 9. Block SVD: decomposition, selection, and materialization

### Synchronous SVD of a map

Include `<uni20/symmetry/block_tensor_svd.hpp>`. The tensor's codomain
provides the rows and its domain provides the columns. Repartition or
permute the input first to choose a different cut.

```cpp
auto [u, s, vh] = linalg::svd(a);
auto [left, values, right, info] =
    linalg::truncated_svd(a, {.maximum_retained_extent = 32});
```

For `a : Y ← X`, both calls return `U : Y ← B`, a real diagonal map
`S : B ← B` and `Vh : B ← X`. The external legs keep their order, even
when both boundaries have several legs. The new bond `B` contains one
sector per retained charge. The truncation policy applies to all charges
together and includes the cluster rule.

Both calls accept `linalg::SvdOptions` to select the driver for each sector.
Pass the options after the tensor in `svd(a, options)` and after the policy
in `truncated_svd(a, policy, options)`. The truncated call also accepts an
optional `BlockSvdReport*` after the options. It returns the same four
fields with or without a report. Block SVD does not run `SvdDriver::Jacobi`
and rejects it with `std::invalid_argument` on the host and on CUDA.

The shared bond requires reduced vectors. Use the staged `block_svd`
interface below for unpaired full bases or to name the bond at
materialization.

All three factors stay on the source device. For both real and complex
maps, `contract(u, contract(s, vh))` and `contract(contract(u, s), vh)`
reconstruct the retained contribution on the host or on CUDA. Use `auto`
for the result because the storage policy of `s` is an implementation detail.

On CUDA each retained sector of dimension `D` stores `D` real values copied
from its device spectrum. Contracting this diagonal map with one leg of a
dense block scales the corresponding rows or columns in a single kernel.
The kernel accepts real factors for complex blocks of the same precision.
It needs neither a square temporary nor a host transfer. See the
[map reconstruction test](../../tests/symmetry/test_block_svd_maps.cpp).

On either device, `norm(s)`, `inner_product(s, s)`, `scale(s, factor)` and
`axpy(s, factor, s)` use the stored components. An adjoint, transpose,
permutation or repartition keeps the same component storage. The adjoint
conjugates complex components. As on the host, `contract(s, s)` produces
a packed sparse tensor with full numerical blocks. A caller that needs
strided blocks for a planar trace can explicitly `copy` the diagonal into
a full block tensor with matching spaces and keys.

Both map calls are synchronous. The
[asynchronous SVD calls](../tensor/operations.md) take dense matrices.

### Selecting leading sector triplets

Pass a `BlockSvdReport` to inspect the solves in charge order. Each entry
records the charge, driver, available rank and computed rank. The staged
host path records one entry per charge. Its computed rank counts triplets
transformed back to the sector basis, including zero for a discarded
charge. CUDA records each solve, including lookahead and retries.

```cpp
BlockSvdReport report;
auto [u, s, vh, info] = linalg::truncated_svd(a, policy, {}, &report);
```

For real and complex fp32 and fp64 on the host, the default driver with a
finite rank limit or a value or weight cutoff reduces each charge once.
It ranks **all** singular values together, applies the truncation and
cluster policy, then transforms only the retained triplets. A cluster may
cross any number of charges. Its extent is known before any vectors are
requested, even with a gap window.

- The host checks that the maximum absolute entry is finite and scales
  extreme inputs as in `gesdd` before factorization. A nonfinite norm is an error.
- When the longer dimension is at least three times the shorter one,
  the host first factors a tall sector as `A = Q R` with `geqrf` or a wide
  sector as `A = L Q` with `gelqf`. Only the square triangular factor goes
  into `gebrd`. This keeps the long dimension out of the bidiagonal
  workspace query. For other shapes `gebrd` acts on the sector directly.
- The host copies the diagonal and off-diagonal from `gebrd` and runs
  `bdsqr` without vectors (dqds) on the copy. It restores the original
  scale and orders each spectrum from largest to smallest before assigning
  local ranks. This keeps the selected ranks consecutive even if rounding
  reverses a tied pair. Selection and discarded weight both use this
  complete spectrum. When `bdsdc` divides a large bidiagonal problem, it
  can raise tiny or zero diagonal entries to its splitting tolerance.
  Its spectrum can therefore overstate small singular values and give
  a zero tail positive weight.
- For a nonempty selection the host uses `bdsdc('I')` for the two
  orthogonal bases. It uses `ormbr` or `unmbr` to transform only the
  requested columns of `U` and rows of `Vh` back to the original basis.
  After QR it applies `Q` on the left of the zero-extended columns with
  `ormqr` or `unmqr`. After LQ it applies `Q` on the right of the
  zero-extended rows with `ormlq` or `unmlq`.
  The report names the vector solver `BlockSvdDriver::Bdsdc` and counts
  these transformed triplets. This avoids inverse iteration, which can
  lose orthogonality on graded spectra even when the provider reports success.
- For sector rank `r = min(m, n)`, the bidiagonal solver needs two real
  `r × r` bases, `3r² + 4r` real work entries and `8r` integer work entries.
  This scratch is needed only while transforming a selected sector.
  The earlier values-only pass needs `4r` real work entries. Until the
  global cut, each sector holds its `m × n` reflector matrix, the extra
  `r × r` triangular factor for a QR or LQ reduction, and linear storage
  for reflectors and bidiagonal entries. A workspace outside the LAPACK
  integer range selects the full SVD before reduction.

On CUDA a finite maximum rank `D` with the default driver requests up to
`D + 1` candidates per charge. For `Keep`, a charge whose final probe
belongs to the retained cluster doubles its range up to its full rank.
The solver repeats this step until it resolves the boundary. CUDA uses
full solves for a normalized squared cutoff, a discarded-weight constraint,
a positive gap window or an unbounded rank.

- CUDA uses the largest eigenpairs of the Hermitian matrix with zero
  diagonal blocks and off-diagonal blocks `A` and `A†`. Each positive
  eigenvalue is a singular value. Its unit eigenvector stacks the two
  singular vectors divided by √2. This avoids squaring the condition
  number. To limit workspace, sectors with a longer dimension more than
  three times the shorter one use full SVD. CUDA also uses full SVD when
  the range reaches the sector rank or the last candidate is at most √ε
  times the leading sector value. The latter resolves the numerical null
  space of the dilation. Here ε is the real component type's machine epsilon.

Other precisions and explicit non-default exact drivers use full solves.
So does an unbounded host rank with no value or weight cutoff.

The CUDA `SelectedEigh` entry includes an orthogonality correction on the
source device. For a graded spectrum, splitting a dilation eigenvector
can leave overlaps between different columns of `U` and between different
rows of `Vh`. Normalizing each vector separately leaves these overlaps.
For `k` candidates, reduced QR and LQ give `U = Qu R` and `Vh = L Qh`.
The solver takes the SVD of the `k × k` core `R S L` and rotates the
two bases by its singular vectors. This preserves the candidate product.
One Newton step toward each polar factor then reduces rounding error
from the rotations. For columns this step is `U (3I − U† U) / 2`, and
for rows it is `(3I − Vh Vh†) Vh / 2`. The null-space test and global
selection use the corrected singular values. No factor leaves the device.

The host divides each singular value by the global leading value and
sums the squares from the smallest up. It uses the discarded sum directly
as the numerator of the discarded fraction. An all-zero map has zero
discarded weight.

CUDA measures the Frobenius norm of `A − U S Vh` for the computed candidates.
The factor copy and matrix product divide both terms by the square root of
the leading sector singular value. CUDA transfers the compact spectrum and
one residual norm per partial sector. Very small tails can include
reconstruction error at the square of the rounding scale.

CUDA keeps the sector scale separate until normalizing against the global
leading value, then adds the omitted weights to the discarded candidate
squares. Both paths can report a finite fraction even if the unscaled
tail norm exceeds the scalar range.

### Staged sector factorization

The staged interface splits the work into three steps.

```text
factorize required logical blocks
    -> select sector-labelled singular subspaces
    -> materialize one or more output tensor sets
```

The factorization stage produces an intermediate decomposition object. It owns
or retains the per-block provider results needed to construct the left and
right singular factors, together with the singular values. Every singular
triplet remains identified by:

- the logical source-block or grouped factorization key;
- the resulting bond charge sector and any coupling-channel data;
- its index within the dense block factorization.

Selection operates on that metadata-bearing spectrum. A truncation policy may
compare singular values across sectors, but it must return selected logical
triplets rather than an unlabelled dense index set. It may also partition the
spectrum into several disjoint selections, for example kept states, discarded
states, and a null space.

Only materialization constructs the resulting `BlockTensor` values. It first
derives the output bond spaces and exact per-sector extents from the selection,
then chooses storage and allocates the final buffers. It finally copies or
moves the selected columns, singular values, and rows from the intermediate
block results. A packed storage policy therefore allocates only the blocks and
extents that the result will retain; no final tensor keeps an unused tail from
an earlier, larger block layout.

This staging is the primary interface. Convenience operations may combine
factorization, a standard truncation policy, and materialization for common
cases, but they must lower to the same stages rather than implement eager
construction followed by in-place structural truncation. Materializing several
partitions together may share scans and allocation planning while still
producing structurally independent output tensors.

The current immediate-host implementation uses the source storage's block
execution policy for factorization. Scheduler-batch storage assembles and
factorizes independent charge sectors concurrently, submitting estimated-
expensive sectors first while keeping each LAPACK call single-threaded. The
decomposition type retains that execution policy and keeps provider results in
canonical charge order. Selected output blocks are still populated serially;
their parallelization plan is specified in
[DMRG Performance Baselines](../tensor_network/dmrg_performance_baselines.md#7-block-svd-parallelization).

Host and CUDA assembly use the same ordered charge fragments. Within a
contiguous column-major block, codomain axes combine into the row index
and domain axes into the column index, first axis fastest in each group.
A boundary without dense axes has extent one. A borrowed matrix view
performs this grouping and writes selected vectors back into blocks in
the same order. Assembly writes each stored rectangle directly into
uninitialized sector storage and zeros only missing rectangles, including
a whole sector with no stored blocks. On the host, the factorizer receives
the assembled matrix as an rvalue. The dense SVD can reuse this storage
for a reduced factor while the original block tensor stays unchanged.

With `SvdDriver::DivideAndConquer`, the host block SVD checks the
documented `gesdd` workspace bounds for each sector before the solve.
If a bound exceeds the LAPACK integer range, it uses `gesvd` directly
on that sector. If a `gesdd` solve returns a positive `INFO`, it
reassembles just that sector from the original blocks, checks that its
entries are finite and tries `gesvd` once with the same vector extents.
Neither case requires a backup on the normal path.

Both rules apply to automatic and explicit divide-and-conquer choices.
The trace identifies the sector and the reason for switching drivers.
`BlockSvdDecomposition::options()` retains the requested driver.
Each sector's `exact_driver` and the corresponding `BlockSvdReport` entry
identify the driver that produced its factors. A failed workspace query,
invalid argument or failed retry retains its usual error handling.
These rules apply only to block SVD. Dense SVD behavior is unchanged.

With cuSOLVER, packed sparse and complete CUDA tensors of real or complex
fp32 or fp64 values can have several dense axes per boundary. Singular
values use the corresponding real type on both host and device. A strided CUDA
matrix with one dense axis on each boundary already has matrix shape.
The solver operates on device sector matrices. Global selection reads a
compact copy of the singular values on the host. The factors remain on
device, including the rank-three vectors of a rank-four Gram tensor.

CUDA materialization copies each consecutive run of selected sector
indices into each output block with one two-dimensional copy. A truncation
policy keeps a prefix in each retained sector, so each block needs one
copy. For example, an explicit selection of indices 0, 2 and 3 needs two
copies per block. A two-site split also scales the selected columns of
`U` or rows of `Vh` once per run using the device singular values.

The CUDA decomposition additionally retains the source tensor's leaf allocation
context independently of its sector list. Materialized left and right factors
therefore remain on the source device, including for an empty decomposition or
when the runtime default device differs. The retained context must outlive the
decomposition and every materialized tensor that uses it.

Host `block_svd` accepts a scalar when the configured dense SVD kernels accept
its column-major sector matrices. The packed MPLAPACK providers extend this
set to real binary80 and MPFR/MPC, and to complex binary80 when its provider is
configured. The source block tensor supplies the working precision for every
sector, including structural zeros. Materialized factors carry this precision
even when the selection is empty.

The factorization and selection calls are:

```cpp
auto decomposition = block_svd(tensor);

auto kept = select_svd_states(
    decomposition.spectrum(), truncation_policy);
auto discarded = complement_svd_selection(
    decomposition.spectrum(), kept);

auto kept_factors = materialize_svd(
    decomposition, kept, {.bond_label = "bond-3"});
auto discarded_factors = materialize_svd(
    decomposition, discarded, {.bond_label = "discarded-bond-3"});
```

The [SVD cluster policy](../tensor/operations.md#svd-truncation-and-degenerate-clusters)
applies to the global spectrum. A cluster can contain states of different
charges. Explicit ID selections and complements preserve exactly their
requested members. The signed `cluster_adjustment` records the original
policy decision and is zero for explicit selections and complements.

An SVD state identifier contains the charge sector and the index within that
sector factorization. It is stable for the lifetime of the decomposition and
does not depend on the globally sorted spectrum position. A selection is an
owning set of these identifiers plus statistics for that set. It may therefore
be retained, complemented, partitioned, and materialized more than once.
Materialization canonicalizes those identities against its target decomposition
and recomputes the norm, weight and boundary values from that target spectrum. A
selection may therefore be reused with a structurally compatible decomposition
without carrying stale statistics from the spectrum that created it.

The ordinary spectrum contains paired singular triplets. When full left or
right vectors are requested, a rectangular sector may additionally have
side-specific null-space vectors which have no partner on the other side.
These are exposed as separate left- and right-null-space selections and may be
materialized as an individual singular-vector factor. They are not represented
as artificial paired triplets.

For a tensor `A : X -> Y`, materializing paired states produces:

```text
U  (left singular vectors)          : B -> Y
S  (diagonal singular values)       : B -> B
V† (right singular vectors adjoint) : X -> B
A_selected = U * S * V†
```

Keeping every nonzero singular value reconstructs `A`. A partial selection
reconstructs its contribution. Each sector has output rows and input columns,
so the dense factors already have the orientation required by this product.

The staged `materialize_svd` returns singular values as a host map from the selected
bond space to itself, using `PackedDiagonalBlockStorage`. Each retained charge
sector is an explicit `{sector, sector}` logical block, while its numerical
storage contains only the dense diagonal. The full block mdspec observes exact
zero away from that diagonal, so the value contracts through the ordinary
BlockTensor and dense-kernel interfaces without allocating structural zeros.
That block mdspec models `DiagonalMdspecLike`; optimized kernels use its
rank-one `diagonal_components()` view rather than scanning the structural
zeros. The initial CPU contraction specialization covers rank-two multiplication
with a diagonal operand, while the ordinary accessor-respecting contraction is
the correctness fallback for other ranks.
The same storage policy supports rectangular and higher-rank generalized
diagonal blocks: an entry is present only when all dense indices are equal.
Logical block presence remains independent and is always specified by the
BlockTensor's stored keys.

The intermediate decomposition is symmetry-aware state, not a dense fallback.
Its block keys, sector charges, coupling descriptors, and boundary orientation
remain available until materialization. Missing blocks represented as implicit
zero must also remain distinguishable when a requested partition includes their
null spaces. Provider-specific temporary storage and asynchronous execution are
implementation choices for the later SVD design; neither may erase this
metadata.

### Self-adjoint block eigendecomposition

Include `<uni20/symmetry/block_tensor_eigh.hpp>` for a map `A : X → X` in
host storage or packed CUDA storage.
The ordered domain and codomain must have the same space types and equal
values, including labels and duality. The upper triangle defines the
self-adjoint matrix by default. Set `triangle` to `linalg::MatrixTriangle::Lower`
to use the other triangle. As with dense `eigh`, the caller supplies a
self-adjoint map. The solver reads one triangle without comparing the two.

#### Synchronous factors on the source device

```cpp
auto [lambda, w] = linalg::eigh(A);
auto reconstructed = contract(w, contract(lambda, adjoint(w)));

auto [values, vectors, info] = linalg::truncated_eigh(gram, {.maximum_retained_extent = 32});
auto corner_cut = linalg::truncated_eigh(corner, {.maximum_retained_extent = 32},
                                         {.order = BlockEighOrder::Modulus});
```

Both calls return `eigenvalues` first, as in dense `eigh`, then
`eigenvectors`. For the common bond `B`, the eigenvalues form a real
packed diagonal map `Λ : B → B` with the original signs. The eigenvectors
form an isometry `W : B → X`. Each charge block of the diagonal stores
one value per retained column of that charge, in the same order. The
product `W Λ W†` gives the original map for a complete solve and the
retained part after a cut. Both factors use the input device, so this
composition works directly on CUDA.

Both calls accept `linalg::BlockEighSolverOptions` as their last argument
to set `order`, `triangle` and `driver`.
The order selects both the global ranking and the meaning of
`info.discarded_weight`.

| `BlockEighOrder` | Use for | Largest first by | Discarded weight |
|---|---|---|---|
| `Algebraic` (default) | Positive semidefinite maps such as a Gram matrix | Signed eigenvalue | Fraction of the trace discarded, or NaN if the cut detects a negative eigenvalue beyond roundoff |
| `Modulus` | Maps that can have negative eigenvalues | Absolute eigenvalue | Sum of discarded squared eigenvalues divided by the squared Frobenius norm |

Keeping all states gives zero discarded weight. Dropping all states gives
one, except that the zero map always gives zero.

With a finite rank limit and the default driver, the host reduces each
real or complex fp32 or fp64 sector to real tridiagonal form. When
MPLAPACK provides binary128 kernels, real and complex binary128
sectors use the same reduction. A nonfinite norm of the selected
triangle is an error. The solver retains the reduced
matrix and the real orthogonal basis from `stedc` across the cut. For a
sector of dimension `n`, these occupy `n²` input scalars and `n²` real
scalars plus linear storage. The global ranking and cluster rules use
the complete spectra. Only selected columns receive the back transformation
by `ormtr` or `unmtr`. In modulus order these columns can come from both
ends of the provider spectrum.

Before reducing each sector the host checks that the `n² + 4n + 1` real
and `5n + 3` integer workspace sizes for `stedc` fit the LAPACK integer
type. If either exceeds its range, the host uses `syev` or `heev` with
linear workspace for that sector and gathers the selected columns from
the full basis. Both paths use the same global ranking. The packed
binary80 and MPFR/MPC adapters use full solves, as do host calls with
an unlimited rank or an explicit divide-and-conquer driver.

The host adds discarded eigenvalues directly from the small end of the
global ranking. In modulus order it squares the scaled values. With a
nonempty proper cut, algebraic order reports NaN if any eigenvalue is
below `-8 n ε M`. Here `n` is the sector dimension, `ε` is machine epsilon
at the working precision and `M` is the largest magnitude among all
computed eigenvalues across charges. A slightly negative discarded sum
within roundoff counts as zero. The weight does not affect the factors,
ranks or cluster adjustment.

A partial algebraic solve on CUDA subtracts all computed eigenvalues,
including lookahead values, from the sector trace reduced on the device.
The same negative tolerance applies to each computed eigenvalue and to
the remaining trace. This difference can lose accuracy for small tails
and positive terms can mask an uncomputed negative eigenvalue. At rank
zero a leading eigenvalue per sector and the trace distinguish the zero
map from a nonzero traceless map. CUDA solves the full spectrum in
modulus order.

The second argument of `truncated_eigh` is a
`linalg::EighTruncationPolicy<R>` for the real component type `R`.
It sets only `maximum_retained_extent` (unbounded by default) and
`clusters`. The rank applies across all charges. The default `Keep`
can exceed the target to finish a cluster. Use `Drop` or `Split` for a
hard bound. A positive `clusters.gap_window` requests the complete
spectrum automatically.

The third result, `truncation`, also records `available_rank` (the full
dimension including any uncomputed states), `retained_rank` (the bond
dimension) and `cluster_adjustment` (the signed change from the target
clipped to the available rank).

#### Staged selection by charge

Use the staged calls for repeated selections or constraints such as
equal counts for conjugate charges. Here `materialize_eigh` returns the
isometry first and always builds the diagonal on the host.

The shared sector-matrix code enumerates the codomain once and uses the
same fragments, offsets and within-fragment order for both axes. This
makes grouping a change of basis by similarity. Sparse holes are zero,
so even a completely missing sector contributes its full zero eigenspace.
Each sector retains its `stored_source_keys` to distinguish absent blocks
from stored zeros.

```cpp
auto exact = block_eigh(A);
auto all = select_eigh_states(exact);
auto factors = materialize_eigh(exact, all, {.bond_label = "k"});

// Resolve a tie at the global rank D, including ties across charges.
auto candidates = block_eigh(A, {.leading = D});
auto kept = select_eigh_states(candidates, D);
auto cut = materialize_eigh(candidates, kept);
```

`spectrum()` ranks states by decreasing algebraic eigenvalue. Use
`BlockEighOrder::Modulus` in the `order` option to rank by decreasing
absolute value, with the positive value first in a ± pair. Equal values
are ordered by charge code and then local rank. Each state carries its
signed `eigenvalue` and an `id` with a charge and zero-based rank within
that charge in the chosen order. To implement prescribed counts, collect
the IDs with `state.id.index < D_q` in each charge and call
`make_eigh_selection(exact.spectrum(), ids)`. This includes equal counts
for conjugate charges. Unknown and duplicate IDs are rejected.

`select_eigh_states` takes the decomposition so it uses the same order and
cluster policy as the driver. For example, use
`block_eigh(A, {.leading = D, .clusters = {.mode = linalg::ClusterMode::Drop}})`
for a hard upper bound on the global selection. An explicit options object
has type `BlockEighOptions<R>` for real component type `R`. The SVD gap and
numerical-zero rules apply to the ranking values. Modulus order groups
`+x` with `-x`. Algebraic order separates signs. It scales the rounding width
by the largest magnitude among the first value and the two compared values,
which also handles a negative tail larger in magnitude than the first value.
A positive `clusters.gap_window` needs the complete spectrum, so
`block_eigh` rejects it together with `leading`.

`leading` budgets candidates per charge before global selection. Specify a
global count no larger than `leading`, or omit the count to take every
candidate. A zero budget gives no states. For positive `leading`, the default
algebraic driver probes one extra eigenpair per sector with a selected
index range when available. It merges the candidates globally and doubles
only ranges exhausted by the boundary cluster until a value outside it or
the end of the sector is visible. The candidate list excludes unused
probes. `Split` requests the original prefix without lookahead. Modulus
order, an explicit divide-and-conquer driver and scalar families without a
selected provider use a complete solve before restricting the candidate
list.
Each `Sector` records `used_selected_range`. Its dense arrays retain
ascending provider order, and `columns` maps each local rank to its
provider column. Full solves on the host accept the configured dense `eigh`
scalar families and preserve the input precision.

A packed CUDA map uses cuSOLVER for real and complex fp32 and fp64. Its
blocks need the layouts that CUDA `block_svd` accepts. Each sector keeps its
eigenvectors and eigenvalues on the device. A host copy of the eigenvalues
supports ranking and the cluster policy. `driver` must be `linalg::EighDriver::Default`.
Another driver throws `std::invalid_argument`.

Materialization builds a bond `B` from the selected multiplicities.
`eigenvectors` is an isometry `W : B → X` with the original codomain
legs followed by the bond. `eigenvalues` is a real packed diagonal
`Λ : B → B` with the original signs. A full selection gives
`A = W Λ W†`. For a CUDA map, `eigenvectors` stays in the device resources of
the input and `eigenvalues` is a host tensor. Each block of `eigenvectors`
takes one device copy for every run of consecutive provider columns. A leading
cut in algebraic order is one run. Modulus order can alternate between the two
ends of the spectrum and need more.

## 10. Decisions made

- Name `BlockTensor`; general order-N with a typed morphism boundary over
  `BlockSpace`/`IrregularSpace`/`LocalSpace`/`QNumSpace`/`DenseSpace`
  decompositions.
  `Domain`/`Codomain` is independent of concrete-space/`Dual<S>` status; there are no
  `Co...` leg kinds. `DenseSpace` is both the dense degenerate case and the
  batched/bundled-tensor tool (block Lanczos, tangent vectors), avoiding
  `vector<BlockTensor>`'s metadata duplication.
- Leg vocabulary: an individual ordered index occurrence is a **leg**; the count
  is the tensor's **order**; "rank" is reserved for MPI (always written "MPI
  rank") and for mdspan's own `rank()`.
- Two-level: lightweight `mdspan` dense-block leaf (one device, no cross-device
  slicing) + block-sparse container of `layout_stride` views over shared buffers,
  on the buffer-with-subviews + completion-token foundation.
- `BlockTensor<T, CodomainType, DomainType, Storage>`; boundary order and
  decomposition kinds are compile-time, while concrete space values and their
  labels are runtime metadata. A runtime-order Python-facing tensor is a later,
  separate class behind the same dispatch.
- Type family over shared boundary and storage types: owning `BlockTensor`,
  non-owning mapped views, and const `ReplicatedBlockTensor`, all described to
  algorithms by the `BlockTensorView` concept (replication remains a separate
  class with move-in commit, canonical block location, and on-demand cached
  replicas; mutable ⇒ singleton location / replicated ⇒ immutable).
- Two storage policies: leaf `TensorStorage` (`Cpu`/`Cuda` memory kind; MPI never a
  leaf kind) and container `BlockTensorStorage` = the `Storage` parameter
  (see the proposed placement options in §5). The container policy fixes the
  per-block record form, the blocks' leaf storage and the async wrapping.
  Distribution is a compile-time capability of the container policy. Placement
  is a runtime value. Dispatch reads policy traits.
- One final, defaulted `CategoryType` parameter carries fusion and braiding
  styles. Factors supply styles at runtime. The tensor admits a symmetry by
  the [admission table](categories.md#admission), including the current
  trivial-associator requirement.
- `PlanarBlockTensor` covers unique fusion with any braiding style.
  `BosonicAbelianBlockTensor` is required for crossings, positional leg
  pairs and tensor networks. The opaque key leaves room for a `CouplingDescriptor`.
- Per-block layout record `(buffer, offset, strides, location, coupling_factor)`;
  per-block location; > 1 buffer per device allowed; cross-location moves explicit;
  `LocalSpace` interleave permitted for zero-copy coalescing. Distributed: structure
  + location map replicated everywhere, local sparse buffer map for present blocks
  only ("not present" = omitted, no explicit label).
- Compatible transforms are views = compile-time morphism-boundary transform +
  lazy op-state + per-block scalars; **inspired by but not using** C++26
  `std::linalg`; op set `N`/`T`/`C` plus provider-specific or prepared `R`;
  per-block `alpha`; scaled/conjugated views read-only, transposed possibly
  assignable.
- Six forward-compat seams; the per-block scalar is the abelian recoupling case;
  bake the `op`/`alpha` interface now with trivial values, add factors as data.

## 11. Open questions

- **Where the `CouplingDescriptor` / fusion query physically lives** — extend the
  existing `Symmetry` handle (current lean), or a separate `FusionCategory` object
  that `Symmetry` refers to (more honest for braided categories, heavier now).
  The bosonic abelian prototype needs none of it, so this is settled when the
  first nontrivial tier is added.
- **`ReplicatedBlockTensor` surface** — a near-mirror of `BlockTensor` (it takes the
  same template parameters) or also a thinner read-only handle alias for the common
  case.
- **Hazard granularity** — buffer-granularity (conservative, simple) vs sub-range
  overlap tracking (precise, more parallel) for mixed coalesced/uncoalesced access to
  one buffer (`block_sparse_tensor.md`). Per-element epoch queues alone cannot order a
  coalesced wide view against the individual block views it overlaps.
- **`ReplicatedBlockTensor` commit semantics** — "move in a *finished* tensor" needs a
  definition of finished under the async runtime: all pending epochs on every block
  drained *and* all completion events (the per-buffer tokens — CUDA events recorded
  at submission) signaled (deferred device sync — the two-clocks rule in
  `../architecture/ordering_and_backend_lowering.md`). Is the commit an explicit
  quiesce/await-all barrier, or is the replicated tensor itself an async value whose
  readers simply await the last writes? The `std::move` alone does not provide either.
- **Block-index identity for MPI** — the canonical, replication-stable identity used
  to derive tags (sector `QNum`s + per-leg sector indices?) and how it survives
  truncation / growth across DMRG sweeps.
- **Layout memory-plan generality** — arbitrary per-block strides vs a constrained
  interleave/contiguous descriptor that guarantees common coalescing groups are
  stride-addressable (`block_coalescing.md`).
- **Closed-variant configurability** — how the `HostOrDevice` buffer variant is gated
  by build features so a CPU-only build stays lean.
- **The name `BlockTensor`** — the container must be carefully distinguished from
  the dense *blocks* it contains (which are ordinary `Tensor`s), and the current
  name describes the storage format rather than the semantic guarantee (symmetry).
  `SymmetricTensor`/`SymTensor` name the semantics but collide with the established
  mathematical meaning of "symmetric tensor" (permutation-invariant, `T_ij = T_ji`)
  — a real hazard in a linear-algebra library. Other candidates: `GradedTensor`,
  `InvariantTensor`, `QTensor`. Renaming is cheap until implementation starts.
