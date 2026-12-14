# Block-Sparse Tensors and Layout

This note proposes a layout for coalescing blocks and distributing them
across devices and MPI ranks. The [implemented BlockTensor](block_tensor_prototype.md)
supports host and single-device CUDA storage. The [BlockTensor design](block_tensor.md)
describes the wider placement model.

Related notes:

- `docs/architecture/storage_kind_and_location.md` — storage memory kind (type) vs location (runtime).
- `docs/architecture/ordering_and_backend_lowering.md` — ordering ownership; two-clocks lifetime rule.
- `docs/backends/cuda/epoch_design_draft.md` — GPU per-buffer hazard model.
- `docs/symmetry/block_coalescing.md` — single-axis GEMM grouping over the layout.
- `docs/architecture/execution.md` — how tensor, dispatch, and scheduling compose.
- `docs/symmetry/qnum.md` — quantum numbers and symmetry.
- `docs/architecture/backend_dispatch.md` — kernel dispatch the tensor feeds.

## Summary

The proposed layout records which device or MPI rank owns each dense
block and how the blocks are arranged in memory. Storage, kernel dispatch,
scheduling and placement all use this information.
The [storage policy](block_tensor.md) determines which location fields
each block carries. Blocks are strided views into shared buffer storage
tracked by the async runtime. Symmetry metadata is part of the type.
The [planner](../architecture/execution.md) decides where to place blocks,
including whether to keep small blocks on the CPU.

## Two-level structure

- **Dense block (leaf).** A lightweight `uni20::mdspan` over dense
  storage that lives on exactly one device. This is mostly C++ detail — extents,
  `layout_stride`, accessor/memory-space policy — not a heavyweight object. A
  block never spans devices.
- **Block-sparse container.** A structured collection of blocks plus the symmetry
  metadata that says which sectors exist and the layout that says where each block
  lives and how it is stored. The container is the "tensor"; the blocks are its
  populated sectors.

## Typed legs

Tensors are general order-N, but the legs are **typed**, because different leg
kinds carry different sparsity:

- **BlockSpace** — symmetry-decomposed virtual index (e.g. an MPS bond). Block-
  sparse: only some charge sectors are populated, with varying sector dimensions.
- **IrregularSpace** — ordered segmented virtual index whose `QNum`s may repeat,
  for example after projecting out part of a symmetry without immediately
  repacking the existing blocks.
- **LocalSpace** — a small dense physical index (e.g. 2 for spin-½, 4 for a
  Hubbard site). Treated as *inherently sparse* through the selection rule: for a
  fixed combination of the other legs, only some local values are allowed. It is
  dense-but-small and regular, which makes it the natural coalescing axis (see
  `block_coalescing.md`). Each state is selected by the block key; an individual
  block omits the trivial within-state dense axis.
- **QNumSpace** — one fixed irrep with no block-key coordinate or dense axis. It
  is used for an explicit operator or boundary charge and contributes that
  fixed charge to the selection rule.
- **DenseSpace** — an ordinary dense index where neither block-sparsity nor a
  selection rule applies. Mostly relevant for the dense-tensor degenerate case.

An MPS site has boundary `(left bond, physical state) ← right bond` and
key `(left bond, physical state, right bond)`. Each selected state has a
dense matrix with left-bond rows and right-bond columns. [Boundary and index conventions](conventions.md)

### Selection rule is part of the type

The selection rule (U(1): `q_right = q_left + q_physical`; `q_bra = q_ket +
q_operator`; `q_left_virtual + q_bra = q_ket + q_right_virtual`) defines which
sector combinations are nonzero. It is a property of the tensor type, not an
optimization. There is **no dense fallback** on a symmetry-typed path: dense
reference helpers must be explicitly named (`to_dense_reference`) and must not feed
back into symmetry-typed state. Any operation that would silently drop
`LocalSpace`/`BlockSpace`/`IrregularSpace`/`QNum`/leg-orientation, or flatten a block-sparse tensor
to dense on a symmetry path, is a correctness bug. Coalescing (below) does *not*
violate this: it is a kernel-execution lowering that round-trips through the
correct sector structure, never a representation change.

## Storage model: blocks as views into shared buffers

Storage is owned by **buffers** that the async runtime hazard-tracks; a tensor's
blocks are **`layout_stride` views into those buffers**, each with its own
`(offset, strides)`. This has three consequences that must be designed in from the
start because they are expensive to retrofit:

1. **Dual views over one buffer.** The same bytes are simultaneously addressable
   as "individual blocks" (for symmetry-correct assembly and scatter) and as a
   wider "coalesced operand" (for a single GEMM). This is what makes single-axis
   coalescing zero-copy when the layout cooperates — see `block_coalescing.md`.
2. **Hazard tracking is buffer-with-subviews, not per-block-allocation.** A
   coalesced op reads/writes a strided region spanning several logical blocks, so
   the epoch/buffer layer must reason about a buffer and its sub-ranges, not just
   whole-object RAW/WAR. Plan-time coalescing keeps this simple: the coalesced op
   *is* the node, so individual-block ops don't run concurrently against the same
   region. Where coalesced and uncoalesced ops share a buffer, conservative
   buffer-granularity hazarding is correct.
3. **Token-pins-storage lifetime.** Following the two-clocks rule in
   `../architecture/ordering_and_backend_lowering.md`: buffer storage lifetime is owned by the
   pending-completion token (released on completion, not on coroutine return).
   This is mandatory for the deferred-sync ("launch returns immediately, sync at
   next access") execution mode, where no coroutine frame is left holding the
   inputs alive.

## The layout object (the linchpin)

A uni20 **layout** is `(block-index → device / MPI-rank map) + (coalescing-aware
memory arrangement)`. One object, consumed everywhere:

| Consumer | What it reads from the layout |
|---|---|
| Tensor storage | block → buffer/offset/strides (memory arrangement) |
| Kernel dispatch | block location → backend/device selection |
| Device scheduling | which device's scheduler/stream an op targets |
| MPI | the distribution, and deterministic block identity for tag derivation |
| Placement planner | the device / MPI-rank map is the planner's *output* |

Because the same object threads all of these, getting it right makes the pieces
compose, and getting it wrong makes them fight at every boundary. The layout type
should be designed first, before the tensor that contains it.

## Distribution from day one

In this design the placement map also covers the single-device case, with
all blocks on the selected device. For MPI, both ranks must derive the
same tag for an edge from the block identity without communicating.
This requires [deterministic graph construction](../architecture/ordering_and_backend_lowering.md)
on both ranks, including reverse-mode AD.

## Decisions made

- Two-level model: lightweight dense `mdspan` block + block-sparse container.
- Typed legs: `BlockSpace` / `IrregularSpace` / `LocalSpace` / `QNumSpace` /
  `DenseSpace`; general order-N; `LocalSpace` is a distinct kind, treated as
  sparse via the selection rule.
- The selection rule and all symmetry metadata are part of the type; no dense
  fallback on a symmetry path.
- Blocks are `layout_stride` views into shared buffer storage; storage is owned by
  buffers, not by blocks.
- Hazard tracking is buffer-with-subviews; storage lifetime is pinned by the
  completion token.
- The layout is a single object = device / MPI-rank map + coalescing-aware memory
  plan, consumed by tensor/dispatch/scheduling/MPI/planner.
- The tensor is policy-free mechanism; placement is the planner's policy.

## Open questions

- ~~**LocalSpace representation.**~~ *Resolved:* `LocalSpace` is a first-class
  immutable `Space` model containing an ordered list of local-state `QNum`s.
  Repeated charges and state order are preserved.
- **Layout memory plan generality.** How much memory-arrangement freedom does the
  layout expose — arbitrary per-block strides, or a constrained interleave/
  contiguous descriptor that guarantees the common coalescing groups are
  stride-addressable? (See the interleaved-vs-contiguous tradeoff in
  `block_coalescing.md`.)
- **Hazard granularity.** Buffer-granularity (conservative, simple) vs sub-range
  overlap tracking (precise, more parallel) for mixed coalesced/uncoalesced access
  to one buffer.
- **Block-index identity for MPI.** What canonical, replication-stable identity is
  used to derive tags (sector quantum numbers + per-leg sector indices?), and how it
  survives truncation/growth across DMRG sweeps.
- ~~**How leg orientation is represented**~~ — *resolved* in
  [Spaces, Duals, and Tensor Morphisms](spaces_duals_and_morphisms.md):
  concrete-space/`Dual<S>` object duality is independent of an occurrence's position
  in the ordered `Domain` or `Codomain`. Moving between sides is explicit wire
  bending, not a metadata flip.
