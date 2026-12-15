# Fusion Trees and Block Storage

**Status:** design brief for discussion, 2026-12-15. Nothing here is implemented.
Every `BlockTensor` today uses unique fusion and stores its blocks with no
per-block scalar. Part of #345. This note addresses the data-structure half
of #349 and sets up the comparison between storage layouts that decides the
rest.

## Summary

A tensor of a non-Abelian or fermionic symmetry has more blocks, and more ways to
lay them out, than the U(1) tensors of today. This brief separates three things
that are easy to conflate:

- **the fusion structure:** which blocks a tensor with a given boundary has,
  how they group, and how an operation maps the blocks of one boundary to those
  of another;
- **the storage policy:** where each block lives in memory, what record is kept
  for it, and which views are free;
- **the kernels:** lists of dense operations, each with one scalar `alpha`, as
  today.

The structure is shared by every storage policy of a category and fixes no part
of the layout. Several storage policies can then coexist behind the `Storage`
parameter. The open design question is whether blocks carry their own scalar
prefactor, and how far blocks are coalesced. A **face-off** between a small set
of candidates measures it. The candidates share one structure layer, one set of
kernels and one set of workloads, and the criteria are fixed before any of them
is measured.

The face-off does not pick defaults. The performance target is a top-20
supercomputer, and the backends must also run well on a laptop. Defaults come
much later, and will probably be whatever works well for a student using the
Python bindings on a laptop. That is not where the performance work should
focus.

## What the reference already provides

The [mathematics reference](../latex/block-tensor-mathematics.pdf) fixes the
meaning of the stored numbers. Parts of it are normative and parts are
proposals; this brief builds on both and does not reopen them.

- **Trees and keys** (reference §9, with its proposal for #349).
  - Standard trees fuse from the left, and the reference normalization makes
    them isometric.
  - A block key is the key coordinates of the legs followed by a *coupling
    descriptor*: the coupled sector, the internal sectors and the vertex labels.
  - With unique fusion the descriptor is empty, and the key is today's
    `BlockKey`.
  - A vertex label is a key coordinate, not a dense axis.
  - The blocks with coupled sector `c` form the sector matrix `t_c`.
- **The two ends** (§9.3). A bend at the right end takes each block to one block
  times `sqrt(d_c / d_c')` and a phase. A bend at the left end of a tensor with
  more than three legs re-associates both trees and mixes blocks.
- **Prefactors** (§10.5, the plan under study). Two kinds of storage are described:
  - *prefactor storage*, with an arbitrary scalar per block;
  - *orthonormal storage*, whose prefactor is fixed at one.

  The section also lists the *diagonal* operations, gives the rule that
  `alpha` absorbs prefactors in a contraction, and proves that right-end bends
  are diagonal in suitable vertex bases, with or without outer multiplicity.
- **Patterns** (§16.7). A fixed pattern of operations, such as the effective
  Hamiltonian of DMRG, has one coefficient for each combination of blocks. This
  is the MPToolkit way of executing a chain.
- **No Clebsch–Gordan storage** (§9.5).

Where this brief differs from [block_tensor.md](block_tensor.md), the brief and
the reference govern:
- The per-block record of `block_tensor.md` §6 is not implemented. Today's
  record holds buffer, offsets, strides and placement, and no coupling factor.
- The `coupling_factor` of §6 is the stored prefactor under study here. It has
  the element type, as §6 and reference §10.5 say.
- The `μ×μ` matrix of §8 becomes vertex labels as key coordinates (reference
  §9.5), so a block keeps one scalar.

## Decisions so far

Ian, 2026-12-15:

- **No defaults yet.** It is far too early to choose one, for U(1) or for
  anything else. Any storage policy can become the default for U(1).
- **Two targets.** Performance is measured for a top-20 supercomputer. A laptop
  running the Python bindings is a usability check, not the performance target.
- **Three fusion styles, optimized independently.** Unique, multiplicity-free
  and generic fusion can each have their own storage policies. Multiplicity-free
  fusion is expected to be the most common in practice.
- **The prefactor has the element type.** Reference §10.5 has been updated to
  say so; it previously allowed a separate type.
- **`mpreal` is not a performance target.** Arbitrary-precision tensor networks
  are a valuable feature with limited applications. Large supercomputer
  calculations need large bases, which means slowly decaying singular values,
  so they do not need high precision. `mpreal` in an MPO is a separate topic.
- **Generic fusion** is designed for now and implemented after multiplicity-free
  fusion, following #352.
- **The storage of a result is chosen by the caller.** As for every Uni20
  kernel, the output is a parameter, so the kernel does not decide its storage.
  The design decision is which combinations of operand and output types each
  kernel accepts. An operation either has all its tensors in one storage, or
  gets an explicit mechanism for choosing the result's storage. The operator
  and the vector in operator × vector may well want different storage.
- **Dependency tracking and ownership are the storage policy's decision.** A
  coupled-sector layout chooses for itself whether epochs and MPI ownership
  apply per key or per `t_c`.
- **Workload weights cannot be set yet.** They are revisited when the first
  measurements exist.

## The three layers

```text
symmetry symbols   F, R, kappa, d, N          #35 (#30–#34)   one per symmetry, cached
        |
fusion structure   keys, groups, transforms   this brief      one per boundary, shared, immutable
        |
storage policy     layout, per-block record   this brief      one per tensor type; several coexist
        |
worklists          dense kernels with alpha   existing dispatch, batched GEMM (#258), shared packing (#439)
```

### The fusion structure

The structure is an immutable object shared by every tensor with the same
symmetry and the same boundary values. It is computed once and cached under that
identity. TensorKit likewise caches the subblock structure it derives from a
space. It holds:

- **the keys, in canonical order.** The order is lexicographic in the leg
  coordinates and then the descriptor. It extends today's order and agrees with
  it exactly for unique fusion. It depends only on the boundary and the
  symmetry, so every MPI rank derives the same block identities. These are the
  legal keys. A tensor stores a subset of them, and its stored ordinals, the
  positions in `stored_keys()`, are its own: a canonical index is never used as
  an ordinal.
- **the degeneracy extents of each key,** read from the leg spaces.
- **groupings,** as index lists into the canonical order:
  - *by coupled sector*: the keys of each `t_c`, with each key's row and column
    offset inside `t_c`;
  - *by uncoupled sectors*: the keys that share every leg coordinate and differ
    only in the descriptor. F-moves act within these groups;
  - *by dense shape*, for batched kernels.
- **lookup** from a key to its canonical index.

A key has a size fixed at compile time by the category and the number of legs:
- the leg coordinates;
- for multiplicity-free fusion, the coupled sector and
  `max(m-2,0) + max(n-2,0)` internal sectors, stored as the symmetry's packed
  charge codes;
- for generic fusion, `max(m-1,0) + max(n-1,0)` vertex labels as well (reference
  §9.2).

The structure never holds storage order, offsets, strides, buffers, placement or
prefactors. The row and column offsets inside `t_c` are structural, because they
follow from the canonical tree order. Only a layout that tiles `t_c` uses them.

### Transforms

An operation that changes the boundary has a **transform** from the source
structure to the destination structure. Such operations are bends, the
transpose, permutations and braids, and traces. A transform is a sparse map over
canonical indices, in three classes:

- **one to one:** each source key goes to one destination key with a scalar.
  This covers every invertible operation of a unique-fusion symmetry,
  including fermion signs, the adjoint, changes of normalization, and right-end
  bends. A trace reduces even then.
- **mixing:** small dense matrices act on the keys of one uncoupled-sector
  group. This covers F-moves, left-end bends of larger tensors, and permutations
  and braids when fusion is not unique.
- **reducing:** several source keys accumulate into one destination key through
  a dense reduction, as a trace does. It is never metadata only.

Transforms are cached under the source structure and the operation. In Uni20 the
operation is a compile-time descriptor, such as `repartition<Side, End, Count>`,
so the cache key is the structure's identity and a static operation identity.

TensorKit has the same two kinds of transform data
(`src/tensors/treetransformers.jl`):
- its `UniqueTreeTransformer` maps every source subblock to one destination
  subblock with a scalar;
- its `GenericTreeTransformer` holds recoupling matrices over groups of trees,
  applied by packing, recoupling and unpacking.

TensorKit chooses between the two by the fusion style of the sectors, so an
SU(2) right-end bend goes through the generic transformer. Its recoupling
matrices act on groups of trees with the same uncoupled sectors
(`fusionblocks`). A group with one tree pair has a 1×1 matrix. A group with
several, such as the two coupled channels of four spin-1/2 legs, has a larger
matrix with one nonzero per column.

Here the class is a property of each transform. A right-end bend is one to one
for multiplicity-free fusion, and for generic fusion in the vertex bases of
reference §10.5. The transform also does not decide what happens to the data:
what a one-to-one transform costs is a property of the storage policy.

For a fixed pattern, the structure layer can compose the transforms and
contraction coefficients into one coefficient per block combination (§16.7).
Whether to execute operation by operation or by whole patterns is a choice for
the plan layer (#351). The structure layer only has to make both possible.

### The storage policy

A storage policy decides:

- which legal keys it stores, their storage order (a permutation of that
  subset of the canonical order), and their offsets and strides. Layout C
  either zero-fills a missing rectangle of a `t_c` or requires complete
  storage; the policy decides. Either way an unstored block contributes
  nothing, as today: it is exact zero, and a zero-filled rectangle must never
  meet a non-finite entry in a one-call kernel, where it would give NaN;
- the per-block record. Today that is buffer, offset, strides and placement;
  one candidate adds a prefactor;
- which views it presents without copying: one key's block, one sector matrix
  `t_c`, or one uncoupled-sector group stacked along a trailing axis;
- what a one-to-one transform costs it: a change of metadata only, or a pass
  over the data;
- which whole-buffer fast paths it supports. A single-call inner product needs
  the same stored keys in both operands, one scale for every block, and zero
  padding as well (#445).

An operation asks the storage for a view. If a policy cannot present a view
without copying, the backend's explicit layout repair (#304) and the grouped
packing of #439 build a temporary operand, which the dispatch profile counts.
Category and storage are matched by concepts, as today. A category with outer
multiplicity may allow fewer storage policies than a multiplicity-free one;
that is acceptable (#346).

### An example

Take SU(2) and the space `V = (0 : 2) + (1/2 : 3)`: spin 0 with degeneracy 2 and
spin 1/2 with degeneracy 3. A tensor `t : (V, V) <- (V)` has four keys. With
one input leg the coupled sector is that leg's sector, and the descriptors are
empty.

| Key `(a1, a2) <- (b1)` | `c` | Block shape | Elements |
|---|---|---|---|
| `(0, 0) <- (0)` | 0 | 2 x 2 x 2 | 8 |
| `(1/2, 1/2) <- (0)` | 0 | 3 x 3 x 2 | 18 |
| `(0, 1/2) <- (1/2)` | 1/2 | 2 x 3 x 3 | 18 |
| `(1/2, 0) <- (1/2)` | 1/2 | 3 x 2 x 3 | 18 |

- **Per-key packed:** four contiguous arrays, of 8 and three times 18 elements.
- **Coupled-sector matrices:**
  - `t_0` is a 13 x 2 matrix: 4 rows for `(0,0)` and 9 rows for `(1/2,1/2)`.
  - `t_1/2` is a 12 x 3 matrix.
  - Each key's block is a row slice, a strided view.

Bend the last output to the inputs, giving `t' : (V) <- (V, V*)`. Each block's
array becomes the same numbers with the last two axes exchanged, which is a
strided view. Each block is multiplied by `sqrt(d_c / d_c')` and a phase, where
`c' = a1`.

So `(0, 1/2) <- (1/2)` gains `sqrt 2` and `(1/2, 1/2) <- (0)` gains `sqrt(1/2)`.
The new sector matrix `t'_0` is made of `(0,0)` with factor 1 and `(0, 1/2)`
with factor `sqrt 2`.

- **Prefactor storage:** the bend is a view with new prefactors, and no number
  moves. The new `t'_0` mixes two prefactors, though.
- **Coupled-sector layout without prefactors** (TensorKit's): the bend rebuilds
  `t'_0` and `t'_1/2` in one pass over the data. Afterwards each is a single
  matrix ready for one GEMM.

This is the trade-off the face-off measures.

## The design space

The candidates differ along four axes. The first two are properties of the
storage; the last two are not.

### Axis 1: layout and coalescing

- **K, per-key packed.** Each key's block is contiguous, in canonical order. This
  is today's packed storage generalized.
  - Strengths: blocks can be permuted in place and viewed strided, and
    one-to-one transforms are cheap.
  - Composition is a GEMM per key pair, batched or grouped. #439 shares packs
    in eligible host contractions: it packs each block that needs it once,
    while the packs fit its scratch budget (`tensor_contraction.md`). Device
    and async contractions get no such sharing today. It still issues one GEMM
    per block pair. A pack into one GEMM per `c` would be new work.
- **C, coupled-sector matrices.** Each `t_c` is one dense column-major matrix,
  and key blocks are strided views into it, as in TensorKit.
  - Strengths: composition is one GEMM per `c` when both operands store every
    rectangle of that `t_c`. A decomposition across the cut uses `t_c` in
    place. A sum is one call, and an inner product one call per `c` with
    weight `d_c` or one call in orthonormal normalization, when both operands
    store the same keys, as today's single-call reductions and reference §10.5
    require. A scale or `axpy` is one call when its factor is finite or the
    `t_c` has no zero-filled rectangle, and under C1 when the blocks share one
    prefactor. Otherwise these take the per-key path over stored blocks.
  - Weakness: any operation that regroups keys has to rebuild the matrices.
- **U, uncoupled-sector stacks.** The keys of one uncoupled-sector group are one
  array with a trailing axis over the trees. This is seam 4 of
  [block_tensor.md](block_tensor.md) ("degeneracy dims × fusion multiplicity"),
  extended to trees.
  - Strength: an F-move is one GEMM on the trailing axis per group, with none of
    the packing and unpacking that a per-tree layout pays.
  - Its cost on composition is not known yet.

### Axis 2: the scalar of a block

- **0, no stored prefactor.** An owning tensor's numbers are its blocks in the
  normalization of its storage: isometric, or orthonormal (reference §10.5).
  - A view carries a factor for each block, computed when the view is formed.
    Today every such factor is one. A kernel that reads the view applies the
    factor through `alpha`.
  - Writing a view into an owner applies the factors to the data.
- **1, a stored prefactor per block.** The record of each block holds a scalar,
  so an owner can absorb a diagonal operation permanently without touching its
  data. Examples are a scale, a materialized bend, or fermion signs after a copy.
  - A prefactor is never zero (reference §10.5), and absorbing must keep it in
    range. A zero scale multiplies the data by zero and keeps the stored keys
    and the prefactor, so a NaN stays a NaN, as under K0. (Reference §10.5,
    and §16.1 after it, says that multiplying by zero sets the arrays to zero
    or drops the blocks; both change to match, together with §10.5's sentence
    on views.) An update that would take the prefactor out of its safe range
    first normalizes the block.
  - The safe range is set by what the kernels form, not by the prefactor
    alone. A contraction runs on the raw arrays with `alpha = Γ p_L p_R / p_C`,
    so `alpha` and the raw products must stay in range too. Scaling a block of
    value 2^600 by 2^−600 shows why: kept as raw 2^600 with prefactor 2^−600,
    it cannot be composed with a like block, since `alpha` would be 2^−1200 or
    the raw product 2^1200. So the safe range bounds the prefactor's exponent
    by a fraction of the element type's exponent range, and a kernel that still
    cannot form its `alpha` in range applies the prefactors to the data first,
    in a scaled pack or by normalizing.
  - The prefactor has the element type, and lives on the host, also for device
    data. A complex phase, such as the braiding phase of an Abelian anyon, needs
    complex elements anyway (reference §10.5).
  - Writing a permuted fermionic tensor is then a bit-exact copy plus new
    prefactors (#207).
- **2, factorized scales.** Each `t_c` carries a row-scale vector and a
  column-scale vector, one entry per tree. This is a candidate only if 1 wins
  but conflicts with coalescing, and only for transforms whose factor separates
  into a codomain part and a domain part.
  - Composition then needs one diagonal scaling, which can be folded into
    packing.
  - Analysis only at first.

- **3, a scale per coupled sector.** A special case of variant 2: one scalar
  per `t_c`. It absorbs a global scale and the `1/sqrt(d_c)` between the
  isometric and orthonormal normalizations, but not per-block phases. It keeps
  one `alpha` per GEMM over `t_c`.

Variant 1 with every prefactor fixed at one is variant 0. So "prefactor or not"
can be a compile-time parameter of each layout, which keeps the face-off cheap
and lets a losing option survive as a mode.

### Axis 3: the coefficient strategy

This axis is independent of storage.
- **Per operation:** each operation applies its transform, as TensorKit does.
- **Per pattern:** a fixed pattern applies one coefficient per block combination
  and lowers to scaled GEMM chains, with the order chosen per block combination
  (§16.7, #351). This is what MPToolkit does for chains with 6j and 9j symbols.

### Axis 4: normalization

The normalization is isometric (option A of the reference) or orthonormal
(option B).
- With a stored prefactor, changing normalization changes only prefactors, so
  the choice moves to the interface.
- Without one, each storage type fixes a normalization. The reference proposes
  orthonormal storage for the vectors of iterative solvers and isometric
  storage for operators.

### Ruled out

- **Explicit Clebsch–Gordan tensors**, for the reasons in §9.5.
- **Dense embedding,** except as a test oracle.
- **Symmetries whose F-symbols are complex in every gauge,** for now (§10.5).
- **A stored matrix in the vertex labels per block,** the `μ×μ` coupling
  factor that `block_tensor.md` §8 anticipated. The vertex-basis result makes
  right-end bends diagonal. Other mixing is a transform, not a record.

### Scalar normalization

A coalesced GEMM over a group of blocks needs one scale for the whole group. In
coupled-sector layout with stored prefactors, the blocks of one `t_c` can carry
different prefactors after a diagonal operation, as in the example above. There
are four ways to reconcile them:

1. **Rescale in place.** Pick one prefactor for the group, rescale the blocks
   whose prefactor differs, and record the common prefactor. This is a pass over
   part of the data, and only allowed on a mutable owner.
2. **Rescale while packing.** When an operand has to be packed anyway, for
   example because a bend view no longer tiles `t_c`, the pack applies each
   block's scale. The pack happens regardless, so the normalization is free.
3. **Per-entry `alpha`.** Grouped GEMM APIs, such as oneMKL `gemm_batch` and
   cuBLAS grouped batched GEMM, take an `alpha` per group. This needs no rescale,
   at the price of smaller GEMMs.
4. **Factorized scales** (variant 2).

Option 2 is why prefactors and coalescing need not conflict. After a bend, the
coupled-sector layout without prefactors pays a rebuild at the bend, and
prefactor storage pays a scaled pack at the next composition. That is one pass
over the data in both cases. The differences are when the pass happens, whether
it is fused with work that is needed anyway, and how often it is repeated when
the same tensor is consumed several times.

Repeated packing can be avoided without changing layout. A packed `t_c` operand
can be kept until the next write to the tensor's data or prefactors, so a
tensor read by several contractions is packed once. This is a kernel-level
cache, open to every layout, and it is sound only where every write is visible
to it. Synchronous storage hands out raw writable handles (`block()`, the
`block()` of a mapped view, `storage().buffer().data()`, `diagonal_values()`),
and no version can count stores through them. So the proposal is:
- implicit reuse only for async storage, where every write is ordered on the
  tensor's epochs. The pack is a task enrolled at submission, which writes an
  `Async` pack of its own. Readers of one epoch run concurrently, so they never
  fill a shared cache themselves. The pack's version is the identity, queue and
  counter, of every source epoch that its read buffers select: a pack can read
  several timelines, as a bend view does when it takes blocks from several
  keys, and assigning a new value to an `async_block` binds a fresh queue.
  Consumers of a pack still enroll their source reads and await them before
  using the pack, so that a failure published after the pack still reaches
  them;
- elsewhere, packed operands are explicit objects owned by the caller or a
  plan, as with oneMKL's `cblas_dgemm_pack` and `cblas_dgemm_compute`.

## The face-off

**Recommendation: yes.** Prefactors help only to the extent that algorithms
spend time on diagonal operations, and coalescing helps only to the extent that
kernels are launch-bound. Both depend on the algorithm (DMRG, fermionic 2D
networks, PEPS-style recoupling) and on the hardware (CPU caches, GPU launch
cost). Neither can be decided on paper. The `Storage` parameter, the dispatch
layer, layout repair and grouped packing make it cheap to keep several policies
and to measure them on equal terms.

**One face-off per fusion style.** Unique, multiplicity-free and generic fusion
are separate optimization problems, and a result for one does not carry over to
another. Multiplicity-free fusion comes first, because it is expected to be the
most common.
- **Unique fusion with bosonic braiding** (U(1), Z(N)) already works, and only
  has to stay as fast as today.
- **Unique fusion with fermionic braiding** (fermion parity) does not exist yet:
  every current operation requires the bosonic Abelian category. It gets its
  own round, on W2. #352 builds it together with SU(2), so this round runs
  alongside the multiplicity-free face-off.
- **Generic fusion** is designed for here, and optimized later on its own.

### The contestants

The first round is a 2 x 2 of layout against prefactor:

| | No stored prefactor | Stored prefactor |
|---|---|---|
| **K, per-key packed** | K0, the baseline: today's storage generalized | K1 |
| **C, coupled-sector matrices** | C0, close to TensorKit | C1, prefactors with coalescing by scalar normalization |

A second round follows only if the first round's workloads show the need:
- **U0**, if F-moves dominate a workload;
- **pattern coefficients against per-operation transforms**, on whichever
  storage wins the DMRG workload;
- **factorized scales**, if C1 loses only because its blocks carry mixed
  prefactors.

### Shared foundations

These come first, so that the face-off compares designs rather than
implementations:

- the symbols for SU(2) and fermion parity (#30–#34, #352);
- the fusion structure, the transforms and their caches;
- if generic fusion is in scope, the vertex gauge of reference §10.5 in the
  symbols layer (#32). One-to-one right-end bends with outer multiplicity
  depend on it;
- one conformance suite: pentagon and hexagon checks, agreement with a dense
  embedding, round trips of every invertible transform in both directions,
  reductions such as traces against explicit dense sums with several
  contributions to one key, complex `kappa` cases (A4) where phases matter, two
  keys of one `t_c` written by two tasks, run twice with each writer held back
  in turn, with a wide read enrolled after both that must not finish before the
  held-back write and then sees both (under epochs per key, also one task that
  holds both writes and completes), its mirror for wide writes (a reader of each
  key held back in turn, a wide write enrolled after it that must not finish
  before the reader is released, the released reader still seeing the old value,
  and a read of the key enrolled after the write that sees the new one), a zero
  scale of non-finite entries, which must leave NaN under every policy,
  compositions and inner products where an unstored block meets a non-finite
  entry, with the stored-pair rule as oracle, sums and scales with an infinite
  or NaN factor over a `t_c` with holes, with the same oracle, a block of value
  2^600 scaled by 2^−600 and composed with a like block, which must give 1 under
  every policy, views formed before an in-place scale or copy into their owner,
  which must read the new value under every storage policy (including an adjoint
  view of an entry 1 whose owner is then scaled by `i`, which must read `-i`), a
  store through a kept handle followed by a contraction, and a writable handle
  kept across a `scale` or copy of its owner, with the behaviour of the chosen
  rule. Under the recommended rule a Debug build reports the kept handle under
  every policy, and a fresh handle then checks both the stored element and an
  untouched element of the same block;
- one set of kernels: grouped GEMM with per-entry `alpha`, grouped packing with
  per-block scale, explicit packed operands that outlive a contraction, and
  BLAS-1 with per-block weights;
- one packing policy for every contestant. W1 applies one effective operator at
  every Lanczos step, so it is measured twice: packing at every apply, and
  packing once per solve into explicit packed operands owned by the solver.

### Workloads

The workloads are fixed before any contestant is measured.

| | Workload | What it stresses | Whose case |
|---|---|---|---|
| W1 | SU(2) two-site DMRG, Heisenberg chain, with MPToolkit energies as oracle | contraction, Krylov, SVD | C, patterns |
| W2 | Fermion parity times U(1), spinless or spinful Hubbard | fermionic permutations, all one to one | 1 |
| W3 | Contractions of 4- to 6-leg SU(2) tensors in PEPS-like patterns | F-moves, left-end bends | U, K |
| W4 | Krylov vector operations on large SU(2) vectors | sums, inner products, norms | orthonormal 0 |
| W5 | Decomposition and truncation per coupled sector | sector-matrix assembly | C |

The performance runs use large bases on supercomputer-class nodes. Here the
GPUs (the GV100 on polaron and the RTX PRO 4500 on fracton) and the multicore
CPUs (polaron, ryzen) stand in for such nodes, with MPI to follow. Block sizes
range from launch-bound to compute-bound. A smaller laptop-scale run on one
CPU checks that nothing is unusable there. The element types are fp64, and fp32
where a workload tolerates it. `mpreal` is not a workload.

### Metrics

- wall time;
- dispatch counts from the dispatch profile (#370), and counters for packs,
  repacks and reuse. Passes and logical bytes are derived from the shapes and
  the copies, and kernel launches come from device traces. Logical bytes are
  reported apart from measured memory traffic;
- peak memory, and metadata per block;
- accuracy against the dense reference, and the dynamic range that prefactors
  reach over a long run;
- a qualitative note on how much kernel code each contestant needed.

### What the face-off decides

It decides which storage policies are worth keeping, and for what, and not which
one is the default.

Results are reported per fusion style and per target. Within each, they are
reported per tensor role, because an algorithm can mix storage policies: an
effective operator in prefactor storage applied to a vector in orthonormal
storage reconciles the two in `alpha` (reference §10.5).

| Role | Workloads |
|---|---|
| Operators and isometries | W1 (effective-operator contractions), W2, W3, W5 |
| Vectors of iterative solvers | W4, and the Krylov parts of W1 and W2 |
| Environments | W1 and W2 (environment updates), W3 |

W2 is scored in the fermionic unique-fusion round; the others are scored in the
multiplicity-free face-off.

- **Score.** For each contestant and role: the geometric mean of its wall times
  over that role's workloads, sizes and machines, relative to the best
  contestant.
- **Keep or drop.** A contestant is kept if it is within about 10% of the best
  for some role on the supercomputer-class runs.
- **The simpler one wins a tie.** Go through the kept contestants from the
  simplest up, and drop one if a simpler contestant that is still kept is at
  most about 10% slower than it on every role. Every role then keeps a contestant
  within about 10% of its best. The order, simplest first: no stored prefactor before
  a stored one, and today's layout before a new one, which gives K0, C0, K1,
  C1. A dropped contestant survives only as a mode, and only if it costs
  nothing.
- **No regression for bosonic unique fusion.** U(1) and Z(N) tensors must stay
  as fast as today.
- **The results are recorded in this note,** with the analytic counts next to
  the times.

## How this fits Uni20 today

- **The type.** `BlockTensor<T, Codomain, Domain, Storage, Category>` stays as
  it is. Storage policies for multiplicity-free and generic fusion are new types,
  matched to the category by concepts (#433). `key_type` comes from the
  structure, and is today's `BlockKey` for unique fusion.
- **Views.** Today's mapped views of permutations, repartitions and adjoints
  become a transform plus a factor per block. The one-to-one case keeps today's
  zero-copy behaviour, now for fermions and for right-end bends too.
- **Kernels.** Worklists of dense operations with `alpha` already exist, and
  prefactors and coefficients change only `alpha`. The exception is a kernel
  that applies prefactors to the data first, to keep `alpha` and the raw
  products in range. Coalescing would happen in two places:
  - batched and grouped GEMM backends. Uniform batches exist since #258; grouped
    GEMM with per-entry `alpha` would be new;
  - packing. #439 shares packs in eligible host contractions, within its
    scratch budget. A scaled pack, a pack into one GEMM per `c`, and packing
    for device and async contractions would extend it.
- **Whole-buffer fast paths.** A single-call reduction needs the same stored
  keys in both operands, zero padding (#445) and one scale for every block. A
  storage with stored prefactors therefore uses per-block reductions, or
  reconciles its scales first.
- **Async.** A prefactor is part of a tensor's value. Changing it in place is a
  write, ordered on the tensor's epochs like any other.
- **Views and stored prefactors (proposed; Ian to confirm).** A view computes
  its own coefficients, the factors of its transform, when it is formed. It
  reads its owner's prefactors when a kernel reads the data, and a conjugating
  view, such as an adjoint or `conj`, conjugates them with the data. So a view
  formed before an in-place `scale`, or before a bit-exact copy into its owner,
  sees the new value, as views do today (`test_block_tensor_adjoint.cpp`). A
  prefactor write does not invalidate views; as today, only replacing or
  structurally modifying the owner does. The alternative, invalidating views on
  a prefactor write, would make a view's validity depend on the storage policy.
  Reference §10.5 says that a view's prefactors are computed when it is formed;
  it changes to match once this is decided.
- **Block handles and stored prefactors (proposed; Ian to confirm).** The
  reference defines a block's coefficients as `p_k A_k`, but `block()`,
  `find_block()` and `block_by_ordinal()` return views of the stored array
  `A_k`. With stored prefactors:
  - a read through a handle returns the block's value: the view's coefficient
    times the owner's current value `p_k A_k`, conjugated as a whole when the
    view conjugates (reference §16.1, §16.7);
  - a handle on a block whose prefactor is not one is input-only, like today's
    scaled views (`block_tensor.md`, Read/write), because a store would have to
    divide by the prefactor, inexactly;
  - mutable access first normalizes the block: an explicit write that
    multiplies `A_k` by `p_k` and sets `p_k` to one;
  - the raw storage keeps exposing arrays and prefactors as stored, for kernels
    that handle prefactors themselves.

  Several dozen call sites under `src/uni20` use handles. Under K0 and C0
  nothing changes for them; under K1 and C1 they read correct values, and those
  that write go through the normalizing access.
- **Writable handles kept across writes (for Ian to decide).** Normalizing when
  mutable access is taken does not cover a writable handle kept across a later
  `scale` or copy of its owner: under K1 and C1 those can change only
  prefactors.
  Today `h = t.block(k); scale(t, 2.0); h[0, 0] = 5.0` is valid and stores 5
  (`block_tensor.md`), while a raw store under K1 would give 10. The options:
  - **pin the block** while a writable handle exists, so that prefactor-only
    operations write its data instead. That needs a handle with a lifetime;
  - **normalize on each store** through a proxy reference, which costs a check
    per store and does not cover raw pointers;
  - **make writable handles short-lived under every policy:** a library
    operation that writes the owner's data or prefactors, through the owner or
    through a view, ends them, checked in Debug builds with a write generation.
    Element stores through handles do not end other handles, and neither does
    the normalizing access, which changes no value. This changes today's
    contract, and it matches how async storage already lends write access, for
    the length of one epoch.

  The third is the recommendation, because it keeps validity independent of
  the storage policy and needs no per-store work.
- **Async under layout C.** Async block storage today holds one `Async` value
  per key. In layout C a key's block is a strided slice of one `t_c`, which
  meets the open question on hazard granularity in `block_tensor.md` §11. The
  storage policy decides its granularity (Ian, 2026-12-15):
  - **epochs per key** still order a wide `t_c` access: the access enrolls
    one buffer on each key timeline it overlaps, as the pack task does for its
    reads. Tasks that use several keys keep today's rules, so this is the
    proposal for layout C;
  - **epochs per `t_c`** give the keys of one `t_c` one queue, so a task's
    accesses to them follow the runtime's rule for one queue
    (`runtime_model.md`): several reads together, or one write. A write and
    another access to that `t_c` can only be used in turn, each released
    before the next is awaited, where per-key queues let a task use them
    together;
  - **assigning and copying an async block** change under either
    granularity. Today assigning a new value rebinds the key to fresh storage
    and a fresh queue, so readers of the old value continue independently,
    and copying an `Async` value takes a snapshot while copying an alias
    shares the slice. A key that stays a slice of `t_c` cannot be rebound:
    assigning to it is a write on its timeline, so a task that holds a reader
    of the old value and one of the new value, valid today, blocks itself.
    - Under epochs per `t_c`, a key's handle is an alias of the sector, since
      only aliases share a queue. Assignment then always writes through, and
      assigning from another key of the same `t_c`, which works today, is
      rejected.
    - Under epochs per key, a reassigned key may instead leave `t_c` until the
      layout coalesces it again. Its rectangle still holds the old value, so a
      wide access submitted meanwhile coalesces the key first, or uses the
      key's own storage and timeline. Coalescing into the old rectangle is a
      write on its old timeline, after the old writers and readers, so it
      blocks a task that holds an old reader, as writing through does;
      coalescing into fresh storage does not. Coalescing also moves keys to
      other storage, which today only an assignment does, so it changes what
      an alias of a key block (`async::reshape_view`, `permute` or `conj` of
      `t.async_block(k)`) reaches: a write through an alias of an unassigned
      key may stop reaching the tensor, or an alias that the assignment cut
      off may reach it again.
    - Either way, the storage policy documents what assignment does, what a
      copy of a key block is, and what an alias of a key block refers to while
      the key is out of `t_c` and after coalescing.
- **Devices and MPI.**
  - Prefactors are host metadata, and `alpha` is passed by host pointer.
  - The structure is replicated on every rank. Storage order and prefactors
    travel with block ownership.
  - Ownership per block or per `t_c` is likewise the storage policy's
    decision.
- **Precision.** A prefactor has the element type, so `float80`, binary128 and
  `mpreal` tensors keep their precision through bends. `mpreal` tensors work,
  but they are not a performance target.

## Plan

1. **This brief,** and decisions on the questions below.
2. **Shared foundations:** symbol data for SU(2) and fermion parity, the fusion
   structure, transforms and caches, and the conformance suite.
3. **The four first-round contestants,** CPU first. Each needs only the
   operations the workloads use: composition, `contract_pairs`, bends, scale,
   sums, inner products and norms, and decompositions per coupled sector.
4. **The face-offs** for multiplicity-free fusion and for fermionic unique
   fusion, which #352 builds together, on CPU and then GPU. Record the results
   here and decide which policies to keep. Defaults wait until the Python layer
   exists.
5. **The rest of the operation matrix (#348)** for the chosen storage policies.
   Pattern coefficients follow (#351) if W1 shows the need.

## Open questions

Every question of the earlier drafts is answered under "Decisions so far". Three
proposals wait for Ian, under "How this fits Uni20 today":
- how views read stored prefactors;
- what block handles return, and how they are written, when a block's
  prefactor is not one;
- how long a writable handle stays valid.

Two things stay open by design:
- the workload weights, until the first measurements exist;
- the mechanism for choosing a result's storage when an operation's tensors
  use different storage policies. It is designed together with the operations
  that need it, such as operator × vector.

## Related

- [The mathematics of BlockTensor](../latex/block-tensor-mathematics.pdf), §9
  (trees, keys, the two ends, representations elsewhere), §10.5 (prefactors and
  two kinds of storage) and §16 (coefficients, patterns).
- [BlockTensor](block_tensor.md): §6 (per-block record), §8 (seams) and §11
  (open questions).
- [Block Coalescing](block_coalescing.md): single-axis coalescing and the
  crossover that decides it.
- [BlockTensor categories](categories.md).
- Issues: #345 (tracking), #346–#352, #35 and #30–#34 (coupling data).
- TensorKit.jl: `src/tensors/tensor.jl` (one flat data vector, coupled-sector
  blocks and strided subblocks) and `src/tensors/treetransformers.jl` (cached
  unique and generic tree transformers). The TensorKit paper, "TensorKit.jl: A
  Julia package for large-scale tensor computations, with a hint of category
  theory", arXiv:2508.10076, was found by search and not read.
- MPToolkit (McCulloch 2007) and QSpace, as summarized in reference §9.5.
