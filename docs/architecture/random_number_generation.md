# Counter-Based Random Number Generation

**Status:** The Philox bijection, fixed word transforms, dense allocation-offset
fills, and the standard-compatible word stream are implemented. Host transforms
cover fp80, fp128 and finite-precision `mpreal`. The [random
module](../../src/uni20/random/) documents their entry points. Single-process
`root(seed)` and `child(node, label)` provide provisional identities.
`DebugScheduler` independently uses `std::mt19937_64` to explore schedules.
Some examples have small generators of their own. The distributed and persistence sections build on the
exploratory [MPI persistent-store proposal](../backends/mpi/persistent_dispatch.md).
The implementation proceeds in layers, and only the lower layers are fixed; see
[Implementation Staging](#implementation-staging).

This note defines how Uni20 produces random tensor values, randomized-algorithm
inputs and Monte Carlo streams. Every draw has an identity: a path in a tree
from a run root down to the allocation or stream where values are generated.
Uni20 guarantees that two draws share an identity only when the program asked
for that, by reusing a seed. For the conditions under which the same draw
replays bitwise, see the contract below.

Related notes:

- [MPI Persistent Object Store and Kernel Dispatch](../backends/mpi/persistent_dispatch.md)
  — root controller, command descriptors and immutable persistent objects.
- [Distributed Kernel Dispatch](distributed_kernel_dispatch.md) — collective
  consistency and commitment.
- [Generated Values](../tensor/creation_and_reshape.md#generated-values) —
  generated tensors, used here for layout-independent random values.
- [Async Runtime Model](../async/runtime_model.md) — submission order and epoch
  causality.
- [BlockTensor Prototype](../symmetry/block_tensor_prototype.md) — stored keys
  and block ordinals.
- [Shared Run Context](../diagnostics/run_context.md) — run provenance.

## Reproducibility Contract

**Guaranteed: no unintended reuse.** Each value is drawn from an *address*: a
Philox key, a counter, and the value's index within that evaluation. No two logically
independent draws are assigned the same address, apart from chance identity
collisions (see [Identity Tree](#identity-tree)), provided that:

- the runs being compared have distinct roots. Fresh entropy gives this by
  default (see [Restart and Persistence](#restart-and-persistence)). With a
  fixed seed, a distinct resume point also gives it;
- every label is unique among its siblings. Counters and plan-assigned indices
  supply this, and SPMD mode needs the same control flow on every rank (see
  [Distributed Execution](#distributed-execution)).

Under those conditions the guarantee holds across operations, components,
ranks, devices, restarts and branches from a checkpoint. Monte Carlo statistics
and randomized algorithms depend on it for correctness.

An evaluation returns four 32-bit words, and a transform turns them into `g`
values, numbered 0 to `g − 1` by their value index. The transform says which
words each value index uses (see [Transforms](#transforms)); the two values of a
normal `double` evaluation, for example, both use all four words. The
guarantee is about how addresses are assigned, not about how often an address is
evaluated. Evaluating an assigned address again is deliberate, and gives the same
words:

- one-element-at-a-time evaluation computes a block once for each of its values;
- a lazy view read twice evaluates its addresses twice;
- a regenerated replica revisits its original's addresses;
- a copied stream replays the original's draws.

Reuse is deliberate in one case. Rerunning with the same seed, or resuming two
jobs from one checkpoint with the same seed, can reproduce the same draws, and
does under the reproducible option. That is what a fixed seed asks for, so
independent replicas need different seeds or fresh entropy.

**Guaranteed: exact words and unit uniforms.** The Philox words of an address,
and the unit uniforms made from them, are the same on every build, machine and
device. They come from integer operations and an exact conversion. Scaled and
normal values computed from them are not covered (see [Transforms](#transforms)).
The promise is per address. Which address a seed reaches depends on the mapping
version, which can change until layer 4 is fixed (see
[Implementation Staging](#implementation-staging)), so the unit uniforms that a
given seed produces can change with it.

**On request: bitwise the same values under a fixed configuration.** This
follows the [project reproducibility policy](reproducibility.md). Today callers
select explicit identities and placement. The automatic placement and label
controls below belong to the distributed design. A
configuration is the build, the machine and device types, the rank count and
the storage layouts. Under the reproducible option, a fixed seed gives bitwise
the same random values in every run of one configuration. The option pins the
two things that otherwise vary between runs:

- **Placement.** Random fills and streams run where the plan put them, and load
  balancing does not move them (see [Dynamic Placement](#dynamic-placement)).
  Words and unit uniforms do not need this; scaled and normal values do
  ([open question 14](#open-questions)).
- **Labels.** Every label on the path is deterministic, not only the
  operation's. Operation labels, spawn indices, shard ids and walker ids come
  from the plan or from program order, not from the order in which concurrent
  tasks reach a node's atomic child counter (see
  [Attaching Identities](#attaching-identities)). A label taken from the GUID
  of an object created during the run is deterministic only if the persistent
  store assigns IDs deterministically, which the MPI proposal leaves open
  ([open question 16](#open-questions)). The same holds for the resume point's
  label, the GUID of a checkpoint manifest. Two runs that resume one recorded
  manifest share it, but a repeated chain of jobs commits manifests of its own,
  with GUIDs that the MPI proposal does not make deterministic.

Without the option, both can vary between runs, and the values with them.
Downstream results are reproducible only if the code that consumes the values
also makes reproducible choices: reduction order, library algorithm selection
and scheduling. Uni20 documents each of its own functions that can vary. Where a
reasonable reproducible route exists, the documentation recommends it: an
option, an alternative function or a different algorithm. Otherwise a caller
who needs bitwise results selects another route under the
[project reproducibility policy](reproducibility.md).

**Not offered:** bitwise identical scaled or normal values, or results, across
builds, compilers, compiler flags, math libraries, machines, devices, rank
counts or storage layouts. Math library functions differ between
implementations and versions, and a library may choose its implementation by
CPU feature at run time, so even one build can give different normal values on
two machines. Normal values computed on the host and on a CUDA device differ in
the last unit or so.
Bitwise reproducibility of results would fix the floating-point evaluation
order everywhere (reduction trees, BLAS algorithm choice, FMA contraction). It
would cost performance and would still break between two compilations.

Where bitwise agreement matters, the design provides it directly instead of
relying on reproducibility:

- Data meant to be identical on several ranks (replicas) is generated once and
  copied. Replicas generated independently have the same words and unit
  uniforms, but their scaled and normal values agree bitwise only within one
  configuration under the reproducible option.
- Discrete decisions derived from floating-point values are made once and
  distributed, not recomputed independently on each rank. Examples are
  truncation ranks, pivots and convergence tests. In the controller model, root
  makes them, as the MPI proposal already requires for global decisions.

Non-goals: cryptographic randomness and quasi-random sequences.

## Interface: Counter Mode

Uni20's random number interface is counter based. Every value is a function of
an identity and a position, so values can be computed in any order, in
parallel, on the host or on a device. A value costs the same whatever was drawn
before it. The interface has no sequential stream mode, and none of it is shaped
to fit one.

Compatibility with the standard library is offered, but it does not constrain
the interface. It is an adapter on top:

- A stream type meets the standard's uniform random bit generator
  requirements, so that user code and standard algorithms such as
  `std::shuffle` can draw from it (see [Monte Carlo Streams](#monte-carlo-streams)).
  That takes more than the `std::uniform_random_bit_generator` concept: the
  requirements in [rand.req.urng] also name a nested `result_type`, which
  `std::shuffle` uses.
- The stream holds an identity, a position and buffered words, and it draws
  through counter-mode evaluations. Its position is a counter, so it can skip
  ahead in constant time.
- Uni20's own fills, transforms and randomized algorithms never go through it.

## Implementation Staging

Uni20 implements this note in four layers. The lower three do not depend on how
identities are derived, so they can be implemented and fixed now. The fourth
depends on decisions that block tensors and distributed execution have still to
make ([open questions 9 to 12](#open-questions)). It stays provisional until
they are made.

| Layer | Content | Status |
|---|---|---|
| 1. Bit generator | The Philox4x32-10 bijection ([Bit Generator](#bit-generator)) | Fixed: Philox4x32-10 is specified externally |
| 2. Transforms | Words to values of each element type and distribution: the bits used, the endpoints, and which words each value uses ([Transforms](#transforms)) | Fixed for uniform `float` and `double`, normal `double` and complex normal `complex<double>`. Host uniform, real normal and circular complex normal are also implemented for fp80, fp128 and `mpreal`. The `float` normal rows wait for open question 5 |
| 3. Fill and stream | A dense view filled from a leaf identity, a position scheme and a transform ([Positions](#positions)), and the standard-compatible stream over the same evaluations ([Monte Carlo Streams](#monte-carlo-streams)). Both obtain words only through `value_block(leaf, position)` | Fixed for dense views and for the stream's word interface. The default for packed blocks is open question 10, and how Uni20's distributions draw from a stream is question 15 |
| 4. Derivation and attachment | The root, `child`, how `value_block` packs a leaf and a position into a Philox key and counter, the word layout of identities, label encoding, and which label each level uses ([Identity Tree](#identity-tree), [Attaching Identities](#attaching-identities)) | Provisional |

These rules keep layer 4 open:

- **Fills never see the tree.** A fill receives a leaf identity and does not
  know how it was derived. A change of derivation therefore changes no fill
  code, on the host or on a device. Fills and streams obtain words only through
  `value_block(leaf, position)`, which belongs to layer 4, so a change to the
  counter packing does not touch them either.
- **Algorithms take a generator.** Randomized algorithms take a generator node
  argument (see [Randomized Algorithms](#randomized-algorithms)). A change of
  derivation therefore changes none of their signatures. Before they accept a
  shared generator, layer 4 has to say who supplies each call's fresh operation
  label ([open question 13](#open-questions)).
- **The first layer-4 implementation is small.** It provides a root from a seed
  and `child(node, label)`, for single-process dense use. Until layer 4 is
  fixed, it may change without notice, and with it the values that a given seed
  produces. The contract's exact promise is per address, not per seed (see
  [Reproducibility Contract](#reproducibility-contract)), and nothing stored
  depends on these values yet.
- **Derivation tests check properties.** Until layer 4 is fixed, they check that
  identical labels give identical identities, that single-step siblings are
  distinct, and that derivation and value counters do not overlap. Only layers
  1 and 2 are tested against recorded values: the Philox known-answer vectors,
  and the unit uniforms that a transform makes from given words, exactly.
  Scaled and normal values from given words are tested against the transform
  bounds, since a recorded value from one host can differ on another.
- **Stored descriptors wait.** A random tensor stored as a descriptor (see
  [Restart and Persistence](#restart-and-persistence)) regenerates only while
  its mapping version stays implemented. Descriptors are therefore not stored
  until layer 4 is fixed.

## Bit Generator

Uni20 uses Philox4x32-10 (Salmon et al., 2011). Each evaluation applies 10
rounds of 32×32→64-bit multiplies and xors to a 128-bit counter under a 64-bit
key and returns four 32-bit words. There is no state beyond the key and the
counter.

- It is counter-based. Any position is computed directly, and evaluation in any
  order or in parallel gives the same values as a sequential pass.
- It suits GPUs. NVIDIA GPUs have a native 32-bit multiply-high, and Philox
  needs 10 rounds where Threefry needs 20. Philox4x64 would need an emulated
  64-bit multiply-high.
- It passes BigCrush, PractRand at 32 TB and Gjrand at 10 TB without
  systematic failures. Manssen, Weigel and Hartmann found no deviation in a
  1024² Ising Metropolis test.
- cuRAND, rocRAND, oneMKL and C++26 `std::philox4x32` implement it, which
  makes cross-checking easy. NumPy's `Philox` is the 4x64 variant and cannot
  serve as a cross-check.

Uni20 implements the bijection itself, as a `constexpr UNI20_HOST_DEVICE`
function of about 30 lines, and tests it on host and device against the
Random123 known-answer vectors. It does not use cuRAND:

- The device API runs only in device code.
- The host API, including `curandCreateGeneratorHost`, fills whole buffers.
- Neither offers a per-element function callable on both host and device.
- CPU-only builds must not depend on the CUDA toolkit.

Computing counters from identities and positions instead of incrementing them
also avoids carry bugs. libstdc++ fixed one in its `philox_engine` in 2026.

## Identity Tree

Every draw has a path from a run root to the place where values are generated:

```text
run root          seed, or entropy drawn once
└─ resume point   fresh start, or the manifest a restart resumed from
   └─ generator   purpose: initialization, sampling, sketching, ...
      └─ operation          n-th operation on this generator, or a distributed op id
         └─ component       output index, block, shard, or an input object's GUID
            └─ allocation   packed buffer, separate block, or Monte Carlo walker
               └─ position  evaluation index within the allocation
```

The levels are a convention, not a fixed schema. A path may skip levels or add
more, provided each label is unique among its siblings when it is assigned.

Three quantities are easy to confuse:

- the Philox **counter**, 128 bits, which is one input of an evaluation;
- a node's **identity** `(k, h)`, 128 bits: the 64-bit Philox key `k`, and the
  high 64 bits `h` of every counter that the node uses;
- the node's **local counter**, the low 64 bits of the counter. Its bit 63
  separates child labels from value positions, so a node has 2⁶³ of each.

One primitive both derives children and generates values:

```text
child(node, label)          = Philox4x32-10 under k at counter (h, label)          label    < 2⁶³
value_block(node, position) = Philox4x32-10 under k at counter (h, 2⁶³ + position)  position < 2⁶³
```

The 128 output bits of `child` are the child's `(k, h)`. Bit 63 of the low
64-bit half of the counter separates derivation from value generation, so a
node can both spawn children and generate values without overlap.

The first mapping version maps the 64-bit quantities onto Philox's 32-bit words
as follows, with `[hi:lo]` joining two words. The key, counter and child lines
belong to layer 4 and are provisional. The layout of values after them belongs
to layer 2 (see [Implementation Staging](#implementation-staging)).

```text
key     = [key[1] : key[0]]                = k
counter = [ctr[3] : ctr[2] : ctr[1] : ctr[0]]  where [ctr[3] : ctr[2]] = h
                                                 [ctr[1] : ctr[0]] = label, or 2⁶³ + position
child   : k = [out[1] : out[0]],  h = [out[3] : out[2]]
```

Value `i` of an evaluation of one-word uniforms uses `out[i]`. Value `i` of an
evaluation of two-word uniforms uses `[out[2i + 1] : out[2i]]`, with the top 53
bits used.
This mapping fixes the values, so it is part of the mapping version, and any
cross-check against another Philox implementation must use it.

Properties, with what holds exactly kept apart from what is a statistical
assumption:

- **Single-step siblings never collide (exact).** For a fixed key, Philox is a
  bijection on the counter. Distinct 63-bit labels passed to `child` under one
  parent therefore give distinct 128-bit child identities. A label absorbed
  over several steps (below) is not covered. Once two such labels differ before
  their last chunk, their last steps run under different keys, and their final
  identities coincide only by chance, as for other identities.
- **Distinct identities never share an evaluation (exact).** A node evaluates
  Philox only under its key `k`, at counters whose high half is `h`. Two nodes
  whose identities differ in `k` or in `h` therefore use disjoint inputs, over
  both their child labels and their value positions.
- **Other identities coincide only by chance (heuristic).** Identities that are
  not siblings can coincide. If derived identities behave like independent
  uniform 128-bit values, the probability that any two of `N` coincide is about
  `N(N − 1) / 2¹²⁹`, or 1.5×10⁻¹⁵ for 10¹² identities, and no registry is needed.
  That is an assumption, not a theorem: bijectivity for each key says nothing
  about outputs under different keys or along deep derivations. It rests on the
  statistical quality of Philox output.
- **Why 128 bits.** Reuse needs both halves of an identity to agree. Two nodes
  with the same key `k` and different prefixes `h` use disjoint counters, so
  equal keys alone reuse nothing. What can coincide by chance is the whole
  identity, so its width sets the estimate above. JAX derives keys the same way
  with Threefry, but a node there is a 64-bit key, and the estimate
  `N(N − 1) / 2⁶⁵` becomes significant around 10⁹ identities.
- **Derivation is cheap.** It costs one Philox evaluation on host or device,
  so a kernel can derive per-walker identities itself.
- **One fixed split, not one per level.** The counter is divided once: 64 bits
  for `h`, one bit that separates derivation from values, and 63 bits for a
  label or a position. Each node therefore has at most 2⁶³ children and 2⁶³
  value evaluations. What the tree avoids is a split among the operation,
  component and allocation levels, chosen per operation.

Labels are 63-bit integers. Longer labels, such as 128-bit GUIDs or strings, are
absorbed over several derivation steps with a prefix-free encoding: a tag and
length in the first chunk. This keeps a two-chunk label at one level from
matching two one-chunk levels ([open question 2](#open-questions)). If plain
integer labels and encoded labels can share a parent, the encoding also
reserves a range for its first chunks that no plain integer label uses. A
multi-step label gets the heuristic guarantee, not the exact one.

The root identity is derived from the seed or entropy and the mapping version.
A change of bit generator, derivation or transform therefore starts a different
tree.

## Attaching Identities

Which label each level uses is part of layer 4, and provisional. The block and
distributed entries depend on [open questions 9 to 12](#open-questions).

| Level | Label | Supplied by | When |
|---|---|---|---|
| Run root | user seed, or 128 bits of entropy | user or controller | run start, recorded in provenance |
| Resume point | 0 for a fresh start, or the GUID of the manifest resumed from | controller | restore |
| Generator | spawn index or purpose | spawning code | program order |
| Operation | node's child counter, or the distributed `op_id` | submitting thread or root | submission |
| Component | output index, block key or ordinal, shard id, or an existing object's GUID | plan or descriptor | plan time |
| Allocation | allocation index within the component, or walker id | plan or kernel | plan time or on device |
| Position | element offset or logical index, divided by `g` | kernel | execution |

**Root-controller mode:**

- Root derives each operation node at submission. The command descriptor
  carries that 16-byte identity in place of a seed.
- Workers derive component and allocation nodes locally from labels they
  already have: block keys or ordinals from the manifest, shard ids from the
  distribution plan.
- Workers hold no generator state and need no communication to label their
  draws.

**CUDA:**

- A launch receives leaf identities: 16 bytes per allocation, referenced from
  each segment of the segmented strided plan proposed in Uni20-dev/uni20#125.
- Alternatively, the kernel derives walker identities itself.

**Persistent objects.** A committed object's GUID is a good component label for
randomness tied to that object. For example, a sketch of an existing matrix `X`
can use `X`'s GUID. An output's GUID cannot be used: the MPI proposal publishes
an object ID only after commit, and the values are generated before that.
Outputs are therefore labelled by operation and component index
([open question 4](#open-questions)).

**Concurrency:**

- A node's child counter is atomic. Labels stay unique when several tasks
  derive from one node concurrently, which satisfies the no-reuse guarantee.
- The labels are deterministic only if the submission order is. The
  reproducible option (see the [contract](#reproducibility-contract)) takes
  them from plan-assigned indices or a deterministic submission order.
- Copies of a node handle share its counter. This is unlike standard-library
  engines, where a copy silently duplicates the stream.

## Positions

An operation chooses one of two position schemes.

**Allocation offset (default).**

- For a fixed-width transform consuming `b` consecutive Philox blocks and
  producing `g` values, an element at allocation offset `o` takes output
  `o % g` from the group starting at block `b * (o / g)` (integer division).
- For a dense view the element position is `origin + mapping(indices...)`.
  The mapping supplies the offset from the storage handle, including for a
  reversed or padded view. The caller's `origin` places that handle within
  the allocation's position space.
- An allocation is the physical allocation on every backend: a packed buffer
  is one allocation, even where a backend gives each block its own logical
  buffer over it, as `PartitionedCudaBuffer` does.
- A view passed on its own does not carry its allocation's origin on the host.
  A block view taken from packed storage points at its first element, and the
  owner keeps the offset. A fill uses an origin only when the caller passes
  one, on every backend, so host and device fills of one view agree even where
  a CUDA buffer knows its offset.
- Without an origin, a fill measures offsets from the start of the view's
  storage span. Such view-relative offsets are allowed only under a
  leaf that belongs to the view alone, such as a child of the allocation's leaf
  labelled by the block. Under a leaf shared with other views, the origin is
  mandatory: two blocks of one packed allocation filled separately from offset
  0 under one leaf would otherwise get the same addresses.
- The host fill groups neighbouring offsets from the same evaluation. The CUDA
  fill uses the strided elementwise kernel, which passes the output offset to
  the transform. Both use the lowest address of the view's storage span as
  their reference before adding the caller's origin.
- Values depend on layout. Packed and separate storage, alignment, and row- or
  column-major order all give different values, which the contract allows.
- The fill covers block views, never padding, so packed alignment padding stays
  zero.

**Logical index.**

- The position is the row-major linear index within the component's logical
  extents. This note defines that index as part of the mapping version.
- The random generator computes the index itself from the decoded indices it
  receives. It does not rely on the synthetic offset of `GeneratedLayout`
  ([`generated_layout.hpp`](../../src/uni20/mdspan/generated_layout.hpp)),
  which that file declares implementation-only.
- Values are independent of layout. This is required when several physical
  copies with possibly different layouts must hold the same values: replicas,
  or a component regenerated on demand in place of communication.
- A random tensor of this kind is a generated view
  ([`generated.hpp`](../../src/uni20/tensor/generated.hpp)) whose generator
  holds the component identity and distribution parameters. Laziness is safe,
  because evaluating it twice gives the same words. Scaled and normal values
  then agree bitwise when both evaluations run on the same processor, and to the
  transform bounds otherwise.
- No CUDA kernel accepts a generated source yet, so these views materialize on
  the host.

## Transforms

A scalar defines the number of consecutive 32-bit words per unit uniform and
how to convert them to [0, 1) and (0, 1]. A distribution declares the interval
of each input uniform, in order, and how many values it returns. For example,
a uniform distribution maps one input to one value, a real normal maps two
inputs to two values, and a circular complex normal maps two inputs to one.

The group takes the fewest whole Philox blocks that fit one sample and packs
as many complete samples as those blocks hold. Each sample reads consecutive
words in block and lane order. Any trailing words are discarded. For a real
normal the two output lanes are the cosine and sine components, in that order.

| Scalar | Outer words per uniform | Uniform `(b,g)` | Real normal `(b,g)` | Circular complex normal `(b,g)` | Placement |
|---|---:|---|---|---|---|
| `float` | 1 | (1,4) | provisional | provisional | host, CUDA for uniform |
| `double` | 2 | (1,2) | (1,2) | (1,1) | host and CUDA |
| `float80` | 2 | (1,2) | (1,2) | (1,1) | host |
| `float128` | 4 | (1,1) | (2,2) | (2,1) | host |
| `mpreal` at `p` bits | 4 | (1,1) | (2,2) | (2,1) | host |

For a `p`-bit grid the closed–open value is `M·2⁻ᵖ` and the open–closed
radius value is `(M+1)·2⁻ᵖ`. The largest mantissa gives exactly one for the
radius. For the fixed formats, lane zero of each word group is least
significant.

| Scalar | Grid bits `p` | Mantissa `M` |
|---|---:|---|
| `float` | 24 | top 24 bits of one 32-bit word |
| `double` | 53 | top 53 bits of the 64-bit word pair |
| `float80` | 64 | all 64 bits of the word pair |
| `float128` | 113 | top 113 bits of the 128-bit block, discarding the low 15 bits of lane zero |

For `mpreal`, the four outer words encode a nested Philox identity in the
same order as `child`: lanes 0 and 1 make the key, lanes 2 and 3 the prefix.
Read nested `value_block(identity, 0)`, then block 1 and so on, starting with
lane zero and taking the most significant bit of each lane first. The first
`p` bits form `M`. The caller supplies a finite working precision. Increasing
it appends bits to the same mantissa and consumes no additional outer
positions. The lower-precision closed–open draw is the lower endpoint of the
containing coarse bin, and the open–closed draw is its upper endpoint. A
normal pair uses a separate identity for each uniform, preserving both bit
prefixes. The normal components themselves depend on rounded transcendental
operations.

Box–Muller takes `u1 ∈ (0, 1]` and `u2 ∈ [0, 1)`. With
`r = sqrt(-2 ln u1)`, value 0 is `r cospi(2 u2)` and value 1 is
`r sinpi(2 u2)`. The complex normal uses these as its real and imaginary
components before scaling and shifting. The binary argument `2 u2` is exact.
Both paths use `math::sincospi`. CUDA evaluates the pair in one intrinsic.
The host uses the scalar's pi-scaled functions, which reduce the argument modulo
½ before multiplying by π when native functions are unavailable. This preserves the small component near every axis.

Box–Muller consumes a fixed number of outer words per sample, as required for random
access by position. Evaluating a group and retaining a single lane gives the
same value as consuming the whole group.

Uniform resolution matters in large runs:

- A 32-bit `u1` caps `|x|` at `sqrt(64 ln 2) ≈ 6.66σ`, where the two-sided
  tail probability is about 2.7×10⁻¹¹. A run that draws 10¹² normal values
  should see about 27 values beyond the cap and sees none.
- A 24-bit `u1`, the resolution of a uniform `float`, caps it at about 5.77σ.
- With 53-bit uniforms the cap is about 8.57σ.

Double-precision values therefore use 53-bit uniforms
([open question 5](#open-questions) covers single precision).

Conventions:

- `uniform(low, high)` is `low + (high - low) u` with `u ∈ [0, 1)`.
- `normal(mu, sigma)` for a real type is `mu + sigma x`.
- For a complex type, `normal(mu, sigma)` with complex `mu` is CN(mu, sigma²):
  `E[z] = mu`, `E|z - mu|² = sigma²` and `E[(z - mu)²] = 0`. The real and
  imaginary parts are the cosine and sine halves of one Box–Muller pair. They
  are independent, each with standard deviation `sigma / sqrt(2)`.

Words and unit uniforms `u` are the same everywhere: they come from integer
operations and an exact conversion. Nothing computed from them is promised bit
for bit, between host and device or between two host builds:

- **Scaled values.** `low + (high - low) u` and `mu + sigma x` are a multiply
  and an add. A compiler may contract them into one fused multiply-add on one
  side and not the other, or under one set of flags and not another. The
  results then differ by the rounding of those operations: a few ulp of
  `|low| + |high - low| u`, or of `|mu| + sigma |x|`. The bound is absolute, not
  relative to the result, because the result can cancel to zero.
- **Normal values.** The tests compare each standard-normal component `x` to
  an independent reference at the four axes and one 53-bit uniform grid step
  on either side. The absolute tolerance is `8 ε |x|`, where `ε = 2⁻⁵²`, so
  a zero component must be exact. For scaled normals the host/device tests
  allow `8 ε (|mu| + sigma |x|)` per real or imaginary component, using the
  corresponding component of the mean. These are numerical validation bounds
  for ordinary finite outputs. Host wide-format tests use the same componentwise
  bound with the epsilon of the selected precision, including MPFR. Rounding in the math library and in the final
  multiply-add can affect the last bits.

## Dynamic Placement

Algorithms may move work between the host and devices at run time, for example
to balance load. Where a value is computed is therefore not part of its
identity:

- **Addresses do not depend on placement.** Identities and positions never
  depend on the processor that evaluates them. In counter mode, a fill split
  between the host and a device gives every element the same words for any
  split. A fill moved to another processor computes positions from the layout
  of the tensor it fills, never from a staging buffer on the processor that
  runs it.
- **Values agree to the transform bounds.** Words and unit uniforms are the
  same wherever they are computed. Scaled and normal values carry the
  last-bit behaviour of the processor that computed them. A tensor filled
  partly on the host and partly on a device mixes the two, and two runs with the
  same seed and build can differ in those bits when their placement differs.
  The reproducible option pins placement (see the
  [contract](#reproducibility-contract)).
- **Streams can move.** A stream's state, its identity, position and buffered
  words, is a trivially copyable value with the same representation on the host
  and on a device. A walker can therefore continue on another processor.
- **Decisions are taken once.** A discrete decision taken from a random value,
  such as accepting a Monte Carlo move, is taken by the processor that
  evaluates it and is not recomputed elsewhere, as the contract requires for
  any decision derived from floating-point values.

## Distributed Execution

- **Replicas.** A replicated component's label is the logical component, never
  the rank or the allocation address. With allocation-offset positions,
  replicas must also share a layout. Otherwise use logical positions, or
  generate once and copy. Replicas generated on different machines or devices
  can differ in the last bits of scaled and normal values. That matters only when
  something takes a discrete decision from them, which the contract already
  routes through a single decision maker.
- **Regenerate instead of communicate.** In a distributed randomized SVD, row
  block `j` of the sketch `Ω` is needed by every rank that holds a block in
  column `j` of `A`. Each such rank derives `Ω_j` from the operation and `j` and
  generates it locally instead of receiving it. Ulp-level differences between
  copies are harmless here, because the sketch only has to be random, not
  consistent to the last bit.
- **SPMD mode.** Every rank derives the same nodes by running the same program.
  - Randomness for replicated data uses shared labels, and needs identical
    control flow, as any collective does.
  - Randomness for rank-local data derives through a rank-local label: the
    owned component or the walker id.
  - If rank-dependent control flow advances a replicated node, the replicas
    hand the same label to different operations, and those draws are reused.
    Debug builds should check, at each random operation and at a rendezvous
    the participating ranks share, that the ranks agree on both the operation
    identity and a plan-level description of the operation, such as its kind
    and output descriptor. Identities alone miss a reordering. If one rank
    submits initialization then sketching on a replicated generator, and
    another submits them the other way round, both see `child(g, 0)` first and
    `child(g, 1)` second.
- **Per-rank seeds** (`seed + rank`) are not used:
  - They make the values depend on the decomposition. The same seed gives
    different values on a different number of ranks.
  - They leave the separation of the streams unspecified. If the seed is the
    starting counter under one common key `K`, the streams overlap: block 1
    under seed `s` is `F_K(s + 1)`, which is block 0 under seed `s + 1`. If each
    seed instead becomes its own key, `F_{K_s}(1)` and `F_{K_{s+1}}(0)` are
    unrelated, and the separation then depends on how seeds become keys, which
    a rank offset does not say.

## Restart and Persistence

- **Default root: fresh entropy for each job.** The entropy is recorded in the
  run provenance. Restarts and branches from a checkpoint then never reuse
  draws, and no generator state needs saving for correctness. A Markov chain
  resumed with fresh randomness is still a valid chain.
- **Fixed seed:**
  - The resume-point label, which is the GUID of the restored manifest,
    separates draws after a restart from the draws before the checkpoint.
  - Two jobs that resume from the same checkpoint with the same fixed seed can
    draw the same numbers, and do under the reproducible option, which is what
    a fixed seed asks for. Independent replicas
    use different seeds or fresh entropy.
- **Exact continuation is not a goal.** A resumed run that reproduced the
  uninterrupted run would need every live node's child counter saved with the
  state, and the results would diverge anyway through floating-point order.
- **Provenance** records the root seed or entropy, the mapping version and the
  resume manifest. That is enough to rerun under the same build and
  configuration.
- **Descriptors instead of payload.**
  - A random tensor can be stored as a descriptor: mapping version, identity,
    position scheme, layout, base and distribution parameters.
  - It regenerates its words and unit uniforms exactly. Values computed from
    them regenerate only to the bounds in [Transforms](#transforms), even on
    the same kind of machine. A value that must not change at all needs a
    stored payload.
  - Whether the store keeps the payload, the descriptor or both is cache
    policy. A descriptor-only store requires its mapping version to remain
    implemented.

## Randomized Algorithms

- **Explicit generator.** Randomized SVD, range finders and Krylov starting
  vectors take a generator node argument, or use a child of the run's default
  node. None of them consults a process-global engine.
- **No reused sketches.** Every call derives a new operation node. Reusing one
  `Ω` for every bond in every sweep would correlate the errors: a direction
  missed once would be missed every time.
- **Results are random variables.** Different sketches give results that differ
  within the approximation error. SVD gauge freedom (signs or phases, and
  rotations within degenerate singular subspaces) already makes bitwise
  comparison meaningless. Tests compare singular values, projectors and
  reconstruction error against tolerances.
- **Reproducing a failure.** If the failing run used the reproducible option,
  rerunning it with the same seed, build and configuration under the option
  reproduces the sketch, which is usually enough to debug it. A run without the
  option may have load-balanced its fills or taken labels in submission order,
  and provenance records neither, so turning the option on afterwards need not
  reproduce it.

## Monte Carlo Streams

- **Stream families.** A stream family is an operation node, and walker `w`
  draws from `child(operation, w)`. That node can be derived on the host or by
  the kernel that runs the walker. A walker has 2⁶³ evaluations.
- **State.** A stream's state is its 128-bit identity, its position, and the
  unused words of its current evaluation. How Uni20's own distributions draw
  from a stream is [open question 15](#open-questions).
- **Word interface.** A stream starts at position 0. Successive calls return
  `out[0]` to `out[3]` of `value_block(node, 0)`, then of position 1, and so on,
  and skipping ahead counts words. This is the sequence of `std::philox4x32`
  with key `k` and counter `(h, 2⁶³ + p)` set at position `p`, so the stream can
  be tested against the standard engine, as the bijection is.
- **Labels.** Assign streams by sample or walker identity, not by rank, thread
  or device. Any single sample can then be replayed on its own by constructing
  its stream. Its words and unit uniforms replay exactly under the same mapping
  version. Its scaled and normal values replay exactly in the same build on the
  same processor, or under the reproducible option with its original
  placement.
- **Standard compatibility.** `PhiloxStream` is the adapter of
  [Interface: Counter Mode](#interface-counter-mode). It runs in host and
  device code. On the host it meets the uniform random bit generator
  requirements: it models the concept and provides `result_type`, which is
  `std::uint32_t`.
  - A copy is an independent value with the same state, so it repeats the
    original's draws, as standard engines do. Node handles differ: their
    copies share one child counter.
  - Only Uni20's own distributions follow the conventions above. The standard
    library's distributions are implementation-defined and differ between
    libstdc++, libc++ and MSVC.

## Testing

- Philox4x32-10 known-answer vectors from Random123, on host and CUDA.
- Derivation:
  - identical labels give identical identities;
  - single-step siblings are distinct;
  - derivation and value counters never overlap.
- Allocation-offset fills:
  - padding stays zero;
  - one-element and grouped evaluation agree;
  - host and CUDA words and unit uniforms agree bit for bit, and scaled and
    normal values agree within the bounds in [Transforms](#transforms).
- Logical-position fills give the same values for packed and separate storage,
  any `BlockAlignment`, and row- and column-major order.
- Replicas produced by the generate-once path are identical.
- A fill split between the host and CUDA in several ways gives the same words
  and unit uniforms as an undivided fill, and a stream state moved between the
  host and a device continues with the same words.
- Under the reproducible option, runs under `DebugScheduler` with different
  random orders and under `TbbScheduler` produce bitwise the same random
  values, scaled and normal values included.
- Restart:
  - after a fresh-entropy restart, and after a fixed-seed resume, no address
    assigned after the checkpoint was assigned before it. The test compares
    addresses, not values: distinct addresses can give equal values, two
    24-bit floats for example;
  - two jobs resuming from the same checkpoint with fresh entropy draw
    different values;
  - under the reproducible option, a repeated three-job chain reproduces every
    job's addresses, and a rewind, which restores an earlier checkpoint and
    writes a new one, draws no address that the abandoned branch drew.
- On the host, an ordinary `std::shuffle` call compiles and runs with the
  stream.
- Distribution checks against independent expected values: mean, variance, and
  a χ² or Kolmogorov–Smirnov test for each distribution. For complex normal
  values, check `E[z] = mu`, `E|z - mu|² = sigma²` and `E[(z - mu)²] = 0`.

## Rejected Alternatives

- **Bitwise reproducibility across configurations.** See the contract. Within
  one configuration it is offered on request.
- **A fixed bit-field counter layout** (operation, block and position fields
  with a per-operation split). It cannot carry GUIDs or deeper hierarchies, it
  needs a split chosen per operation, and the right block identity varies with
  the circumstances.
- **64-bit derived keys.** Collisions become likely at realistic scale. The tree
  carries 128-bit identities.
- **A stream interface as the common denominator.** If the interface were
  designed so that every source fit the standard library's engine model, each
  value would depend on draw order, and so on scheduling. Positions could not
  be evaluated in parallel or out of order. The standard model is offered as an
  adapter instead (see [Interface: Counter Mode](#interface-counter-mode)).
- **Sequential engines such as MT19937.** They carry 2.5 KB of state, and their
  values depend on draw order and hence on scheduling. Jump-ahead is expensive,
  copies duplicate streams, and the GF(2)-linear structure fails
  linear-complexity tests.
- **cuRAND as the implementation.** It has no per-element function that works
  on both host and device.
- **Per-rank seeds.** See [Distributed Execution](#distributed-execution).
- **A process-global engine consulted inside algorithms.**

## Open Questions

1. **Derivation primitive.** Use Philox evaluation, as proposed, with the JAX
   precedent using Threefry. The alternative is a standard 128-bit hash such as
   SipHash-128, whose collision behaviour is better studied but which needs a
   device implementation for walker derivation.
2. **Label encoding.** Choose the prefix-free encoding for GUIDs and strings.
3. **Default root.** Use fresh entropy for each job, as proposed, or a fixed
   default seed.
4. **Reserved IDs.** Decide whether the persistent store should reserve object
   IDs before commit, so that outputs can be labelled by GUID.
5. **Single-precision normal values.** Use one word per uniform, giving four
   real values per evaluation and a cap of 6.66σ with 32-bit uniforms or 5.77σ
   with 24-bit ones, or two words, giving two values and 8.57σ. The choice
   changes which evaluation and value index each element uses. The `float` normal
   rows, and any fill that uses them, stay provisional until it is made.
6. **Default node.** Decide whether the run context owns a run-level default
   generator node, seeded from configuration.
7. **Extended scalars (resolved).** The [transform table](#transforms) specifies
   the host fp80, fp128 and `mpreal` grids and their allocation offsets.
8. **Python surface.** `numpy.random.SeedSequence.spawn` is the closest
   existing analogue of the identity tree.

Questions 9 to 12 concern block tensors and distributed execution, and
question 13 concerns randomized algorithms. All five decide layer 4 (see
[Implementation Staging](#implementation-staging)):

9. **Block labels.** Label a block by its symmetry key or by its ordinal.
   - A key stays the same when other blocks are added, removed or reordered,
     and on every rank. It is several words long, so it needs the label
     encoding of question 2.
   - An ordinal is one word, but it depends on the set of blocks and their
     order, so two tensors with the same block but different other blocks
     label it differently.
10. **Positions in block storage.** Choose the default position scheme for a
    `BlockTensor`.
    - Allocation offsets are cheapest, but the values then depend on the
      packing and on `BlockAlignment`.
    - Logical indices give the same positions in any layout. Replicas and
      regeneration in place of communication can use them, or allocation
      offsets when every copy has the same layout and base.
    - A block split across ranks gives the same words for any split only if
      every element gets the same leaf and the same position under each split.
      The leaf is then derived only from labels that do not depend on the
      decomposition, with no shard or allocation level below the block. The
      position is the logical index of the whole block, not of the shard, so
      each shard carries the whole block's coordinate origin and extents.
    - If the segmented plan of Uni20-dev/uni20#125 fuses adjacent segments, it
      must not fuse segments that have different leaf identities.
11. **Who derives operation nodes in distributed execution.** In
    root-controller mode, root derives them and command descriptors carry them.
    In SPMD mode, every rank derives them by running the same program. The
    choice follows the MPI design, which is still exploratory.
12. **Redistribution.** A block that moves between ranks or devices takes its
    values with it. Decide whether a block may instead be regenerated after a
    move. Two cases differ:
    - Regenerating an existing block after a move. Keeping its original
      position map (its leaf, layout and base, or each shard's leaf and origin
      if it was generated as shards) as small metadata gives the same Philox
      inputs and value indices in any destination layout, even with
      allocation-offset positions. Whole-block logical indices also work if the
      destination keeps the original leaf.
    - Generating the same block independently under two decompositions. Each
      element needs the same leaf and the same position in both: a leaf
      derived only from decomposition-independent labels (question 10), and
      whole-block logical indices, or allocation offsets with the same layout
      and base.

    In both cases the words and unit uniforms agree exactly, and values
    computed from them agree to the bounds in [Transforms](#transforms).
13. **Fresh operation labels.** Decide who supplies the label of each call's
    operation node: the generator node's atomic child counter, as
    [Attaching Identities](#attaching-identities) proposes, or the caller, who
    passes a fresh node to every call. `child(node, label)` is deterministic,
    so without one of the two, two calls given the same label reuse a sketch.
    This must be settled before randomized algorithms accept a shared
    generator.
14. **Reproducible transforms.** Choose how the reproducible option makes
    scaled and normal values reproducible.
    - Pin their placement, as the contract says. This is simple, but it gives
      up load balancing for random fills under the option.
    - Or compute the transforms with explicitly rounded operations: Uni20's own
      `log` and `sincos`, `fma` wherever a multiply and an add meet, and no
      contraction. Host and device then agree bit for bit, and placement can
      stay dynamic, at some cost in speed.
15. **Stream draw rule.** Specify how Uni20's own distributions draw from a
    stream: the order in which they take words, whether each draw starts at an
    evaluation boundary or continues from buffered words, and what happens to
    buffered words when the distribution changes. Until this is written, the
    stream's standard-compatible word interface is fixed, and its use by
    Uni20's distributions is not.
16. **Object IDs under the reproducible option.** Two labels can be GUIDs of
    objects created during the run: a component label, and the resume point's
    label, which is the GUID of a checkpoint manifest. Under the option, a
    repeated chain of jobs must give each of its checkpoints the label the first
    chain gave it, while different checkpoints keep distinct labels, or draws
    are reused across "restarts and branches from a checkpoint". Choose one:
    - require the persistent store to assign object IDs, manifest IDs included,
      deterministically under the option;
    - or have the option use indices instead of GUIDs: operation and component
      indices for components, and for the resume point a path that follows the
      checkpoint's history. The manifest stores the resume node of the job that
      wrote it, and a job that restores it takes two `child` steps from that
      node: the checkpoint's ordinal within the writing job, then a job label
      given with the restore, supplied by the plan or the user as the seed is.
      Checkpoints of one job are then exactly distinct, and a repeated history
      derives the same path. The job label keeps apart two jobs that restore
      one checkpoint; with equal job labels they are replicas, as two jobs with
      one seed are.
    - A flat index does not work. Numbered per job, every job's first
      checkpoint gets the same index, so consecutive jobs of a chain share a
      resume label. Numbered per chain, a rewind repeats an index. Numbered from
      zero, a first checkpoint collides with the fresh-start label.

## References

- J. K. Salmon, M. A. Moraes, R. O. Dror and D. E. Shaw, "Parallel random
  numbers: as easy as 1, 2, 3", SC '11 (2011). Defines Philox and Threefry.
- M. Manssen, M. Weigel and A. K. Hartmann, "Random number generators for
  massively parallel simulations on GPU", Eur. Phys. J. Special Topics 210, 53
  (2012), arXiv:1204.6193.
- arXiv:2203.04058: TestU01, PractRand and Gjrand results for a set of
  generators that includes Philox4x32-10.
- WG21 P2075, `std::philox_engine` for C++26.
