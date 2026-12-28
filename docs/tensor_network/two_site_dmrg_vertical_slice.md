# First Pure-Uni20 Two-Site DMRG Slice

**Status:** implemented immediate-host and single-device CUDA-resident U(1) sweeps.

## Scope

The first pure-Uni20 DMRG-shaped path solves a length-two spin-half Heisenberg
problem in the total-charge-one sector. In the [codomain-first convention](../symmetry/conventions.md), the
calculation uses these operations.

```text
TwoSiteCenter BlockTensor
    -> output-first local effective-Hamiltonian apply
    -> physical-leg permutations and grouped BlockTensor contraction
    -> BlockTensorMatrixFreeOps
    -> symmetric_lanczos_standard
    -> right-end bend from three outputs and one input to two of each
    -> block_svd decomposition
    -> state selection
    -> left / diagonal singular-value / right-adjoint materialization
```

Every Krylov vector and SVD factor retains its U(1) boundary spaces and stored
block keys. The effective Hamiltonian is applied through stored-block worklists
and dense leaf kernels.

## Canonical Types

[Site types](../../src/uni20/tensor_network/site_types.hpp) are aliases
over `BlockTensor`. Each accepts a final [category](../symmetry/categories.md)
argument after `Storage`. The two-site DMRG operations use the default
`symmetry::BosonicAbelian`.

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

The center has key `(left bond, left physical, right physical, right bond)`.

```text
Codomain<left bond, left physical, right physical> <- Domain<right bond>
```

The local operator maps the two input physical spaces to the two output
physical spaces. Its key is `(out₁, out₂, in₁, in₂)`. All four are ordinary
physical spaces: `TwoSiteLocalOperator` is
`Codomain<Left, Right> <- Domain<Left, Right>`, with no `Dual<>` factors. For
a fixed pair of bond indices, its action is

```text
Y[l,p′,q′; r] = sum_{p,q} H[p′,q′; p,q] C[l,p,q; r].
```

## Effective-Hamiltonian Apply

`LocalTwoSiteEffectiveHamiltonian` owns the local Hamiltonian and implements
the Krylov call `operation(output, input)`. The application has three steps.

1. Permute the center outputs from `(l,p,q)` to `(p,q,l)`.
2. Compute `contract_adjacent<2>(op, center_view)`, giving `(p′,q′,l) ← r`.
3. Permute the outputs back to `(l,p′,q′)` and copy into the fixed destination.

The permutations borrow the center and result blocks. The grouped contraction
allocates the result blocks.

## Verified Result

The integration test uses two legal center blocks, corresponding to
`|up,down>` and `|down,up>`. Lanczos finds the singlet energy `-3/4` and a
normalized antisymmetric vector. Repartitioning that vector to a matrix gives
two charge sectors with singular value `1/sqrt(2)` in each. Contracting the
materialized factors in the order `U * S * V†` reconstructs the original
center to numerical tolerance.

## MPO And Environment Planner

`TwoSiteEffectiveHamiltonian` compiles the general operands:

```text
left environment + two MPO sites + center + right environment
```

The planner uses the following environment boundary and key.

```text
Codomain<bra bond, dual(MPO auxiliary)> <- Domain<ket bond>
key = (bra bond, MPO auxiliary, ket bond)
```

The MPO key is `(left auxiliary, bra, ket, right auxiliary)`. Each center
block has left-bond rows and right-bond columns. With environment blocks
`E[bra,ket]`, a joined term in these coordinates reads

```text
R += alpha * E_left * B * transpose(E_right)
```

The prototype freezes the center boundary and stored-key pattern at
construction. A reachable output block omitted from that pattern is rejected:
Krylov application may not silently change vector spaces. Coordinate-indexed
joins snapshot the MPO coefficients into a canonical sparse
`f(r,a,b,c)` plan, coalescing duplicate coordinates.

`make_two_site_effective_hamiltonian(...)` constructs the operation used by the
DMRG sweep. It retains identity mapped views of the environments by value, so
compiling each bond copies descriptor metadata but not environment payload.
The environment-cache owners must keep those payloads alive and unchanged
throughout the local solve. The operation forms
[weighted sums of fixed blocks](rabc_contraction_scheduling.md#fixed-environments-in-a-two-site-solve)
once at construction. It retains no MPO payloads after compiling `f`.

MPO coefficient blocks remain immediately host-readable because construction
snapshots their scalar values into the sparse `f` plan. Center and environment
blocks need only model `BlockTensorView`; they may expose immediate mdspans or
descriptor-backed CUDA mdspecs.

For the backend expression `A * B * transpose(C)`, the bindings are
`A = E_left` and `C = E_right`. Only the MPO key coordinates change in this join.

The current backend is right-first. Effective-Hamiltonian construction
prepares each distinct `(B_b,C_c)` group, the output order, and reusable
intermediate storage before the local Krylov loop. Every application computes
each `B_b * transpose(C_c)` value once, then accumulates independent output
groups through ordinary dense contraction dispatch. The canonical `f` plan
remains neutral so future backends can choose left-first, right-first, or mixed
execution from the same hypergraph. The prepared intermediate leaf storage
matches the fixed center storage, so a packed CUDA center and CUDA environments
dispatch their dense contractions to cuBLAS without host materialization.
Multi-device placement, communication, and hybrid planning remain deferred.

## CUDA-Resident Sweep Checkpoint

`PackedCompleteBlockStorage<CudaStorage>` supplies descriptor-backed dense
blocks with stable offsets into one CUDA allocation. Each block is also an
independent logical CUDA buffer with its own completion ledger. The fixed
BlockTensor vector primitives dispatch fill, copy, scale, and AXPY through CUDA
kernels. Selecting `ParallelPackedCompleteBlockStorage<CudaStorage>` submits
independent blocks from the scheduler batch without giving up packed allocation.
Full block inner products and Euclidean norms use cuBLAS dot and norm routines;
only the scalar result is synchronized back to the host. The small projected
tridiagonal eigensystem remains a host LAPACK operation.

The CUDA regressions cover both a manually resident local eigensolver and
end-to-end resident bond and directional-sweep updates. The MPS and environment
cache use packed CUDA storage. Center contraction, the right-first R/A/B/C
workspace, fixed local Krylov solve, selected site factors, and completed-side
environment updates remain in that memory domain. MPO scalar coefficient tables
remain on the host and are no longer retained after plan construction. Boundary
and derived environments, widened local tensors, SVD decompositions, selected
factors, and installed sites preserve an explicit leaf allocation context. The
CUDA test exercises this on a non-default enrolled device when two devices are
available.

The blocking cuSOLVER Tensor SVD supports tall, square, and wide CUDA matrices
with real or complex fp32/fp64 elements. The CUDA BlockTensor bridge assembles
real fp32/fp64 charge-sector matrices on the device and launches independent
sector factorizations from scheduler participants. Wide sectors are transposed
and their factors restored on-device.
U, S, and Vh remain resident; only compact singular-value arrays are copied to
the host for global selection. Selected U columns and Vh rows are gathered directly into
resident site storage, with the singular values applied by a CUDA transform on
the factor selected by the sweep direction.

The U(1) test factors the Heisenberg interaction into neutral `Sz` and two
charge-changing MPO channels. The compiled planner produces only the four terms
relevant to the fixed total-charge-one center and reproduces the same `-3/4`
Lanczos ground state as the local-operator path. A separate two-dimensional
bond test verifies the exact `A * B * transpose(C)` dense geometry.

## Environment Update Checkpoint

Identity boundaries plus left and right `MpoEnvironment` updates are now
implemented as symmetry-preserving sparse BlockTensor operations. Each update
accepts distinct bra and ket MPS sites, while a convenience overload uses the
same site for expectation values. See
[MPO Environment Updates](environment_updates.md) for the exact key joins and
dense formulas.

## Finite-Chain Cache Checkpoint

`FiniteMps`, `FiniteMpo`, and `MpoEnvironmentCache` now provide validated chain
ownership, complete or lazy left/right cache construction, and exact
revision-based invalidation. Adjacent MPS sites can be replaced together while
changing only their shared internal bond. See
[Finite Chains And Environment Caches](finite_chains.md).

## Directional Split Checkpoint

`decompose_two_site_center()` applies the staged block-SVD to the center cut.
After explicit state selection, `materialize_two_site_mps_split()` absorbs the
singular values into the site in the sweep direction and constructs a canonical
MPS pair. `replace_two_site_from_svd()` installs that pair through the finite
chain's revision-tracked replacement boundary while returning the diagonal
bond tensor and truncation statistics. See
[Directional Two-Site MPS Splitting](two_site_splitting.md).

## Directional Sweep Checkpoint

The directional sweep forms each center, solves the cached MPO effective
Hamiltonian in the selected local center storage, installs its selected split,
and refreshes the completed-side environment in the same leaf memory domain
before visiting the next bond. See
[Directional Two-Site DMRG Sweeps](two_site_dmrg_sweeps.md).

## Next Boundary

Alternating directional traversal and zero-discard terminal-energy convergence
are implemented for a host or single-device CUDA-resident MPS and environment
cache. MPO coefficients and the compact truncation spectrum remain host-side.
Post-truncation measurement, general initial-state canonicalization,
multi-device placement, asynchronous provider completion, and MPI execution
remain independent extensions.
