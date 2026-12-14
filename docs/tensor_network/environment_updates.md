# MPO Environment Updates

Environment updates support immediate host blocks and packed blocks on one
CUDA device. The MPO coefficients remain host-readable.

An MPO environment is a symmetry-preserving three-leg tensor:

```cpp
MpoEnvironment<Scalar, BraBond, Dual<Auxiliary>, KetBond, Storage>
```

with the following [boundary and key order](../symmetry/conventions.md).
Its auxiliary factor is the dual of the MPO auxiliary, and it obeys
`q_bra = q_ket + q_aux`. Left and right environments share this type.

```text
Codomain<bra bond, dual(MPO auxiliary)> <- Domain<ket bond>
key = (bra bond, MPO auxiliary, ket bond)
```

Its stored dense block has bra-bond rows and ket-bond columns. A legal but unstored block is zero. Environment
updates join stored MPS, MPO, and environment keys and allocate only the
reachable result blocks.

## Identity Boundaries

`make_identity_mpo_environment<Scalar>(bond, auxiliary, index)` constructs one
identity matrix block for every sector of `bond`. The selected auxiliary state
must carry the identity charge. This selection is explicit because the left and
right boundary states of a triangular MPO need not have the same auxiliary
index.

Use `BlockSpace` bonds and a `LocalSpace` auxiliary. The default output
uses separate sparse host blocks. For packed CUDA storage, pass the device
resources as the fourth argument to
`make_identity_mpo_environment<Scalar, PackedSparseBlockStorage<CudaStorage>>`.
`MpoEnvironmentCache` uses the corresponding end site's allocation context
for each boundary.

## Directional Updates

An MPS site has the following boundary and key.

```text
Codomain<left bond, physical> <- Domain<right bond>
key = (left bond, physical, right bond)
```

An MPO site uses:

```text
Codomain<left auxiliary, bra physical> <- Domain<ket physical, right auxiliary>
key = (left auxiliary, bra, ket, right auxiliary)
```

The primary update overloads accept distinct bra and ket sites. The
three-argument convenience overload uses one site for both and therefore
constructs the ordinary expectation-value environment.

For dense blocks `A` (bra site), `B` (ket site), and `E` (incoming
environment), the left update evaluates:

```text
E_right += w * adjoint(A) * E_left * B
```

The right update evaluates:

```text
E_left += w * conj(A) * E_right * transpose(B)
```

Here `w` is one scalar MPO coefficient. Both updates conjugate the bra site
exactly once. In the right update, `transpose(B)` exchanges the ket site's
two bond indices and preserves its complex coefficients.

## Sparse Planning

The table gives the key order for a left update.

| Operand | Required coordinates |
| --- | --- |
| Incoming environment | `(bra-left, aux-left, ket-left)` |
| Bra site | `(bra-left, bra-physical, bra-right)` |
| MPO site | `(aux-left, bra-physical, ket-physical, aux-right)` |
| Ket site | `(ket-left, ket-physical, ket-right)` |
| Output environment | `(bra-right, aux-right, ket-right)` |

The reverse join matches the incoming environment to the
sites' right bonds and the MPO's right auxiliary. Its output key is
`(bra-left, aux-left, ket-left)`.

Only stored input combinations participate. Reachable output keys are sorted
and deduplicated before the result is allocated. Terms are then grouped by
output block. The first contribution overwrites with beta zero; later
contributions accumulate with beta one. Distinct output blocks may execute as
synchronous lightweight scheduler-batch items when selected by the output
storage policy.

The planner joins stored blocks directly. Each contribution uses a rank-two
temporary in the output block's memory domain. On CUDA the result inherits
the incoming environment's allocation context and the temporary uses the
result's device resources.

Finite-chain ownership, lazy or complete directional construction, and
revision-based invalidation are specified in
[Finite Chains And Environment Caches](finite_chains.md).

## Validation

The update requires exact equality of every connected space, including labels,
and one shared symmetry and scalar type. Tests cover:

- identity boundaries with multiple U(1) bond sectors
- left and right updates of a two-site U(1) Heisenberg product state
- distinct complex bra and ket sites, including bra conjugation
- multiple physical paths accumulating into one output block
- nontrivial dense bond dimensions in both directions
- [resident bond updates and directional sweeps](../../tests/krylov/test_cuda_rabc_contraction.cpp)
  with packed CUDA sites and environments
