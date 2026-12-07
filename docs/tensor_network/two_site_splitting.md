# Directional Two-Site MPS Splitting

**Status:** implemented immediate-host and packed CUDA block-SVD finite-chain
replacement checkpoint.

The two-site split keeps Uni20's staged truncation model. Factorization and
selection remain separate:

```cpp
auto decomposition = decompose_two_site_center(center);
auto selection = select_svd_states(decomposition.spectrum(), policy);

auto installed = replace_two_site_from_svd(
    mps,
    first_site,
    decomposition,
    selection,
    MpsSweepDirection::left_to_right,
    {.bond_label = "bond"});
```

The reusable decomposition exposes the complete singular spectrum. The caller
may apply a standard truncation policy, construct an explicit selection, or
materialize other selected or null-space factors before changing the MPS.

## Matrix Boundary

This section and the next describe the target convention from
[#382](https://github.com/Uni20-dev/uni20/issues/382). Today's sites are still
domain-first: `materialize_two_site_mps_split()` builds the left site from
`right_singular_vectors_adjoint` and the right site from
`bend(left_singular_vectors)`.

The target [codomain-first center](../symmetry/conventions.md) has key
`(left bond, left physical, right physical, right bond)`. To expose the SVD
cut, bend its last output (right physical, `q`) to the right end of the domain.

```text
center:      (l, p, q) ← (r)
matrix view: (l, p)    ← (r, dual(q))
```

The bend is a borrowed view. `block_svd()` factorizes one matrix per conserved
charge with `(l,p)` on the row side and `(r,dual(q))` on the column side.

## Factor Orientation

For a selected bond space `b`, `U * S * V†` reconstructs the retained part
of each sector matrix.

| Factor | Boundary | MPS role |
| --- | --- | --- |
| `U = left_singular_vectors` | `(l,p) ← b` | Left site, with `U† U = I` on the selected bond |
| `S = singular_values` | `b ← b` | Schmidt values to absorb in the direction of travel |
| `V† = right_singular_vectors_adjoint` | `b ← (r,dual(q))` | Right site after bending the last input back to the codomain, with `V† V = I` on the selected bond before the bend |

Here `bend` returns `dual(q)` to the right end of the codomain as `q`.
It gives the right site the boundary `(b,q) ← r`.

```text
left_to_right: first = U      second = bend(S * V†)
right_to_left: first = U * S  second = bend(V†)
```

The site left behind by the sweep is the selected isometry. The site in the
direction of travel carries the singular values.

## Materialization And Installation

`materialize_two_site_mps_split()` constructs two owning `MpsSite` values in a
selected local sparse storage policy with ordinary dense blocks. Async,
complete, and generalized-diagonal site policies are not materialization
targets for this synchronous path. Host and CUDA factor storage are preserved
when gathering the selected states. The operation also returns the real diagonal
`singular_values` tensor, exact truncation statistics, and the absorption
direction. The selected state set must be nonempty; an empty internal MPS bond
is rejected even though empty selections remain useful for other block-SVD
materializations.

`replace_two_site_from_svd()` selects the finite MPS storage policy, constructs
both sites, and then calls `FiniteMps::replace_pair()`. The chain validates both
external bonds, both physical spaces, and the new shared internal bond before
installing the pair. The returned `InstalledMpsBond` retains the diagonal
Schmidt tensor and truncation diagnostics after its values have been absorbed
into one site.

Replacing the pair increments both site revisions. An attached
`MpoEnvironmentCache` consequently preserves `left[i]` and `right[i+2]` while
invalidating all entries that depend on either replacement site. Any local
effective-Hamiltonian object borrowing the invalidated environments must be
destroyed before replacement.

## Current Limits

The path is synchronous and supports immediate-host LAPACK or packed CUDA
cuSOLVER factorization. Both use sparse BlockTensor operations and explicit
owning materialization of the two replacement sites. The host path supports
real and complex LAPACK scalars. The CUDA path currently supports real `float`
and `double`; it applies selected singular values to the resident factor through
a CUDA transform.

Move-aware materialization, per-block async factorization, CUDA complex
factorization, distributed sector selection, normalization policy, and
canonical-form diagnostics remain later work. The ground-state DMRG path
composes this split with cached environments, the effective Hamiltonian, native
Lanczos, pair replacement, and incremental cache refresh. See
[Directional Two-Site DMRG Sweeps](two_site_dmrg_sweeps.md).
