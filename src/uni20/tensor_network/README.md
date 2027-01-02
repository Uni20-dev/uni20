# Tensor-Network Layer

This module owns tensor-network vocabulary and algorithms built from the
symmetry, dense linalg, and Krylov layers. It does not define a second tensor
container: MPS sites, MPO sites, local operators, and optimization centers are
aliases over `BlockTensor` with canonical morphism boundaries.

An MPS site maps its right bond to its left bond and physical output. Two adjacent
sites compose directly into a center with outputs `(left, p1, p2)` and input
`right`. Across the bond between the sites, the SVD gives the first site from
`U` and the second from `V†`. The sweep direction determines which site absorbs
the singular values. A directional density split obtains one isometry from
the reduced density matrix and projects the original center onto that basis
to form the other site. An MPO environment maps the ket bond to the bra bond and
auxiliary factor. Its dense blocks have bra rows and ket columns.

Current entry points:

- `site_types.hpp`: canonical `MpsSite`, `MpoSite`, `MpoEnvironment`,
  `TwoSiteCenter`, `TwoSiteLocalOperator`, and `ScalarEnvironment` aliases.
- `environment.hpp` builds identity boundaries and updates sparse environments
  on the host or one CUDA device with shared or distinct bra and ket sites.
- `finite_chain.hpp`: validated homogeneous finite MPS and MPO owners with
  revision-tracked site and adjacent-pair replacement.
- `environment_cache.hpp`: lazy or complete directional environment caches
  with exact revision-based invalidation.
- `two_site_split.hpp`: staged two-site block-SVD, directional singular-value
  absorption, canonical site materialization, and finite-MPS replacement.
- `two_site_density.hpp` implements the per-charge density projection for
  [bond truncation](../../../docs/tensor_network/two_site_dmrg_sweeps.md#choosing-the-bond-truncation).
- `dmrg_lanczos.hpp`: lightweight fixed-step local Lanczos projection used by
  DMRG instead of a convergence-seeking generic eigensolver.
- `two_site_dmrg.hpp`: fixed-work local ground-state updates, directional
  finite-chain traversal with incremental environment refresh, and alternating
  terminal-energy convergence.
- `two_site_effective_hamiltonian.hpp` provides output-first local and
  MPO/environment apply objects and compiles the sparse R/A/B/C plan.
- `rabc_contraction_plan.hpp` defines the logical key tables and coefficients.
  `rabc_operation.hpp` and `rabc_contraction.hpp` define the operation tag,
  dispatch and preparation interface.
- [`backends/`](backends/): operation-specific tensor-network executors that
  bind logical plans to contraction order, intermediate storage, and nested
  dense-kernel dispatch.

Concrete physical-model constructors live one layer above this module in
`models/`; they return these ordinary finite-chain owners rather than defining
parallel tensor-network containers.

MPO compilation and sweep policy belong here. Generic symmetry selection and
BlockTensor operations remain in `symmetry/`;
tensor-network connectivity is implemented here; dense numerical kernels remain
in `linalg/` and `kernel/`; Krylov solvers continue to treat BlockTensor vectors
as opaque.

`TwoSiteEffectiveHamiltonian` compiles environment and MPO
stored keys into an immutable sparse `f(r,a,b,c)` plan using coordinate-indexed
joins. MPO scalar coefficient blocks remain immediate; center and environment
blocks may use immediate host or packed CUDA storage. The first backend is a
right-first executor whose intermediates preserve the center leaf storage.
On both the host and CUDA, the constructor can combine compatible single-use
environment contributions into
[fixed weighted sums](../../../docs/tensor_network/rabc_contraction_scheduling.md#fixed-environments-in-a-two-site-solve).
It selects and prepares the backend once, retaining its `(B,C)` grouping,
output order, and intermediate workspace across Krylov matvecs. Each
application forms each distinct `B_b * transpose(C_c)` once and then batches
independent output-block accumulations. The host executor combines weighted
intermediates with the same `(r,a)` into one product per pair. CUDA applies
one scaled product per remaining term. The logical plan contains no
contraction-order or placement decision.

A [single-device CUDA sweep](../../../docs/tensor_network/two_site_dmrg_sweeps.md)
keeps the MPS, cached environments, center, local Lanczos vectors and selected
site factors on the device. Density matrices and their eigenvectors also
stay on the device. The MPO coefficients, projected Lanczos eigensolve and
global state selection use the host.

The corresponding contracts and implementation status are indexed in the
[tensor-network documentation](../../../docs/tensor_network/).
