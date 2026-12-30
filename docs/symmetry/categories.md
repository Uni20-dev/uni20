# BlockTensor categories

A `Symmetry` value supplies fusion and braiding styles at runtime. A
`BlockTensor` type declares which styles it admits and which operations a
caller can use. The final template argument is a type tag defined in
[`category.hpp`](../../src/uni20/symmetry/category.hpp).

```cpp
using namespace uni20;
using namespace uni20::symmetry;
using NoBraiding = Category<FusionStyle::unique, BraidingStyle::none>;
using Matrix = BlockTensor<double, Codomain<BlockSpace>, Domain<BlockSpace>,
                           PackedSparseBlockStorage<>, NoBraiding>;
static_assert(Matrix::category_type::fusion == FusionStyle::unique);
static_assert(Matrix::category_type::braiding == BraidingStyle::none);
```

Omitting the tag selects `BosonicAbelian`, an alias for
`Category<FusionStyle::unique, BraidingStyle::bosonic>`.

## Admission

`BlockTensor` checks both rows that apply to its category during boundary
validation. Each row lists the values admitted on that axis.

| Axis | Tensor style | Admitted symmetry styles |
|---|---|---|
| Fusion | `unique` | `unique` |
| Fusion | `multiplicity_free` | `unique`, `multiplicity_free` |
| Fusion | `generic` | All fusion styles |
| Braiding | `none` | All braiding styles, including `none` |
| Braiding | `bosonic` | `bosonic` |
| Braiding | `fermionic` | `bosonic`, `fermionic` |
| Braiding | `general` | `bosonic`, `fermionic`, `general` |

Every category currently requires `has_trivial_associator()` because the
implementation omits recoupling phases. Failed admission throws
`std::invalid_argument` naming the symmetry and the unmet requirement.
Mapped views inherit the source category without repeating the check.

`Symmetry::fusion_style()` takes the most general fusion style among the
factors. `Symmetry::braiding_style()` returns `none` if any factor lacks a
braiding. Otherwise `general` takes precedence over `fermionic`, which takes
precedence over `bosonic`. A product has a trivial associator exactly when
all factors do. The empty product and the built-in `U(1)`, `Z(N)` and
`Parity` factors have unique fusion, bosonic braiding and a trivial associator.

## Capabilities

The examples illustrate the mathematical requirements from “Capabilities”
in [The Mathematics of BlockTensor](https://github.com/Uni20-dev/uni20/blob/main/docs/latex/block-tensor-mathematics.pdf).
[Fermion parity and SU(2) symbols](qnum.md#fusion-and-symbols) are available
independently of tensor operations. Fermion parity has a trivial associator
and requires fermionic braiding for crossings. SU(2) requires MPFR and has a
nontrivial associator, so the current tensor admission check rejects it.

| Example | Category fusion | Category braiding | Data or operation required |
|---|---|---|---|
| U(1) | `unique` | `bosonic` | One sector per leg, ordinary permutation |
| U(1) with crossings omitted | `unique` | `none` | Planar operations only |
| Fermion parity on Z₂ | `unique` | `fermionic` | Parity signs at crossings |
| SU(2) | `multiplicity_free` | `bosonic` | Internal sectors of fusion trees |
| SU(3) | `generic` | `bosonic` | Additional vertex multiplicity labels |
| Fibonacci or Ising anyons | `multiplicity_free` | `general` | Recoupling matrices and directed braids |

`PlanarBlockTensor` requires unique fusion. It accepts every braiding style
because planar operations never cross legs. For fermion parity, each planar
operation has the same blocks as for ordinary parity, including in a product
with U(1). No exchange signs enter these operations. The `Matrix` above can
use `contract` and `adjoint` with braiding disabled.

| Operation | Required category |
|---|---|
| `contract`, `operator*`, `contract_adjacent` at either end, `tensor_product`, planar `trace` | Unique fusion |
| Identity view, `adjoint`, `conj`, `transpose`, `repartition`, joining, splitting and regularizing legs | Unique fusion |
| Linear operations, inner products, norms, precision, host and CUDA transfers, Krylov vector operations | Unique fusion |
| `block_svd`, `linalg::svd`, `linalg::truncated_svd`, `block_eigh`, `linalg::eigh`, `linalg::truncated_eigh` | Unique fusion |
| `permute`, `contract_pairs`, `partial_trace` and tensor-network algorithms | `BosonicAbelian` |

Inputs and fixed outputs must have the same category, even when their
tags admit the same runtime symmetry. Views, owning results and decomposition
factors inherit the input category. Storage and backend requirements still
apply. In particular, the positional pair APIs require bosonic braiding even
when a particular list of pairs could be drawn without crossings.

A [leg join](block_tensor.md#joining-and-splitting-two-legs) or a
[regularization map](block_tensor.md#regularizing-one-leg) has no category
of its own. Applying it preserves the operand category. To store a map for
fermion parity, specify the category explicitly.

```cpp
using Fermionic = Category<FusionStyle::unique, BraidingStyle::fermionic>;
auto u = join_legs(a, b);
auto stored = materialize_join<double, Fermionic>(u);
```

Omitting the category selects `BosonicAbelian` and runs its usual admission
check. A symmetry containing `FermionParity` fails that check.
