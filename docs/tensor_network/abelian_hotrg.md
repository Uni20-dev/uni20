# Abelian HOTRG

`examples/models/abelian_hotrg.hpp` is the block-tensor HOTRG engine of the
[examples](../../examples/models/), generic over the bosonic Abelian symmetries
of the library. It coarse-grains a square-lattice network whose site tensor is a
charge-conserving `BlockTensor`, with the cut taken per charge sector.
`xy_hotrg_example` runs it on a U(1) vertex and `clock_potts_hotrg_example` on a
Z(q) vertex or, for an external field,
[without symmetry](#the-run-without-symmetry). The dense counterpart is
[Dense HOTRG](dense_hotrg.md).

| File | Contents |
| --- | --- |
| `abelian_hotrg.hpp` | the site tensor, the cut rules, the step with its isometry, the flow with its step observer, the ring readers |
| `abelian_hotrg_replay.hpp` | saved half steps of a flow, and their replay with impurity tensors |
| `empty_symmetry.hpp` | `with_empty_symmetry`: a dense tensor or vertex as a block tensor [without symmetry](#without-symmetry) |
| `charge_labels.hpp` | `group_kind`, `charge_group` and `charges_of`: integer labels of one U(1) or Z(N) factor, for the models and the programs |
| `abelian_hotrg_reference.hpp` | the same quantities by dense loops on integer labels, for comparison only |
| `xy_model.hpp` | the XY model: `block_vertex`, its U(1) block vertex |
| `clock_model.hpp`, `potts_model.hpp` | the clock and Potts models: bond weights, critical coupling, the three forms of the vertex, the block energy impurity, and the dense vertex in a field with its magnetization and energy impurities |
| `dense_tensors.hpp` | the dense rank-3 and rank-4 tensor types and the dense vertex with its logarithmic scale |
| `zn_vertex.hpp` | the Z(q) vertex built from a list of bond weights, as a block tensor and as dense spin-basis and charge-basis tensors, the block energy impurity, and the dense vertices, one-site impurities and energy impurities in a field |
| `clock_potts_hotrg.hpp` | `coupling` and `field`, the example's ring reader, and `measured_run`, the block flow of a given vertex with its two impurities |
| `hotrg_cuda.hpp` | `--execution=cuda` of both programs: the check for a device and the upload of a vertex |
| `program_outputs.hpp` | `outputs` of both programs: the destinations of their tables and of the counts they write |
| `program_run.hpp` | `request`, `run` and `refuse` of both programs: opening the outputs, running the calculation and reporting the outcome |
| `cut_options.hpp` | the cut options of both programs: counts files, the cluster mode and the cut schedule |
| `xy_tables.hpp` | the temperature grid, the ring level tables and the level crossings of the XY program |
| `clock_potts_tables.hpp` | the ring level table and the exact zero-field `ln Z / N` at `q = 2` of the clock and Potts program |
| `xy_hotrg_example.cpp` and the other `xy_hotrg_*` files | the XY executable, its checks and level spectroscopy |
| `clock_potts_hotrg_example.cpp` and the other `clock_potts_hotrg_*` files | the clock and Potts executable and the table behind `--check` |

## Scope

The engine handles the bosonic Abelian symmetries of the library: none
(`Symmetry::trivial()`), one factor such as U(1), Z(N) or parity, and products of
factors. SU(2) and fermion parity are out of scope: the library refuses to build
the site tensor over a non-Abelian or a non-bosonic symmetry. Except in the
[run without symmetry](#the-run-without-symmetry), the models and the programs
use one U(1) or Z(N) factor with integer labels, described under
[The charge group](#the-charge-group). Dense arrays appear only in the
reference header, in the tests, in the checks, in the XY example's `--dense`
comparison and as the input of [`with_empty_symmetry`](#without-symmetry), never
on the symmetric path.

## Element types

The step, the flow, the replay and `measured_run` take every real type that
`uni20::block_svd` and `uni20::block_eigh` factor in the build, as the concept
`abelian_hotrg::cut_scalar` states. These are `fp32` and `fp64`, and with the
[MPLAPACK kernels](../linalg/scalar_configuration.md) `fp80`, `fp128` and
`mpreal`. A type without kernels is refused at compile time.

In `mpreal` the tensor sets the working precision. `flow` refuses a vertex
`log_prefactor` of another precision before it touches the tensor. An exact
number, such as `mpreal(0)`, goes with every tensor.

`ring_levels` diagonalizes the ring of one tensor whole and takes the same types.
The rings of two and three tensors, `block_ring_levels`, use Uni20's Arnoldi
solver, which takes `uni20::LapackReal`: `fp32`, `fp64` and `fp128`. The ring
reader of the clock and Potts example, `read_ring_levels`, throws
`std::invalid_argument` if it is asked for one of these rings in another type.

## Models and bases

Each model has a module that gives its initial tensor; the block engine knows no
model. A module includes the engine headers whose tensor types it returns, an
engine includes no module, and a caller (an example, a test) includes the
modules it needs. `zn_vertex.hpp` knows no model either: it turns the `q` bond
weights a model module supplies into the block, the spin and the charge form.
It refuses a weight that is negative or not finite, and the spin form is for
weights with `λ_m = λ_{q-m}`. It also builds the dense forms in an external
field, described under [External field](#external-field-and-magnetization) and
[Energy](#energy).

| Model | Spin basis, dense | Charge basis, dense | Charge basis, block tensor |
| --- | --- | --- | --- |
| XY | none: the variable is a continuous angle | by expanding the block form (`xy_hotrg::dense_vertex` in `xy_hotrg_dense.hpp`) | `block_vertex`, U(1), Fourier window `-M .. M` |
| clock | `spin_vertex` | `charge_vertex` | `block_vertex`, Z(q), zero field only |
| Potts | `spin_vertex` | `charge_vertex` | `block_vertex`, Z(q), zero field only |

The Ising model is the clock model at `q = 2`.

Every form of the XY vertex carries the logarithmic prefactor `2 beta`, with
`beta = J / T`; the face weight of charge `n` is `sqrt(exp(-beta) I_n(beta))`.

In the spin basis of the clock and Potts models the legs are indexed by the
local variable `s = 0 .. q-1`, and the vertex is
`T[a,b,c,e] = sum_s M(s-a) M(s-b) M(s-c) M(s-e)`, the differences taken mod q,
with

```text
M(d) = (1/q) sum_{m = 0}^{q-1} sqrt(sqrt(q) λ_m) cos(2 pi m d / q)
```

the symmetric square root of the bond Boltzmann matrix `W(s - s')`, `exp(K)`
factored out. It exists for ferromagnetic coupling, where the Fourier weights
`λ_m` are not negative, which `bond_weights` already requires.

In the charge basis the legs are indexed by the characters of Z(q). It is the
unitary Fourier transform of the spin basis, `F[a, m] = exp(2 pi i a m / q) / sqrt(q)`
on `u` and `l` and its conjugate on `r` and `d`, with the normalization of
`bond_weights`, `sqrt(q) λ_m` being the eigenvalues of `W`:

```text
charge[u,l,r,d] = (1 / q^2) sum_{a,b,c,e} T[a,b,c,e] exp(2 pi i (a u + b l - c r - e d) / q)
                = delta(u + l - r - d mod q) sqrt(λ_u λ_l λ_r λ_d)
```

Dense forms use the layout `[u, l, r, d]` of the dense engine; the block form is
`T : (l, d) <- (u, r)` with key order `[l, d, u, r]`, its mirror image. Every
form of the clock and Potts vertices without a field carries the same
logarithmic prefactor `2K`.

### External field and magnetization

The dense forms of the clock and Potts models take an external field `h`, any
finite real number, in units of `J`. With `K = J / T` and the states
`s = 0 .. q-1`, the partition function is `Z = sum exp(-K E / J)`. A field breaks
Z(q), so there is no Z(q) block form with one. The
[replay of a block flow](#step-observer-saved-steps-and-replay) carries the
magnetization only in a flow without symmetry.

The clock model is written with the angle of the spin, `theta_s = 2 pi s / q`:

```text
E / J = - sum over bonds of cos(theta_i - theta_j)  -  h * sum over sites of cos(theta_i - phi)
```

The direction of the field is fixed at `phi = 0`, so the field term is
`- h cos(theta_i)`; a negative `h` is the field at `phi = pi`. The order
parameter is the component of the spin along `phi = 0`, `m = <cos(theta)>`. The
Ising model is the clock model at `q = 2` with `sigma = cos(theta)`, `+1` at
`theta = 0` and `-1` at `theta = pi`.

The Potts model has no angle: its `q` states are equivalent, and nothing places
them on a circle. The field acts on one state:

```text
E / J = - sum over bonds of delta(s_i, s_j)  -  h * sum over sites of delta(s_i, 0)
```

By the permutation symmetry it does not matter which state that is; it is the
one with index 0. A positive `h` favours it. A negative `h` disfavours it and
leaves the other `q - 1` states equivalent. In the place of the angle, the states
are the `q` corners of a regular simplex, unit vectors `e_s` in `q - 1`
dimensions with `e_a . e_b = (q delta(a, b) - 1) / (q - 1)`. The order parameter
is the component along the corner the field acts on,

```text
m = <e_s . e_0> = (q <delta(s, 0)> - 1) / (q - 1)
```

At `q = 2` the corners are `+1` and `-1`, the Ising spin; at `q = 3` they are
three directions 120 degrees apart, the 3-state clock. The field term is written
with the delta, as the Potts bond is, and not with `e_s . e_0`; the two differ by
the factor `q / (q - 1)` in `h` and a constant.

In both models `m` is 1 when every spin points along a positive field and 0 when
all states are equally likely, so it lies between 0 and 1 for `h >= 0`. For
`h < 0` it is negative or zero. The formulas below use what the field multiplies,
`c(s)`, and the order parameter of a state, `o(s)`:

| Model | `field_coupling`, `c(s)` | `order_parameter`, `o(s)` |
| --- | --- | --- |
| clock | `cos(theta_s)` | `cos(theta_s)` |
| Potts | `delta(s, 0)` | `(q delta(s, 0) - 1) / (q - 1)` |

The field enters the vertex through a weight on each site, scaled so that its
largest value is exactly 1 for either sign of `h`; the scale goes into the
logarithmic prefactor:

```text
shift = max over s of h c(s)
w(s)  = exp(K (h c(s) - shift))
log_scale = 2 K + K shift
```

The impurity tensor of the order parameter is the vertex with `w(s) o(s)` in the
place of `w(s)`. It shares the prefactor of the vertex at the same `(q, K, h)`:
`m` is the network with one vertex replaced by the impurity, divided by the
network without the replacement.

```text
spin    T[a,b,c,e]        = sum_s w(s)      M(s-a) M(s-b) M(s-c) M(s-e)
        impurity[a,b,c,e] = sum_s w(s) o(s) M(s-a) M(s-b) M(s-c) M(s-e)

charge  T[u,l,r,d]        = w^(n)     sqrt(λ_u λ_l λ_r λ_d)      n = u + l - r - d mod q
        impurity[u,l,r,d] = (w o)^(n) sqrt(λ_u λ_l λ_r λ_d)      x^(n) = (1/q) sum_s x(s) cos(2 pi n s / q)
```

The charge forms are the same Fourier transform of the spin forms as without a
field. They are real because `c` and `o` are even in `s`; the builders of
`zn_vertex.hpp`, which take any two lists, rely on that and do not check it. At
`h = 0` both vertices are the forms without a field, element for element: every
`w(s)` is 1, and the charge form takes `w^(n) = delta(n, 0)` exactly.

### Energy

The energy per site in units of `J` is

```text
u = <E> / (N J) = - d(ln Z / N) / dK    at fixed h
```

It includes the field term: `u` is the average of all of `E / J` above, not of
the bonds alone. The vertex with its prefactor holds the whole dependence of `Z`
on `K`, so the energy impurity `En` is minus the derivative of
`exp(log_scale) T`, with `exp(log_scale)` divided out. It shares the prefactor
of the vertex at the same `(q, K, h)`. With `w'(s) = (h c(s) - shift) w(s)` and
`λ'_m = dλ_m / dK`, the list `bond_weight_derivatives`:

```text
En = - ( dT/dK + (2 + shift) T )

spin    M'(d) = dM(d)/dK = (1/q) sum_m sqrt(q) λ'_m / (2 sqrt(sqrt(q) λ_m)) cos(2 pi m d / q)
        dT/dK = sum_s w'(s) M M M M
              + sum_s w(s) (M' M M M + M M' M M + M M M' M + M M M M')

charge  g_m   = λ'_m / (2 λ_m)
        dT/dK = (w')^(n) sqrt(λ_u λ_l λ_r λ_d) + T (g_u + g_l + g_r + g_d)
```

The charge form is the Fourier transform of the spin form. At `h = 0` every
`w'(s)` is 0, and the charge form is exactly zero wherever `u + l - r - d` is not
a multiple of `q`. Both forms divide by the bond weights and need them to be
positive. In the spin basis the rounding error of `u` grows about as
`epsilon / sqrt(K)` at high temperature: for the 3-state clock model at
`h = 0.2`, against the enumerated 2 x 2 torus in fp64, it is `8.7e-13` at
`T = 1e8` and `1.2e-8` at `T = 1e16`.

At zero field there is also a block form, `block_energy(q, K)`, in the blocks and
spaces of `block_vertex(q, K)` and with its prefactor. With `g_m` as above, its
element is

```text
block   En[l,d,u,r] = - (g_u + g_l + g_r + g_d + 2) sqrt(λ_u λ_l λ_r λ_d)
                                                        q_u + q_r = q_l + q_d mod q
```

It is the mirror image of `charge_energy(q, K, 0)`: the left and right legs are
exchanged, as between the two vertices.

The expectation value of an impurity, the network with one vertex replaced by it
divided by the network without the replacement, is the quantity itself: `m` for
the magnetization, `u` for the energy, with no factor or constant to add.

### Functions

| Function | Basis | Result |
| --- | --- | --- |
| `spin_vertex(q, K, h)` | spin | vertex and its prefactor, by `zn_vertex::spin_in_field` |
| `charge_vertex(q, K, h)` | charge | vertex and its prefactor, by `zn_vertex::charge_in_field` |
| `spin_magnetization(q, K, h)` | spin | impurity of `o(s)`, by `zn_vertex::spin_site_impurity` |
| `charge_magnetization(q, K, h)` | charge | impurity of `o(s)`, by `zn_vertex::charge_site_impurity` |
| `spin_energy(q, K, h)` | spin | impurity of `u`, by `zn_vertex::spin_energy_impurity` |
| `charge_energy(q, K, h)` | charge | impurity of `u`, by `zn_vertex::charge_energy_impurity` |
| `block_energy(q, K)` | charge, block tensor | impurity of `u` at zero field, by `zn_vertex::block_energy_impurity` |
| `bond_weight_derivatives(q, K)` | | the list `dλ_m / dK` |
| `field_coupling(q, p)` | | the list `c(s)` at precision `p` |
| `order_parameter(q, p)` | | the list `o(s)` at precision `p` |

`clock_model` and `potts_model` both have all ten. The six that take `h` throw
`std::invalid_argument` for a field or a prefactor that is not finite, and where
`bond_weights` does; the two energy functions also for a bond weight that is
zero, and `charge_energy` for one so small that a `g_m` is not finite.
`bond_weight_derivatives` throws it for `q < 2` and for a `K` that is not
finite and positive, `field_coupling` and `order_parameter` for `q < 2` only.
`block_energy` throws it where `bond_weights` does, for a `2K` that is not finite,
for a bond weight that is zero and for one so small that a `g_m` is not finite.

## The run without symmetry

A field breaks Z(q), so `clock_potts_hotrg_example --symmetry=none` runs the
engine [without symmetry](#without-symmetry), in the spin basis. It takes three
dense tensors from the module of the model, `spin_vertex(q, K, h)`,
`spin_magnetization` and `spin_energy`, makes a block tensor of each with
`with_empty_symmetry`, and passes the three to `measured_run`. That calls
`abelian_hotrg::flow` once on the vertex and carries the two impurities in step
with it: after each half step `abelian_hotrg::advance` applies the isometry to
them ([saved steps and replay](#step-observer-saved-steps-and-replay)), so no
step is kept, and after each round `abelian_hotrg::expectation` gives `m` and `u`.
Each row of the `flow` table gives `ln Z / N`, `m` and `u` on the block closed on
itself in both directions. `measured_run` takes block tensors with any symmetry
that the engine takes. An impurity carries no charge, so with Z(q) it can carry
the energy but not the magnetization. The
[example's README](../../examples/models/README.md#the-run-without-symmetry-and-the-field)
lists the options and the columns.

The cut is the global rule of [the cut](#the-cut), with `--bond` as its total.
`--clusters` sets its `linalg::ClusterMode` and `--gap-window` its gap window. A
tie is what `linalg::ClusterPolicy` counts as one by default, as for
`--rule=global` with Z(q). The default keeps a tied cluster whole, and the bond
can then exceed `--bond`. A cut inside a degenerate cluster keeps whichever
vectors the solver returns. For `q >= 3` that breaks, by an amount of the size of
the truncation error, the symmetry `s -> -s` that the field leaves and, at zero
field, Z(q); the results then depend on the solver. For example, the 3-state
Potts model at `T = 1` and zero field with `--bond=2` ties two states at the
first cut. The default keeps three, and `m` is zero up to rounding after one
round. `--clusters=split` keeps two, and `m` is about `-0.25` on macOS arm64.

Without a field `m` is exactly zero on any finite block, but this run does not
impose the symmetry, so the printed value is zero only up to rounding errors
that the run can amplify, to order one below the transition. Above it the value
still leaves the rounding level when the cut falls between nearly equal Gram
values of different representations; the 3-state Potts model at `T = 1.2` reaches
`3.7e-6` with bond 6 on Linux x86-64. The default tolerance keeps the members of
one representation together and does not prevent that. The
[example's README](../../examples/models/README.md#the-run-without-symmetry-and-the-field)
gives the measured cases.

## The charge group

The engine labels a charge by the library's `QNum` and compares charges in the
library's order (`QNum::operator<=>`). The identity comes first. Among the
integer charges of one U(1) factor the order then runs `+1, -1, +2, -2, ...`,
and among the integer residues of Z(N) `1, N-1, 2, N-2, ...`, which is
`0, 1, 3, 2` for Z(4). Charges add and take their duals in the group of the
symmetry.

Integer labels of one U(1) or Z(N) factor serve the models and the programs.
They are the business of `charge_group` in `charge_labels.hpp`, which the engine
does not include. `charge_group::of(symmetry)` accepts one factor, U(1) or Z(N),
and the class is the only place that knows which of the two it is. Labels are
integers in both groups, and a half-integer charge has none. The class also gives
the cut's test `distance <= d` (`within_distance`), the twist sign (`twist_sign`)
and the conversion of a table between labels and charges (`by_charge`,
`by_label`).

| Operation | U(1) | Z(N) |
| --- | --- | --- |
| label of a sector | the integer value | the residue `0 .. N-1` |
| distance from the identity | `abs(q)` | `min(k, N - k)` |
| real twist sign (rotation by pi) | `(-1)^q` | `(-1)^k` for even N; none for odd N |

The Z(N) labels are residues because they are the keys of `--counts` files and
of the output tables. The programs convert the engine's tables to labels before
they print or write them. A `BlockSpace` orders its Z(N) sectors in the library's
order, which for Z(4) is `0, 1, 3, 2` and not the residue order, so every
comparison with a dense array looks the index up by charge
(`reference::dense_charges`).

## The site tensor and its mirror

```text
                 u
                 |
            +----+----+
         l -+    T    +- r          T : (l, d) <- (u, r),   q_u + q_r = q_l + q_d
            +----+----+
                 |
                 d
```

`T` has the key order `[l, d, u, r]`: inputs on top and on the right, outputs
on the left and at the bottom. Charges add in the group of the symmetry. The two
vertical faces share one `BlockSpace` and the two horizontal faces another. The
clock and Potts `block_vertex` has one
1 x 1 block per conserving key, with the element `sqrt(λ_u λ_r λ_l λ_d)` of the
model's bond Fourier weights, `bond_weights(q, K)`, and carries the factor
`exp(2K)`, which the flow restores in `ln Z / N`.

`dense_hotrg.hpp` and `cytnx_rg` use `T[ym, xm, xp, yp] = [u, l, r, d]` with `u`
and `l` as inputs and the rule `u + l = r + d`. The engine here is its mirror
image: the step along y takes its isometry from the Gram of the fused right
pair, whose legs are inputs. The vertex weights are symmetric in all four legs,
so `ln Z / N` and every level agree, and a vertical charge keeps its
orientation, so ring sector `k` compares with sector `k` of the dense layout.
The relation to the `cytnx_rg` layout is the same as to `dense_hotrg.hpp`. The
tests compare the flow without symmetry with stored flows of that engine
(`hotrg_reference_values.hpp`), from tensors that are their own mirror image;
the cross-check below compares with `cytnx_rg` directly.

Two facts are tested and not assumed:

- The dense form of the block vertex equals `charge_vertex` at the
  mirror, for `q = 2 .. 5` clock and `q = 3, 4` Potts.
- Uni20 labels the new bond of a cut by the charge of the fused input pair,
  the group's sum of its two charges, without conjugation: the labels of the
  dense reference under the mirror. With the counts `D_1 != D_2`, the cut's
  spectrum per label equals the dense Gram diagonalized per fused charge, the
  counts reappear on both horizontal faces after a step along y and on both
  vertical faces after a step along x, and ring sector `k` equals dense sector
  `k`.

## The cut

A cut diagonalizes the Gram of a fused pair of legs per charge sector, and a
`cut_rule` chooses the states of the new bond. The kept states are the columns of
the isometry `W : (r1, r2) <- (k)`, where `(r1, r2)` is the fused pair and the new
bond `k` has one sector for each charge that keeps a state. The charge of a new
bond state is the fused charge, the group's sum of the two charges. The cut
tables are keyed by `QNum` and iterate in the library's order.

| Rule | States kept |
| --- | --- |
| `global` | the leading `D` Gram eigenvalues whatever their charge; `clusters` resolves a tie at the boundary |
| `conjugate_pairs` | the leading eigenvalues with the k-th states of a charge and its dual kept together, at most `D` |
| `allowed` | either rule, restricted to the charges for which this function of the charge returns true; empty admits every charge |
| `sector_counts` | explicit `D_q`, keyed by `QNum`, and nothing else: neither rule, no `D`, no `clusters`, no `gap_window` and no `allowed` applies to them; a sector with fewer states keeps all of them, and only a positive `relative_cutoff` keeps fewer; a schedule gives them per move; a key of another symmetry is refused |

The global rule resolves a tie at the boundary with `cut_rule::clusters`, a
`linalg::ClusterMode`, by the
[cluster rule of the truncated SVD](../tensor/operations.md#svd-truncation-and-degenerate-clusters):
eigenvalues within a relative `epsilon^(3/8)` (`1.3e-6` in fp64) or 32 epsilon of
the largest eigenvalue from the one at the cut belong to its cluster.

| `clusters` | Effect on a cut that falls inside a cluster |
| --- | --- |
| `Keep` (default) | the whole cluster is kept, so the bond can exceed `D` |
| `Drop` | the whole cluster is dropped; a cut that then keeps no state is an error |
| `Split` | the first `D` states are kept, in descending order, exactly equal values by the library's order of charges |

`cut_rule::gap_window`, zero by default, lets the global rule
[move the cut to a wide gap](../tensor/operations.md#moving-the-cut-to-a-wide-gap):
up to that fraction of `D` above `D` with `Keep` and below it with `Drop`. It has
no effect with `Split` or with the pairs rule. The later gaps matter, so
`gram_cut::selected_eigh` then computes the full spectrum.

Under `Split`, of exactly equal values in two charges the one whose charge comes
first is kept: `+q` before `-q` for U(1), and `0, 1, 3, 2` for Z(4). Values that
are equal in exact arithmetic and differ by rounding are ordered by that
difference, so a `Split` cut can differ between machines.

The pairs rule locks a charge to its dual: a unit is one eigenvalue of a
self-dual charge (cost 1) or the k-th eigenvalues of a charge and its dual
together (cost 2), so `D_q` is the same for a charge and its dual. In Z(N) that
is `D_k = D_{N-k}`, and of the integer residues the self-dual ones are `0` and,
for even N, `N / 2`; in Z(2) the label 1 is self-dual and counts singly. A charge
whose dual is absent from the spectrum keeps no states. Units within a relative
`1e-9` of each other form a cluster that is taken whole or not at all, so the
bond may hold fewer than `D` states.

Tested in `tests/models/check_clock_potts_hotrg_output.py`: for Potts `q = 3`
at `T = 0.0001`, where the three charges are degenerate, the pairs rule with
`--bond=1` exits non-zero because it keeps no state, and with `--bond=3` it
succeeds. The global rule with `--bond=1` keeps one state of each charge at the
first cut by default, one state in every cut with `--clusters=split`, and exits
non-zero with `--clusters=drop`.

Z(2) and charge-conjugation-symmetric data cannot show a wrong conjugation or
leg order. The convention tests therefore run at `N >= 3` with input that
breaks charge conjugation: explicit counts `{0: 3, 1: 3, 2: 2}`. A step along y
alone with these counts leaves ring sectors `k` and `N - k` equal, because
charge conjugation combined with the left-right reflection maps the tensor to
itself. The ring-sector test therefore uses the y step followed by the x step.

## Normalization

Every tensor is divided by its Frobenius norm initially and after each half
step, and the logarithm of the removed factor is accumulated. `ln Z / N`
carries that accumulation with the vertex `log_prefactor`, so it does not
depend on the normalization. The ring levels are ratios of eigenvalues of one
tensor, so a common factor cancels in `X = (m / 2 pi) ln |λ_0 / λ|`.

## Without symmetry

The engine takes a tensor without symmetry as one block of the neutral charge of
`Symmetry::trivial()`. `with_empty_symmetry` in `empty_symmetry.hpp` makes that
block tensor from a dense tensor `t` in the layout `[u, l, r, d]`:

```cpp
auto const vertex = with_empty_symmetry(clock_model::spin_vertex(q, K, h));
auto const magnetization =
    with_empty_symmetry(clock_model::spin_magnetization(q, K, h), uni20::precision_of(K));
```

The first form takes a vertex, a `scaled_tensor`, and returns a `scaled_vertex`
whose log prefactor is its `log_scale`. The second takes a tensor, for example
an impurity, and the working precision. The elements are
`block[l,d,u,r] = t[u,l,r,d]`. Each leg has one sector of the neutral charge, of
the dimension of that leg of `t`, labelled `"y"` for `u` and `d` and `"x"` for
`l` and `r`. `u` and `d` must have the same dimension, and so must `l` and `r`;
otherwise it throws `std::invalid_argument`. A leg of dimension zero is refused
by `BlockSpace`, with the same exception.

The caller chooses the basis by the dense tensor it passes. No leg is mirrored,
so a truncated flow of a tensor that is not left-right symmetric may keep other
states than the [dense engine](dense_hotrg.md), whose isometry comes from the
other pair of legs. The dense spin-basis tensors of the clock and Potts modules
are symmetric in their four legs.

## Update in pieces

By default `apply_isometry` forms both halves of the update,
`(W† lower) (upper W)`. With one sector of dimension `D`, each half has
`D⁵` elements. Set `cut_rule::update_piece_size`, or pass a positive
`--update-piece-size` to the XY or clock and Potts block program, to
compute `W† (lower (upper W))` in
[pieces of the new right bond](../symmetry/block_tensor.md#contraction-in-pieces).
Both intermediates now contain that bond. For a piece of `n` states, each
has `n D⁴` elements in the same one-sector example. The coarse tensor
still has `D⁴` elements, and all its pieces are collected before joining.

The two sites are put in contraction order once per update. Each piece
of `W` gives a first intermediate with axes `[ū, l1, k1, r̄2, s̄]`.
The last two axes meet the first two of the lower site, ordered
`[r̄2, s̄, l2, d]`. For each matching block pair the middle contraction
can use one matrix product with `(ū, l1, k1)` as rows and `(l2, d)` as
columns. This avoids packing the lower block repeatedly for different
values of `u` and `k1`. The last contraction applies `W†` to `l1` and `l2`.

The choice applies to both axes and to replay, including impurities.
It leaves the Gram, cut and ring calculations unchanged. Reordering the
products can change rounding. Smaller pieces require more contractions
and, on CUDA, more kernel launches.

## Step observer, saved steps and replay

A `step_result<R, Storage>` holds the coarse tensor `tensor`, the isometry
`W : (r1, r2) <- (k)` of [the cut](#the-cut), the cut record and the
optional `update_piece_size`. For `step_y(t, rule)`, `tensor` is
`apply_isometry(t, t, isometry, rule.update_piece_size)`. An x step
exchanges the axes before the y step and exchanges them back on the coarse
tensor. The isometry stays in the exchanged frame. A step does not normalize.

`flow` takes an optional last argument, a step observer. It is called as
`on_step(along, step, norm)` after each half step has been normalized, with
`along` of type `axis`, `step` a `step_result<R, Storage> const&` and `norm` the
Frobenius norm that `step.tensor` was divided by. Each round calls it for y, then
for x, and then calls the round observer `observe(record, t)`. The flow keeps no
isometry: the record holds none, and each one is released when `on_step` returns.
The numbers of the flow do not depend on whether there is a step observer. The
`seconds` of a round include the time spent in `on_step`.

`abelian_hotrg_replay.hpp` uses these to carry impurity tensors beside the pure
tensor. An impurity is the block of sites with one of its sites replaced. It is
neutral: it has the symmetry and the four spaces of the vertex, their leg labels
included, so it carries no charge. With the symmetry kept the order parameter
carries a charge, so its expectation value is zero, and of the quantities of the
clock and Potts models only the energy is carried, with
[`block_energy`](#energy). The magnetization comes from a flow without symmetry
(`Symmetry::trivial()`), in which the vertex in a field is one charge block and
the magnetization impurity is another.

The model modules do not build these two block tensors.
[`with_empty_symmetry`](#without-symmetry) makes them from the dense forms
`spin_vertex(q, K, h)` and `spin_magnetization(q, K, h)`.

A `saved_step<R, Storage>{along, isometry, norm, update_piece_size}` holds what a replay needs of a
half step, and `step_saver<R, Storage>{&steps}` is a step observer that appends
one to a list, which must outlive the flow. A `carried<R, Storage>` holds the
`pure` tensor, the `impurities` and `initial_norm`. Four functions act on it:

- `start(unit, impurities)` divides the vertex and every impurity by the
  Frobenius norm of the vertex, as `flow` normalizes its input. An impurity is
  given with the prefactor of the vertex taken out, the same factor
  `exp(unit.log_prefactor)`; one with another prefactor gives an expectation
  value that is off by the ratio of the two, and `start` cannot see it. `start`
  throws `std::invalid_argument` if that norm is not positive and finite, or if
  an impurity differs from the vertex in symmetry or in one of its spaces.
- `advance(state, step)` applies one saved step. It throws
  `std::invalid_argument` if the norm of the step is not positive and finite, and
  the contraction of the library throws it for an isometry that does not fit the
  tensors in symmetry or spaces. A call that throws leaves the state as it was.
- `replay(unit, steps, impurities)` is `start` followed by `advance` over the
  steps in order, and throws as they do.
- `expectation(state, which)` is
  `torus_trace(impurities[which]) / torus_trace(pure)`. It throws
  `std::invalid_argument` if there is no impurity `which`, if the pure trace is
  not finite or is smaller in modulus than the smallest normal number of the
  element type, or if the quotient is not finite. `mpreal` has no smallest normal
  number, so there only a pure trace of zero is refused as too small.

Take two sites joined along the axis of the step, `X` above `Y` in a y step and
`X` to the right of `Y` in an x step. With `E = exchange_axes`, `W` the isometry
and `n` the optional piece size from the saved step, `advance` computes

```text
A(X, Y) = apply_isometry(X, Y, W, n)                for a y step
A(X, Y) = E( apply_isometry(E(X), E(Y), W, n) )     for an x step

S_i <- ( A(S_i, T) + A(T, S_i) ) / (2 norm)      every impurity, with T before the step
T   <-   A(T, T) / norm
```

A half step doubles the block of sites, and the replaced site lies in either
half with equal weight, so the carried impurity is the average over the position
of the replaced site in the block of sites. The sum over the positions is this
average times the number of sites. Each half step costs one `apply_isometry` for
the pure tensor and two for each impurity, with no Gram and no factorization.
The replay is for host tensors.

The saved norm is used, not recomputed, and the tensors are divided by it as the
flow divides its own. On the machine and build that saved the steps, this
rebuilds the tensor of the flow to rounding. With steps saved on another machine
or by a flow on a device, the scale of the pure tensor drifts from that of the
flow by a rounding difference that doubles at every half step. Expectation values
are ratios and do not see it, until the scale leaves the range of the element
type; `expectation` then throws. The step observer of a flow on a device has to
copy each isometry to the host with `uni20::to_host` before it saves the step,
which `step_saver` does not do.

The impurities can be advanced after the flow, from the saved steps:

```cpp
auto const vertex = clock_model::block_vertex<R>(q, K);
auto const energy = clock_model::block_energy<R>(q, K);

std::vector<saved_step<R>> steps;
auto t = vertex.tensor;
auto const record = flow(t, vertex.log_prefactor, schedule, rounds, nullptr, step_saver<R>{&steps});
R const u = expectation(replay(vertex, steps, {energy}), 0);
```

They can also be advanced in step with the flow, which keeps no list of steps.
With the same `vertex` and `energy`:

```cpp
auto state = start(vertex, {energy});
auto t = vertex.tensor;
auto const record = flow(t, vertex.log_prefactor, schedule, rounds, nullptr,
                         [&](axis along, auto const& step, R const& norm) {
                           advance(state, {along, step.isometry, norm, step.update_piece_size});
                         });
R const u = expectation(state, 0);
```

## Readers and the twist

`ring_levels` diagonalizes every charge sector of the one-tensor ring whole, so
each level comes with its multiplicity. `block_ring_levels` reads the leading
levels of the rings of two and three tensors per charge by restarted Arnoldi,
either at every ring momentum or at zero ring momentum only.
`ring_spectrum` keeps the solver's `converged` flags and relative `residuals`
in the same descending modulus order as the returned `eigenvalues`. Each
bound is divided by the largest modulus in the sector. A zero bound gives
zero. A nonzero bound at zero scale has no ratio. The clock and Potts
reader also uses this result for a dense ring, with empty residuals and
true flags.

The flag records the [solver's Ritz test](../krylov/algorithms.md) for that
level, using the ring tolerance (by default `epsilon^(3/4)`). It can differ
from a test against the sector maximum. The dense reference checks use
`all_converged()` and `max_residual()` and compare at 8 times the stopping
tolerance, rounded up to a power of two times epsilon (`2^16 epsilon` in fp64). The
engine's default basis of 8 vectors suits the two leading levels of a sector.
The example reads `--levels` levels with the solver's default basis,
`max(20, 6 L + 8)`, since a basis of 8 can stop on closely spaced third and
fourth levels before they converge.

A twist puts a sign on the closing bond, one per charge. The caller gives it as a
`charge_sign`, a function of the charge that is true where the sign is -1; an
empty one is the periodic ring. A sign that multiplies as the charges add is a
symmetry of every charge-conserving tensor. The engine asks for no more than what
its ring code relies on:

1. The neutral charge is not flipped.
2. On every stored block of `T : (l, d) <- (u, r)` the signs obey
   `s(l) s(d) = s(u) s(r)`.
3. On a ring of `m` tensors read in the sector of charge `c`, every choice of
   `m` vertical charges that add up to `c` has the product of signs `s(c)`.

`twisted` and `ring_levels` check rules 1 and 2, and `block_ring_levels` all
three; a sign that breaks one is refused with `std::invalid_argument`.
`ring_translate` and `ring_project` check nothing: the rules are their
precondition, and `ring_project` also needs a total charge that the sign does not
flip. At zero ring momentum, a sector whose charge the sign flips has no levels,
and `block_ring_levels` refuses that request.

The sign `(-1)^q` of U(1), or `(-1)^k` of Z(N) at even N, is the rotation by pi.
It is the only sign the programs and their checks use. They take it from
`charge_group::twist_sign()`, which refuses odd N with `std::invalid_argument`
before the engine is asked.

## Checks

`clock_potts_hotrg_example --check` runs the following in fp64, one row per
item in the `checks` table, and exits non-zero if any row fails. The
bounds are the ones of `tests/models/test_zn_hotrg.cpp` and
`tests/models/test_model_vertices.cpp`, which run the same
comparisons in `fp32`, `fp64` and, with MPLAPACK, `fp128`, except the
executable's ring reader, the sanity ranges, the rows of the run without
symmetry and the rows of the block replay, whose bounds are the checks' own.
The Onsager comparison runs in `fp64` and `fp128` only, and the replay of a pairs
flow from its counts is tested in `test_u1_hotrg.cpp`, on the XY vertex.

| Against | Rows |
| --- | --- |
| definitions | the dense form of the block vertex against `charge_vertex` at `(clock, 3)` and `(potts, 4)`; the Gram against the four-tensor loop; the untruncated y step against the 1 x 2 torus and the untruncated round against the 2 x 2 torus; the rings of two and three tensors against dense sectors at Z(3) (charge-conjugation-breaking input, sectors 1 and 2 also confirmed to differ by more than twice the bound) and, at zero momentum, at Z(4); the executable's ring reader at its default `--levels` and `--krylov-dimension`, 4 zero-momentum levels per charge of the ring of two tensors against dense sectors on closely spaced levels (clock `q = 5`, `T = 0.90592`, global rule with `clusters = Split`, bond 16, 3 rounds); the twist refused at Z(3) and equal to the reference at Z(4) |
| cut rules | pairs keeps `D_1 = D_2` at `q = 3`; global with `clusters = Split` keeps exactly `D`; explicit counts are kept as given; the counts of a pairs flow replayed reproduce its `ln Z / N` to `1e-14` |
| exact results | the enumerated 2 x 2 torus at `(clock, 3)` and `(clock, 4)`; Onsager at `q = 2`, bond 8, 12 rounds, to `1e-5` at `K = 0.40` and `5e-5` at `K_c`; the 4-state clock as two Ising copies; the 3-state clock at `K` as Potts at `3K / 2`, minus `K` |
| block replay | the energy of the Ising model, carried on the isometries of a block flow, against Onsager's closed form at `K = 0.40` and `K = 0.50` |
| without symmetry | the rows of the table below: the energy and the magnetization against exact Ising results, and the 2 x 2 torus in a field against enumeration |
| sanity ranges | 3-state Potts at `K_c`, bond 24, 5 rounds, ring of two tensors: `x_sigma` from charges 1 and 2 in `[0.12, 0.15]` around the exact 2/15, and `x_epsilon` from the second charge-0 level in `[0.7, 0.9]` around 4/5 |

The two scaling-dimension rows are sanity ranges, not gates. They show that the
ring readers and the charge labels produce the right levels at a moderate bond;
the finite-bond error is the distance to the exact values.

The rows of the run without symmetry call `measured_run` in fp64 with tied
clusters kept. The measured values are absolute differences, on macOS arm64; the
last row also covers Linux x86-64:

| Row | Parameters | Measured | Bound |
| --- | --- | --- | --- |
| Onsager's closed form of `u` against `-d(ln Z / N)/dK`, a central difference of `onsager_lnz` with step `1e-4` | `K = 0.40`; `K = 0.50` | `8.1e-8`; `7.0e-8` | `1e-6` |
| `u` against that closed form | clock `q = 2`, `h = 0`, bond 8, 12 rounds, `K = 0.40`; `K = 0.50` | `4.1e-4`; `6.7e-4` | `2e-3` |
| `m` against Yang's spontaneous magnetization | clock `q = 2`, `K = 0.50`, `h = 1e-4`, bond 8, 12 rounds | `2.2e-4` | `1e-3` |
| `ln Z / N`, `m` and `u` against the enumerated 2 x 2 torus | clock `q = 3`, `K = 0.75`, `h = 0.2`; Potts `q = 3`, `K = 1`, `h = -0.2`; bond 9, 1 round | at most `2.0`, `1.25` and `3.0` epsilon | `128` epsilon |

The closed forms are those of the infinite lattice, for `E / J = - sum s s'`:

```text
k = 2 sinh(2K) / cosh(2K)^2,   K1(k) = pi / (2 AGM(1, sqrt((1 - k)(1 + k))))
u(K) = - coth(2K) [ 1 + (2 / pi) (2 tanh(2K)^2 - 1) K1(k) ]
m(K) = (1 - sinh(2K)^-4)^(1/8)    for K above the critical coupling
```

The first row measures the error of the central difference. The next two measure
the truncation at bond 8: both values are settled by round 9. The last is not
truncated, and its differences are rounding errors.

The two rows of the block replay run the clock model at `q = 2` with the pairs
rule at bond 8 for 12 rounds, replay the saved steps with `block_energy` and
compare with the same closed form of `u`. On macOS arm64 the differences are
`4.1e-4` at `K = 0.40` and `6.7e-4` at `K = 0.50`, and the bound is `2e-3`. The
run without symmetry has the same errors at these points: this error is the
truncation at bond 8.

The tests of the shared engine and of the programs' cut options are GoogleTest
suites of `uni20_models_tests`; the typed suites run each test once per
precision.

| File | Suite | Tests | Covers |
| --- | --- | --- | --- |
| `test_zn_hotrg.cpp` | `HotrgChargeGroup` | 6 | the charge group of `charge_labels.hpp`, its adapters to charges and what it refuses |
| `test_zn_hotrg.cpp` | `ZnHotrgCuts` | 10 | the cut rules on given spectra |
| `test_zn_hotrg.cpp` | `ClockPottsVertex` | 1 | the example's temperature argument |
| `test_zn_hotrg.cpp` | `ClockPottsRun` | 2 | each round of `measured_run` equals the replay of its saved steps, without symmetry and with Z(3); the example's ring reader on parallel block storage |
| `test_model_vertices.cpp` | `ModelVertices` | 32 | the clock and Potts modules: their three forms, critical couplings and refusals; the charge vertex as the product of its weights and the bond weights as their Fourier sums; the forms in a field, the magnetization and energy impurities, the block energy impurity, and their refusals; one round in both bases against the exact torus |
| `test_abelian_hotrg_pieces.cpp` | `HotrgPieces` | 4 | values and stored keys for trivial, Z(3) and U(1) symmetry, unequal leg dimensions, missing blocks, empty input and the size of both intermediates |
| `test_abelian_hotrg_replay.cpp` | `AbelianHotrgReplay` | 17 | the step observer and the isometry of a step; saved steps and replay: the tensor of the flow rebuilt, impurities carried in step or later, the average over the two places, parallel block storage, refusals; exact tori at zero field and in a field, the derivative with the isometries held fixed in both, the spin and charge bases in a field, stored flows in a field without symmetry |
| `test_zn_hotrg.cpp` | `ZnHotrg` | 12 | steps, flow, rings and twist at Z(N) |
| `test_zn_hotrg.cpp` | `ZnHotrgOnsager` | 1 | the q = 2 flow against Onsager |
| `test_u1_hotrg.cpp` | `U1Hotrg`, `U1HotrgNormalization`, `U1HotrgGramCut` | 14, 1, 1 | the engine on the XY vertex of `xy_model.hpp` |
| `test_abelian_hotrg_labels.cpp` | `AbelianHotrgLabels` | 19 | no symmetry, parity and a product of factors; `with_empty_symmetry`: every element kept, legs that do not match refused, a stored flow, the same `ln Z / N`, `m` and `u` in the spin and charge bases; the order of exactly equal values; conjugate pairs on a product with a U(1) factor and on half-integer charges; charges of another symmetry and signs that are no symmetry, refused; the three rules of a twist; 14 typed tests, and 5 in fp64 only |
| `test_abelian_hotrg_wide.cpp` | `AbelianHotrgPrecision` | 1 | a flow refuses a prefactor of another precision and leaves its tensor as it was; in a build with the MPLAPACK kernels of `mpreal` |
| `test_abelian_hotrg_wide.cpp` | `AbelianHotrgWide` | 9 | the types of `cut_scalar`; the block flow against the dense flow with each Gram factorization; the replay and `measured_run` against the exact 2 x 2 torus in a field; parallel block storage; the one-tensor ring against the trace; `scaling_dimension` and `expectation` at the working precision, with the refusals of `expectation`; the rings of two and three tensors refused where Arnoldi does not run; 9 typed tests, in fp64 and, with the MPLAPACK kernels, in fp80 and in mpreal at 128 and 256 bits |
| `test_cut_options.cpp` | `CutOptions` | 7 | `cut_options.hpp`: counts files of integer charges and of residues, what they refuse, the text written for a move, and the cut schedule of the options |

In a build with cuBLAS and cuTENSOR, `uni20_abelian_hotrg_cuda_tests` compares the
engine on a device with the host: `XyHotrgCuda` on the XY vertex, and `ZnHotrgCuda`
on the 3-state Potts and 4-state clock models near their critical points, at a bond
where no cut falls inside a multiplet. The latter also checks an update in
pieces against the full host update using the same isometry.
`tests/models/check_hotrg_cuda.py` compares
the records that the two programs write with `--execution=cpu` and
`--execution=cuda`. The script, and the unit tests of whole flows, also need
cuSOLVER.

### What the carried magnetization is

The carried magnetization is an expectation value on the block. It corresponds
to the derivative of `ln Z / N` with respect to the field with the isometries
held fixed: that derivative is `K m` for the clock model and
`K ((q - 1) m + 1) / q` for the Potts model. The isometries of a truncated run
also move with the field, so the derivative of the run's own `ln Z / N` is not
the same number. The difference is a truncation effect. It is recorded here for
two cases, both runs without symmetry, and no check bounds it. The derivative
is the central difference of `lnz_per_site` between two runs at `h - 1e-4` and
`h + 1e-4`; all values are those of the last round, in fp64. A block flow with
Z(q) kept carries no magnetization
([replay](#step-observer-saved-steps-and-replay)).

| Case | `K m` | `d(ln Z / N)/dh` | Difference |
| --- | --- | --- | --- |
| clock `q = 3`, `T = 1.25`, `h = 0.2`, bond 4, 3 rounds | `0.7752595` | `0.7778237` | `-2.6e-3` |
| clock `q = 2`, `T = 2`, `h = 0.1`, bond 4, 4 rounds | `0.4674508` | `0.4677138` | `-2.6e-4` |

## Cross-check against `cytnx_rg`

The example was compared with the Z(q) HOTRG of `cytnx_rg` (HOTRG_analytical
`bfacba92`, Cytnx `1.1.2+lab.5.g880b9a1`, on a Linux x86-64 node) on 18 cases:
the 2-state clock at `T_c` and `0.9 T_c`; the 3-state clock and Potts models
at `T_c`; the 4-state clock and Potts models at `T_c`; the 5-state Potts model
at `T_c`; and the 5-state clock model at `T = 0.90592` and `0.95212`. Each case
ran at `D = 16` and `D = 30` for 5 rounds. The Uni20 side ran in fp64 on macOS
arm64 with the example's default ring reader, with `--temperature` set to the
`repr` of the `cytnx_rg` temperature, so both sides start from the same
`K = 1 / T`.

| Run | Result |
| --- | --- |
| `cytnx_rg`'s `D_q` replayed with `--counts`, labels `k -> k` | 16 cases: the same `D_q` at every move; `ln Z / N` within `8.4e-16` relative; discarded weights within `9.6e-16`; ring levels of one, two and three tensors within `3.3e-14` of the leading level |
| the same, 2 cases | clock `q = 4` and Potts `q = 5` at `D = 16` agree exactly until a replayed `D_k` cuts an exactly degenerate pair inside one sector; from there `ln Z / N` differs by up to `6.7e-5` relative |
| `--rule=global --clusters=split` at the same `D`, which keeps exactly `D` states | 13 cases have the same `D_q` as `cytnx_rg` at every move and agree as the replay does; in 5 the cut first falls inside an exact tie (gap at most `5.1e-15` relative). In 4 of those the two codes keep the tied state in different charges; in the 5-state clock model at `T = 0.90592` and `D = 30`, `cytnx_rg` keeps both tied states, 31 in all |
| `--rule=global` with the default `--clusters=keep` | 12 cases have the same `D_q` as `cytnx_rg` at every move, the 31-state move among them; in 6 a tied cluster straddles the cut and is kept whole, so the bond exceeds `D`: 17, 17 and 19 states in three clock cases at `D = 16`, 31 and 32 at `D = 30`, and 25 in the 5-state Potts model at `D = 16` |

Which vectors of an exactly degenerate group a cut keeps depends on the basis
each code works in, so a tie at the cut ends the agreement of a replay and of
a `split` cut. The default keeps the tied cluster whole: its result does not
depend on that choice, and the bond can exceed `D`. The levels are compared as
distinct values: the Arnoldi reader of
`block_ring_levels` starts from one vector and can list an exactly degenerate
level once, where the dense reader of `cytnx_rg` lists it twice.

Charge labels: one round of the 3-state clock model at `D = 8` with the counts
`{0: 3, 1: 3, 2: 2}` forced on both moves, with both sides on macOS arm64, gives
the same `ln Z / N` whichever of `k` and `3 - k` the replay assigns on either
move, because the clock and Potts vertices are symmetric under charge
conjugation and the mirror reflections. The one-tensor ring fixes the map of the
x move: its sectors 1 and 2 differ by `1.4e-3` relative, and they match
`cytnx_rg` sector by sector (to `6e-16`) only under `k -> k`. The map of the y
move leaves every observable of these vertices unchanged.
