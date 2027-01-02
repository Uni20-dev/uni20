# Abelian TRG

`examples/models/abelian_trg.hpp` is a tensor renormalization group (Levin and
Nave, Phys. Rev. Lett. 99, 120601 (2007)) on block tensors, in the namespace
`uni20::examples::abelian_trg`. It uses the site tensor and the cut rules of the
[Abelian HOTRG](abelian_hotrg.md). The dense counterpart is
[Dense TRG](dense_trg.md). No program uses the engine yet.

## Scope

The symmetries are those of the HOTRG engine: the bosonic Abelian symmetries of
the library, none included. The site tensor is the HOTRG's `site_tensor`
`T : (l, d) <- (u, r)`,
[described there](abelian_hotrg.md#the-site-tensor-and-its-mirror), and the
model modules give it as they do for the HOTRG. The steps and the flow take
the HOTRG's [element types](abelian_hotrg.md#element-types)
(`abelian_hotrg::cut_scalar`): `fp32` and `fp64`, and with the MPLAPACK kernels
`fp80`, `fp128` and `mpreal`.

The header includes `abelian_hotrg.hpp`. It has the two cuts, the step, the step
back and the flow. It has no ring reader and no replay of its own.

## The step

A step acts on the two sublattices `A` and `B` of a checkerboard; in a flow
they are the same tensor. It cuts each along a diagonal:

```text
main cut of A    X : (Dual<u>, l) <- (r, Dual<d>)  =  S1 S2
                     S1 : (Dual<u>, l) <- (n)          S2 : (n) <- (r, Dual<d>)
anti cut of B    T : (l, d) <- (u, r)              =  S4 S3
                     S4 : (l, d) <- (m)                S3 : (m) <- (u, r)
```

`X` is `T` with `d` bent up and `u` bent down. The charges of the new bonds are
`n = q_l - q_u = q_r - q_d` and `m = q_l + q_d = q_u + q_r`. Each cut is one
block SVD with one selection over all charges, and both of its pieces carry the
square roots of the kept singular values.

The four pieces around a plaquette make the coarse tensor
`T' : (l', d') <- (u', r')`:

```text
      \                     /
       l'                 u'
         \               /
          S2 ---- a ---- S4
          |               |
          b               c
          |               |
          S3 ---- e ---- S1
         /               \
       d'                 r'
      /                     \

a = A.r - B.l    b = A.d - B.u    c = B.d - A.u    e = B.r - A.l
```

`S2` is the piece of the `A` at the north west of the plaquette, `S4` of the `B`
at the north east, `S3` of the `B` at the south west and `S1` of the `A` at the
south east. `glue(s1, s2, s3, s4)` takes the four pieces in the order of
`dense_trg::glue`; they need not come from a cut, and a wrong order does not
compile. It makes three contractions, with no leg crossing another: `S2` with
`S4` over `a`, `S3` with `S1` over `e`, and the two halves over `b` and `c`.

`T'` is a `site_tensor` again. `l'` and `r'` are on the space of `n`, `u'` and
`d'` on that of `m`, and the frame is turned by 45 degrees clockwise.

```cpp
step(ta, tb, main_rule, anti_rule);    // ta on the sites of A, tb on those of B
step(t, main_rule, anti_rule);         // step(t, t, main_rule, anti_rule)
step_back(t, main_rule, anti_rule);    // the mirror image of step(t, ...)
```

Each returns a `step_result<R, Storage>`: the coarse `tensor`, and `main` and
`anti`, the two cuts. A cut is a `split_result` with the pieces `out` and `in`
(`S1` and `S2`, or `S4` and `S3`), the diagonal `singular_values`, which stay on
the host for every storage, and the record `cut`. The new bonds are labelled
`"main"` and `"anti"`. In `step` the main cut makes the horizontal bond and the
anti cut the vertical one. A step does not normalize.

`step` throws `std::invalid_argument` if `A.r` and `B.l`, `A.d` and `B.u`, `B.d`
and `A.u`, or `B.r` and `A.l` differ as spaces, if the two tensors differ in
precision, if a rule's `method` is not `svd`, if a key of its `sector_counts` is
not a charge of the tensors' symmetry, or if a rule keeps no state.

## The second step

`step_back(t, ...)` exchanges the axes of `t` with
`abelian_hotrg::exchange_axes`, takes a step, and exchanges the axes of the
coarse tensor back. This is the mirror image of the step: it turns the frame by
45 degrees counterclockwise. A step and a step back, one round, therefore leave
the frame as it was.

Two clockwise steps would leave the frame a quarter turn away, as in the
[dense engine](dense_trg.md#scales-and-lattice-geometry). Turning a block tensor
back would exchange inputs with outputs. Exchanging the axes keeps inputs as
inputs and outputs as outputs, so no leg is bent and no charge changes sign.

`main` and `anti` of `step_back` are the cuts and pieces of the exchanged tensor,
not of `t`. So `main_rule` chooses the states of the *vertical* bond of the
result and `anti_rule` those of the horizontal one. The messages of its refusals
name the legs of the exchanged tensor.

## The cut

The rule is the HOTRG's [`cut_rule`](abelian_hotrg.md#the-cut), and `kind`,
`total`, `allowed`, `sector_counts`, `tie`, `clusters` and `gap_window` mean
what they mean there. TRG uses the rule differently in four respects.

- The rule sees the singular values of the cut. The HOTRG's sees their squares,
  the eigenvalues of a Gram matrix. `tie`, the tolerance of `clusters` and the
  wide-gap test of `gap_window` act on these values, so the same setting can
  choose another cut here than there.
- `relative_cutoff` is a fraction of the largest singular value. The default is
  zero. The [dense engine](dense_trg.md#what-a-cut-keeps) measures its cutoff
  against the Frobenius norm.
- `method` must be `svd`, the default. There is no Gram matrix.
- TRG ignores `cut_rule::update_piece_size` because it has no HOTRG isometry update.

The first cut of a model tensor has a null space: two of the four singular
values of an Ising vertex are zero, and the SVD returns them at the order of
epsilon or, with some libraries, as exact zeros. Later cuts can have one too.
With a cutoff of zero a rule can keep the states that are not exactly zero, and
an explicit count is taken as written. A `relative_cutoff` above them removes them; the tests use 512 epsilon. It also
lowers an explicit count to the number of states above it.

With charge conjugation, `q` and `-q` have equal singular values. Both rules
keep them together: the global rule, with its default `clusters`, by keeping the
whole cluster, so the bond can exceed `total`; `conjugate_pairs` within `total`.
The library never joins values at or below 32 epsilon of the largest to a
cluster, so with a cutoff of zero the global rule can split a pair in the null
space.

A step does not enforce that equality. In a longer flow rounding errors can grow
until the values of `q` and `-q` differ by more than the tolerance of
`clusters`, epsilon^(3/8) or about `1e-6` in `fp64`. The global rule can then
keep different counts for them. `conjugate_pairs` keeps equal counts, but the
values can separate there too. `conjugate_asymmetry` shows the separation of the
values that both keep, and `kept` whether the counts differ. For the clock model
with `q = 5`, `K = 0.7`, 16 states and a cutoff of 512 epsilon in `fp64` on
macOS arm64 the asymmetry is below `1e-14` in the first four rounds, `5e-9` in
the fifth and `0.06` in the sixth, where the global rule first keeps different
counts.

| Field of `cut_record<R>` | Meaning |
| --- | --- |
| `spectrum` | singular values per charge, descending |
| `kept`, `bond()` | `D_q` of the new bond, and their sum |
| `squared_norm` | the sum of the squares of all singular values |
| `discarded` | the dropped fraction of `squared_norm` |
| `gap` | `(smallest kept - largest dropped) / smallest kept`; 1 if nothing is dropped, 0 if the smallest kept value is zero; can be negative |
| `conjugate_asymmetry` | as in the HOTRG: the largest relative mismatch between the `k`-th values of `q` and of its dual, over the `k` that both keep |

A negative `gap` means that a dropped value is larger than a kept one: the
counts are not those of the leading states. Explicit counts and `allowed` can
give this, and `conjugate_pairs` where the values of `q` and `-q` differ.

## The flow

```cpp
namespace trg = uni20::examples::abelian_trg;
auto vertex = uni20::examples::clock_model::block_vertex<double>(3, K);
uni20::examples::abelian_hotrg::cut_schedule const schedule{
    .rule = {.total = 24, .relative_cutoff = 512 * uni20::numeric_limits<double>::epsilon()}};
auto const record = trg::flow(vertex.tensor, vertex.log_prefactor, schedule, 8);
double const lnz = record.lnz.back(); // ln Z per site
```

`flow(t, log_prefactor, schedule, rounds, observe, on_step)` runs `step` and
`step_back` on a uniform lattice, in place. The last two arguments are optional.
`t` is divided by its Frobenius norm initially and after each step. After `r`
rounds it is upright and stands for `4^r` sites, a square of width `2^r`:

```text
t1 = step(t)          divide by its Frobenius norm n1
t  = step_back(t1)    divide by its Frobenius norm n2
weight /= 4;  sum += weight * (2 log n1 + log n2)
lnz = sum + weight * log(torus_trace(t))
```

`sum` starts at `log_prefactor` plus the logarithm of the norm of the input, and
`weight` at 1. A `cut_schedule` has four moves in each round: first main, first
anti, second main, second anti. One written for the HOTRG, with two, is accepted
and means something else. A cut without an entry is made by `schedule.rule`.
Moves beyond the run are not used, but their charges are checked.

The `flow_record<R>` has one entry per round in `log2_width`, `log_norm_first`,
`log_norm_second`, `cut_first` and `cut_second` (each with `main` and `anti`),
`lnz` and `seconds`, and the two numbers `initial_log_scale` and `unit_lnz`, the
latter `ln Z` per site of the input tensor alone.

**A trace that is not positive.** `torus_trace` of the coarse tensor is the
partition function of the block it stands for, up to truncation and a positive
factor, so it can be negative when weights are. The `lnz` of that round is then
NaN (minus infinity for a trace of exactly zero), and the flow goes on: the
norms, the cuts and later rounds do not depend on it. The same holds for
`unit_lnz` and the trace of the input. The
[dense flow](dense_trg.md#scales-and-lattice-geometry) throws instead.

**Observers.** `observe(record, t)` is called after each round with the record
and the normalized tensor. `on_step(which, step, norm)` is called after each
step has been normalized, with `half::first` and then `half::second`, before the
observer of the round. `step` is a `step_result<R, Storage> const&`, for the
second step with the cuts of the exchanged tensor, and `norm` is the norm it was
divided by. The pieces are released when `on_step` returns, or at once if there
is none. The numbers of the flow do not depend on it. The `seconds` of a round
include `on_step` and not `observe`.

**Errors.** `flow` throws `std::invalid_argument` if `rounds` is negative,
`log_prefactor` is not finite or has another precision than `t`, the method of
`schedule.rule` is not `svd`, opposite faces of `t` differ as spaces, a table of
sector counts has a key that is not a charge of the symmetry, a tensor has no
positive finite norm, or a cut keeps no state. A call refused for its arguments
or for the norm of the input leaves `t` as it was. A throw from a round, its
step observer included, leaves `t` normalized, as it stood after the last
completed round, or as the normalized input.

The [ring readers](abelian_hotrg.md#readers-and-the-twist) of the HOTRG take the
tensor after a round as it is.

**Device storage.** `step` and `flow` are templates over the block storage. For
device storage the main cut takes an owning copy of the regrouped `X`, because
the SVD reads column-major blocks, and the square roots of the singular values
are uploaded. `tests/symmetry/test_abelian_trg_cuda.cpp` compares a device with
the host in what the signs of singular vectors do not change: the tensor glued
from the host's pieces, the numbers and the product of the two pieces of each
cut, and `ln Z` and the cut records of a flow. It is built when the cuTENSOR,
cuBLAS and cuSOLVER backends are.

## Without symmetry

A tensor over `Symmetry::trivial()`, as
[`with_empty_symmetry`](abelian_hotrg.md#without-symmetry) makes it, is one
block of the neutral charge, and every operation above works on it. This runs
the block code; it does not call `dense_trg`.

The tests compare a flow with `dense_trg::flow`, one round with two dense steps,
on `ln Z / N` of each round and on the discarded weight of each step:

| Comparison | Cases (states, rounds) |
| --- | --- |
| no symmetry | Ising `K = 0.5`, `h = -0.1` (8, 8); clock `q = 3`, `K = 0.9`, `h = 0.2` (9, 6) |
| Z(q) blocks against the dense spin vertex | `q = 2`, `K = 0.4` (8, 6); `q = 3`, `K = 0.6` (9, 6); `q = 5`, `K = 0.7` (11, 4) |

The bound on the relative difference of `ln Z / N` is 32 epsilon in both. In
`mpreal` the same models run with (4, 3) at `q = 2`, (5, 3) at `q = 3` and
(7, 2) at `q = 5`.

## Checks

`tests/models/test_abelian_trg.cpp` runs in `fp32`, `fp64` and, with the
MPLAPACK kernels, in `fp80`, `fp128` and `mpreal` at 128 and 256 bits, over
Z(q), U(1) and no symmetry, not every test over each. In `mpreal` the
comparisons with the dense flow and the tensors without symmetry are smaller.

| Subject | What is checked |
| --- | --- |
| step | two different tensors keep the 2 x 2 chessboard torus, summed by loops; the spaces and labels of the new bonds; `step(t)` equals `step(t, t)` and `glue` of its pieces; refusals, two precisions among them |
| round | untruncated, the tori of 2 x 2, 2 x 4 and 4 x 2 sites, and the ring levels, **per charge**; `step_back` is the mirrored step; unequal bonds |
| cut | the record against its definition, with a negative gap, without charge conjugation and with unequal counts of `q` and `-q`; the pieces miss the tensor by the discarded weight; null-space states go with a cutoff; `q` and `-q` stay together under both rules |
| flow | the dense flow, as above; the small torus of clock and XY vertices; Onsager's free energy and the levels of critical Ising (`fp64` and `fp128`) |
| control | explicit counts replay a flow and reach their own cuts; observers see every step and change nothing; what is left after a throw, in the first round too; refusals; a negative trace costs one `lnz` |
| storage | a round in the parallel block storage gives the blocks and elements of the serial one; no test runs on several threads |
