# Dense HOTRG example

The example in [`examples/models/`](../../examples/models/) implements real,
square-lattice HOTRG with a one-site unit cell. One round contracts in the y
direction and then the x direction, targeting `D` states on each fused
leg. The Gram matrix, truncation methods, contraction geometry, and transfer-matrix
diagnostics are in `dense_hotrg.hpp`. The tensor types, the places, the timers
and the scaling dimensions are in `dense_tensors.hpp`, which the TRG and the
model modules use too.

The `svd` and cuTensorNet SVD cuts use
[cluster-aware truncation](../tensor/operations.md#svd-truncation-and-degenerate-clusters).
They keep the entire boundary cluster by default and reshape the isometry
to the actual retained rank. The other Gram solvers use a fixed prefix.
`--benchmark-gram-cut` requests `Split` for equal-rank projector comparisons
and timings. Use actual bond dimensions when estimating workspace.

For bitwise replay of `flow`, fix the execution device, Gram-cut driver,
contraction providers and truncation parameters. The randomized cuts derive a
sketch identity from the seed, round and direction. An exact `--gram-cut=svd`
removes sketch dependence. Either choice inherits the replay conditions of its
products and factorizations. [Bitwise reproducibility](../architecture/reproducibility.md)

## Scales and lattice geometry

A dense vertex comes from a model module, for example
`clock_model::charge_vertex(q, K)`. It is a `scaled_tensor<R>`, representing
`exp(log_scale) * tensor`. Here `K = J/T > 0`. The ferromagnetic bond weights
have `exp(K)` removed before their Fourier transform, so they use decaying
exponentials. The vertex carries `log_scale = 2*K`. This avoids constructing
large Boltzmann factors even at low temperature. The final physical logarithm
must still fit the selected scalar's exponent range.

`flow(unit, D, rounds)` normalizes the input before forming the first Gram
matrix. Subsequent steps normalize their coarse tensors and retain the removed
scales as `log_norm_y` and `log_norm_x`. For round `k`, starting at 1, the
per-site log partition function is

```text
sum = initial_log_scale + sum_j<=k 4^(-j) * (2*log_norm_y[j] + log_norm_x[j])
lnz[k] = sum + 4^(-k) * log(torus_trace(T[k]))
```

The input normalization is included in `initial_log_scale`; `unit_lnz` is the
one-site periodic result. Input and coarse periodic traces must be positive.
`T0` holds the latest normalized tensor, and an optional observer receives the
record and that tensor after each round.

`log2_width[k]` stores the exact integer exponent of the represented square's
width. No integer or floating-point lattice width, volume, or product of
normalizations is constructed. There is no 62-round limit. The inverse volume
is updated by division by four in `R`; contributions eventually round away or
underflow according to that scalar's precision and exponent range. This does
not terminate the tensor flow. It also does not establish convergence: the
bond dimension and truncation errors still matter.

`scaling_dimensions(eigenvalues, log2_columns, log2_rows)` uses only the
difference of the geometry exponents. Equal exponents cancel even for very
large represented squares. Near-degenerate eigenvalues use `log1p` to preserve
their small gap. Only positive eigenvalues larger than 64 working-precision
epsilons times the leading eigenvalue are reported.

## Step observer, saved steps and replay

`flow` takes an optional last argument, a step observer. It is called as
`on_step(along, step)`, with `along` of type `axis` and `step` a
`step_result<R, Place> const&`: the coarse tensor `step.T`, the isometry
`step.U` and the norm `step.norm` the tensor was divided by. Each round calls it
for y, then for x, and then calls the round observer `observe(record, T)`.
The arguments before it must be written out, here with their defaults:

```cpp
std::vector<saved_step<R>> steps;
auto const record = flow(unit, D, rounds, nullptr, cut_method::svd, {}, {}, step_saver<R>{&steps});
```

`dense_hotrg_replay.hpp` uses these calls to carry impurity tensors, blocks in
which one site has been replaced, beside the pure tensor. A
`saved_step<R>{along, U, norm}` holds what a replay needs of a half step, and
`step_saver<R>{&steps}` is a step observer that appends one to a list. A
`carried<R>` holds the pure tensor, the impurities and `initial_norm`. Four
functions act on it:

- `start(unit, impurities)` divides the vertex and every impurity by the largest
  modulus of the vertex, the normalization of `flow`;
- `advance(state, step)` applies one saved step;
- `replay(unit, steps, impurities)` is `start` followed by `advance` over the
  steps in order;
- `expectation(state, which)` is
  `torus_trace(impurities[which]) / torus_trace(pure)`.

With `A(X, Y) = apply_isometry(X, Y, U, axis::y)` for a y step and
`apply_isometry(exchange_axes(X), exchange_axes(Y), U, axis::x)` for an x step,
`advance` is

```text
S_i <- ( A(S_i, T) + A(T, S_i) ) scaled by R(1 / norm) / 2      every impurity, with T before the step
T   <- A(T, T) scaled by R(1 / norm)
```

The saved norm is used, not recomputed, so the replay rebuilds the pure tensor
of the flow. An impurity is the average over the sites of the block with one
site replaced; the sum over the sites is this times the number of sites.

The impurities can be advanced at the same time as the flow, by calling
`advance` for the two new steps inside the round observer, or later, by calling
`replay` after the flow. Each half step costs one update contraction for the
pure tensor and two for each impurity. The replay takes host tensors only. The
block engine has the same kind of replay, `abelian_hotrg_replay.hpp`; see
[Abelian HOTRG](abelian_hotrg.md#step-observer-saved-steps-and-replay).

## Selecting arithmetic

All model parameters, tensor elements, decomposition results, normalization
logs, and physical diagnostics use the selected real type. Wall-clock timings
use `double`. Runtime precision is carried through tensor allocations and
passed explicitly to SVD and eigensystem operations. No process-global MPFR
precision setting is needed.

| CLI selection | Working precision | Required decomposition provider |
| --- | --- | --- |
| `fp32` | native float | native LAPACK |
| `fp64` (default) | native double | native LAPACK |
| `fp80` | configured binary80 scalar | MPLAPACK binary80 |
| `fp128` | configured binary128 scalar | MPLAPACK binary128 |
| `mpreal --bits=N` | N binary digits (default 128) | MPLAPACK MPFR |

Unavailable choices are rejected. `--bits` is valid only with `mpreal`.
The [default Gram cut](https://github.com/Uni20-dev/uni20/pull/413) is
`selected-eigh` for `fp32`, `fp64` and `fp128`. It requests the leading
eigenpairs by index. For `fp80` and `mpreal` the default is `svd`.

`--gram-cut=svd|eigh|selected-eigh|jacobi-eigh|jacobi-svd|dc-eigh|dc-svd|rsvd|nystrom`
chooses how a step takes the leading vectors of the gram. `svd` and `eigh` work
at every precision. `selected-eigh`, `dc-eigh` and `dc-svd` need LAPACK drivers
that cover `fp32`, `fp64` and `fp128`, so `fp80` and `mpreal` reject them. The
two Jacobi methods use cuSOLVER and need `--execution=cuda`; the two `dc`
methods run only on the host. Enabling cuTensorNet adds the CUDA choices
`cutensornet-gesvd`, `cutensornet-gesvdj` and `cutensornet-gesvdp` to both
`--gram-cut` and the benchmark. Each uses the same Uni20 truncation policy.
The randomized `rsvd` and `nystrom` cuts support
`fp32` and `fp64` on both host and CUDA. On the host, they also support `fp80`,
`fp128` and `mpreal` (MPFR) when the corresponding MPLAPACK provider is enabled.
They accept `--seed`, `--oversampling` and
`--power-iterations`. HOTRG defaults to seed 1, eight extra columns and three
power steps. Both cuts report the gap from one extra approximate value when
truncating. `--benchmark-gram-cut` compares the methods (see
the [model examples](../../examples/models/)).
`--execution=cuda` runs the same step on CUDA tensors for `fp32` and `fp64`,
in a build with the CUDA, cuBLAS and cuSOLVER backends; the wider types are host
only. See the [model examples](../../examples/models/) for what the
device step does where a CUDA tensor has no counterpart of a host idiom.
Temperature is supplied as decimal `T/Tc` and parsed directly at the selected
precision. The critical coupling `log(1 + sqrt(2))/2` is evaluated at that same
precision; `--temperature=1` denotes criticality without a stored double `Tc`.

```bash
./build/examples/ising_hotrg_example --precision=fp128 --bond=8 --rounds=8
./build/examples/ising_hotrg_example --precision=mpreal --bits=256 --bond=4 --rounds=2
./build/examples/ising_hotrg_example --temperature=0.0001 --bond=4 --rounds=2
./build/examples/ising_hotrg_example --bond=1 --rounds=128
```

The contraction layouts lower to GEMM for every configured scalar. The
contraction API carries the operation precision into direct and looped GEMM
backends, so MPFR uses MPLAPACK for its contractions as well as its SVD and
eigensystems. Tests require these provider selections; reference-loop execution
cannot count as MPFR GEMM validation.

The isometry update processes up to eight values of the retained left
bond `k1` at a time. This index survives all three contractions, so each
batch fills its own part of the result. The update reuses two column-major
workspaces across batches.

1. Contract the upper tensor with the corresponding columns of the isometry
   to form `H1[u,r1,s,l2,k1]`.
2. For each `k1`, multiply H1 by the same lower tensor `T[s,l2,r2,d]`.
   The rows are `(u,r1)`, the columns `(r2,d)` and the inner index `(s,l2)`.
   Each matrix product spans the full inner dimension. A permuted output view
   puts `k1` last in storage, giving `H2[u,r1,r2,d,k1]`.
3. At fixed `(d,k1)`, the adjacent `(r1,r2)` axes of H2 contract directly
   with the full isometry. This batch writes the corresponding `k1` range
   of `[u,d,k1,k2]`. A final rank-four permutation puts the result in
   physical site order, including the axis exchange for an x step.

At uniform bond `D` each workspace holds `D^4 * min(D, 8)` elements.
For fp64 at `D = 48`, H1 and H2 occupy 324 MiB each. They coexist during
the middle product and no regrouped copy of H2 is needed. The lower tensor
stays in its original order, so its `[l,u,r,d]` permutation can be released
before the Gram cut.

The Onsager diagnostic uses bounded exponentials and midpoint quadrature in
the selected type. `--onsager-points=N` controls its discretization independently
of arithmetic precision. Increasing `--bits` alone does not make the default
400000-point quadrature a high-precision reference. HOTRG bond truncation,
quadrature discretization, and arithmetic rounding are separate error sources.

## Presentation

The executable routes its setup, checks, timing summary, help and errors through
the presentation/display layer. Flow rows use a typed data table and its live
terminal sink. Numerical columns retain the selected scalar type and precision;
unavailable levels and references are optional values. The `log2(width)` column
stores the exponent, so a value of 1100 denotes a width of `2^1100`.

Output follows `UNI20_GLYPHS`, `UNI20_CHARSET`, `UNI20_COLOR`, `NO_COLOR`, and
terminal width (`COLUMNS`). Narrow terminals use the presentation layer's
vertical layout when needed, keeping numerical tokens intact. The live table
does not retain a second copy of the flow history.

## Exact strip reference and validation

`ising_strip_reference.hpp` contains 100-significant-digit decimal strings for
strip widths 2 through 256 at exact reduced temperatures 1 and 6/5. Values are
parsed directly into the tested type. A table is selected only when its rational
temperature rounds to the same value as the input; nearby temperatures are not
snapped to criticality. Runs above the table's precision retain the reference
decimals as exact values for presentation, displaying at most their original
100 significant digits without additional binary-rounding digits. Computed
HOTRG values continue to use the selected working precision.

The data come from the canonical fixture in
[Exact_Solution commit 1361a14](https://github.com/ianmccul/Exact_Solution/blob/1361a14aa978908bee8f82ac8f50d9ad9e2f466d/tests/data/ising_reference_high_precision.json),
submitted in [upstream PR #1](https://github.com/pcchen/Exact_Solution/pull/1).
That fixture was checked at 140 and 180 decimal working digits before rounding
to 100 significant digits. The generated header records its source SHA256.
Regenerate or check it with:

```bash
python3 scripts/generate_hotrg_reference.py /path/to/Exact_Solution/tests/data/ising_reference_high_precision.json
python3 scripts/generate_hotrg_reference.py /path/to/Exact_Solution/tests/data/ising_reference_high_precision.json --check
```

`tests/models/test_dense_hotrg.cpp` uses the shared numerical precision cases
for fp32, fp64, and each configured wide provider, including MPFR at 128 and
256 bits. It checks independently enumerated torus partition functions,
untruncated width-2 and width-4 strip spectra, low-temperature ground-state
limits, normalization before a potentially overflowing Gram matrix, and
128-round flows carrying increments smaller than double precision. Large equal
geometry exponents and tiny spectral gaps are also checked. The strip error
bound accounts for eigenvalue conditioning through `epsilon * exp(2*pi*X)`.
These comparisons validate up to 256 bits, below the fixture's 100-digit limit.

`tests/models/test_dense_hotrg_replay.cpp` checks the step observer, the saved
steps and the replay at the same precisions: the replay rebuilds the flow's
tensor, and the carried magnetization and energy of the clock and Potts models
in a field equal the averages of enumerated tori. With the isometries held
fixed, the carried averages agree with the derivatives of a truncated
`ln Z / N`: `K <c>` in the field, with `c` what the field multiplies, and `-u`
in `K`.

The test report records the actual contraction/decomposition dispatch and
marks unavailable scalar providers and inapplicable complex arithmetic.
`ising_hotrg_example --check` retains the original double-precision definition,
enumeration, truncation, and GEMM-dispatch checks. CTest also exercises CLI
precision selection, low temperatures, and 1100 rounds without constructing
the represented lattice size.
