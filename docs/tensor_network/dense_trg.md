# Dense TRG example

The example in [`examples/models/`](../../examples/models/) implements the
tensor renormalization group of Levin and Nave (Phys. Rev. Lett. 99, 120601
(2007)) for a real, uniform square-lattice network with a one-site unit cell.
Site tensors are dense `Tensor<R, 4>` in the order `T[ym, xm, xp, yp]` of the
[dense HOTRG example](dense_hotrg.md), written `[u, l, r, d]` here.

| File | Contents |
| --- | --- |
| `dense_tensors.hpp` | the dense tensor types, the host and CUDA places, the timers, the trace on a torus, the transfer matrix and its scaling dimensions, Onsager's free energy |
| `dense_trg.hpp` | the cut, the plaquette, one step, the flow, the transfer-matrix reader |
| `dense_trg_reference.hpp` | the same quantities by loops over entries and over spin configurations |
| `ising_trg_output.hpp` | options and output destinations of the executable |
| `ising_trg_cli.cpp` | `main()`: `uni20::cli` options, run context, output session |
| `ising_trg_example.cpp` | `calculate()`: one flow of the Ising model and its tables |
| `ising_trg_checks.cpp` | `run_checks()`: the table behind `--check` |

The executable `ising_trg_example` needs `UNI20_BUILD_EXAMPLES=ON` and
`UNI20_BUILD_CLI=ON`. The unit tests in `tests/models/test_dense_trg.cpp` need
neither.

## One step

The sites are coloured like a chessboard. `split` cuts a site tensor in two
along a diagonal by a truncated SVD of the regrouped tensor, and
`linalg::scale_columns` then puts the square roots of the kept singular values
on the columns of `U` and on the rows of `V^T`:

```text
main cut, A sites:  T[(u, l); (r, d)] = U S V^T,  S1[u, l, m] = U sqrt(S),  S2[m, r, d] = sqrt(S) V^T
anti cut, B sites:  T[(u, r); (l, d)] = U S V^T,  S3[u, r, m] = U sqrt(S),  S4[m, l, d] = sqrt(S) V^T
```

`glue` contracts the four pieces that meet around a plaquette into the new site
tensor:

```text
T'[u', l', r', d'] = sum_{a, b, c, e} S2[l', a, b] S4[u', a, c] S1[c, e, r'] S3[b, e, d']

a = S2.r - S4.l    b = S2.d - S3.u    c = S4.d - S1.u    e = S3.r - S1.l
```

The pieces may come from two tensors, the cut of an A site and the cut of a B
site. The four bonds can then have four different dimensions. In the coarse
tensor `u'` and `d'` have the rank of the anti cut, and `l'` and `r'` the rank
of the main cut.

Every summed index joins a right leg to a left leg or a down leg to an up leg,
as the bonds of a square lattice do. The four open legs are the SVD bonds, read
clockwise from the north-west on the lattice turned by 45 degrees: `l'` is NW,
`u'` is NE, `r'` is SE and `d'` is SW. The order is `(S2 S4)`, `(S3 S1)`, then
the two joined: two products of cost `D^5` and one of cost `D^6`, with `D^4`
memory. Each is written as a matrix product, the surviving group leading or
trailing and the summed group adjacent on both operands, which is the form that
dispatches to GEMM. Each regrouping in between is a `permute<>` view copied
into a column-major tensor.

`step(A, B, D)` takes the tensor `A` of the A sites and the tensor `B` of the B
sites. It requires the four bonds `A.r - B.l`, `A.d - B.u`, `B.d - A.u` and
`B.r - A.l` to fit and the two tensors to have one precision, cuts `A` along
the main diagonal and `B` along the anti diagonal, glues the plaquette and
divides the coarse tensor by its largest modulus. A coarse tensor is not
positive, because the signs of the singular vectors are the solver's, so the
HOTRG example's largest positive entry does not serve here. `step(t, D)` is
`step(t, t, D)`, the uniform lattice.

| Field of `step_result` | Meaning |
| --- | --- |
| `T` | the coarse tensor, divided by `norm` |
| `main`, `anti` | the two cuts whole: the pieces, the singular values, the discarded weight and the gap |
| `norm` | the largest modulus the coarse tensor was divided by |
| `discarded`, `gap` | the worse of the two cuts': the larger `discarded` and the smaller `gap` |

## What a cut keeps

A cut targets `D` singular values from one descending list. All three
methods [keep the boundary cluster](../tensor/operations.md#svd-truncation-and-degenerate-clusters).
The pieces use the actual retained rank, which can exceed `D`. For example,
at low temperature the Ising doublet survives even with `D = 1`.
Each cut reports two numbers. A step keeps those of both cuts and also reports
the worse of the two.

| Field | Meaning |
| --- | --- |
| `discarded` | the discarded fraction of the sum of squared singular values, which is the squared relative error of the two pieces multiplied back |
| `gap` | `(smallest kept - largest discarded) / smallest kept`; 1 when nothing is discarded, 0 when the smallest kept value is zero |

The gap describes the adjusted cut. Inside the null space of a rank-deficient
tensor the gap is a ratio of two rounding errors and carries no information.

A positive `relative_cutoff` sets the initial threshold at that fraction of
the Frobenius norm before resolving ties. Exact cuts pass its square as
the truncation policy's `normalized_squared_singular_value_cutoff`. An untruncated
flow asks for the bond `no_truncation` and the cutoff
`null_space_cutoff<R>(p)`, which is 512 epsilon at the working precision. The
cutoff is needed because the cut of a block has a null space: a
bond of the coarse lattice carries no more than the boundary of its block does,
and the SVD returns the rest as singular values of the order of epsilon.
Carrying them would square the bond at every step. In `fp32` the cutoff is
`6e-5` and also drops genuine small singular values, so a test must not assert
the bond dimension of an untruncated flow.

### Randomized cuts

`--svd=rsvd` uses `linalg::randomized_truncated_svd` with one Gaussian
sketch per diagonal per step. Each derives its random identity from
`--seed` (default 1), the zero-based step and the diagonal. The sketch
has `D + 1 + oversampling` columns, capped at the smaller matrix dimension.
One extra triplet supplies the gap at rank `D`. The other columns help
resolve the leading subspace and any cluster crossing the cut.
`--oversampling` defaults to 8 and `--power-iterations` to 3.

The cut applies the usual cluster rule to **all** projected singular
values. If it would keep the last one and the sketch covers only part
of the spectrum, the run stops with a request to enlarge the sketch or
use an exact SVD. A complete spectrum can be kept in full. Gaps and
ties in a partial sketch are estimates and can change with the seed.

The relative cutoff uses the Frobenius norm of the **original** tensor.
For a sketch the unknown tail cannot be summed directly, so the reported
discarded fraction is `1 - sum((s_i / ||T||_F)^2)` over retained values,
clamped to zero for negative roundoff. This includes weight outside the
sketch, but subtraction can lose significant digits near zero. The exact
cuts continue to sum the discarded tail directly.

## Scales and lattice geometry

One step halves the number of sites: the lattice spacing grows by `sqrt(2)`
and the lattice turns by 45 degrees. After `k` steps a coarse tensor stands for
`2^k` sites. For even `k` this is an upright `2^(k/2) x 2^(k/2)` block, so two
TRG steps cover what one HOTRG round does. For odd `k` the block is a square
turned by 45 degrees; after one step it is two sites, each the neighbour of the
other in all four directions.

Two steps turn the frame by a quarter turn. `rotate_back` relabels the legs of
the tensor `T2` after two steps so that it is upright,
`T[u, l, r, d] = T2[r, u, d, l]`. It is a copy with the legs relabelled, and no
number changes; the result is in the same place as `T2`. `flow` does not call
it and keeps the turned frame.

`flow(unit, D, steps)` takes the `scaled_tensor<R>` of the HOTRG example,
`exp(log_scale) * tensor`, and normalizes it by its largest modulus before the
first cut. The plaquette is quadratic in the site tensor, so a finite but large
input would otherwise overflow. Every step keeps the scale it removed as
`log_norm`. For step `k`, starting at 1, the per-site log partition function is

```text
sum = initial_log_scale + sum_j<=k 2^(-j) * log_norm[j]
lnz[k] = sum + 2^(-k) * log(torus_trace(T[k]))
```

that of the torus of `2^k` sites which one coarse tensor closes into. The
periodic trace of every coarse tensor must be positive; `flow` throws
otherwise. `unit_lnz` is the one-site result. `log2_sites[k]` stores the
exponent `k`, and no lattice size or product of normalizations is formed, so
the number of steps has no 62-step limit. `T0` holds the latest normalized
tensor, and an optional observer receives the record and that tensor after each
step.

## Reading the spectrum

`ring_levels` joins the two horizontal legs of a coarse tensor,
`M[ym, yp] = sum_x T[ym, x, x, yp]`. At an even step `k` this is the transfer
matrix of a periodic strip of `2^(k/2)` sites advanced by as many rows, so
`X_i = ln(lambda_0 / lambda_i) / (2 pi)` with no normalization bookkeeping. At
an odd step the block is not upright, the matrix is not a strip's, and the
executable shows no exact value beside the reading.

The two legs of one bond of a coarse tensor are the two pieces of one cut,
`U sqrt(S)` on one side and `sqrt(S) V^T` on the other. The transfer matrix is
therefore similar to a symmetric matrix without being symmetric, and
`ring_levels` uses `linalg::nonsymmetric_eigen`. It returns the real parts in
descending order together with `imaginary`, the largest imaginary part over
the largest real part in modulus, which should be read before the levels.

## Selecting arithmetic and execution

The model tensor, the cuts, the scales and the diagnostics use the selected
real type, with the working precision passed explicitly to the SVD, the
eigensolver and the contractions. Wall-clock timings use `double`.

| CLI selection | Working precision | Required decomposition provider |
| --- | --- | --- |
| `fp32` | native float | native LAPACK |
| `fp64` (default) | native double | native LAPACK |
| `fp80` | configured binary80 scalar | MPLAPACK binary80 |
| `fp128` | configured binary128 scalar | MPLAPACK binary128 |
| `mpreal --bits=N` | N binary digits (default 128) | MPLAPACK MPFR |

Unavailable choices are rejected, and `--bits` is valid only with `mpreal`.
`--svd=dc-svd` uses LAPACK divide and conquer and is the host default
for `fp32`, `fp64` and `fp128`. The `fp80`, `mpreal` and CUDA paths reject
it and default to `--svd=svd`, which uses `gesvd` at every precision.
Both exact drivers use the same [grouped cut](../tensor/operations.md#ordered-tensor-cuts)
and truncation policy. Only `SvdOptions::driver` changes.
`--temperature` is decimal `T/Tc`, parsed at the selected precision, and the
critical coupling is evaluated at that precision.

`--execution=cuda` runs the same step on CUDA tensors of `float` or `double`,
in a build with the CUDA, cuBLAS and cuSOLVER backends, on the device chosen by
`--cuda-device=N`. `split`, `glue`, `step` and `flow` are templates over the
tensor type with the `host_place` and `device_place` of `dense_tensors.hpp`; the
option only decides where the model tensor is placed. The regroupings, the
truncated SVD, the scaling by the square roots and the contractions dispatch
on the tensor's storage, so the two factors of a cut never leave the device.
What differs on a device:

| Host | CUDA tensor |
| --- | --- |
| the singular values are read in place | the host reads the exact or projected spectrum and uploads the retained square roots as one vector |
| the largest modulus, by a loop over the storage | the square root of `maximum_host` of the squared tensor |
| `--svd=dc-svd` | refused: the divide-and-conquer driver is LAPACK's |

The observer of a device flow receives a host copy of the coarse tensor, on
which the transfer matrix is read. The executable exits with status 77 when the
requested device cannot be used, which CTest reports as a skipped test.

## Output

The executable uses the shared CLI, run context and output session. A flow
writes three typed tables:

| Table | Columns |
| --- | --- |
| `flow` (main result) | `log2_sites`, `bond`, `discarded`, `lnz_per_site`, `onsager_relative_error`, `x1`, `exact_x1`, `x2`, `exact_x2`, `imaginary`; summary `unit_lnz`, `onsager_lnz` |
| `cuts` | `log2_sites`, `bond_y`, `bond_x`, `discarded`, `gap`, `log_norm` |
| `timing` | seconds in total, in the contractions, in the axis regroupings and in the SVDs of the cuts |

The cut timer includes rank selection and scaling the two factors.
The exact grouped SVD includes the input regrouping in this time.
Randomized cuts regroup the input separately under `axis regroupings`.

`--check` writes `checks` (`check`, `passed`, `value`) as its main result,
followed by `strip_readings` and `dispatch`. CSV, TSV and single-table JSON
export the main result; the terminal and `--format=named-json` carry every
table, and `--export FORMAT:PATH` adds further destinations. Real values keep
the selected scalar type and are round-trip decimal strings in JSON. A level
the tensor does not carry, or a step with no exact strip, is `null` in JSON and
an empty field in CSV and TSV. The Onsager column uses midpoint quadrature in
the selected type; `--onsager-points=N` controls its discretization
independently of the arithmetic precision.

```bash
./build/examples/ising_trg_example --bond=16 --steps=24
./build/examples/ising_trg_example --temperature=1.2 --format=csv
./build/examples/ising_trg_example --precision=mpreal --bits=256 --bond=4 --steps=4
./build/examples/ising_trg_example --format=named-json --output=flow.json
./build/examples/ising_trg_example --check
```

## Validation

`tests/models/test_dense_trg.cpp` uses the shared numerical precision cases for
fp32, fp64 and each configured wide provider, including MPFR at 128 and 256
bits. On a tensor with unequal leg dimensions and no symmetry it checks that
the two pieces of a cut multiply back to the tensor along either diagonal, that
a truncated cut keeps the leading values and reports its discarded weight and
gap, that the three matrix products are the plaquette term by term and reach
GEMM, and that an untruncated step keeps the partition function of the 2 x 2
torus. A step of two different tensors, with four different bond dimensions,
keeps the chessboard 2 x 2 torus `A B / B A`. Two steps and `rotate_back` give
a tensor that closes into the two tori, 2 wide by 4 tall and 4 wide by 2 tall,
of the original tensor. These differ unless the tensor is symmetric under the
exchange of its vertical and horizontal legs; a left-right mirror symmetry does
not make them equal. A tensor with a reflection symmetry, such as the Ising
vertex, cannot tell the four bonds of the plaquette apart, which is why these
tests do not use it. Untruncated flows are compared with partition functions
summed over spin configurations: the Ising model on tori of 1, 2, 4 and 16
sites, and the 3-state clock, 3-state Potts and 4-state clock models up to 4
sites. The enumeration compensates its sum: a plain running sum of the 65536
weights of the 16-site torus is off by more than 100 epsilon, far more than the
flow. The transfer-matrix levels of untruncated flows are compared with the
exactly solved strips of 2 and 4 sites at `T = Tc` and `T = 1.2 Tc`, with the
bound `epsilon * exp(2*pi*X)` that accounts for eigenvalue conditioning.
Further tests compare divide and conquer with `gesvd` and check randomized
cuts against the reconstruction error and known clusters. They also cover a
128-step flow that keeps a log scale of 128 epsilon, normalization before a
plaquette that would overflow, the low-temperature limit, a cut inside the null
space, and rejected input.

Every comparison records its error in the test report, in units of the scale
of its bound, so the margin of each tolerance can be read off a run. The
tolerances are powers of two at least eight times the largest error measured
over the six scalar cases.

`ising_trg_example --check` runs the fp64 checks behind the same definitions
and adds what needs a larger bond: Onsager's free energy at bond 16, the
strip readings along a truncated flow, the backends one step dispatches to,
and, with `--execution=cuda`, the step on CUDA tensors against the host. The
dispatch check and table need `UNI20_ENABLE_DISPATCH_DIAGNOSTICS=ON`, the
default; the unit test of the plaquette expects no event without it. Coarse
tensors are not compared entry by entry across two SVD codes, because a
singular vector may come back with either sign. CTest also runs flows at each
configured precision, at low temperature and over 1100 steps, the rejected
option combinations, and `tests/models/check_ising_trg_output.py`, which reads
the CSV and named-JSON tables of the built executable.

## What is not there

- No entanglement filtering. This is plain TRG: it does not remove the
  short-range correlations a block keeps at its corners, so there is no Gilt,
  TNR or loop optimization, and no environment (SRG) in the cut.
- The engine takes dense `Tensor<R, 4>` only. Cluster selection uses
  singular values alone, without charge labels or per-sector counts.
- `flow` runs one site tensor, although `step` accepts two: in a flow the A
  and B sites carry the same tensor. There are no impurity tensors, so the only
  results are `ln Z` and the transfer-matrix levels.
- Real scalars and the square lattice only.
- On CUDA only `fp32` and `fp64`, `svd` and `rsvd`, and one device.
