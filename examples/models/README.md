# Model Examples

`spin_half_heisenberg_dmrg_example.cpp` constructs a U(1) spin-half Néel
product MPS and reduced-boundary Heisenberg MPO, then runs alternating two-site
DMRG sweeps. It prints one summary per directional traversal, elapsed time, and
the difference from a registered reference energy when one is available.

`--execution=cpu` is the default. A CUDA build with the CUDA, cuBLAS, and
cuSOLVER backends also supports `--execution=cuda`. The MPS, environments,
two-site centers, Krylov vectors, and selected factors then remain on the selected
device; the MPO coefficients and compact singular-value selection data remain
on the host. On CUDA this example supports only real `double`.

The default four-site calculation can verify the exact open-chain energy

```text
-(3 + 2 sqrt(3)) / 4
```

with

```bash
spin_half_heisenberg_dmrg_example --check
```

The larger reference case is

```bash
spin_half_heisenberg_dmrg_example \
    --sites=20 --max-states=64 --max-sweeps=8 \
    --energy-tol=1e-10 --local-matvecs=4 \
    --scalar=real --precision=fp64 --block-threads=1 --check
```

`--local-matvecs=N` selects the fixed number of effective-Hamiltonian
applications requested for each local update. It defaults to four. This is a
local work budget, not a convergence tolerance; sweep-level environment and
energy convergence remain the controlling DMRG criteria.

`--energy-tol=VALUE` overrides the sweep-level energy tolerance. Its default is
zero, which selects `100 * numeric_limits<Real>::epsilon()` after applying the
chosen scalar precision.

`--scalar=complex` runs the same calculation with `uni20::complex<Real>`
storage and arithmetic. This is useful for controlled comparisons with
implementations that do not provide a real-scalar path.
`--precision=fp32|fp64` selects `Real` independently; the default is `fp64`.
Reference checks use precision-specific tolerances; the four-site fp32 real and
complex paths are registered CTests with a `1e-6` analytic-energy tolerance.

In an MPLAPACK-enabled build, `--precision=fp128` runs the same U(1)
BlockTensor DMRG path with `uni20::float128` or
`uni20::complex<uni20::float128>` storage. Precision selection does not change
the symmetry or block-sparse model.

Use `--truncation=auto|svd|eigensolver` to choose the bond split.
The default `auto` uses SVD on the CPU. On CUDA it accepts a density
projection when the requested or observed discarded fraction is at least
4096 working epsilons. Below that limit it uses SVD, which can require a
retry after the density solve. For accurate small Schmidt values use
`--truncation=svd`. To force the density projection on every bond use
`--truncation=eigensolver` and omit `--svd`.

`--max-discarded-weight=VALUE` requests a relative squared-norm loss in
`[0,1]`. The state cap and cluster policy can change the selected rank.
For example, `--execution=cuda --max-discarded-weight=1e-12` allows the
density method even on bonds with smaller measured losses. See the
[automatic rule](../../docs/tensor_network/two_site_dmrg_sweeps.md#choosing-the-bond-truncation).
A weight cutoff can keep the rank below the target of a fixed-dimension
benchmark. Omit the weight option to measure a rank limit alone.

`--svd=svd` and `--svd=dc-svd` both select direct SVD, including in
automatic mode. The host default for fp32, fp64 and fp128 is divide and
conquer (`dc-svd`). Sectors whose `gesdd` workspace exceeds the LAPACK
integer range use `gesvd` directly. A nonconverged sector retries with
`gesvd` once. Use `--svd=svd` for `gesvd` throughout. CUDA accepts only
`--svd=svd`. The example prints the truncation policy and, when applicable,
the SVD driver used for direct solves.

`--block-threads=N` installs a `TbbScheduler` with concurrency `N`. Sparse
environments use `ParallelPackedSparseBlockStorage`; transient two-site centers
and their Krylov vectors use `ParallelPackedCompleteBlockStorage`. Independent
output blocks execute as synchronous lightweight batch items. Dense BLAS should
normally remain single-threaded when block-level concurrency is greater than
one.

For CUDA execution, `--cuda-submitters=N` independently limits the number of
lightweight batch runners that may submit device work. It defaults to one and
is bounded by `--block-threads`; `--cuda-streams=N` separately controls the
number of device streams available to those runners. The cuBLAS pool defaults
to one handle per stream and the cuSOLVER pool defaults to two handles, capped
by the stream count. `--cuda-cublas-handles=N` and
`--cuda-cusolver-handles=N` override those provider capacities. CPU execution
leaves lightweight batch concurrency uncapped within the scheduler arena.

On CPU, `--mps-storage=packed` retains the default serial packed storage for
MPS sites.
`--mps-storage=parallel-packed` enables scheduler batches while retaining one
packed site allocation. `--mps-storage=parallel-aligned-packed` pads each block
start to a 64-byte boundary within that allocation, while
`--mps-storage=parallel-separate` gives every dense site block an independently
aligned allocation. The environment and transient center policies are
unchanged, so these modes isolate MPS-site storage and execution effects.
CUDA execution currently selects parallel packed CUDA storage for the MPS,
environments, and transient centers independently of `--mps-storage`.

The default `--measurements=off` disables library timing.
`--measurements=coarse` records inclusive wall times without adding waits.
On CUDA a phase can return with work still queued. For example, the H timer
may measure submission while the next Krylov reduction waits for the products.
The steady sweep elapsed time includes the final stream synchronization.

For attribution, `--measurements=detailed` waits for the CUDA streams before
and after each measured bond phase and Krylov operation. It also reports
per-charge SVD and density batch overlap and scheduling overhead. These extra waits
change the amount of overlap. Compare performance using whole sweeps with
measurements off or coarse. H time is included in the local eigensolver
and should be counted only once when summing phases.

In an energy-convergence run, `--max-states` sets the target. The bond can grow
past it to keep a degenerate Schmidt cluster. `--steady-sweeps=N` selects
the fixed-dimension benchmark and explicitly splits ties to reach the
requested dimension. Starting from the same rank-one Néel state, it runs
unmeasured alternating growth traversals until a completed traversal actually
reports `max-m` equal to `--max-states`. That traversal remains part of warm-up.
It then times `N` additional traversals and reports growth, steady, and combined
wall time separately. For spin one-half, the bond dimension can grow by at most
a factor of two per directional traversal, so `m=128`, `256`, and `512`
normally require seven, eight, and nine growth traversals respectively. The
example allows two additional growth traversals before reporting that the
requested dimension is not reachable for the selected fixture. `--max-sweeps`
is used only by the convergence path.

For example, the following commands compare the same optimized executable and
initial state after reaching `m=512`:

```bash
MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
spin_half_heisenberg_dmrg_example \
    --execution=cpu --sites=100 --max-states=512 --steady-sweeps=2 \
    --local-matvecs=4 --block-threads=8

MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
spin_half_heisenberg_dmrg_example \
    --execution=cuda --cuda-device=0 --cuda-streams=4 --cuda-submitters=1 \
    --sites=100 --max-states=512 --steady-sweeps=2 \
    --local-matvecs=4 --block-threads=8
```

The CUDA runtime, initial host-to-device MPS transfer, MPO construction, and
environment-cache construction occur before either reported timer. CUDA stream
work is synchronized at every traversal boundary so each wall time includes
completion of the submitted device work.

The first end-to-end scaling tables, local Matrix Product Toolkit orientation,
and exact current parallel boundary are recorded in
[DMRG Performance Baselines](../../docs/tensor_network/dmrg_performance_baselines.md).

Its comparison energy, `-8.682473334398985`, was calculated with Matrix Product
Toolkit `mp-dmrg-2site` from a Néel product state using `m=128`. The reference is
reproducible with:

```bash
spinchain-u1 -S 0.5 -o spinchain-u1.lattice
mp-construct --finite --repeat 10 -l spinchain-u1.lattice \
    -o spinchain-u1-l20-neel.psi '0.5:-0.5'
mp-dmrg-2site -w spinchain-u1-l20-neel.psi \
    -H spinchain-u1.lattice:H_J1 -m 128 -s 12 \
    --maxiter 40 --miniter 4 --maxtol 1e-12 --flush
```

The example remains entirely symmetry-aware. The reference energy is a terminal
assertion and does not feed a dense state back into the DMRG path.

## Dense HOTRG of the 2D Ising model

`ising_hotrg_example.cpp` coarse-grains the square-lattice Ising model with HOTRG
(Xie, Chen, Qin, Zhu, Yang and Xiang, Phys. Rev. B 86, 045139 (2012)) on dense
`Tensor<R, 4>` site tensors `T[ym, xm, xp, yp]`. The algorithm lives in the
example-local header `dense_hotrg.hpp`: one step along an axis joins two tensors
on that axis and squeezes the pair of legs on each side of the other axis back
to one leg with a single isometry, the leading eigenspace of the gram of one such
pair taken through `truncated_svd`. A round is a y step then an x step, so after
`k` rounds one coarse tensor spans `2^k x 2^k` sites.

The CPU path installs a `TbbScheduler` with oneTBB's default concurrency.
Large [GEMM batches][uniform-gemm-batches]
can therefore run independent products concurrently. Each product uses a
single BLAS thread.

<!--!
[uniform-gemm-batches]: #uniform-gemm-batches
-->
[uniform-gemm-batches]: ../../docs/linalg/mdspan_dispatch.md#uniform-gemm-batches

```bash
./build/examples/ising_hotrg_example                 # T = Tc, bond 16, 8 rounds
./build/examples/ising_hotrg_example --bond=24 --rounds=8 --temperature=1.2
./build/examples/ising_hotrg_example --precision=fp128 --bond=8 --rounds=8
./build/examples/ising_hotrg_example --precision=mpreal --bits=256 --bond=4 --rounds=2
./build/examples/ising_hotrg_example --check
```

The default run prints, round by round, the free energy per site against
Onsager's and the two lowest scaling dimensions against the exactly solved strip
of the same width. The scaling dimensions are read from the coarse tensor's own
transfer matrix: joining its two horizontal legs gives `M = V^(2^k)` for a
periodic strip of `2^k` sites, so `X_i = ln(lambda_0 / lambda_i) / (2 pi)` with
no normalization bookkeeping.

`--check` verifies the original double-precision implementation and exits non-zero on any failure:

- the gram, the update network, and one step along both axes against the
  definition, by brute-force loops on a random tensor with unequal leg dimensions;
- untruncated flows against partition functions enumerated over spin
  configurations (Ising to the 4 x 4 torus, the 3- and 4-state clock model, the
  3-state Potts model);
- Onsager's free energy;
- every contraction of a round reaching GEMM, through the dispatch diagnostics;
- the transfer-matrix scaling dimensions against the exactly solved strip;
- two inputs at the edge: a cut that falls inside the null space of the gram, and
  a 128-round flow whose lattice width `2^rounds` would not fit in 64 bits.

The exact strip values are stored as 100-significant-digit decimal strings in
`ising_strip_reference.hpp`, parsed at the selected precision, for widths
2 to 256 at `T = Tc` and `T = 1.2 Tc`. They come from the Onsager/Kaufman closed
form as implemented in <https://github.com/pcchen/Exact_Solution>; the header
records their provenance; `scripts/generate_hotrg_reference.py` regenerates it
from the canonical JSON fixture. The comparison tolerance is per level rather than
a fixed epsilon: the transfer matrix holds `lambda_i / lambda_0 = exp(-2 pi X_i)`,
so the rounding of the leading eigenvalue limits `X_i` to about
`eps exp(2 pi X_i) / (2 pi)`.

The dense update batches up to eight retained left-bond values through all
three contractions. A permuted output view of the middle product keeps the
two right bonds adjacent for the final GEMM batch. Only the rank-four
regroupings require a copy. See the
[dense HOTRG layouts](../../docs/tensor_network/dense_hotrg.md) for the
contraction order and workspace sizes.

The flow carries normalization logarithms and integer `log2_width` exponents;
it never forms the represented lattice size or products of removed scales.
The initial tensor is normalized before the first Gram matrix, and bond weights
factor out the growing exponential before evaluation. There is no 62-round cap.
Temperature is parsed as `T/Tc` and the critical coupling is computed at the
selected precision.

`uni20_models_tests` covers all configured arithmetic types, including MPFR at
128 and 256 bits. At the requested MPFR precision the contractions use the
tiled CPU GEMM kernel (`cpu_tiling`) and the decompositions use MPLAPACK.
The Onsager quadrature sample count remains a
separate accuracy control. See [the HOTRG numerical contract](../../docs/tensor_network/dense_hotrg.md)
for supported providers, reference regeneration, and precision coverage.

### The same step on CUDA tensors

In a build with the CUDA, cuBLAS and cuSOLVER backends, `--execution=cuda` runs
the flow on CUDA tensors of `float` or `double` (`--precision=fp32` or `fp64`),
on the device chosen by `--cuda-device=N`:

```bash
./build/examples/ising_hotrg_example --execution=cuda --bond=32 --rounds=5
./build/examples/ising_hotrg_example --execution=cuda --check
```

The step in `dense_hotrg.hpp` is written once: the gram, the update network, one
step and the flow are templates over the tensor type, and `host_place` and
`device_place` allocate in their place. The model tensor is built and
normalized on the host and transferred once, and the flow's observer receives a
host copy of each coarse tensor, because a CUDA tensor has no element access.
The contractions run in cuBLAS and the regroupings are device copies of
`permute<>` views. Where a CUDA tensor has no counterpart of a host idiom, the
header has an overload for it:

| Host idiom | CUDA tensor |
| --- | --- |
| the largest entry, by a loop over the storage | `maximum_host(t)` |
| scaling, by a loop over the storage | `transform_inplace(t, linalg::scale{f})` |
| the traces, by element access | `sum_host` of `diagonal_view<0, 3, 1, 2>(t)`, and of `diagonal_view<0, 2, 1, 3>` for the gram |
| `truncated_svd` of the gram | `truncated_svd` computes a reduced cuSOLVER SVD, copies the retained factor prefixes on the device, and reads the full spectrum on the host for truncation statistics |

The reductions return host scalars. The retained Gram factors stay on the device.
With `--execution=cuda`, `--check` runs the group I checks. These compare the gram and the update
network against the host entry by entry, one step along each axis, and two flows of the
critical Ising model. `--second-cuda-device=N` also enrolls device `N` and
checks that a step on a tensor held there keeps its results on that device.

### Cutting the gram

Each step keeps the leading `D` vectors of a symmetric positive semidefinite
gram of size `D^2 x D^2` at the plateau. `--gram-cut=M` chooses how:

| Method | Host | CUDA |
| --- | --- | --- |
| `svd` | `truncated_svd` (LAPACK `gesvd`, or MPLAPACK) | `truncated_svd` (reduced cuSOLVER SVD and device prefix copies) |
| `cutensornet-gesvd`, `cutensornet-gesvdj`, `cutensornet-gesvdp` | none | cuTensorNet exact SVD driver with the same Uni20 truncation policy and statistics (requires `UNI20_BACKEND_CUTENSORNET`) |
| `eigh` | `eigh` (LAPACK `syev`, or MPLAPACK) | cuSOLVER `syevd`, then the trailing columns by a GEMM |
| `rsvd` | Gaussian randomized truncated SVD | Device-resident randomized SVD |
| `nystrom` | Randomized Nyström PSD eigensolver | Device-resident Nyström eigensolver |
| `selected-eigh` (default) | `eigh` over an index range by tridiagonal divide and conquer (`sytrd`, `stedc`, `ormtr` in LAPACK or MPLAPACK binary128) | cuSOLVER `syevdx`, then the columns by a GEMM |
| `jacobi-eigh` | none | `eigh_jacobi` (cuSOLVER `syevj`), then the trailing columns by a GEMM |
| `jacobi-svd` | none | `svd_jacobi` (cuSOLVER `gesvdj`), then the leading columns by a GEMM |
| `dc-eigh` | `eigh` with `EighDriver::DivideAndConquer` (LAPACK `syevd`) | none: `eigh` on CUDA is already `syevd` |
| `dc-svd` | `svd` with `SvdDriver::DivideAndConquer` (LAPACK `gesdd`), then the leading columns | none |

`selected-eigh` asks for only the top `D + 1` eigenpairs: `D` to keep and one
more for the gap at the cut. It covers float, double and binary128; binary80
and MPFR runs reject it, since their adapters have only the full solver. It is
the default for the types it covers, and `svd` is the default for the others.
The `svd` and cuTensorNet SVD cuts can exceed `D` to keep a whole cluster.
Other dense Gram cuts use a fixed prefix. The Gram benchmark explicitly
splits ties to compare equal ranks. Away from ties the two default drivers
give the same flow to rounding. At bond 32 on the host the selected
cut takes 0.5 s of a 15 s run, where `svd` takes 24 s of 39 s (#411).

The Jacobi methods run only with `--execution=cuda`, and the host benchmark
leaves them out. The divide-and-conquer methods run only on the host, and cover
float, double and binary128; binary80 and MPFR runs reject them. A Jacobi solve that stops at its sweep limit ends the run
rather than cutting with unconverged vectors.

The deterministic methods agree to rounding when the cut separates the kept
subspace. The two randomized cuts approximate it in fp32 or fp64 on either host or CUDA.
On the host they also support fp80, fp128 and MPFR with the corresponding MPLAPACK
provider. For MPFR, `--bits` sets the precision of the sketch and factorization. Both ask
for one extra value when truncating, so the displayed gap estimates the
separation at the cut. Their discarded fraction uses the approximate kept
spectrum and the trace of the original Gram.

`--seed=N` defaults to 1. Each cut derives its sketch from the seed, the
zero-based round, and the physical axis (y = 0, x = 1). Repeating a flow with
the same settings on the same backend replays the sketches.
`--oversampling=P` adds extra Gaussian columns (default 8).
`--power-iterations=Q` sets the number of stabilized power steps (default 3).
Nyström makes `Q+1` passes over the Gram and rSVD makes `2Q+2`. Both accept
zero oversampling and zero power steps.

`--benchmark-gram-cut` compares the methods at fp64 on the selected place, for
the bonds in `--bonds=D,D,...`:

```bash
./build/examples/ising_hotrg_example --benchmark-gram-cut --bonds=8,16,24,32 --rounds=6
./build/examples/ising_hotrg_example --execution=cuda --benchmark-gram-cut --bonds=16,32,48,64 --rounds=5
```

It cuts the y-step gram of a 4-round critical flow with each method, keeps the
fastest of `--repeat=N` runs, and reports the error of the kept spectrum and of
the discarded weight, the distance `||U U^T - V V^T||_F` between the kept
subspaces, and the gap at the cut, all against a host `eigh` of the same gram.
It then runs a `--rounds` flow with each method and reports the final ln Z/N and
X_1 against the `svd` flow. More methods are tracked in
[issue 200](https://github.com/Uni20-dev/uni20/issues/200).

| Cut of one gram | `svd` | `eigh` | `selected-eigh` |
| --- | --- | --- | --- |
| Quadro GV100 (CUDA 12.9), bond 64 | 2.12 s | 0.41 s | 0.38 s |
| Host (Intel Alder Lake, OpenBLAS), bond 32 | 2.00 s | 0.47 s | 0.047 s |

A five-round flow takes 15.7 s, 9.2 s and 9.2 s on the GV100 at bond 64, and
14.1 s, 8.5 s and 7.0 s on the host at bond 32. On the GPU, `syevdx` still
reduces the whole gram to tridiagonal form, which dominates; asking for fewer
eigenpairs saves little there.

On the same GV100, the Jacobi solvers are slower and less accurate than
`syevd` on these grams. At bond 64, `jacobi-eigh` cuts in 7.7 s and `jacobi-svd`
in 13.7 s, against 0.41 s for `eigh`. Their spectrum errors are 2.9e-12 and
3.2e-13, against 2.1e-15, and a five-round flow's ln Z/N is off the `svd` flow by
1.6e-14 and 1.5e-14, against 2.2e-16. These runs use cuSOLVER's default
tolerance (machine precision) and sweep limit.

On the host at bond 32, the divide-and-conquer drivers cut the gram in 0.090 s
(`dc-eigh`, LAPACK `syevd`) and 0.24 s (`dc-svd`, `gesdd`), against 0.48 s for
`eigh` and 1.95 s for `svd`. Their five-round flows take 7.1 s and 7.7 s, against
8.7 s and 14.2 s, and agree with the `svd` flow to rounding. The `selected-eigh` cut takes 0.047 s.

#### Randomized cuts at bond 32

The following fp64 measurements use a 1024 × 1024 critical-Ising Gram after
four rounds. Each cut time is the fastest of three calls on the same Gram.
Flow times cover five rounds. The seed is 1, with eight extra columns and three
power steps per solver. Host BLAS uses one thread. Each machine builds its
reference flow locally, so its basis within a degenerate subspace can differ.

| Execution | Cut | Cut (ms) | Five-round flow (s) | Spectrum error | Subspace distance | Absolute error in final $X_1$ vs SVD |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Intel Alder Lake, OpenBLAS | selected-eigh | 46.8 | 7.04 | 4.67e-16 | 1.2e-13 | 5.83e-16 |
| Intel Alder Lake, OpenBLAS | rsvd | 18.1 | 6.82 | 1.14e-10 | 0.00158 | 3.42e-11 |
| Intel Alder Lake, OpenBLAS | nystrom | 10.4 | 6.8 | 4.65e-7 | 0.0524 | 2.49e-9 |
| Quadro GV100, CUDA 12.9 | selected-eigh | 14.6 | 0.193 | 2.33e-16 | 2e-12 | 1.53e-15 |
| Quadro GV100, CUDA 12.9 | rsvd | 6.15 | 0.168 | 1.09e-12 | 0.000154 | 3.84e-11 |
| Quadro GV100, CUDA 12.9 | nystrom | 5.81 | 0.18 | 1.72e-8 | 0.00987 | 2.59e-8 |
| RTX PRO 4500 Blackwell, CUDA 13.5 | selected-eigh | 21 | 0.55 | 4.67e-16 | 1.88e-12 | 5.27e-16 |
| RTX PRO 4500 Blackwell, CUDA 13.5 | rsvd | 6.52 | 0.488 | 9.83e-12 | 0.000462 | 7.37e-11 |
| RTX PRO 4500 Blackwell, CUDA 13.5 | nystrom | 5.32 | 0.485 | 8.61e-8 | 0.0252 | 4.09e-8 |

On the GV100, the three-step Nyström cut and the one-step rSVD cut each
read the Gram four times. Nyström took 5.81 ms with subspace distance 0.00987,
and rSVD took 4.5 ms with distance 0.0394. At the HOTRG default, rSVD read the
Gram eight times and reached distance 0.000154 in 6.15 ms.
The flow also includes tensor contractions and axis regroupings, so its
speedup can be much smaller than the speedup of the cut.

## Dense TRG of the 2D Ising model

`ising_trg_example.cpp` coarse-grains the same model with TRG (Levin and Nave,
Phys. Rev. Lett. 99, 120601 (2007)) on the same dense site tensors
`T[ym, xm, xp, yp]`. The algorithm lives in the example-local header
`dense_trg.hpp`. One step cuts every site tensor in two along a diagonal by a
truncated SVD, with the square root of the singular values on each piece, and
contracts the four pieces that meet around a plaquette into one new site
tensor. The sites are coloured like a chessboard: A sites are cut along the
main diagonal, B sites along the other. Build the executable with
`UNI20_BUILD_EXAMPLES=ON` and `UNI20_BUILD_CLI=ON`. It installs a
`TbbScheduler` with oneTBB's default concurrency, which runs the tiles of large
host matrix products in parallel. The SVD of a cut is one provider call and is
not split.

```bash
./build/examples/ising_trg_example                 # T = Tc, bond 16, 16 steps
./build/examples/ising_trg_example --bond=24 --steps=16 --temperature=1.2
./build/examples/ising_trg_example --svd=rsvd --bond=32 --steps=20 --oversampling=8 --power-iterations=2
./build/examples/ising_trg_example --precision=fp128 --bond=8 --steps=8
./build/examples/ising_trg_example --check
./build/examples/ising_trg_example --format=csv --export=named-json:flow.json
```

One step halves the number of sites, so the lattice spacing grows by `sqrt(2)`
and the lattice turns by 45 degrees. After `k` steps a coarse tensor stands for
`2^k` sites, and for an upright `2^(k/2) x 2^(k/2)` block when `k` is even, so
two TRG steps cover what one HOTRG round does. The `log2_sites` column gives
the number of completed steps. The default run prints, step by step, the
largest discarded weight of the two cuts, the free energy per site against
Onsager's, and the two lowest scaling dimensions read from the coarse tensor's
transfer matrix. At every even step these stand beside the exactly solved
strip of the same width; at an odd step the block is not upright and there is
no strip to compare with.

The shared CLI accepts both `--bond 16` and `--bond=16`. Use `--help` for
options and `--build-info` for the build configuration. CSV, TSV and
single-table JSON export the flow, or the check results with `--check`. The
terminal and named JSON also carry the tables that follow: `cuts` (the bond
dimensions, discarded weight, gap and removed scale of every step) and
`timing`. An unavailable level or reference is `null` in JSON and an empty
field in CSV or TSV. Use `--overwrite` to replace an existing result file.

The files follow the layout of the XY example:

| File | Contents |
| --- | --- |
| `dense_trg.hpp` | the cut, the plaquette, one step, the flow, the transfer-matrix reader |
| `dense_trg_reference.hpp` | the same quantities by plain loops, for checks and unit tests |
| `ising_trg_output.hpp`, `ising_trg_cli.cpp` | options, `main()`, output destinations |
| `ising_trg_example.cpp` | the flow and its tables |
| `ising_trg_checks.cpp` | the table behind `--check` |

A cut targets `--bond` singular values from one descending list. All three
methods keep the whole boundary cluster in that list. At low temperature even
`--bond=1` can keep the Ising doublet. Each cut reports the discarded fraction of the
sum of squared singular values and the gap at the adjusted cut,
`(smallest kept - largest discarded) / smallest kept`.

The two legs of one bond of a coarse tensor are the two pieces of one cut, so
its transfer matrix is similar to a symmetric matrix without being symmetric.
`ring_levels` therefore uses the nonsymmetric eigensolver and reports the
largest imaginary part next to the levels.

The plaquette joins a right leg to a left leg and a down leg to an up leg on
each of its four bonds. On a reflection-symmetric tensor, such as the Ising
vertex, a contraction that joins legs of the same name instead gives the same
numbers for the first steps, so the step is tested on a tensor with unequal
leg dimensions and no symmetry. `--check` verifies the engine in double
precision and exits non-zero on any failure:

- both cuts, the truncation and the plaquette against the definition, by
  loops over the entries, and the partition function of the 2 x 2 torus before
  and after an untruncated step;
- untruncated flows against partition functions summed over spin
  configurations (Ising to the 4 x 4 torus, the 3- and 4-state clock model,
  the 3-state Potts model);
- Onsager's free energy at bond 16;
- every contraction of a step reaching GEMM, through the dispatch diagnostics;
- the transfer-matrix scaling dimensions against the exactly solved strip,
  with no truncation and along a truncated flow;
- two inputs at the edge: a cut that falls inside the null space, and a
  256-step flow whose number of sites `2^steps` would not fit in 64 bits.

The definitions these checks compare against are in
`dense_trg_reference.hpp`. `uni20_models_tests` runs the same comparisons in
every configured arithmetic type, including MPFR at 128 and 256 bits. See
[the TRG note](../../docs/tensor_network/dense_trg.md) for the scale
bookkeeping, the null-space cutoff of an untruncated flow, precision coverage
and validation.

The default cut on the host is LAPACK divide and conquer (`--svd=dc-svd`)
for `fp32`, `fp64` and `fp128`. The `fp80`, `mpreal` and CUDA paths use
`--svd=svd` (`gesvd`), which is available at every supported precision.
Both exact methods cost order `D^6` for each of the two `D^2 x D^2` cuts.

`--svd=rsvd` uses a Gaussian sketch. The defaults match HOTRG
(`--seed=1`, `--oversampling=8`, `--power-iterations=3`). The sketch
includes one value beyond the target bond for the gap, plus the extra
columns. The cut keeps the boundary cluster in this approximate spectrum.
If the cluster reaches the end of a partial sketch, increase
`--oversampling` or choose an exact cut. The reported discarded fraction
subtracts the retained fraction of the input's squared Frobenius norm
from one and can lose digits when it is small.

With fixed sketch settings, randomized cuts cost order `D^5`. The first
two contractions also cost order `D^5` and the last still costs order
`D^6`. The `timing` table reports the SVDs, contractions and axis
regroupings separately.

### What the TRG example does not do

- It is plain TRG with no entanglement filtering: no Gilt, TNR or loop
  optimization, and no environment in the cut.
- It takes dense tensors only. The global cut uses singular values alone
  and has no per-sector counts.
- It has one site tensor on the square lattice, real scalars, and no impurity
  tensors: the results are `ln Z` and transfer-matrix levels.

### The TRG step on CUDA tensors

In a build with the CUDA, cuBLAS and cuSOLVER backends, `--execution=cuda` runs
the flow on CUDA tensors of `float` or `double`, on the device chosen by
`--cuda-device=N`:

```bash
./build/examples/ising_trg_example --execution=cuda --bond=32 --steps=16
./build/examples/ising_trg_example --execution=cuda --check
```

The step in `dense_trg.hpp` is written once, as templates on the tensor type,
with the places of `dense_tensors.hpp` (`host_place`, `device_place`). The flag
only decides where the model tensor is placed: the flow builds and normalizes
it on the host and, for a device, uploads it once. Every operation of a step
then runs where its tensor lives, because the regroupings and the contractions
dispatch on the tensor's storage.

Both `linalg::truncated_svd` and `linalg::randomized_truncated_svd` keep the
factors where the tensor lives. `linalg::scale_columns` puts the
square roots of the kept singular values on the columns of `U` and on the rows
of `V^T`. Three things differ on a device:

- the host selects the rank from the exact or projected spectrum and
  uploads the square roots of the retained values as one vector;
- the largest modulus is taken as the square root of the largest entry of the
  squared tensor;
- `--svd=dc-svd` is a LAPACK driver and is refused with `--execution=cuda`.

The observer of a device flow receives a host copy of the coarse tensor, on
which the transfer matrix is read. With `--execution=cuda`, `--check` adds a
group that compares the device with the host: both cuts and the plaquette on a
tensor with no symmetry, the 2 x 2 torus across an untruncated step, truncated
and untruncated flows, and where the products of a step run.

## U(1) HOTRG of the 2D XY model

`xy_hotrg_example.cpp` coarse-grains the square-lattice XY model with HOTRG on
U(1) block tensors. The model module `xy_model.hpp` gives the site tensor
(`xy_model::block_vertex`). The algorithm lives in the example-local header
`abelian_hotrg.hpp`: the dense engine of `dense_hotrg.hpp` with the site tensor
replaced by the charge-conserving morphism `T : (l, d) ← (u, r)`, a
`BlockTensor` in `PackedSparseBlockStorage<>` by default. Its inputs are on the top and
right and its outputs on the left and bottom, as in the
[drawing convention](../../docs/symmetry/conventions.md) and the MPO site, so a
row of the lattice is an MPO. Its codomain-first block order is
`[l, d, u, r]`. The vertex carries charges `-M .. M` with weights
`sqrt(I_n(beta))`, the Fourier window of `exp(beta cos(theta))`; the coarse
bonds carry whatever charges the cut keeps. Build the executable with
`UNI20_BUILD_EXAMPLES=ON` and `UNI20_BUILD_CLI=ON`.

Use `--execution=cuda` with `--precision=fp32` or `--precision=fp64`
for a flow or a frozen-cut scan. This requires CUDA, cuBLAS, cuSOLVER and
cuTENSOR. `--cuda-device=N` selects visible ordinal N (default 0). If no
CUDA device is available the command exits with status 77. CPU execution
is the default. The independent `--check` and extended precision run on
CPU only.

The engine's `site_tensor<R, Storage>` and ring states use packed sparse
blocks. The Fourier vertex starts on the host. In a CUDA build,
`uni20::to_device(vertex.tensor, resources)` gives
the Gram and isometry update a CUDA site. Their intermediate tensors and
ring states inherit the site's allocation context. cuSOLVER factors each
charge sector of the Gram on that device. Selection reads the singular
values or eigenvalues on the host and the selected isometry is assembled
on device.

The torus trace closes the horizontal and then the vertical legs. Only
the final scalar is read back. The one-site spectrum explicitly transfers
the horizontally traced strip to host LAPACK. Two- and three-site rings
keep their Arnoldi states on the site's device, including the twist and
zero-momentum projection. Each start uses the same seeded uniform stream
in canonical block order. Norms, inner products and the small projected
eigenproblem are host observations.

By default the executable visits blocks serially and installs a
`TbbScheduler` with oneTBB's automatic concurrency. Within a block, host
kernels can use the scheduler for tiled permutations and large GEMM batches.
On CPU, `--block-threads=N` selects `ParallelPackedSparseBlockStorage<>` for
sites, contraction and trace outputs, and ring states. It limits the scheduler
to N participants. Even N = 1 selects this policy. Keep BLAS single-threaded
when comparing scheduler sizes.

For a dense CPU comparison, run the same window, temperature, bond cap and
rounds with `--rule=global` and then add `--dense`. This expands the scaled
vertex with `to_dense_reference` and runs the independent dense engine with
a global SVD cut. The dense flow restores the same logarithmic prefactor
and has no sector counts or ring readers. It rejects paired cuts, other
Gram solvers, sector controls, block threads and spectroscopy options.
Both engines keep degenerate clusters at a global cut by default. Use
`--clusters=split` to reproduce a fixed-size cut. Of exactly equal values in two
charges, the block engine keeps the one whose charge comes first in the library's
order, `+q` before `-q`. Values that are equal only in exact arithmetic are
ordered by rounding, so roundoff can decide which member of a degenerate charge
pair survives, and a `split` run can differ between machines.

Compare the sum of the flow's `seconds` column in both runs. Each round
times the y and x steps through the torus trace, excluding vertex setup,
dense expansion and ring readings. The dense flow also reports this sum
as `coarse_seconds`. With `--profile` it gives the dense engine's contraction,
regrouping and cut times.

```bash
./build/examples/xy_hotrg_example                    # T = 0.893, window 2, bond 9, 4 rounds
./build/examples/xy_hotrg_example --window=4 --bond=32 --rounds=5 --temperature=0.9
./build/examples/xy_hotrg_example --execution=cuda --window=1 --bond=4 --rounds=1 --block-rings=2,3 --profile
./build/examples/xy_hotrg_example --window=4 --bond=32 --block-threads=8
./build/examples/xy_hotrg_example --rule=global --max-charge=2
./build/examples/xy_hotrg_example --rule=global --window=4 --bond=16
./build/examples/xy_hotrg_example --rule=global --window=4 --bond=16 --dense
./build/examples/xy_hotrg_example --precision=mpreal --bits=256 --window=1 --bond=5 --rounds=2
./build/examples/xy_hotrg_example --locate --window=4 --bond=32 --rounds=5
./build/examples/xy_hotrg_example --check
./build/examples/xy_hotrg_example --format=csv --record=flow.json
./build/examples/xy_hotrg_example --locate --rings=1,2 --format=named-json --output=scan.json
```

The default run prints, round by round, the kept bond dimensions along both
axes, the discarded weight of both cuts, `ln Z / N`, and two scaling dimensions
read from the coarse tensor's transfer matrix. The `log2_width` column gives the
number of completed rounds. On a ring of `m` tensors the circumference in original
lattice spacings is `m × 2^log2_width`.

The shared CLI accepts both `--bond 32` and `--bond=32`. Use `--help` for
options and `--build-info` for the build configuration. CSV, TSV and single-table
JSON export the main flow, crossings or check results. Terminal and named JSON
support successive tables. `--record=FILE` adds a named-JSON export containing the
cuts, normalized Gram spectra, transfer eigenvalues and requested multi-tensor
rings in block flow mode. In locate mode it holds the frozen counts, readings at each
temperature, timings and crossings. Each table has a schema with stable column
IDs. Native real values are round-trip decimal strings in JSON, and an `mpreal`
value is written with its precision. An unavailable level or crossing is `null`
in JSON and an empty field in CSV or TSV. Use `--overwrite` to replace an
existing result file.

For each multi-tensor ring, `max_residual` in `block_rings` and `residual`
in the temperature scan's `readings` table give the maximum over the requested
periodic and twisted sectors. Each Arnoldi bound is scaled by the largest
returned modulus of its own sector. A zero bound contributes zero. If any
nonzero bound has no nonzero scale, the maximum is empty. The one-tensor
scan uses zero because it diagonalizes each sector directly.

For block tensors, `--profile` adds an `Engine profile` table to the terminal
and named JSON output. It reports the Gram, the three parts of the cut, the update,
normalization, the one-tensor reader, and the setup, operator applications
and Arnoldi solve for the multi-tensor rings. The `result_copy` row counts
copies into owning tensors for results, closing tensors and Krylov scratch.

Each row gives the exclusive and inclusive wall time, call count and scalar
bytes copied by the engine. The byte count multiplies by the size of the scalar
object, which for `mpreal` does not include its digits. Exclusive times omit
nested phases and add up to the profiled time. The table's metadata gives the
whole run's wall time and the time outside every phase.

For CUDA, `--profile` waits for the selected device at entry and exit of
each phase. This includes asynchronous execution in elapsed time and
limits overlap. Runs without `--profile` omit these timing barriers.

One step along y is three block-tensor stages. The engine is the mirror image
of `dense_hotrg.hpp`'s: it takes the isometry from the right pair, whose legs
are inputs. The XY vertex is symmetric under the mirror, so the two engines
agree. In block form the mirror is not a plain exchange of the horizontal
labels. With directed charges it sends `(l, r)` to `(−r, −l)`, because the
selection rule `l + d = u + r` must still hold. The comparison therefore goes
through `to_dense_reference` (`abelian_hotrg_reference.hpp`). It expands a site
tensor into a dense array, mapping its right leg to the dense left leg and its
left leg to the dense right leg.

- **Gram.** The Gram of the fused right pair, `theta : (r1′, r2′) ← (r1, r2)`,
  is two compositions over two legs and one other-hand pairing over two legs.
  No leg crosses another. `gram_y` contracts bent and adjoint views
  (`repartition`, `adjoint`) directly. The last step stands the two products
  side by side and joins their inner legs (`contract_adjacent<2, BoundaryEnd::Left>`).
  It reads bent views and writes the Gram in its final order.
- **Cut.** The Gram factorization gives the spectrum per charge of the
  pair. A `cut_rule` selects the states that form the isometry
  `W : (r1, r2) ← (k)`.
- **Update.** Join the two sites on their vertical bond. Project the fused right
  and left bonds with the cut isometry and its transpose (the example is real).
  In output-first indices the update is

  ```text
  T′[kL,d; u,kR] = Σ W†[kL; l1,l2] Tlower[l2,d; s,r2] Tupper[l1,s; u,r1] W[r1,r2; kR]
  ```

  The sum runs over the vertical bond `s` and the four horizontal legs. `kL`
  and `kR` are the new left and right bonds. `W` closes the right bonds of the
  upper vertex and its transpose the left bonds of the lower vertex
  (`contract_adjacent<1>` twice). The two halves then share `(l1, s, r2)` and
  compose (`contract`), so no leg crosses another and the largest step is one
  matrix product for each pair of blocks.

The XY and clock and Potts block programs accept `--update-piece-size=8`
to process at most eight states per contraction of the new right bond.
Any positive size selects the [update in pieces](../../docs/tensor_network/abelian_hotrg.md#update-in-pieces).
This reduces intermediate storage for large sectors and may increase runtime.
Omit it for the two halves above. It does not apply to the XY `--dense` engine.

The XY Gram has two dense axes per side. CUDA `block_svd` and `block_eigh`
combine these axes within each packed `ColumnMajor` block and split selected
vectors back into rank-three factors. Strided views, including permuted,
repartitioned and adjoint views, still need one dense axis per side.
Grouped-axis APIs and complex cuSOLVER support remain open in
[#381](https://github.com/Uni20-dev/uni20/issues/381).

The step along x is the step along y of the axis-exchanged tensor. Each step
divides by the block Frobenius norm from `norm_host`. This scale is invariant
under unitary changes of basis within a charge sector. The physical partition
function comes from closing the opposite legs and restoring the accumulated
log scales.

The Gram, update and multi-tensor rings pass permuted, bent and adjoint
views directly to the contractions. These views borrow the stored blocks
from their owners. The host BLAS backend can still
[pack individual blocks](../../docs/linalg/tensor_contraction.md#packed-gemm)
or stage a strided matrix in a batch. The enclosing phase includes that
work in its time. The `result_copy` byte count excludes backend workspace.

In the [D=32 comparison](https://github.com/Uni20-dev/uni20/pull/434)
with `--window=4 --rounds=5 --block-rings=2,3` and one OpenBLAS thread,
the cost of borrowing operands varied by CPU.

| Host and CPU | Wall time, copies → views | Peak RSS with views |
| --- | ---: | ---: |
| polaron, Xeon Gold 6254 | 29.78 → 38.00 s (+28%) | No saving |
| fracton, Threadripper 9970X | 13.87 → 14.52 s (+5%) | 25% lower |
| ryzen, Core i7-12700KF | 18.94 → 17.81 s (−6%) | 29% lower |

The Xeon slowdown comes from `contract_adjacent<2>(x_ready, middle)` in
the three-site `ring_apply`. Both operands are strided views. The packed
GEMM path can repack a block for each pair that uses it.
[#438](https://github.com/Uni20-dev/uni20/issues/438) tracks measuring
that cost and packing each block once per contraction.

### The cut rule

`--gram-cut=svd` uses the left singular vectors of each Gram sector, and
`--dense` always does. `--gram-cut=eigh` computes all eigenpairs of each sector.
`--gram-cut=selected-eigh` (default) starts with `D` candidates per sector and
looks past the global cut until the boundary cluster ends. A global charge
filter changes that boundary, so a cluster-aware cut with `--max-charge`
uses the full spectrum. The pairs rule requests one extra state to detect a
tie that crosses the cut. A replay uses the largest requested sector count
as its cap. The spectrum table lists only computed candidates. The trace
and discarded weight include the omitted tail using the Gram diagonal.
The factorization phase in `--profile` is `cut_svd`, `cut_eigh` or
`cut_selected_eigh`, respectively.

| Option | States kept |
| --- | --- |
| `--rule=pairs` (default) | The leading `D` Gram eigenvalues, with the k-th states of `+q` and `-q` taken or dropped together, so that `D_q = D_-q`. Values equal to within `1e-9` form a cluster, and a cluster is taken whole or not at all, so the bond may hold fewer than `D` states. |
| `--rule=global` | Target the leading `D` Gram values across all eligible sectors. |
| `--clusters=keep` (global default) | Include every member of the [boundary cluster](../../docs/tensor/operations.md#svd-truncation-and-degenerate-clusters), even beyond `D`. |
| `--clusters=drop` | Drop the whole cluster to stay within `D`. An empty bond is an error. |
| `--clusters=split` | Take the original prefix even at a tie. Exactly equal values are taken in the library's order of charges, `+q` before `-q`; rounding orders values that are equal only in exact arithmetic, so a run can differ between machines. |
| `--gap-window=F` | Move the cut to a [wide gap](../../docs/tensor/operations.md#moving-the-cut-to-a-wide-gap) between `D` and `(1 + F) D` states with `keep`, or between `(1 - F) D` and `D` with `drop`. Zero by default; refused with `split`. |
| `--max-charge=Q` | Either rule, restricted to `\|q\| <= Q`. |
| `--counts=FILE` | Explicit `D_q`: one line per move, `q:count q:count ...`, moves in the order y, x, y, x. Moves beyond the file fall back to `--rule`. A listed move is taken as written, whatever `--rule` and `--max-charge` say. |

Every cut reports its `D_q` and its discarded weight, the dropped Gram
eigenvalue sum over the trace. `--write-counts=FILE` writes the `D_q` of a flow
in the format `--counts` reads, so a flow can be replayed with the same map.
The counts file must be new, even when `--overwrite` is used for result files.

### Reading the spectrum

`ring_levels` joins the two horizontal legs of one coarse tensor. This is the
transfer matrix of a periodic strip one coarse tensor wide, and charge
conservation makes it block diagonal in the charge of the vertical leg.
`block_ring_levels` reads the ring of two or three coarse tensors: the ring is
applied to a block-tensor state `(d1, ..., dm) -> (charge)` by block
contractions, and its leading eigenvalues in one charge sector are found by the
restarted real Arnoldi solver of `uni20/krylov` through
`BlockTensorMatrixFreeOps`. The solver tests convergence when its basis is
full, so the reader uses a basis of 8 (`--krylov-dimension`), which at bond 32
takes about half the time of the solver's default of 20 and gives the same
levels.
Both readers can put the U(1) rotation by pi, `(-1)^q`, on the closing bond,
which is the pi-twisted boundary condition. On a ring of `m` tensors after `k`
rounds the circumference is `C = m 2^k` and
`X = (m / 2 pi) ln(lambda_0 / lambda)` against the periodic charge-0 vacuum.

Two limits of these readers:

- **The one-tensor ring is the least accurate.** A sector holds only the `D_q`
  states of the bond, a level is `exp(-2 pi X)`, and a circumference is
  reached with one more round than on two tensors. For `M = 4` near the
  transition, its levels differ from the two-tensor ring's at the same
  circumference by up to 4 % at `D = 48`, its `T*` by 2e-4 to 6e-4 at
  `D = 64`, and the charge-0 level at `X = 1` reads 0.81 to 0.88 at `D = 32`
  and 1.01 to 1.03 at `D = 48`.
- **The rings of two and three tensors have exactly degenerate pairs.** The
  ring commutes with the translation `S` of its tensors (`ring_translate`),
  and a level whose translation eigenvalue is not real is a pair: every level
  of the pi-twisted sectors of odd charge on a ring of two, and every level of
  nonzero ring momentum, in every sector, on a ring of three. The Arnoldi
  solver starts from one vector and returns such a pair once or twice, as
  rounding decides.

The reader therefore has two modes. With `ring_momentum::any` it reads a whole
charge sector, and only the leading level is reliable. With
`ring_momentum::zero` the operator is `P_0 M`, where
`P_0 = (1/m) (1 + S + ... + S^(m-1))` projects on zero ring momentum, so the
iteration stays in that sector and returns each of its levels once. With the
twist the leg that crosses the closing bond takes the bond's sign, so `S^m` is
`(-1)^q` and the sector exists at even charge only. The levels `--locate` reads
(`W`, `V`, the level above `V`, and the charge-1 level) have zero momentum, and
the example reads them in that mode; it reads the pi-twisted charge-1 sector
whole.

### Locating the transition

`--locate` finds the Berezinskii-Kosterlitz-Thouless temperature by level
spectroscopy (Ueda and Oshikawa, Phys. Rev. B 104, 165132). `W` is the lowest
periodic charge-2 level and `V` the lower of the two leading levels of the
pi-twisted charge-0 sector. They carry the same leading logarithmic correction
on the transition line, so the zero of `W - V` in `T` is the estimate `T*(C)`.
The `D_q` of every move are chosen once, at `--t-ref`, and reused at every
temperature of the grid `--t-min`, `--t-max`, `--t-step`, which makes each
level a smooth function of `T`. The zero is reported by linear and by quadratic
interpolation, with `X_W`, `X_V` and the charge-1 level at the crossing.
`--locate` takes `--precision=fp32`, `fp64` or `fp128`.

For the window `M = 4` in fp64, on rings of three tensors, `T*` by quadratic
interpolation reads as follows; Ueda and Oshikawa give `0.892943(2)`.

| `D` | `C = 12` | `C = 24` | `C = 48` | `C = 96` | Largest discarded weight per move |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 0.893081 | 0.893232 | 0.894319 | 0.896435 | 7.4e-2 |
| 48 | 0.893187 | 0.893286 | 0.893631 | 0.894155 | 5.8e-2 |
| 64 | 0.893132 | 0.893027 | 0.892878 | 0.892517 | 4.6e-2 |
| 96 | 0.893120 | 0.893023 | 0.892935 | 0.892861 | 3.2e-2 |

`C = 12` and `C = 24` are settled in `D`; `C = 96` is not settled at `D = 96`.
One temperature, with five rounds and the rings of one, two and three tensors,
takes about 28 s at `D = 32` and 150 s at `D = 48` on a Xeon Gold 6238.

### Element types and checks

The contractions, the Gram and the one-tensor reader are written for any real
element type with an explicit working precision. The step and the flow take the
types that `uni20::block_svd` and `uni20::block_eigh` factor:
`--precision=fp32`, `fp64` and, in a build with the
[MPLAPACK kernels](../../docs/linalg/scalar_configuration.md), `fp80`,
`fp128` and `mpreal`. `--bits=N` sets the working precision of `mpreal` in bits,
128 by default, from 2 to 1048576, and is refused with another precision. The
rings of two and three tensors are read by Arnoldi, which takes `fp32`, `fp64`
and `fp128`, so `--block-rings` and `--locate` are refused in `fp80` and
`mpreal`. A flow, `--dense` and `--block-threads` run in both. The
[abelian HOTRG guide](../../docs/tensor_network/abelian_hotrg.md#element-types)
gives the types of the engine.

`--check` verifies the engine in double precision, whatever `--precision` says,
and exits non-zero on any failure:

- the vertex, the Gram, an untruncated step and an untruncated round against
  dense loops over the definition, to the 2 x 2 torus;
- the dense vertex leg order and untruncated flow, and parallel against
  serial packed cuts and trace.
- each cut rule, and a flow replayed from its own `D_q`;
- the one-tensor ring against the trace, periodic and twisted, and the rings of
  two and three tensors against dense sectors diagonalized whole, with and
  without the projection on zero ring momentum.

The vertex uses Uni20's scaled modified Bessel sequence for orders `0…M`.
Each stored leg weight is the square root of `exp(-β) I_n(β)`. Four legs remove
a common factor of `exp(2β)` per site, so the flow restores `2β` directly in
`ln Z / N`. Low temperatures can therefore be used even when the physical
vertex would overflow. Vertex weights, spectroscopy and crossing interpolation
use the selected scalar precision, including parsing the temperature grid.
`--temperature` is read at the working precision too.

The dense arrays these checks compare against are in
`abelian_hotrg_reference.hpp`. They leave the symmetry-aware path and are used for
comparison only. `uni20_models_tests` compares the engine with them in `fp32`,
`fp64` and, with MPLAPACK, `fp128`. The
[test files of the guide](../../docs/tensor_network/abelian_hotrg.md#checks)
include the one for `fp80` and `mpreal`.

## Clock and Potts HOTRG on Z(q) block tensors

`clock_potts_hotrg_example.cpp` coarse-grains the square-lattice `q`-state clock
and Potts models with HOTRG on Z(q) block tensors. The engine is
`abelian_hotrg.hpp`, the engine of both this example and the XY example. It runs
on any bosonic Abelian symmetry of the library; this example uses it with one
Z(q) factor or without symmetry, and the XY example with one U(1) factor. The
modules `clock_model.hpp` and `potts_model.hpp` give the vertex of each model,
built on `zn_vertex.hpp`; the program selects between them by `--model`, where it
builds its tensors. With Z(q) the site tensor is the morphism
`T : (l, d) ← (u, r)` with `q_u + q_r = q_l + q_d (mod q)`, one 1 x 1 block per
conserving key, and the element `sqrt(λ_u λ_r λ_l λ_d)` of the model's bond
Fourier weights `λ`, `bond_weights(q, K)`. The charges are the residues
`0 .. q-1` of the factor `Q:Z(q)`. A vertex carries the factor `exp(2K)`, which
the flow restores in `ln Z / N`, so low temperatures stay finite.
`abelian_hotrg_replay.hpp` saves the half steps of a flow and replays them with
impurity tensors; with `block_energy` it carries the energy per site at zero
field as an expectation value.

Build the executable with `UNI20_BUILD_EXAMPLES=ON` and `UNI20_BUILD_CLI=ON`. It
installs a `TbbScheduler` with oneTBB's default concurrency, as the XY example
does. On the CPU, the Z(q) flow and its rings use
`ParallelPackedSparseBlockStorage<>`, so independent blocks run in parallel on
this scheduler. There is no `--block-threads` option. The CPU affinity of the
process limits the concurrency, for example `taskset -c 0-3`.

`--execution=cuda` runs the Z(q) flow and its rings on one CUDA device, in `fp32`
or `fp64`, with the requirements, `--cuda-device` and exit status 77 of the
[XY example](#u1-hotrg-of-the-2d-xy-model), which also says what stays on the
device. `--symmetry=none` and `--check` run on the CPU only and are refused with
`--execution=cuda`.

`--symmetry=none` runs the same engine without symmetry, on tensors in the spin
basis. This run takes an external field and prints the magnetization and the
energy per site; see
[The run without symmetry and the field](#the-run-without-symmetry-and-the-field).

```bash
./build/examples/clock_potts_hotrg_example                 # Potts q = 3, T = 1, bond 16, 4 rounds
./build/examples/clock_potts_hotrg_example --model=clock --q=5 --temperature=1.0 --bond=32
./build/examples/clock_potts_hotrg_example --model=clock --q=2 --temperature=2.5 --bond=8
./build/examples/clock_potts_hotrg_example --model=clock --q=5 --rule=global --max-distance=1 --bond=9
./build/examples/clock_potts_hotrg_example --precision=mpreal --bits=256 --bond=4 --rounds=2
./build/examples/clock_potts_hotrg_example --execution=cuda --bond=32
./build/examples/clock_potts_hotrg_example --check
./build/examples/clock_potts_hotrg_example --write-counts=counts.txt --record=flow.json
```

| Option | Meaning |
| --- | --- |
| `--symmetry=zq\|none` | Z(q) block tensors (default), or no symmetry, in the spin basis. |
| `--model=clock\|potts` | The Hamiltonian: `-J cos(2 pi (a - b) / q)` or `-J delta(a, b)`. |
| `--q=Q` | Number of states, at least 2. |
| `--temperature=T` | `T > 0` in coupling units `J = 1`; `K = 1 / T`. Any model and `q`. |
| `--field=H` | External field in units of `J`, a finite number of either sign (default 0). A field that is not zero needs `--symmetry=none`. |
| `--bond=D` | Target bond dimension (the global rule and a run without symmetry keep a tied cluster by default). |
| `--rounds=N` | Number of y/x blocking rounds. |
| `--update-piece-size=N` | Split each sector of the new right bond into [pieces](../../docs/tensor_network/abelian_hotrg.md#update-in-pieces) of at most `N` states. `N` must be positive. The default update forms both halves in full. |
| `--gram-cut=svd\|eigh\|selected-eigh` | The factorization of each Gram sector: all singular vectors, all eigenpairs, or the leading eigenpairs only (default). |
| `--rule`, `--clusters`, `--max-distance`, `--counts`, `--write-counts` | The cut, below. |
| `--levels=L`, `--rings=M,...` | Levels per charge to print, and the ring sizes (1, 2 or 3 tensors), all three by default. `fp80` and `mpreal` read the ring of one tensor only: it is their default, and another size is refused. |
| `--krylov-dimension=B` | Arnoldi basis size of the rings of two and three tensors. The default `0` takes the solver's `max(20, 6 L + 8)` for `L` levels, enough for closely spaced levels; a nonzero `B` is used as given, at least `L + 2`. |
| `--execution=cpu\|cuda`, `--cuda-device=N` | Run on the CPU (default) or on the visible CUDA device `N` (default 0); CUDA takes `fp32` and `fp64` only. |
| `--precision=fp32\|fp64\|fp80\|fp128\|mpreal` | Scalar precision, `fp64` by default; `fp80`, `fp128` and `mpreal` need a build with their MPLAPACK kernels. See [element types](../../docs/tensor_network/abelian_hotrg.md#element-types). |
| `--bits=N` | Working precision of `mpreal` in bits, 128 by default, from 2 to 1048576; refused with another precision. `--temperature` and `--field` are read at the working precision. |
| `--check` | The reference checks, in `fp64` whatever `--precision` says. |
| `--record=FILE` | Additional named-JSON file with the complete scientific record. |

The `flow` table gives, round by round, the kept bond (the larger of the two
cuts), the discarded weight of both cuts, `ln Z / N`, the `exact` value at
`q = 2`, and the `seconds` of the two steps and the torus trace, without the
rings. The `exact` value is the Onsager `ln Z / N` of the infinite lattice,
which a torus of width `2^log2_width` approaches slowly. The clock weight
`exp(K cos(pi (a - b)))` at `q = 2` is the Ising weight at coupling `K`, so
`exact` is `onsager(K)`. The Potts weight `exp(K delta)` is
`exp(K / 2) exp((K / 2) s s')`, so `exact` is `K + onsager(K / 2)`. At `q = 2`
the program evaluates the Onsager value with 400000 quadrature points, which in
`mpreal` takes seconds and is most of the time of a small run. The summary holds
`unit_lnz`, `K` and `log_prefactor`. The
`cuts` table gives the `D_q` of each move, and `levels` the leading levels of each
ring size in each charge with `X = (m / 2 pi) ln |λ_0 / λ|`, against the largest
charge-0 level of that ring. The `gram_spectrum` table is in the record only.
With `--gram-cut=selected-eigh` it lists the computed candidates and not the rest
of the discarded tail. The other two methods list every state.

Read `converged` for each level. Arnoldi can resolve the leading levels while
a smaller one in the same charge sector remains unconverged. All returned
levels stay in the table. On rings of two and three tensors, `residual` is
that level's Ritz residual bound divided by the largest returned modulus in
its sector. The solver tests each level on its own scale, with a floor for
levels near zero and a default tolerance of `epsilon^(3/4)`. Comparing the
printed residual with the tolerance can therefore give a different answer.

An empty residual means either a dense one-tensor ring (always marked
converged) or a nonzero bound in a sector with zero scale. A zero Arnoldi
bound gives zero even at zero scale. A basis of 8 can stop before closely
spaced third and fourth levels converge.

The `log2_width` column gives the number of completed rounds, and a ring of `m`
tensors has circumference `m × 2^log2_width`.

### The cut rule

| Option | States kept |
| --- | --- |
| `--rule=pairs` (default) | The leading `D` Gram eigenvalues, with the k-th states of `k` and `q - k` taken or dropped together, so that `D_k = D_{q-k}`. The self-dual charges `0` and, for even `q`, `q / 2` count singly. Values equal to within `1e-9` form a cluster, and a cluster is taken whole or not at all, so the bond may hold fewer than `D` states. |
| `--rule=global` | Target the leading `D` Gram eigenvalues whatever their charge. |
| `--clusters=keep` (global default) | Include every member of the [boundary cluster](../../docs/tensor/operations.md#svd-truncation-and-degenerate-clusters), even beyond `D`. |
| `--clusters=drop` | Drop the whole cluster to stay within `D`. An empty bond is an error. |
| `--clusters=split` | Take the original prefix even at a tie. The block engine takes exactly equal values in the library's order of charges, `0, 1, 3, 2` for `q = 4`; rounding orders values that are equal only in exact arithmetic, so a run can differ between machines. |
| `--gap-window=F` | Move the cut to a [wide gap](../../docs/tensor/operations.md#moving-the-cut-to-a-wide-gap) between `D` and `(1 + F) D` states with `keep`, or between `(1 - F) D` and `D` with `drop`. Zero by default; refused with `split`. |
| `--max-distance=R` | Either rule, restricted to charges with `min(k, q - k) <= R`. |
| `--counts=FILE` | Explicit `D_k`: one line per move, `k:count k:count ...`, moves in the order y, x, y, x. A listed move is taken as written, whatever `--rule`, `--bond`, `--clusters`, `--gap-window` and `--max-distance` say. Moves beyond the file fall back to these options. |

The three factorizations of `--gram-cut` agree to rounding while the cut lies in
a gap of the spectrum. If it splits degenerate states, each method can keep a
different combination of them, and the discarded weights of later cuts can then
differ. `selected-eigh` computes the eigenpairs that the cut can keep and looks
past the bond only as far as a tie at the cut requires. It computes the whole
spectrum with `--gap-window`, and with `--max-distance` under the global rule
unless `--clusters=split` is set. The [XY example](#the-cut-rule) gives its
candidates per charge.

With Z(q), `--clusters` and `--gap-window` apply to the global rule only and are
refused with the pairs rule. The run without symmetry uses the global rule and
takes them without `--rule`.

With Z(q), at very low temperature the charges are degenerate and the leading
cluster holds every charge, so the pair rule with `q = 3` needs a bond of at
least 3. The global rule at an exact tie depends on `--clusters`: for Potts
`q = 3` at `T = 0.0001` with `--bond=1`, `keep` holds one state of each charge,
so the bond is 3; `split` holds one state, here of charge 0, in every cut; and
`drop` leaves the first cut without a state, so the run fails.

The counts text lists the charges in residue order, `0:3 1:3 2:2`, whatever
order the engine stores the sectors in. `--write-counts=FILE` writes the `D_k` of
a flow in the format `--counts` reads. A label outside `0 .. q-1` is refused,
with the label and the line number, instead of being reduced modulo `q`. The
counts file must be new, even when `--overwrite` is used for result files.

### Reading the spectrum

`ring_levels` reads the periodic transfer matrix of one coarse tensor and
`block_ring_levels` the ring of two or three, per charge, as in the XY example.
The rings of two and three tensors are read at zero ring momentum, without a
twist. The engine also reads the pi-twisted rings, which put the sign `(-1)^k`
on the closing bond. This is the Z(q) element `q / 2` and exists for even `q`
only; a twist on an odd `q` is refused. The sign is real, so the twisted rings
stay real. This executable has no twist option yet.

`--check` runs the reference checks in fp64, one row per item in the `checks`
table, and exits non-zero if any row fails. They are listed in the
[abelian HOTRG guide](../../docs/tensor_network/abelian_hotrg.md).

### The run without symmetry and the field

```bash
./build/examples/clock_potts_hotrg_example --symmetry=none --model=clock --q=3 --temperature=1.25 --field=0.2 --bond=8
./build/examples/clock_potts_hotrg_example --symmetry=none --model=potts --q=3 --temperature=0.9 --field=0.01 --bond=8 --rounds=8
```

A field breaks Z(q), so a run with Z(q) refuses one that is not zero. With
`--symmetry=none` the tensors are in the spin basis, each leg has one sector of
the neutral charge, and the cut is the global rule. The field adds
`-h cos(2 pi s / q)` (clock) or `-h delta(s, 0)` (Potts) to `E / J` at each
site; the [abelian HOTRG
guide](../../docs/tensor_network/abelian_hotrg.md#external-field-and-magnetization)
gives the conventions.

| Options | `--symmetry` |
| --- | --- |
| `--model`, `--q`, `--temperature`, `--bond`, `--rounds`, `--gram-cut`, `--update-piece-size`, `--precision`, `--bits`, `--record` and the output options | both |
| `--field` other than zero | `none` |
| `--clusters`, `--gap-window` | `none`; `zq` with `--rule=global` |
| `--rule`, `--max-distance`, `--counts`, `--write-counts`, `--levels`, `--rings`, `--krylov-dimension`, `--execution=cuda`, `--cuda-device` | `zq`; refused with `none` |

`--check` runs the same reference checks whatever `--symmetry` says.

A run without symmetry prints one table, `flow`, with one row per round:

| Column | Meaning |
| --- | --- |
| `log2_width` | The number of completed rounds; the block has width `2^log2_width`. |
| `bond` | The larger kept bond of the round's two cuts. States of zero weight are not kept, so the bond can stay below `--bond` at a very low temperature. |
| `discarded_y`, `discarded_x` | The discarded weight of each cut. |
| `lnz_per_site` | `ln Z / N` of the block closed on itself in both directions. |
| `exact` | The Onsager value of the infinite lattice, as with Z(q); only at `q = 2` and zero field. |
| `magnetization` | The order parameter `m` on the same block: `<cos(2 pi s / q)>` (clock) or `(q <delta(s, 0)> - 1) / (q - 1)` (Potts). |
| `energy` | The energy per site in units of `J` on the same block, with the field term included. |

The summary holds `unit_lnz`, `K`, `h` and `log_prefactor`.

By default a cluster of tied Gram values at the cut is kept whole, so the bond
can exceed `--bond`; `--clusters=split` never keeps more than `--bond` states,
and `--clusters=drop` drops the cluster.

At zero field the exact magnetization of a finite block is zero. A run without
symmetry does not impose the symmetry of the states, so it prints zero only up to
rounding errors, and the run can amplify them. Read the column at zero field as
a check of the symmetry of the run, not as a measurement.

Below the transition the ordered states are nearly degenerate on the block.
Rounding errors grow with the number of rounds and decide the printed value,
which is not the spontaneous magnetization.

Above the transition the value can also leave the rounding level. If the cut
falls between nearly equal Gram values that belong to different representations,
the asymmetry that rounding leaves is mixed into the kept states in proportion to
the inverse of their gap, and it can grow over several rounds before it decays.
The default tolerance keeps the members of one representation together and does
not prevent this. For the 3-state Potts model at `T = 1.2` over ten rounds in fp64
on Linux x86-64, the largest value is `3.7e-6` with bond 6, `1.5e-7` with the
bonds 7 and 8, between `2e-8` and `5e-8` with the bonds 2 and 10, `2e-12` to
`4e-12` with the bonds 3 and 11, and `1e-15` to `2e-15` with the bonds 4, 5, 9
and 12. The values depend on the platform and the solver.

Use a small field to measure the magnetization.
