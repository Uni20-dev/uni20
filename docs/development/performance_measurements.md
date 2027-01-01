# Performance Measurements

Uni20 algorithms select their timing instrumentation through a measurement
policy. The default policy compiles out the timing calls.

For backend selection, call counts and stack attribution, use a separate
[kernel dispatch profile](../architecture/kernel_dispatch.md#profiling-dispatches).
Set `UNI20_ENABLE_DISPATCH_DIAGNOSTICS=OFF` when building benchmark binaries
that should omit the dispatch observer check. For a worked comparison of CPU
reference and BLAS timings, see [Profile a batch of matrix products](dispatch_profiling_tutorial.md).

The shared vocabulary is defined in
[`performance_measurements.hpp`](../../src/uni20/common/performance_measurements.hpp).

`UNI20_ENABLE_DISPATCH_DIAGNOSTICS=ON` is the default. With this setting,
dispatch checks whether an observer is active. The scheduler also checks for a
profiling hook on coroutine resumption, direct transfer between tasks, and
synchronous batch execution, even when the environment profile is off. The
benchmark setting above compiles out all of these checks.

## Measurement Levels

`MeasurementLevel` defines three compile-time levels:

| Level | Cost model | Intended use |
|---|---|---|
| `none` | Direct invocation only | Ordinary algorithms and benchmarks |
| `coarse` | Two host clock reads per measured phase | Operation and phase attribution |
| `detailed` | Coarse timing plus per-item storage and clock reads | Load balance, overlap, and scheduler-tail investigations |

`NoMeasurements` is the disabled timing policy. Instrumented algorithms use
`if constexpr` so the timing policy adds no clock reads, counters, atomic
operations, virtual calls, recorder checks, or profiling state.

`DurationMeasurements<Event, EventCount>` records count, total, minimum,
maximum, and mean inclusive host wall duration for a fixed event enum. It is not
thread-safe: coarse phase events are recorded by the calling thread.

`DetailedMeasurements<Event, EventCount>` additionally retains individual
`BatchMeasurement` records. Detailed item functions write disjoint slots, and
the calling thread aggregates those slots after the synchronous batch joins.
The measured item path performs two clock reads, ordinary slot writes, and two
relaxed atomic increments which establish an unambiguous start/finish boundary
order for overlap accounting.

## Algorithm Integration

An algorithm with an ordinary and an instrumented overload follows this shape:

```cpp
template <class Measurements>
  requires performance::DurationMeasurementPolicy<Measurements, event>
auto operation(arguments..., Measurements& measurements)
{
  return performance::measure_duration(
      measurements,
      event::phase,
      [&] { return implementation(arguments...); });
}

auto operation(arguments...)
{
  performance::NoMeasurements measurements;
  return operation(arguments..., measurements);
}
```

Do not replace the policy with a recorder pointer in the ordinary overload. A
null check still changes the hot path and makes the disabled cost depend on
branch prediction and compiler interprocedural analysis.

Measurement collectors are separate from mathematical result objects. This
keeps profiling lifetime, storage, and reporting out of tensor and solver
semantics. A caller creates a collector, passes it explicitly, and reports or
resets it after the operation.

## Synchronous Batch Measurements

`measure_batch()` accepts the item count, a synchronous batch executor, and an
indexed item function. Its levels behave as follows:

- `none` passes the original function directly to the executor;
- `coarse` measures only the executor's inclusive wall duration;
- `detailed` wraps each item, retains disjoint start/finish slots, aggregates
  after join, records the batch, and rethrows any executor exception.

One detailed batch record contains:

- requested, started, and completed item counts;
- inclusive batch wall duration;
- summed and maximum completed-item durations;
- first-item start delay and item-start spread;
- item-finish spread and return-after-last-finish duration;
- peak overlap of measured item intervals.

Wall durations use the steady clock. Peak overlap uses the independently
sequenced start and finish boundaries, so equal clock timestamps preserve
serial ordering and zero-duration items without an ambiguous tie-break.

The executor contract must guarantee that each started index is invoked at most
once and that no item remains active after return. Uni20's lightweight scheduler
batch interface already provides that synchronous join boundary.

These measurements deliberately perturb fine-grained work. Use them to locate
imbalance or scheduler overhead, then repeat the final benchmark with
`NoMeasurements`.

## Clock And Execution Domain

`WallClock` is `std::chrono::steady_clock`; durations are host wall durations in
nanoseconds. A host duration around a CUDA or other asynchronous provider call
measures submission unless the operation synchronizes before returning. It must
not be presented as device execution time.

Future CUDA timing should use CUDA events retained by the appropriate lease or
task frame. MPI timing may need communicator-aware aggregation. Both can use the
same compile-time policy principle while supplying domain-specific records.

## Two-Site DMRG

`TwoSiteDmrgPerformanceMeasurements` records inclusive run, sweep, bond, center
construction, local eigensolver, individual effective-Hamiltonian application,
block SVD, density eigensolver, state selection, factor materialization, and
environment-update phases. The detailed alias
`DetailedTwoSiteDmrgPerformanceMeasurements` also records Krylov vector
allocation, vector-update, and reduction calls, plus per-charge solves in
`svd_sector_batch` and `density_sector_batch`. A bond that retries with SVD
records both `block_density` and `block_svd`, two `state_selection` events and
one `factor_materialization`. The latter includes the directional projection
when the density solve is accepted.

```cpp
DetailedTwoSiteDmrgPerformanceMeasurements measurements;

auto result = run_two_site_dmrg(
    mps,
    mpo,
    environments,
    options,
    measurements,
    ParallelPackedSparseBlockStorage<>{});
```

The phase hierarchy is inclusive: run contains sweeps, sweeps contain bond
updates, and bond updates contain their component phases. Do not sum parent and
child durations as if they were exclusive.

The current detailed checkpoint groups Krylov copy, AXPY, scale, and zeroing as
vector updates. It does not yet time each contraction group or selected-factor
construction item. Those require explicit lower-level event propagation. They
must not be approximated by adding clocks to every generic tensor operation in
ordinary builds.

The registered spin-half Heisenberg DMRG example exposes these policies as
`--measurements=off`, `--measurements=coarse`, and
`--measurements=detailed`. The switch selects separate template instantiations
before entering the DMRG run.

A detailed DMRG collector can define `synchronize_phase()`. DMRG then calls
it before starting each measured bond phase or Krylov operation and again
inside the timer after the operation returns. The ordinary detailed collector
above has no such hook. The [Heisenberg example](../../examples/models/)
supplies one on CUDA to wait for its device streams. This measures host wall
time through completion and reduces overlap. Use it to attribute work to
phases, including H inside the local eigensolver. Use the whole steady sweep
with measurements off or coarse for throughput. Those modes add no phase
waits, so queued work can finish during a later phase.
