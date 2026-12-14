# Async Quick Reference

This page is intentionally compact. Use it for fast lookup during implementation,
code review, and AI-agent prompting.

For explanations, see:

- `getting_started.md`
- `buffers_and_awaiters.md`
- `coroutines_primer.md`
- `cookbook.md`
- `runtime_model.md`
- `exceptions_and_cancellation.md`

## Core Types

| Type | Purpose | Key methods |
|---|---|---|
| `Async<T>` | Async value + epoch queue | `read()`, `write()`, `wait()`, `get_wait()`, `move_from_wait()` |
| `ReadBuffer<T>` | Read gate for one epoch | `co_await reader`, `transfer()`, `maybe()`, `or_cancel()`, `wait()`, `release()` |
| `WriteBuffer<T>` | Exclusive mutable gate for one epoch | `co_await writer`, `transfer()`, `storage()`, `take()`, `take_release()`, `release()` |
| `AsyncTask` | Owns an initially suspended coroutine before admission | schedule via `schedule(...)` |
| `AccountedTask` | Host coroutine with optional wall/thread CPU measurements | `receipt()`, `schedule(...)`; see [accounting](task_accounting.md) |
| `IScheduler` | Internal route for resuming an already-bound task | no public submission API |
| `IAsyncScheduler` | Typed host-task scheduler interface | `schedule`, `execute_batch`, `pause`, `resume`, wait hooks |

Task ownership cycle:

```text
public AsyncTask/CudaTask
  -> runnable scheduler activation
  -> running coroutine
  -> suspended awaiter-owned BasicTask
  -> runnable scheduler activation
  -> ...
```

The promise's scheduler pointer and `TaskRegistry` records are non-owning. A
suspended awaiter-owned task is not queued in, or owned by, the scheduler.

Buffer model:

- `ReadBuffer<T>` is shared read access to one epoch
- `WriteBuffer<T>` is exclusive mutable access, including reading the old value
- `maybe()`, `or_cancel()`, `storage()`, `take()`, and `transfer()` select await paths; they do not create new buffers or epochs
- for one queue, an ordinary operation uses any number of readers or one writer, never a separate reader plus writer
- mutation reads the existing value through its one `WriteBuffer<T>`

Async aliases:

- `make_async_alias<View>(parent, args...)` constructs a durable view descriptor
  that retains `parent` and shares its exact epoch queue
- `make_async_alias_from_parent<View>(parent, args...)` also passes the parent's
  stable reserved address to a descriptor that resolves only after the shared
  epoch is readable; `async::reshape_view` uses this form
- alias descriptor types declare `async_alias_tag`, making `Async<View>` copies
  structural handle copies
- ordinary `Async<T>` copies remain scheduled value copies

## Canonical Coroutine Pattern

```cpp
auto kernel = [](ReadBuffer<int> in, WriteBuffer<int> out) static -> AsyncTask {
  auto owned = co_await in.transfer();
  int v = owned.get();
  owned.release();
  co_await out = v + 1;
  co_return;
};
```

Rules:

- coroutine lambdas are captureless
- coroutine lambdas are `static`
- pass buffers as coroutine parameters

## Read/Write Semantics

### Async<T> initialization

- `Async<T>()`: storage exists, value is unconstructed
- `Async<T>(args...)`: value is constructed immediately

### Async<T> assignment

| Expression | Meaning |
|---|---|
| `owning = value` | Rebind: detach and create fresh storage plus a fresh `EpochQueue`. |
| `mutable_alias = value_or_alias` | Write through: retain descriptor, owner, and queue, including for an exact-type source. An identical descriptor is a no-op. For distinct aliases on the same queue, supply an explicit owning snapshot. |
| `read_only_alias = anything` | Ill-formed: assignment to const or transforming read-only proxies is forbidden. |
| `async_assign(destination, source)` | Keep the destination timeline. Owning assignment enrolls its source read first. A write-through alias needs an independent source or the identical descriptor. |

`is_async_alias_v<T>` distinguishes aliases from independent values. Mutable
aliases provide an ADL-visible `assign_through(target, source)` operation;
read-only aliases do not. Every `Async<T>` can produce the same
`WriteBuffer<T>` epoch handle, but its proxy exposes only operations supported
by the payload: alias descriptors are read-only and cannot be emplaced, moved
out, or retargeted.

### ReadBuffer<T> await results

| Expression | Result |
|---|---|
| `co_await reader` (lvalue) | `T const&` |
| `co_await reader.transfer()` | `OwningReadAccessProxy<T>` |
| `co_await reader.maybe()` | `T const*` |
| `co_await reader.transfer().maybe()` | `std::optional<OwningReadAccessProxy<T>>` |
| `co_await reader.or_cancel()` | `T const&` or `task_cancelled` |
| `co_await reader.transfer().or_cancel()` | `OwningReadAccessProxy<T>` or `task_cancelled` |

### WriteBuffer<T> await results

| Expression | Result |
|---|---|
| `co_await writer` | `WriteAccessProxy<T>` (`T&` for values, `T const&` for aliases) |
| `co_await writer.transfer()` | `OwningWriteAccessProxy<T>` |
| `co_await writer.storage()` | `shared_storage<T>&` for independent values only |
| `co_await writer.transfer().storage()` | `OwningStorageAccessProxy<T>` for independent values only |
| `co_await writer.take()` | `T` moved out, then storage destroyed; values only |
| `co_await writer.transfer().take()` | `T` moved out, then storage destroyed and writer released; values only |
| `co_await writer.take_release()` | `T` moved out, then storage destroyed and writer released; values only |
| `co_await writer.transfer().take_release()` | `T` moved out, then storage destroyed and writer released; values only |

Awaiter/proxy distinction:

- expressions such as `writer.storage()` and `writer.take()` create temporary awaiters
- lvalue await paths return borrowed access tied to the original buffer
- `transfer()` moves the epoch capability through the awaiter into an owning result
- repeated awaits on one buffer use the same epoch; they do not enroll another writer

Critical write rule:

- `co_await writer = value` constructs empty storage and otherwise evaluates
  `stored_value = value`
- for aliases, the same expression invokes matching `assign_through` and never
  replaces the descriptor
- proxy assignment requires the source to both construct `T` and make
  `stored_value = source` valid for independent values
- `co_await writer += x` and `co_await writer -= x` also emplace independent values when unconstructed
- value-proxy `get()`, `operator->`, or conversion to `T&` throws `buffer_write_uninitialized` before initialization
- alias-proxy `get()` and `operator->` expose only the const descriptor
- use one writer, without a separate reader, to inspect and mutate an existing value
- operations that need a simultaneous reader and writer require distinct queues
  for those leases. Sequential accesses can reuse a queue. See the
  [deadlock diagnostics policy](runtime_model.md#deadlock-diagnostics).

Explicit alternatives:

- `proxy.emplace(...)` explicitly reconstructs an independent value in the same timeline
- `proxy.get() = value` assigns an independent value known to be constructed
- tensor element copying and backend dispatch use named operations such as `copy(...)`

## Async Ops (async_ops.hpp)

| Helper | Typical use |
|---|---|
| `async_assign(dst, src)` | copy-like value propagation |
| `async_move(dst, src)` | For an owning destination, convert an immediate source before enrolling the writer. An async source enrolls its own writer first. |
| `async_binary_op(out, a, b, op)` | Construct the output's `value_type` while both inputs are readable, then write it. An ordinary owning output may also be an input. |
| `async_compound_op(lhs, rhs, op)` | Update in place using a writer for `lhs` and a distinct reader or immediate value for `rhs`. |

Helper awaiters:

- `all(a, b, ...)`
- `try_await(awaitable)`
- `write_to(writer.transfer(), value)`

## Exceptions and Cancellation

Main exception types (`async_errors.hpp`):

- `task_cancelled`
- `buffer_read_uninitialized`
- `buffer_write_uninitialized`
- `async_value_uninitialized`

Unhandled exception behavior:

- promise captures `std::exception_ptr`
- forwards exception to registered sink epochs
- downstream awaiters rethrow on access

Sink registration:

- automatic for `WriteBuffer` coroutine parameters
- explicit via `co_await propagate_exceptions_to(buf1, buf2, ...)`

## Scheduler Choice

| Workload | Production (oneTBB) | Single-threaded testing and debugging |
|---|---|---|
| Host tasks only | `TbbScheduler` or NUMA-aware `TbbNumaScheduler` | `DebugScheduler` |
| Includes CUDA tasks | `TbbCudaScheduler` | `DebugCudaScheduler` |

Production applications install one scheduler in `main()` with
`set_global_scheduler(&scheduler)` and keep it for the entire run.
Tests use `ScopedScheduler` around APIs that submit globally, or supply the
scheduler explicitly for each submission and wait. Both CUDA schedulers also
run host tasks. See [Choosing a Scheduler](schedulers.md#choosing-a-scheduler).

For independent synchronous work, `async::execute_batch(count, callable)`
uses the installed scheduler and joins before returning. Without one, it runs
on the caller and warns once per process for batches larger than one item.
Install `DebugScheduler` for intentionally serial execution. See
[Lightweight Task Batches](schedulers.md#lightweight-task-batches).

## TaskRegistry Debugging

### Build-time

- `-DUNI20_DEBUG_ASYNC_TASKS=ON`
- `-DUNI20_DEBUG_DAG=ON`
- `-DUNI20_ENABLE_STACKTRACE=ON` when supported; this is the fresh-build default

If `<stacktrace>` is unavailable, the option defaults to `OFF` and the build
continues with degraded stacktrace output. Use `-DUNI20_ENABLE_STACKTRACE=OFF`
to disable otherwise available support explicitly.
`UNI20_DEBUG_DAG` adds Graphviz DOT snapshots and enables task-registry instrumentation.

### Runtime verbosity

Environment variable: `UNI20_DEBUG_ASYNC_TASKS`

- `none`, `off`, `false`, `0` -> no dump
- `basic`, `on`, `true`, `1` -> basic dump
- `full`, `all`, `verbose`, `2` -> full dump

Unknown/unset currently defaults to `basic`.

### DAG snapshots

Use `TaskRegistry::graphviz_dot()` or `TaskRegistry::dump_graphviz()` to capture the
current task/epoch/value graph. With `UNI20_DEBUG_DAG=ON`, coroutine
`ReadBuffer`/`WriteBuffer` parameters become coarse dependency edges before the task
runs, and concrete buffer `co_await` sites add finer dependency edges.
With stacktrace support, DOT labels use `created_at`, `scheduled_at`, and
`awaiting_at` for source locations. When only an enclosing function can be
identified, they use `created_in`, `scheduled_in`, or `awaiting_in`. The
registry omits a call-site label if it cannot identify a caller. Full traces
are available in tooltips. Use `TaskRegistry::set_stacktrace_options(...)` to
control how many frames appear there. Setting `max_frames=0` preserves compact
labels and omits the full trace text. Without stacktrace support the registry
still emits the DAG structure.

Use `TaskRegistry::snapshot()` for structured records, then
`TaskRegistry::diagnose_snapshot(snapshot)` for blocked-task, missing-writer, and
cycle annotations. `TaskRegistry::graphviz_dot(snapshot, diagnostics)` renders the
same captured point in time as DOT without recapturing runtime state.
`task_registry_report(snapshot, diagnostics)` renders the same data model through
the common presentation layer.

Open DOT snapshots with `xdot` and hover task, epoch, and `co_await` elements for
complete captured provenance. Visible graph labels and terminal reports retain
compact source locations.

DOT snapshots also annotate common debug cases:

- blocked readers/writers
- missing writers for currently blocked reads
- dependency cycles inferred from blocked-read and producer edges

Optional diagnostic labels:

```cpp
value.debug_name("x");
task.debug_name("update x");
```

Labels only affect debug output; they do not affect scheduling or dependencies.

For deadlock or external-debug paths, prefer
`TaskRegistry::graphviz_dot_best_effort()` or
`TaskRegistry::dump_graphviz_file_best_effort(path)`. These avoid waiting forever
if a debug lock is held and mark unavailable parts of the graph in the DOT output.

Queued dump request flow:

```cpp
uni20::TaskRegistry::request_graphviz_dump();
uni20::TaskRegistry::service_debug_requests();
```

Schedulers service queued requests at progress points. For out-of-band requests,
start the optional diagnostics service and trigger it with a request file or Linux
signal:

```cpp
uni20::TaskRegistry::DiagnosticsServiceOptions options;
options.request_file = "/tmp/uni20-dag/request";
options.signal_number = SIGUSR1;
uni20::TaskRegistry::start_diagnostics_service(options);
```

Reserve an unused `SIGUSR1` or `SIGUSR2` for diagnostics. Uni20 detects installed
handlers. If your program consumes a signal through `sigwait()` or `signalfd()`,
choose a different signal for diagnostics.

Alternatively, setting `UNI20_DEBUG_DAG_SIGNAL=SIGUSR1` before launching the
program starts the service during program initialization. Uni20's signal handler
only records the request, and the service thread writes the dump at its next poll;
no diagnostics run in the handler. See [the task registry guide](task_registry_debug.md)
for the details.

Useful environment defaults:

- `UNI20_DEBUG_DAG_OUTPUT_DIR`
- `UNI20_DEBUG_DAG_FILE_PREFIX`
- `UNI20_DEBUG_DAG_REQUEST_FILE`
- `UNI20_DEBUG_DAG_SIGNAL`
- `UNI20_DEBUG_DAG_POLL_MS`
- `UNI20_DEBUG_DAG_STACKTRACE_FRAMES`
- `UNI20_DEBUG_DAG_STACKTRACE_INTERNAL_FRAMES`
- `UNI20_DEBUG_DAG_DUMP_ON_EXCEPTION`

Automatic coroutine-exception diagnostics are debug-registry-only and disabled by
default. The environment switch enables both the live presentation report and DOT;
code can use `TaskRegistry::set_coroutine_exception_diagnostics_options(...)` with
`.write_graphviz = false` when it wants only the report.

Presentation controls also apply to terminal task-registry reports:

- `COLUMNS` overrides wrapping width
- `UNI20_COLOR` and `NO_COLOR` control ANSI styles
- `UNI20_GLYPHS` selects emoji, Unicode, or ASCII semantic glyphs
- `UNI20_CHARSET` selects UTF-8 preservation or ASCII fallback
- `UNI20_FALLBACK_TERMINAL_WIDTH` sets the width for terminals that cannot report their size (default 132). Redirected reports wrap only at an explicit width

## Fast Troubleshooting

| Symptom | Likely cause | First check |
|---|---|---|
| `scheduler does not accept task route` when a CUDA operation starts | the parent uses a host-only scheduler or the device is outside the scheduler's device set | check the installed scheduler and the input device |
| `buffer_write_uninitialized` | requested mutable reference before construction | replace with proxy assignment (`co_await writer = value`) or proxy `emplace(...)` |
| reader blocks forever | read/write dependency cycle or missing release | verify epoch ordering and `reader.release()` placement |
| cancellation unexpectedly propagates | `or_cancel()` path used and no value present | inspect upstream writer and exception sink routing |
| deadlock dump at shutdown | unresolved suspended tasks | inspect `TaskRegistry::dump()` task/epoch links |
| async DAG is unclear | hidden read/write ordering | inspect `TaskRegistry::graphviz_dot()` |

## Where to Look (Code and Tests)

Core code:

- `src/uni20/async/async.hpp`
- `src/uni20/async/buffers.hpp`
- `src/uni20/async/epoch_context.hpp`
- `src/uni20/async/async_task_promise.hpp`
- `src/uni20/async/debug_scheduler.hpp`
- `src/uni20/async/tbb_scheduler.hpp`

Tests that encode current behavior:

- `tests/async/test_async_basic.cpp`
- `tests/async/test_async_awaiters.cpp`
- `tests/async/test_task_registry.cpp`
- `tests/async/test_tbb_scheduler.cpp`
- `tests/async/test_reverse_value.cpp`
