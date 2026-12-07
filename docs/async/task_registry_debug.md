# TaskRegistry Debug Instrumentation

`TaskRegistry` is the async runtime introspection layer used for deadlock and
lifecycle diagnostics.

This document explains what it tracks, how to enable it, and how to interpret
presentation reports and Graphviz snapshots.

## Enablement

### Build-time switches

- `-DUNI20_DEBUG_ASYNC_TASKS=ON`
- `-DUNI20_DEBUG_DAG=ON`
- `-DUNI20_ENABLE_STACKTRACE=ON` when supported; this is the fresh-build default

CMake defaults `UNI20_ENABLE_STACKTRACE` to the result of a compile-and-link
probe. If unavailable, it defaults to `OFF` and the build continues with
degraded output and an explicit warning. Forcing it `ON` with an unsupported
toolchain is a configuration error; setting it `OFF` explicitly disables
otherwise available stacktrace capture.

`UNI20_DEBUG_DAG` enables async value nodes and coroutine argument dependency capture.
It requires the task registry and therefore enables `UNI20_DEBUG_ASYNC_TASKS`.

For a complete build-capability check and guided demonstration, build and run:

```bash
cmake -S . -B ./build_codex/build_gcc14_debug_dag \
  -DCMAKE_BUILD_TYPE=Debug \
  -DCMAKE_CXX_COMPILER=g++-14 \
  -DUNI20_DEBUG_DAG=ON \
  -DUNI20_ENABLE_STACKTRACE=ON
cmake --build ./build_codex/build_gcc14_debug_dag \
  --target async_diagnostics_guide_example
./build_codex/build_gcc14_debug_dag/examples/async_diagnostics_guide_example
```

GCC 14 is a useful baseline for libstdc++ `std::stacktrace`; CMake still performs
the authoritative compile-and-link capability probe for the selected compiler and
standard library.

### Runtime verbosity switch

Environment variable: `UNI20_DEBUG_ASYNC_TASKS`

- `0`, `none`, `off`, `false`, `no` -> no dump
- `1`, `basic`, `on`, `true`, `yes` -> basic diagnostics
- `2`, `full`, `all`, `verbose` -> full diagnostics

Unset or unknown values currently default to `basic`.

## What Is Tracked

The registry is observational. It stores task identities, transitions, stack
information, and dependency associations, but it never owns a coroutine frame
or keeps one alive. A registry entry for a suspended task does not mean that the
scheduler owns or has queued that task.

### Tasks

Each task record includes:

- task id (monotonic convenience id)
- coroutine handle address
- transition count
- current state (`constructed`, `running`, `suspended`, `leaked`)
- creation timestamp
- last transition timestamp
- creation stacktrace (when available)
- last-transition stacktrace (when available)

### Epoch contexts

Each epoch context record includes:

- epoch id
- epoch address
- generation counter
- phase
- next epoch (id/address when present)
- creation timestamp
- creation stacktrace (when available)

### Associations

Dump output correlates tasks with epochs at dump time by scanning epoch snapshots:

- reader associations
- writer associations

This gives useful suspension context without requiring high-overhead always-on edge tracking.

### Diagnostic memory lifetime and deferred reclamation options

`NodeInfo` allocations currently survive for the process lifetime. They retain
diagnostic metadata, not ownership of tensor values or coroutine frames. This
policy is intentional; see [sanitizer boundaries](../development/testing.md#sanitizer-boundaries)
for the narrow leak-checking suppression. There is no metadata cleanup API.

Reclamation is deferred. Cleaning up only at program exit would provide little
practical benefit. A useful future operation would reclaim metadata during a
long calculation without adding reference counting to every diagnostic edge or
disturbing the execution being debugged.

A diagnostic allocation arena would make allocation and bulk release simple,
but switching allocation to a new arena does not make the old one disposable.
Live `Async<T>` values, epochs, coroutine dependency lists and in-progress
snapshots can still refer to old nodes. Scheduler completion alone does not end
these lifetimes. Keeping arenas alive through shared ownership would introduce
arena-wide reference counting; one long-lived value could retain the entire old
arena. That is not the preferred direction merely to remove sanitizer reports.

Two options remain worth investigating if diagnostic memory growth becomes a
practical problem:

- **Explicit phase release:** bulk release after every diagnostic reference to
  a completed phase has disappeared. This is relatively simple, but unsuitable
  for iterations that carry live async values between phases without additional
  lifetime tracking.
- **Collection at an explicit quiescent checkpoint:** identify live metadata
  and reclaim unreferenced nodes while preserving live node addresses and IDs.
  Individually reclaimable allocations or reusable arena slots could avoid
  copying live nodes and rewriting their references. Allocation blocks containing
  live nodes would remain allocated; this need not release every byte immediately.

The second option is the more useful candidate for a continuing calculation,
not an approved design. It requires an audit of all references, including
coroutine promises, epochs, aliases and temporary snapshot state. Node names
must not accidentally keep dead nodes alive; stale label entries would need
removal. Diagnostic pointers held outside the registry also need an explicit
lifetime contract. Cleanup must exclude concurrent submission, resumption,
async-object mutation and diagnostic capture across the affected runtime;
suspended tasks remain live references. These requirements cannot currently be
replaced by a call to one scheduler's `run_all()`.

Any implementation should demonstrate that live values and subsequent snapshots
remain valid, repeated cleanup reclaims dead metadata, and normal debug execution
does not acquire per-edge ownership overhead. No allocation arena, collection
mechanism or new synchronization is implemented by this proposal.

### Graphviz DAG snapshots

`TaskRegistry::graphviz_dot()` returns a Graphviz DOT document for the current async
runtime context. Internally this is a renderer over a structured
`TaskRegistry::GraphSnapshot` plus `TaskRegistry::GraphDiagnostics`, so callers can
inspect the same data model without parsing DOT. The graph includes:

- task nodes with lifecycle state
- epoch nodes with phase/generation
- async value nodes when `UNI20_DEBUG_DAG=ON`
- dashed coarse argument edges captured from coroutine `ReadBuffer`/`WriteBuffer`
  parameters
- concrete `co_await` edges for awaitables that expose async value metadata
- live epoch wait edges for currently suspended readers and writers
- best-effort diagnostics for blocked tasks, missing writers, and dependency cycles
- optional source provenance from stack walking when `UNI20_HAS_STACKTRACE=1`

Async value node labels show storage identity and current construction state.
`storage=0x...` is the `shared_storage<T>` control-block identity;
`state=constructed` means a `T` object exists at snapshot time,
`state=unconstructed` means the storage exists but does not currently hold a
constructed `T`, and `state=invalid` means no storage control block was available.
Shape-like objects that expose `mdspan().extents()` or `extents()` may also show
`value=shape=(...)`; built-in scalar values show their value. Other constructed
objects omit the `value=...` line by default. Custom types can provide a one-line
`uni20_async_debug_value(T const&)` overload in their own namespace to override
the default. If it throws, the dump shows `value=(debug value threw: ...)` for that
value and continues. `state=expired` means the storage has since been released;
see below.

#### Reading live values

A snapshot may run while the program is running: on the diagnostics service
thread, at a scheduler progress point, or from another thread. It never keeps
anything alive for history, and it never reads anything that may already be gone:

- **Released values.** A value node outlives its value, for example in the await
  history of a task. Once the storage has been released, the node keeps its edges
  and shows `state=expired`.
- **Values released during the snapshot.** While a snapshot reads an epoch or a
  value, it holds a reference to it. If the program drops the last owner at that
  moment, the epoch or value is destroyed when the snapshot finishes reading it,
  on the snapshotting thread. Its destructor, or that of an exception the epoch
  stores, may release async buffers and so wake waiting tasks. Until the snapshot
  has released everything, `TaskRegistry::snapshots_in_progress()` reports it,
  and `DebugScheduler` does not report a deadlock while it does.
- **Values being written.** A snapshot formats a value only after joining the
  value's current epoch as a reader, and only while that epoch is in its reading
  phase. Its writers have then finished, and the next writer waits for the
  snapshot as it waits for any reader, for as long as the formatter runs. When
  the read ends, the snapshotting thread reschedules that writer, possibly after
  a `run_all()` that found nothing runnable has returned; `get_wait()` on a
  result waits for it. The snapshot never waits for a writer. If it cannot
  join, the label shows `value not read: <reason>` in place of the value, and
  the state and address are still shown. The reasons are `writer active`,
  `epoch busy` (a best-effort snapshot found the epoch's lock taken),
  `not in a reading phase`, and `no live epoch`.
- **Writers already waiting.** A snapshot also joins an epoch whose next writer
  is already queued behind its ordinary readers. If the snapshot is still
  formatting when those readers finish, it extends that writer's wait, and
  overlapping snapshots can extend it further. Each extension is bounded by one
  formatting. Values with a waiting writer are often the ones a deadlock dump
  needs to show, so the snapshot still reads them. If this delay ever matters,
  admission could instead refuse an epoch that already has a successor.

No registry or epoch lock is held while a value's formatter runs, so a custom
`uni20_async_debug_value` may use the synchronized accessors of an epoch it
already holds, such as `EpochContext::node()`, even for the epoch the snapshot
joined. It must only observe: it must not write or wait for async values, and a
hook that waited for a writer of the value it is formatting would wait for
itself. Nor may it walk an `Async` or its epoch queue: the program serializes
queue-head operations, such as enrolling the next writer, on its own threads, and
the snapshot does not take part in that.

Writes that bypass the epochs are not synchronized with a live snapshot: through
`Async<T>::value_ptr()`, a copied `storage()` handle, `unsafe_set()` or
`unsafe_value_ref()`. Avoid them while snapshots may run, or expect a snapshot to
race with them.

A node created from a raw `T const*` pointer, rather than from async storage, has
no lifetime guarantee. A snapshot shows only its identity and never formats it.

Async values and coroutine tasks can be labelled explicitly for diagnostic output:

```cpp
Async<double> value;
value.debug_name("residual block");

auto task = kernel(value.read(), output.write());
task.debug_name("apply preconditioner");
scheduler.schedule(std::move(task));
```

These labels are optional. Unlabelled nodes keep the generic `data N` and `task N`
labels, and labels do not affect scheduling, dependency tracking, or coroutine
lifetime.

When stacktrace support is available, task and epoch labels include compact
source locations such as `created_at=examples/foo.cpp:31`,
`scheduled_at=examples/foo.cpp:42`, and `awaiting_at=examples/foo.cpp:57`.
With function symbols alone the label uses `created_in`, `scheduled_in`, or
`awaiting_in`. For example, an optimized reduction gallery can identify
`reduction_gallery` even when only libc has line information. If only startup
or scheduler frames remain, the label omits the call site. Concrete `co_await`
edges use the same rules.

The registry captures the native frames before selecting a label. It walks
outward through registry and submission wrappers. A recognizable coroutine
body can identify an application's `co_await`. For an internal coroutine, the
walk stops there, even when optimization has inlined the scheduler's resume
function. The function driving the scheduler may be waiting on a different
task. Undecoded symbols remain available in the tooltip. On creation, a visible
`get_return_object` call provides a landmark for looking past the coroutine
factory to its caller. With only function names,
the registry keeps the nearest identifiable application function because the
factory may have been inlined. An installed application header can
supply that caller's location.

A source line belongs to the selected native frame. For example, with GCC 13
and `-O2 -g`, inlining removed `reduction_gallery` from the scheduling trace.
The label then pointed to the line in `main` that calls the whole gallery.
In a separate diagnostic build, adding `-DCMAKE_CXX_FLAGS=-fno-inline` with
`RelWithDebInfo` and LTO disabled recovered the individual creation and
scheduling lines. Keep the original optimization settings for timing runs.

The [stack-frame probe](../../examples/common/#inspecting-stacktrace-frames)
prints the raw frames around a known function on the application thread and
on a oneTBB worker. CMake checks whether the toolchain can compile and link
`std::stacktrace`. Frame selection uses the running program's own capture
because a configure-time executable has different callers, symbols, and
optimization settings.

Full stacktraces are kept out of visible labels and emitted as Graphviz
tooltips. DOT tooltip lines are wrapped to 100 display cells because xdot does
not wrap its Pango tooltip labels itself. The number of frames serialized into
snapshots and DOT tooltips is controlled by `TaskRegistry::StacktraceOptions`,
which can be
set programmatically with `TaskRegistry::set_stacktrace_options(...)` or reset
from environment defaults with `TaskRegistry::reset_stacktrace_options()`.
Set `max_frames=0` to keep compact locations while omitting full stacktrace text;
set it to `std::numeric_limits<std::size_t>::max()` for uncapped traces.
If a label names an unhelpful location, set `UNI20_DEBUG_DAG_STACKTRACE_FRAMES=all`
to inspect the event's full captured stack in its tooltip. For a task that ran
a kernel, `UNI20_DISPATCH_PROFILE=stack` and `UNI20_DISPATCH_PROFILE_OUTPUT=jsonl:path`
also record each dispatch stack during execution. Match the log's `task_id`
to the task in the graph. The tooltip captures the creation, scheduling or
await event, while the log captures the dispatch.
This provenance is best-effort and compiler/debug-info dependent. Without
stacktrace support, DAG structure and diagnostics still work; the provenance
fields are simply empty and omitted from DOT labels.

Diagnostic annotations are intentionally conservative. A missing-writer annotation
means a task is currently blocked reading an epoch with no visible writer task or
writer activity in the registry snapshot. A dependency-cycle annotation is inferred
from current blocked-read wait edges plus tracked producer edges; it identifies a
likely cycle to inspect, not a proof of terminal font- or scheduler-dependent
behavior.

Use `TaskRegistry::graphviz_dot_best_effort()` or
`TaskRegistry::dump_graphviz_file_best_effort(path)` for deadlock/debugger paths.
The best-effort path avoids indefinite waits on registry and epoch locks; if a lock
is busy, the DOT output marks that part of the snapshot as unavailable.

Use `TaskRegistry::snapshot()` when program code wants structured task, epoch, and
async-value records. In provenance records, `function` preserves the captured symbol
and `stacktrace` contains display text with abbreviated extents.
`TaskRegistry::diagnose_snapshot(snapshot)` derives blocked
task, missing-writer, and dependency-cycle annotations from that immutable snapshot.
`task_registry_report(snapshot, diagnostics)` produces a presentation-native
terminal/plain-text report from the same records; it does not require parsing DOT.
`TaskRegistry::graphviz_dot(snapshot, diagnostics)` renders a pre-captured snapshot,
which is useful when another subsystem needs both structured diagnostics and a DOT
artifact from the same point in time.

An exception escaping an `AsyncTask` or `CudaTask` coroutine reaches the shared
`TaskPromiseBase::unhandled_exception()` implementation while that task is still
present in the registry. The promise marks the task failed and records the
exception summary before propagating the exception to writer sinks. Automatic
diagnostics are debug-registry-only and opt-in:

```cpp
auto previous = uni20::TaskRegistry::coroutine_exception_diagnostics_options();
uni20::TaskRegistry::set_coroutine_exception_diagnostics_options({
    .enabled = true,
    .write_graphviz = true,
    .dump_options = {.output_dir = "/tmp/uni20-failures", .file_prefix = "failure"},
});

// Schedule and observe the async work. Restore `previous` afterward.
```

The policy is process-wide rather than thread-local because a coroutine may resume
on a different worker thread. Only the coroutine that originates an exception
triggers automatic capture; downstream coroutines that rethrow a failure an epoch
reported when it resumed them are still marked failed in later live snapshots but do not each write a
duplicate file. “Unhandled” here has the standard coroutine meaning of escaping
one coroutine body. The exception may still be intentionally observed later at an
`Async<T>` boundary.

The snapshot APIs are intended for diagnostics at normal program checkpoints,
deadlock handlers, debugger calls, or controlled interruption paths. They are not
async-signal-safe signal handlers.

## Programmatic and External Dump Requests

For normal program control, call one of:

- `TaskRegistry::graphviz_dot()`
- `TaskRegistry::dump_graphviz_file(path)`
- `TaskRegistry::request_graphviz_dump()` followed by
  `TaskRegistry::service_debug_requests()`

`DebugScheduler`, `TbbScheduler`, and `TbbNumaScheduler` service queued dump requests
at scheduler progress points. This lets instrumentation request a dump without
performing file I/O on the requesting path. A caller can still service explicitly
when it needs a specific output directory or deterministic timing.

For external triggers, start the optional diagnostics service:

```cpp
uni20::TaskRegistry::DiagnosticsServiceOptions options;
options.dump_options.output_dir = "/tmp/uni20-dag";
options.dump_options.file_prefix = "run";
options.request_file = "/tmp/uni20-dag/request";
options.signal_number = SIGUSR1; // Linux/POSIX use only
uni20::TaskRegistry::start_diagnostics_service(options);
```

The service owns a background thread. At each poll it checks for a signal request
or a request file and writes a best-effort DOT dump with the service's output
options if either is present. It also services queued `request_graphviz_dump()` calls.

On Linux the service installs a process-wide signal handler, so it can start
after worker threads already exist. For a signal sent to the process (for
example, `kill -USR1 <pid>`), the kernel chooses a thread that has the signal
unblocked. The handler only increments a lock-free counter. If it interrupts a
system call on that thread, `SA_RESTART` restarts some calls automatically.
Calls such as `poll()` and `select()` can still return `-1` with `errno` set
to `EINTR`.

To confine delivery to the diagnostics thread, block the configured signal with
`pthread_sigmask()` in the main thread before creating other threads. New threads
inherit that mask, and the diagnostics thread explicitly unblocks the signal for
itself. Any existing thread that also needs to block the signal must update its
own mask.

The signal must be `SIGUSR1` or `SIGUSR2`, the two signals POSIX reserves for
applications, and `start_diagnostics_service()` returns false for any other. The
kernel raises a fault signal such as `SIGFPE` at the faulting instruction, which
traps again as soon as a handler returns. Reserve an unused signal for diagnostics.
The service checks the disposition with `sigaction()` and refuses to replace an
installed handler. A program can also receive a blocked signal through `sigwait()`
or `signalfd()` while leaving its disposition at the default. Uni20 cannot detect
those consumers. For example, if a checkpoint thread waits for `SIGUSR1`, reserve
`SIGUSR2` for diagnostics if it is free. Sharing `SIGUSR1` would allow the
diagnostics thread to receive a signal intended for checkpointing.

A program that installs its own handler after the service starts takes the signal
back, and stopping the service then leaves that handler in place.

The service reads and changes the signal's action in separate steps, so install the
program's own handlers before starting the service, not concurrently with
`start_diagnostics_service()` or `stop_diagnostics_service()`.

A process gives a signal to the service once: stopping the service restores the
signal's previous action, and a later start with a signal returns false. A service
without a signal can still be started again. Setting `UNI20_DEBUG_DAG_SIGNAL` starts
the service during program initialization.

After `fork()`, only the parent retains the diagnostics thread. The child's
diagnostics finalizer skips shutdown of the inherited service. In the child of a
multithreaded process, use only async-signal-safe operations until `exec()` or
`_exit()`. See [fork(2)](https://man7.org/linux/man-pages/man2/fork.2.html).

Default output and service settings can be configured with environment variables:

| Variable | Meaning |
|---|---|
| `UNI20_DEBUG_DAG_OUTPUT_DIR` | Default DOT output directory; defaults to `/tmp` |
| `UNI20_DEBUG_DAG_FILE_PREFIX` | Default DOT filename prefix; defaults to `uni20-dag` |
| `UNI20_DEBUG_DAG_DUMP_ON_EXCEPTION` | Enable a live registry report and DOT snapshot when an exception originates in an async coroutine; defaults to off |
| `UNI20_DEBUG_DAG_REQUEST_FILE` | Control file consumed by `start_diagnostics_service()` |
| `UNI20_DEBUG_DAG_SIGNAL` | Signal for the service: `SIGUSR1` or `SIGUSR2`, also written `USR1`, `USR2` or as the signal's number; setting it starts the service during program initialization, and any other signal is reported on stderr |
| `UNI20_DEBUG_DAG_POLL_MS` | Diagnostics-service poll interval in milliseconds |
| `UNI20_DEBUG_DAG_STACKTRACE_FRAMES` | Maximum stack frames retained in snapshots and DOT tooltips; `0` hides trace text, `all`/`full`/`unlimited`/`max` disables the cap |
| `UNI20_DEBUG_DAG_STACKTRACE_INTERNAL_FRAMES` | Whether stacktrace text includes internal Uni20/libstdc++ frames; defaults to `true` |

`TaskRegistry::default_graphviz_dump_path()` produces paths of the form
`<dir>/<prefix>.<pid>.<sequence>.dot`.

## Output Conventions

- timestamps are local time with timezone offset
- tasks and epochs are numbered to improve human scanability
- terminal reports use the common presentation layer and compact source locations
- complete captured stacktraces are available in Graphviz tooltips; when stacktrace support is unavailable, output is explicitly marked degraded
- Graphviz source provenance is optional; missing provenance does not mean missing dependency data
- task, epoch, and edge tooltips escape Pango markup characters and encode real
  line breaks so `xdot` can display wrapped C++ templates and references correctly

Presentation output queries the actual destination stream. A terminal uses its
detected width, with a 132-column fallback if the terminal size is unavailable.
Redirected dumps have no automatic wrapping width. A positive `COLUMNS` overrides either default. `UNI20_COLOR`, `NO_COLOR`,
`UNI20_GLYPHS`, and `UNI20_CHARSET` provide the normal presentation controls.

## APIs

| API | Purpose |
|---|---|
| `TaskRegistry::dump()` | full global dump (deadlock triage path) |
| `TaskRegistry::dump_epoch_context(epoch, reason)` | focused dump for one epoch |
| `TaskRegistry::snapshot()` | captures the current task/epoch/value graph as structured records |
| `TaskRegistry::snapshot_best_effort()` | captures a structured snapshot without indefinite lock waits |
| `TaskRegistry::diagnose_snapshot(snapshot)` | derives blocked-task, missing-writer, and cycle annotations |
| `task_registry_report(snapshot, diagnostics)` | builds a presentation-native report from a captured snapshot |
| `TaskRegistry::graphviz_dot()` | returns current task/epoch/value DAG as Graphviz DOT |
| `TaskRegistry::graphviz_dot_best_effort()` | returns a partial DOT snapshot without indefinite lock waits |
| `TaskRegistry::graphviz_dot(snapshot, diagnostics)` | renders a captured snapshot and annotations as DOT |
| `TaskRegistry::dump_graphviz(stream)` | writes DOT to a C stream, stderr by default |
| `TaskRegistry::dump_graphviz_file(path)` | writes DOT to a file |
| `TaskRegistry::dump_graphviz_file_best_effort(path)` | writes a best-effort DOT snapshot to a file |
| `TaskRegistry::coroutine_exception_diagnostics_options()` | returns the active process-wide exception diagnostics policy |
| `TaskRegistry::set_coroutine_exception_diagnostics_options(options)` | enables, disables, or redirects automatic exception diagnostics |
| `TaskRegistry::reset_coroutine_exception_diagnostics_options()` | restores the environment-derived exception diagnostics policy |
| `TaskRegistry::default_stacktrace_options()` | returns stacktrace formatting defaults from environment variables |
| `TaskRegistry::stacktrace_options()` | returns active stacktrace formatting options |
| `TaskRegistry::set_stacktrace_options(options)` | updates active stacktrace formatting options |
| `TaskRegistry::reset_stacktrace_options()` | resets stacktrace formatting options from environment variables |
| `TaskRegistry::name_task(handle, label)` | assigns an optional diagnostic label to a task node |
| `TaskRegistry::name_async_value(node, label)` | assigns an optional diagnostic label to an async value node |
| `TaskRegistry::request_graphviz_dump()` | queues a dump request for scheduler/service processing |
| `TaskRegistry::service_debug_requests(options)` | writes queued requests on the calling thread |
| `TaskRegistry::start_diagnostics_service(options)` | starts background signal/control-file servicing |
| `TaskRegistry::stop_diagnostics_service()` | stops the background diagnostics service |
| `TaskRegistry::dump_mode()` | current runtime mode |

State hooks are invoked from promise/task runtime paths, so transitions are tied to
coroutine-handle operations, not high-level wrapper object usage.

## Typical Triage Workflow

1. run with `UNI20_DEBUG_ASYNC_TASKS=full`
2. inspect suspended tasks and their associated epochs
3. inspect epoch phases and next-epoch links
4. check `created_at`, `scheduled_at`, and `awaiting_at` locations in DOT labels
5. hover task, epoch, and `co_await` elements in `xdot` to inspect full captured provenance

If output volume is too large during exception handling paths, use focused epoch dumps
(`dump_epoch_context`) at throw sites and reserve full dump for deadlock endpoints.

## Related References

- DAG debug example: `dag_debug_examples.md`
- Runtime semantics: `runtime_model.md`
- Exception routing: `exceptions_and_cancellation.md`
- Scheduler deadlock behavior: `schedulers.md`
- Fast lookup: `quick_reference.md`
