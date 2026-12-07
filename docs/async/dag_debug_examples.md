# Async DAG Debug Examples

`examples/async/async_diagnostics_guide_example.cpp` is the best entry point for
the complete diagnostics surface. It reports the selected compiler and build
capabilities, explains CMake and environment controls, renders a deliberately
blocked DAG through the presentation layer, and writes a Graphviz snapshot. It
also remains runnable in a build without task instrumentation, where it reports
the facilities that are unavailable.

`examples/async/async_coroutine_failure_example.cpp` deliberately violates a
coroutine precondition, propagates the resulting structured exception through a
dependent coroutine, and observes the original concrete exception at
`get_wait()`. The task promise captures the live registry after marking the
originating coroutine failed but before writer-sink propagation. It renders that
snapshot immediately and, unless `--no-dot` is passed, writes the same snapshot
as Graphviz DOT.

`examples/async/async_dag_debug_example.cpp` demonstrates the Graphviz diagnostics path.
It builds a small async graph, writes snapshots before execution, while a task is
suspended, after partial progress, and after completion.

The examples label selected nodes with `Async<T>::debug_name(...)` and
`AsyncTask::debug_name(...)`. These calls are opt-in diagnostics only; they make the
DOT easier to read and compile down to no useful runtime output in dummy registry
builds.

`examples/async/async_dag_gallery_example.cpp` generates several graph shapes inspired by
the existing async examples:

- branching expression graphs from `examples/async/async_ops_example.cpp`
- compact expression versus explicit-kernel graphs from `examples/async/async_kernel_shapes_example.cpp`
- a small map/reduce tree from `examples/async/async_tbb_reduction_example.cpp`

`examples/async/async_dag_deadlock_tbb_example.cpp` builds a deliberate two-task TBB
dataflow cycle, lets the worker threads block, then has the application thread
sleep and capture a best-effort DOT snapshot of the deadlocked DAG.

Build with DAG instrumentation:

```bash
cmake -S . -B ./build_codex/build_gcc13_debug_dag \
  -DCMAKE_BUILD_TYPE=Debug \
  -DUNI20_DEBUG_DAG=ON
cmake --build ./build_codex/build_gcc13_debug_dag --target async_dag_debug_example
cmake --build ./build_codex/build_gcc13_debug_dag --target async_dag_gallery_example
cmake --build ./build_codex/build_gcc13_debug_dag --target async_dag_deadlock_tbb_example
cmake --build ./build_codex/build_gcc13_debug_dag --target async_diagnostics_guide_example
cmake --build ./build_codex/build_gcc13_debug_dag --target async_coroutine_failure_example
```

`UNI20_DEBUG_DAG=ON` implies `UNI20_DEBUG_ASYNC_TASKS=ON`. New `Debug` build
trees default to DAG instrumentation, but an existing CMake cache can still hold
older or explicitly configured `OFF` values; pass `-DUNI20_DEBUG_DAG=ON` when
refreshing such a tree.

Run the example:

```bash
./build_codex/build_gcc13_debug_dag/examples/async_dag_debug_example /tmp/uni20-dag-example
./build_codex/build_gcc13_debug_dag/examples/async_dag_gallery_example /tmp/uni20-dag-gallery
./build_codex/build_gcc13_debug_dag/examples/async_dag_deadlock_tbb_example /tmp/uni20-dag-deadlock 2
./build_codex/build_gcc13_debug_dag/examples/async_diagnostics_guide_example \
  --output=/tmp/uni20-diagnostics-guide.dot
./build_codex/build_gcc13_debug_dag/examples/async_coroutine_failure_example \
  --output-dir=/tmp/uni20-coroutine-failure
```

The example writes DOT files similar to:

```text
/tmp/uni20-dag-example/async-dag-01-constructed.dot
/tmp/uni20-dag-example/async-dag-02-suspended.dot
/tmp/uni20-dag-example/async-dag-03-partial.dot
/tmp/uni20-dag-example/async-dag-04-complete.dot
/tmp/uni20-dag-example/async-dag-request.<pid>.<seq>.dot
/tmp/uni20-dag-example/async-dag-service.<pid>.<seq>.dot
```

The gallery example writes DOT files similar to:

```text
/tmp/uni20-dag-gallery/async-dag-gallery-branch-01-constructed.dot
/tmp/uni20-dag-gallery/async-dag-gallery-kernel-shapes-01-constructed.dot
/tmp/uni20-dag-gallery/async-dag-gallery-reduction-01-constructed.dot
/tmp/uni20-dag-gallery/async-dag-gallery-reduction-02-after-one-run.dot
/tmp/uni20-dag-gallery/async-dag-gallery-reduction-03-complete.dot
```

The deadlock example writes DOT files similar to:

```text
/tmp/uni20-dag-deadlock/async-dag-deadlock-tbb-01-scheduled.dot
/tmp/uni20-dag-deadlock/async-dag-deadlock-tbb-02-after-sleep.dot
```

The coroutine-failure example uses collision-safe process and sequence suffixes:

```text
/tmp/uni20-coroutine-failure/uni20-coroutine-failure.<pid>.<seq>.dot
```

Its failed task is highlighted in red, includes the exception summary in its
label and tooltip, and remains connected to any downstream task that was
suspended when the exception escaped.

Render a snapshot with Graphviz:

```bash
dot -Tsvg /tmp/uni20-dag-example/async-dag-02-suspended.dot \
  -o /tmp/uni20-dag-example/async-dag-02-suspended.svg
```

For interactive provenance, open a snapshot with `xdot` and hover task, epoch,
and `co_await` elements:

```bash
xdot /tmp/uni20-diagnostics-guide.dot
```

Uni20 escapes Graphviz tooltip text for xdot's Pango-markup renderer, so C++
names containing `<`, `>`, and `&` remain readable. Tooltip lines are wrapped
to 100 display cells because xdot does not wrap them itself. Visible labels stay
compact; full captured stacktraces live in tooltips.

## Interpreting the Graph

The graph is a point-in-time scheduler and dependency snapshot:

| Graph item | Meaning |
|---|---|
| `data_N` | `Async<T>` value node. Labels come from `Async<T>::debug_name(...)` when set and include `storage=...`, `state=...`, and optional `value=...` metadata. |
| `task_N` | Coroutine task. The label shows the optional task name, task id, lifecycle state, transition count, and coroutine pointer. |
| `epoch_N` | Read/write ordering generation for one async value. Epoch nodes explain why a task is currently allowed to run or blocked. |
| `arg read` | Coarse constructor-time dependency from a `ReadBuffer` parameter. |
| `arg write` | Coarse constructor-time dependency from a `WriteBuffer` parameter. |
| `co_await read` | Fine-grained read dependency observed when the coroutine actually awaited the buffer. |
| `co_await write` | Fine-grained write dependency observed when the coroutine awaited/acquired a writer. |
| `created_at` / `created_in` | Source line or enclosing function for task or epoch creation. |
| `scheduled_at` / `scheduled_in` | Source line or enclosing function for the task's first submission to a scheduler. |
| `awaiting_at` / `awaiting_in` | Source line or enclosing function for the most recent concrete `co_await` on a suspended task. |
| `epochs` | Association between a value node and an epoch context. |
| `next` | Link from one epoch generation to the next generation of the same async value. |
| `await read` | A reader task is currently queued on that epoch. |
| `await write` | A writer task is currently queued on that epoch. |

With stacktrace support, the registry shows the best available source line
(`_at`) or function name (`_in`). A node can have neither when the stack
contains only runtime frames. The tooltip gives the captured stack.

Color conventions:

- blue cylinders are async value nodes
- orange boxes are coroutine tasks
- gray ovals are epoch contexts
- pale yellow tasks are blocked
- red or pink nodes/edges are diagnostic highlights, such as missing writers or
  likely dependency cycles

Completed tasks and some epoch contexts are destroyed as execution progresses, so
later snapshots can be sparse. Prefer pre-execution or suspended snapshots when
you want to inspect the shape of a computation.

For data nodes, `storage=0x...` is the `shared_storage<T>` control-block identity.
`state=constructed` means a `T` object exists at snapshot time; `state=unconstructed`
means the storage exists but does not currently hold a constructed `T` object.
`state=invalid` means no storage control block was available. `state=expired` means
the storage has since been released, for example a value that a task awaited earlier
and that went out of scope: the node and its edges stay in the graph, but there is no
value to show. A value that a writer may be changing is not formatted: the label
shows `value not read: writer active` or another reason instead. See
[reading live values](task_registry_debug.md#reading-live-values) for what a
snapshot taken while the program runs guarantees. Shape-like objects
that expose `mdspan().extents()` or `extents()` may also show
`value=shape=(...)`; built-in scalar values show their value. Other constructed
objects omit the `value=...` line by default. Custom types can provide a one-line
`uni20_async_debug_value(T const&)` overload in their own namespace to override
the default. If it throws, the dump shows `value=(debug value threw: ...)` for that
value and continues.

The `02-suspended` graph is the most useful one to inspect: it contains the
scheduled tasks, async value nodes when `UNI20_DEBUG_DAG=ON`, constructor-captured
`arg read`/`arg write` edges, concrete `co_await read` edges, and the blocked
reader waiting for `late_input`. The diagnostic note and highlighted nodes mark
this as a missing-writer case until the later writer is scheduled.

When built with `UNI20_ENABLE_STACKTRACE=ON` and compiler/library support, visible
labels include compact source locations. Full stacktraces are emitted as Graphviz
tooltips on task, epoch, and concrete `co_await` edges. Use
`UNI20_DEBUG_DAG_STACKTRACE_FRAMES` or `TaskRegistry::set_stacktrace_options(...)`
to cap the tooltip trace length; `0` keeps visible source labels but hides full
trace text, and `all`/`full`/`unlimited`/`max` removes the cap. Without stacktrace
support, the same graph structure is emitted without those provenance labels.

In the gallery output, `reduction-01-constructed` is the best first graph to view.
It shows the full binary tree before execution. `kernel-shapes-01-constructed`
is useful for comparing how expression helpers and explicit coroutine kernels
appear in the same task registry snapshot. The labels in these graphs are examples
of how call sites can name meaningful values and kernels without changing the DAG
semantics.

In the TBB deadlock output, `02-after-sleep` is the useful snapshot. It should show
two suspended tasks: `left = right + 1` waits to read `right`, while
`right = left + 1` waits to read `left`. The diagnostic note should report blocked
tasks and a dependency cycle, and the cycle participants are highlighted in red.
The example intentionally exits after writing the DOT instead of calling
`get_wait()` or `run_all()`, since the dataflow cycle cannot complete.

The same example also demonstrates:

- direct file dumps with `TaskRegistry::dump_graphviz_file(...)`
- best-effort file dumps with `TaskRegistry::dump_graphviz_file_best_effort(...)`
- queued programmatic requests with `request_graphviz_dump()` plus
  `service_debug_requests(...)`
- control-file requests through `start_diagnostics_service(...)`

If either example is built without `UNI20_DEBUG_ASYNC_TASKS`, it still compiles,
but the registry is a dummy. The executable exits before writing DOT files and
prints the DAG-instrumented configure/build command to use instead.
