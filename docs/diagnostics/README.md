# Diagnostics And Presentation Documentation

This directory covers semantic formatting, user-facing display, correctness
diagnostics, and Graphviz output.

## Current Guides

- [Command-line Applications](command_line.md) covers optional CLI11 parsing,
  semantic help, application identity and precision-aware argument handling.
- [Presentation Formatting](presentation.md) defines styled text, semantic
  glyphs, width-aware layout, reports, tables, and Tensor previews.
- [Typed Data Tables](data_tables.md) documents owning typed results, checked
  insertion, deferred display formatting, CSV/TSV/JSON export, and streaming sinks.
- [Using Run Contexts](run_context_usage.md) covers typed metadata, configuration
  sources, provenance/timing, owned output sessions and runnable examples.
- [Trace Macros](trace_macros.md) documents `CHECK`, `PANIC`, `ERROR`, tracing,
  stacktraces, and presentation-layer rendering.
- [Dispatch profiling](../development/dispatch_profiling_tutorial.md) connects
  backend choices to call sites, stacks and async task dependencies.
- [Graphviz Basics](graphviz.md) is the developer reference used by async DAG
  diagnostics.

## Design And Forward Work

- [Run Context and Output Sessions](run_context.md) records the shared design,
  implementation boundaries and remaining Bethe adoption work.
- [Display Layer](display_layer.md) records implemented display/report slices
  and remaining sink, Python, async-queue, and context work.
- [Diagnostics and Logging](logging_plan.md) is a design note for durable and
  structured diagnostics beyond terminal display.

## Source Navigation

- [Common diagnostics and presentation](../../src/uni20/common/)
- [Async task-registry diagnostics](../../src/uni20/async/)
- [Linalg dispatch diagnostics](../../src/uni20/linalg/)
- [Presentation examples](../../examples/presentation/)
- [Common diagnostic examples](../../examples/common/)
