# src/uni20/common

This directory contains shared infrastructure used across most Uni20 modules:
diagnostics, presentation, and lightweight containers. Code here should remain
broadly reusable and should avoid depending on high-level tensor, linalg, async,
or symmetry layers.

## Contents

- `trace.hpp`, `trace_impl.hpp`, `trace_format_mdspan.hpp`: checked diagnostics
  and trace formatting in the `tracer` namespace.
- `diagnostic_error.hpp`: structured user/runtime error base with source and
  stacktrace context.
- `gtest.hpp`: test helper integration.
- `presentation*`, `display*`, `terminal*`: user-facing formatting and terminal
  helpers, including mdspan previews and policy-aware stacktrace presentation
  when available.
- `data_table.hpp`: owning typed result tables, checked insertion, deferred
  display formatting, report snapshots, CSV/TSV export and optional row retention.
- `json.hpp`: JSON string escaping and a JSON Lines writer for live event logs.
- `data_table_json.hpp`, `data_table_sinks.hpp`: typed JSON export and synchronous
  terminal/file adapters with replay, projection and explicit finalization.
- `program.hpp`: parser-independent application identity, banners and help documents.
  CLI11 integration lives in the optional [`../cli/`](../cli/) module.
- `metadata.hpp`, `configuration.hpp`: owned native metadata, immutable snapshots,
  checked source resolution, origins and explicit attribute copying.
- `run_context.hpp`, `output_session.hpp`: run provenance/timing, grouped reports,
  owned table outputs, replay, finalization and I/O failure reporting.
- `insert_only_table.hpp`, `ordered_code_hash.hpp`: [concurrent lookup of immutable values](../../../docs/architecture/insert_only_table.md) and ordered hashing of 64-bit codes.
- `aligned_buffer.hpp`, `static_vector.hpp`: small storage utilities.
- `nifty_counter.hpp`: ordered one-time initialization and finalization shared
  by namespace-scope users across translation units.
- `floating_eq.hpp`, `half_int.hpp`, `namedenum.hpp`, `string_util.hpp`,
  `demangle.hpp`: common scalar, enum, string, and type-name helpers.

## Notes

- Keep diagnostics usable from low-level code. Avoid making common utilities
  depend on module-specific types.
- Configured mdspan integration and structural helpers belong in
  [`../mdspan/`](../mdspan/).

## Related Documentation

- [Source tree map](../)
- [Diagnostics and presentation](../../../docs/diagnostics/)
- [Presentation formatting](../../../docs/diagnostics/presentation.md)
- [Typed data tables](../../../docs/diagnostics/data_tables.md)
- [Using run contexts](../../../docs/diagnostics/run_context_usage.md)
- [Trace macros and failure policy](../../../docs/diagnostics/trace_macros.md)
