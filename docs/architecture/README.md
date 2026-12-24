# Architecture Documentation

This directory explains how Uni20's tensor, async, dispatch, and future
heterogeneous-execution layers fit together.

## Current Contracts

- [Bitwise reproducibility](reproducibility.md) describes fixed-configuration replay, provider settings and the caller’s choices.
- [Architecture Overview](overview.md) is the concise map of implemented and
  planned layers.
- [Insert-only lookup tables](insert_only_table.md) describes immutable entries, lock-free reads and the lifetime of borrowed values.
- [Kernel Dispatch](kernel_dispatch.md) is the canonical contract for operation
  tags, backend lists, type probing, runtime decline, diagnostics, and dispatch
  failure.

## Supporting Design

- [Backend Dispatch](backend_dispatch.md) develops the per-backend capability
  and clean-decline contract generalized by kernel dispatch.
- [Execution Architecture](execution.md) records the forward CPU, CUDA, and MPI
  mechanism/policy split.
- [Deployment Environment](deployment_environment.md) records the HPC system
  shape and portability constraints that guide those execution interfaces.
- [Ordering and Backend Lowering](ordering_and_backend_lowering.md) assigns
  ordering, completion, and lifetime responsibilities across layers.
- [Storage Kind and Location](storage_kind_and_location.md) separates
  compile-time memory semantics from runtime placement.
- [Counter-Based Random Number Generation](random_number_generation.md) defines
  the reproducibility contract, the identity tree that derives Philox keys and
  counters, how identities attach to allocations in distributed and persistent
  settings, and Monte Carlo streams. The single-process implementation includes
  Philox identities, transforms, streams and dense fills.

## Exploratory Design

- [Distributed Kernel Dispatch](distributed_kernel_dispatch.md) records
  non-normative constraints for future distributed planning, commitment,
  collective consistency, and composition with local dispatch.

When the two dispatch documents overlap, `kernel_dispatch.md` defines the
implemented dispatcher and `backend_dispatch.md` supplies rationale and future
backend guidance. The execution and lowering documents are active design notes,
not claims that CUDA or MPI execution is complete. The distributed-dispatch note
is explicitly speculative; the concrete persistent MPI proposal lives under
[`docs/backends/mpi/`](../backends/mpi/).

## Source Navigation

- [Source tree map](../../src/uni20/)
- [Dense linalg and dispatch](../../src/uni20/linalg/)
- [Async runtime](../../src/uni20/async/)
- [Provider backends](../../src/uni20/backend/)
- [Storage policies](../../src/uni20/storage/)
