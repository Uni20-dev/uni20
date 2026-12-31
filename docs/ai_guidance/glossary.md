# Uni20 Review Vocabulary

- **Audience:** repository-aware assistants and reviewers
- **Authority:** non-normative vocabulary
- **Canonical sources:** `AGENTS.md` and the named repository snapshot

This glossary defines only durable review language. It does not describe the
current class hierarchy, API surface, backend inventory, or roadmap.

## Evidence Terms

### Named snapshot

The branch, commit, tag, PR, or diff whose behavior is under discussion. Current
`main` is the default only when the user does not name another snapshot.

### Canonical subsystem documentation

Repository documentation that defines intended subsystem behavior. It must be
read from the named snapshot; an uploaded copy may be stale.

### Current implementation detail

Behavior established by source, tests, and build configuration in the named
snapshot. Its presence in an AI guidance file is not evidence that it still
exists.

### Design direction

A maintainer decision or canonical design statement not yet fully represented
by implementation. Do not infer it merely from an unfinished helper or draft.

## Correctness Terms

### Epoch causality

The dependency order that makes an async operation legal. Scheduler timing or a
particular task order is not a correctness argument.

### Semantic view

A view whose layout or accessor changes the values observed through it. A
pointer-shaped data handle alone does not permit bypassing those semantics.

### Clean decline

A backend's refusal that leaves a later backend able to run the operation, if
it could have run it before. The inputs and the values that the operation reads
are unchanged, and no result is committed. Once a backend commits to the
operation or publishes a result, failure is an operation error and must not
trigger fallback.

### Output preparation

What an operation or a backend does to an output before a result is written:
its shape, its storage and, for runtime-precision scalars, its precision. It is
allowed before a decline, because a later kernel can still run, and it is not
undone when the call is then rejected. It is not a violation of a clean
decline. See the [output contract](../tensor/operations.md#output-contract).

### Raising and rounding

Rounding converts a value to fewer bits. Raising stores it with more bits, but the
new bits contain no information. Rounding is automatic, and raising needs
`assume_exact`. See the [precision policy](../tensor/precision_policy.md).

### Operation precision

The number of bits in which an operation calculates: the precision that the caller
passes, otherwise the common precision of the tensors, or the scalar type for
built-in types.

### Symmetry metadata

Quantum-number, block-space, local-space, and leg-orientation information that
is part of the mathematical object. It must not be silently erased or replaced
by an implicit dense path.

### Explicit cost

Allocation, materialization, synchronization, host/device transfer, and dense
projection that is visible in the API or documented operation contract rather
than hidden in lowering.
