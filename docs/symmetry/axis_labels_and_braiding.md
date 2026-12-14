# Axis Labels, Contraction, and Braiding

Status: design note. This is intended to fix the core policy before Python
bindings and higher-level tensor-network interfaces acquire accidental
semantics. It complements the block-sparse tensor and symmetry design in
[BlockTensor](block_tensor.md). The ordered `Domain`/`Codomain` boundary and
independent `Space`/`Dual<S>` semantics are defined in
[Spaces, Duals, and Tensor Morphisms](spaces_duals_and_morphisms.md).

## Problem

Tensor-network code benefits from human-readable leg names such as `left`, `phys`, `right`, `bra`, `ket`, or `bond_12`. These names make diagrams, diagnostics, and debugging substantially easier.

However, labels are dangerous if they become a second way to address tensor axes. A tensor already has a canonical axis order. If labels are also used as an independent axis-ordering system, the library can end up with two competing truths:

- the integer axis order used by storage, strides, kernels, and permutations;
- the label order used by contraction expressions and user code.

This is fragile even for ordinary dense tensors. It becomes mathematically untenable for fermionic, braided, or non-Abelian tensor networks, where reordering legs can carry signs, R-matrices, fusion-tree changes, or other algebraic data. In those settings, changing labels cannot repair an incorrect leg order. The fix must be an explicit tensor operation.

## Core Rule

Integer axis positions are canonical. In the examples below, `A` has one
output and two inputs. Its last input and the first output of `B` both carry
the space label `bond-7`.

Labels are semantic leg metadata. They describe axes and validate intended
compatibility, but they do not decide which axis an operation acts on.

Consequences:

- `extent(2)` is canonical.
- `permute([0, 2, 1])` is canonical.
- `contract(A, 2, B, 0)` is canonical.
- `label="right"` is attached to the space value carried by that leg occurrence.
- Labels move with axes under permutation.
- Relabeling changes exact space equality, but not extent, sectors, ordering,
  or numerical data.

For `BlockTensor`, each canonical axis position is one ordered occurrence in
the tensor's domain or codomain. The occurrence carries a concrete space value,
possibly through `Dual<S>`. Axis position, morphism side, object duality, and
leg label are distinct properties; none can be reconstructed from another.

This is deliberately stricter than label-driven tensor contraction systems. It is less magical, but it is inspectable, testable, and compatible with braided tensor categories.

## Labels As Assertions

Labels provide compatibility checks. A contraction specifies explicit axis
numbers and may additionally assert expected labels:

```python
contract(A, 2, B, 0, expect=("bond-7", "bond-7"))
```

This means:

- contract axis 2 of `A` with axis 0 of `B`;
- `A` axis 2 must carry the expected `"bond-7"` label;
- `B` axis 0 must carry the expected `"bond-7"` label;
- if either assertion fails, report an error before doing the contraction.

The label check catches wrong-axis bugs without making labels the addressing mechanism.

Labels do not need to be globally unique. Ambiguous, repeated, and empty labels
are valid because positions, not strings, identify axes. Exact equality of two
space values includes their labels; a separate structural-compatibility
operation may explicitly ignore labels.

A more object-oriented spelling could be:

```python
contract(A.axis(2).expect("bond-7"), B.axis(0).expect("bond-7"))
```

The key point is that the user still names the axis position.

## Permutations And Labels

If labels are attached to axes, then a permutation moves labels with the axes:

```python
A.labels == ["out", "phys", "bond-7"]
permuted = A.permute([0, 2, 1])
permuted.labels == ["out", "bond-7", "phys"]
```

This is safe because labels describe the axes after the operation. They are not used to decide what the permutation means.

Relabeling changes the semantic compatibility tag:

```python
A.set_axis_label(2, "bond")
```

This must not alter storage, strides, leg order, symmetry data, or braiding. It
does alter exact space equality and can therefore change whether a checked
composition accepts two leg occurrences.

The implemented bosonic `permute<Axis...>` and `repartition` operations use the
corresponding zero-copy transformation rule. `permute` accepts canonical
flattened codomain-then-domain positions, as the [boundary convention](conventions.md) defines them.
It exchanges factors only within each morphism side. `repartition` explicitly bends an edge factor between sides.
Both permute logical key coordinates and dense mdspan axes while retaining each
payload address. Braiding will use the same logical-to-physical binding seam and
add its category-defined exchange factor; it must not use labels or rewrite
payload values to encode the exchange.

A tensor-network helper that names a bond must update both endpoint
occurrences:

```python
network.set_bond_label(edge, "bond-17")
```

Updating only one endpoint deliberately leaves the two legs unequal and should
be detected before contraction.

## Braiding And Adjacency

For ordinary dense tensors with no symmetry or braiding, any pair of compatible axes can be contracted. For braided, fermionic, or non-Abelian tensor networks, the ordering of legs is part of the mathematical state.

In those contexts, contraction should require adjacent compatible legs. If the requested contraction would cross other legs, it should fail and require an explicit braid or permutation operation first.

Example policy:

```python
contract(A, 2, B, 0)  # valid only if these are adjacent/boundary legs
contract(A, 1, B, 0)  # error if axis 1 is not adjacent to the contraction boundary
A2 = A.braid_to_boundary(1)
contract(A2, boundary_axis, B, 0)
```

For an adjacent pair in the C++ interface, the last input of the left
operand contracts with the first output of the right operand. `permute` and
`repartition` can bring other bosonic pairs to those positions.
For bosonic Abelian tensors, requesting [positional contraction or partial
trace](block_tensor.md#positional-contraction-and-partial-trace) explicitly
permits the planner to perform these exchanges. `AxisPair` selects positions
in the original codomain-first order. Matching labels alone cannot select a leg.

The exact API can change, but the semantic rule should not: if algebraic reordering is required, the user must request it explicitly.

This is essential for fermionic signs and non-Abelian R/F-move bookkeeping. A label change cannot stand in for a braid.

## Presentation Layer

The presentation layer can use labels heavily, because presentation is not algebra.

Useful diagnostics include:

- tensor-network sketches with labeled legs;
- contraction diagrams showing selected axes;
- errors that show why a non-adjacent contraction is illegal;
- diagrams before and after `permute` or `braid`;
- optional display of extents, block sectors, directions, conjugation, and symmetry information.

A simple terminal sketch is already valuable:

```text
             w
             ↓
           ┌───┐
           │ B │
           └─┬─┘
       p     ↓ bond-7
       ↓     │
     ┌─┴─────┴─┐
     │    A    │
     └────┬────┘
          ↓
         out
```

Unicode, color, Markdown, HTML, and Jupyter renderers can improve the presentation, but the data model should remain semantic: nodes, axes, labels, directions, and operations.

## Python Interface Guidance

Python may expose persistent string labels, but must not use them as canonical
axis addresses. There is no robust way to make strings behave like positions
without recreating the ambiguity this design is trying to avoid.

Recommended Python style:

```python
OUT, PHYS, BOND = 0, 1, 2
A.extent(PHYS)
permuted = A.permute([OUT, BOND, PHYS])
contract(A, BOND, B, 0, expect=("bond-7", "bond-7"))
```

An `einsum`-style layer may use labels inside a single expression:

```python
einsum("vpx,xw->vpw", A, B)
```

Those labels are local to the expression. They should not become persistent tensor state that silently drives later contractions.

## C++ Interface Guidance

C++ has more room for stronger axis handles or tag objects:

```cpp
struct output_axis {};
struct physical_axis {};
struct bond_axis {};

extent<physical_axis>(A);
permute<output_axis, bond_axis, physical_axis>(A);
```

or runtime handles:

```cpp
auto input = A.axis(2).expect("bond-7");
auto output = B.axis(0).expect("bond-7");
contract(A, input, B, output);
```

These mechanisms are acceptable only if they remain unambiguous handles to canonical axes. They must not introduce a second independent leg ordering.

## Design Principle

Labels help users see and verify intended leg compatibility. They do not define
axis order or structural sector content.

If a tensor has the wrong leg order, the repair is a permutation or braid. If
a tensor has the wrong labels, the repair is coordinated relabeling. These are
different operations and the API must keep them different.
