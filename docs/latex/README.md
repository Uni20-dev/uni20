# Design Papers

This directory stores long-form source documents and rendered artifacts that do
not fit the ordinary Markdown reference set.

- `block-tensor-mathematics.tex` and `block-tensor-mathematics.pdf` are the
  mathematical reference for `BlockTensor`. The paper defines sectors, spaces,
  maps and blocks, the operations on maps and the rules they obey, three ways of
  drawing diagrams, and the conventions for tensor-network objects. It is
  current for bosonic Abelian symmetries. Uni20 also supports planar operations
  with fermion parity. For other symmetry classes the paper defines the
  fusion and braiding data, works through examples, and compares the options
  for block storage and normalization. It also covers irreducible tensor
  operators and what networks in two and three dimensions require of each
  symmetry class. Section 16 proposes the coefficients of the operations for
  a general symmetry.
  It replaces the earlier papers
  `planar-tensor-network-design` and `block-tensor-spaces-and-morphisms`.
- `rabc_hypergraph_partitioning.tex` and `rabc_input_anchored_model.tex`, with
  their PDFs, are two design notes from June 2026 on scheduling the DMRG
  R/A/B/C contraction. The first gives the general model of block placement,
  shared intermediates and their sums. The second restricts it to a cost model
  that is simpler to optimize. They were written for the TensorContraction
  prototype, so "current implementation" in them means that prototype, and
  they write `C` where Uni20 now uses `transpose(C)`. See
  [R/A/B/C Contraction Scheduling](../tensor_network/rabc_contraction_scheduling.md)
  for the present state.
- `tensor_contraction.tex` and `tensor_contraction.pdf` preserve a November 2025
  background paper on the earlier contraction design.

The contraction paper is historical background. Its source paths, Tensor
vocabulary, and kernel layering predate the current Tensor and operation-tag
dispatcher. Use
[Tensor Operations](../tensor/operations.md),
[Kernel Dispatch](../architecture/kernel_dispatch.md), and the
[documentation index](../) for current contracts.

Rebuild a PDF with `latexmk -pdf <name>.tex` and commit it with its source.
