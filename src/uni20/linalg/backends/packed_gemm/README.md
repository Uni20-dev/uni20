# Packed GEMM contraction

[`plan.hpp`](plan.hpp) selects which operands need packing and counts distinct
workspace elements. [`contract.hpp`](contract.hpp) probes the GEMM provider,
allocates that workspace in the output's memory domain, and dispatches the
copies, GEMM and any output scatter.

See the [contraction policy](../../../../../docs/linalg/tensor_contraction.md#packed-gemm)
for default selector order, measured cost thresholds and per-call scratch limits.
