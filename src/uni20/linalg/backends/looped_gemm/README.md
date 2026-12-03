# src/uni20/linalg/backends/looped_gemm

This backend projects one M group, one N group and the contracted K group
to rank-two matrices. It groups the remaining free indices by their joint
output and input strides. The longest regular group becomes a `gemm_batch_op`.
Any remaining groups enumerate disjoint batches. Each output slice receives
the original `beta` once. A shared operand has batch stride zero.

The retained execution selector chooses a whole-batch kernel or falls back
to its ordinary GEMM implementations. A backend that declines the first batch
allows the next contraction strategy to try. Once a batch has written output,
failure to dispatch a later batch is terminal for that contraction.

Immediate mdspans are advanced through their accessor offset policy. Deferred
mdspecs must provide a descriptor `offset_by` operation; this preserves the
storage and resource identity needed by host, CUDA, and future execution-domain
acquisition.

Every projected matrix must still expose a unit-stride axis. Slicing does not
materialize or pack a tensor that lacks one; such instances cleanly decline to
the next contraction backend.

## Related Documentation

- [Linalg backend source map](../)
- [Tensor contraction](../../../../../docs/linalg/tensor_contraction.md)
- [Kernel dispatch](../../../../../docs/architecture/kernel_dispatch.md)
