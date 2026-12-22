#pragma once
#include <cuda_runtime_api.h>
#include <uni20/linalg/backends/cuda/elementwise_plan.hpp>
namespace uni20::linalg::detail::cuda_reference
{
// Each stored axis has at least two entries. The bit width of a representable
// element count bounds the number of such axes, regardless of tensor rank.
inline constexpr auto contraction_axis_capacity = std::numeric_limits<std::int64_t>::digits;
struct DeviceContraction
{
    StridedElementwisePlan64<3, contraction_axis_capacity> free;
    StridedElementwisePlan64<2, contraction_axis_capacity> contracted;
    bool conj_lhs, conj_rhs;
    bool reads_inputs() const { return contracted.element_count != 0; }
};

// The free diagonal index also selects the contracted coordinate in the dense
// operand. A rectangular map can have output rows or columns beyond the diagonal.
struct DeviceDiagonalContraction
{
    StridedElementwisePlan64<3, contraction_axis_capacity> free;
    std::int64_t diagonal_size, dense_stride;
    bool conj_dense, conj_factor, both_diagonal;
    bool reads_inputs() const { return diagonal_size != 0; }
};
template <class S>
void enqueue_contraction(DeviceContraction const&, S* output, S alpha, S const* lhs, S const* rhs, S beta,
                         cudaStream_t stream, int device);
template <class S, class F>
void enqueue_contraction(DeviceDiagonalContraction const&, S* output, S alpha, S const* dense, F const* diagonal,
                         S beta, cudaStream_t stream, int device);
} // namespace uni20::linalg::detail::cuda_reference
