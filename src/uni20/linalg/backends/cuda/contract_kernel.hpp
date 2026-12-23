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
    bool conj_lhs, conj_rhs, both_diagonal;
    bool reads_inputs() const { return diagonal_size != 0; }
};

// Offsets for the destination and the two inputs, followed by one row-minus-column
// difference per input. A dense operand leaves its difference at zero.
struct DeviceDiagonalOuterProduct
{
    StridedElementwisePlan64<5, contraction_axis_capacity> free;
    bool conj_lhs, conj_rhs, product;
    bool reads_inputs() const { return product; }
};

template <class Plan, class S, class F>
void enqueue_contraction(Plan const&, S* output, S alpha, S const* lhs, F const* rhs, S beta, cudaStream_t stream,
                         int device);
} // namespace uni20::linalg::detail::cuda_reference
