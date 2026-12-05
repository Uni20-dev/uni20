#pragma once

#include <uni20/core/types.hpp>
#include <uni20/linalg/backends/cuda/elementwise_plan.hpp>
#include <uni20/mdspan/permutation_axes.hpp>

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>

namespace uni20::linalg::detail::cuda_tiling
{
using TileAxes = uni20::detail::ElementwiseTileAxes<2>;

constexpr std::size_t outer_rank = 8;
using Outer32 = cuda_reference::StridedElementwisePlan32<2, outer_rank>;
using Outer64 = cuda_reference::StridedElementwisePlan64<2, outer_rank>;

template <class Plan>
void enqueue_copy(void* dst, void const* src, std::size_t word_bytes, std::size_t words, TileAxes axes,
                  Plan const& outer, cudaStream_t stream, int device);

template <class S, class F, class Plan>
void enqueue_arithmetic(S* dst, S const* src, F alpha, F beta, TileAxes axes, Plan const& outer, cudaStream_t stream,
                        int device);
template <class S, std::size_t N, class Op, class Plan>
void enqueue_transform(S* dst, std::array<S const*, N> const& src, Op op,
                       uni20::detail::ElementwiseTileAxes<1 + N> axes, Plan const& outer, cudaStream_t stream,
                       int device);
} // namespace uni20::linalg::detail::cuda_tiling
