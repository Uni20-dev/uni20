#pragma once

#include <uni20/linalg/async/detail/cuda_output.hpp>
#include <uni20/linalg/backend_selector.hpp>
#include <uni20/linalg/backends/cuda/product_output.hpp>
#include <uni20/linalg/operation_tags.hpp>

#include <optional>

namespace uni20::linalg
{
// The output stays owned by the selected backend. Await any allocation before
// its ordinary task factory inspects the resulting layout for provider support.
template <class Backend, class Out, class S, class A, class B>
  requires(std::same_as<Backend, CudaReferenceBackend> || std::same_as<Backend, CublasBackend>) &&
          uni20::detail::StreamAllocatableCudaTensor<
              std::remove_pointer_t<decltype(detail::existing_product_output(std::declval<Out&>()))>>
std::optional<async::CudaTask> try_make_output_preparation_task(Backend, assign_product_op, Out& out, S const&, A& a,
                                                                B& b)
{
  auto const shape = detail::matrix_product_shape(a, b);
  auto lhs = a.data_descriptor();
  auto rhs = b.data_descriptor();
  if (!uni20::detail::has_zero_extent(shape) && lhs && rhs && lhs.buffer().device() != rhs.buffer().device()) return {};
  auto* current = detail::existing_product_output(out);
  auto device = detail::product_device(lhs, rhs, current);
  if (!detail::needs_product_allocation(current, shape, device, lhs, rhs)) return {};
  using T = std::remove_pointer_t<decltype(current)>;
  auto& resources = detail::product_resources(lhs, rhs, current, device);
  return uni20::detail::co_allocate_cuda_output(out, convert_tensor_extents<tensor_extents_t<T>>(shape), resources);
}
} // namespace uni20::linalg
