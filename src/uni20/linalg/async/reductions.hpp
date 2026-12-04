#pragma once

/**
 * \file reductions.hpp
 * \ingroup linalg
 * \brief Async Tensor wrappers for full and axis-selective sums.
 */

#include <uni20/async/async.hpp>
#include <uni20/async/awaiters.hpp>
#include <uni20/async/debug_scheduler.hpp>
#include <uni20/common/trace.hpp>
#include <uni20/linalg/async/detail/output.hpp>
#include <uni20/linalg/async/dispatch.hpp>
#include <uni20/tensor/reductions.hpp>

#if UNI20_BACKEND_CUDA
#include <uni20/linalg/async/detail/cuda_output.hpp>
#include <uni20/linalg/backends/cuda/reduction_task.hpp>
#endif
#if UNI20_BACKEND_CUBLAS
#include <uni20/linalg/backends/cublas/reduction_task.hpp>
#endif
#if UNI20_BACKEND_CUTENSOR
#include <uni20/linalg/backends/cutensor/reduction_task.hpp>
#endif

#include <concepts>
#include <cstddef>
#include <memory>
#include <string>
#include <tuple>
#include <utility>

namespace uni20
{
namespace detail
{

template <class OutputTensor, class InputTensor>
void validate_async_reduction_aliasing(async::Async<OutputTensor> const& output, async::Async<InputTensor> const& input)
{
  ERROR_IF(std::addressof(output.queue()) == std::addressof(input.queue()),
           "async reduction output must not share an epoch queue with its input");
}

template <AsyncTensorOutput OutputTensor, TensorView InputTensor, std::size_t InputRank, std::size_t ReducedRank>
void prepare_async_sum_output(async::shared_storage<OutputTensor>& storage, InputTensor const& input,
                              linalg::ReductionAxes<InputRank, ReducedRank> const& axes)
{
  auto const required = reduction_output_extents(input, axes);
  if (storage.constructed())
  {
    prepare_output(*storage, required);
    return;
  }

  using extents_type = tensor_extents_t<OutputTensor>;
  if constexpr (std::constructible_from<OutputTensor, extents_type const&>)
  {
    auto const extents = convert_tensor_extents<extents_type>(required);
    if constexpr (std::constructible_from<OutputTensor, uninitialized_t, extents_type const&>)
      storage.emplace(uninitialized, extents);
    else
      storage.emplace(extents);
  }
  else
  {
    throw async::buffer_write_uninitialized{};
  }
}

template <class BackendSelector, AsyncTensorOutput OutputTensor, TensorView InputTensor, std::size_t InputRank,
          std::size_t ReducedRank>
async::AsyncTask co_sum(BackendSelector const selector, async::WriteBuffer<OutputTensor> output,
                        async::ReadBuffer<InputTensor> input, linalg::ReductionAxes<InputRank, ReducedRank> axes)
{
  if constexpr (async::is_async_alias_v<OutputTensor>)
  {
    AsyncAliasWriteDescriptorAwaiter output_descriptor_awaiter(output);
    auto awaited = co_await async::all(output_descriptor_awaiter, input);
    auto mutable_output = std::get<0>(awaited);
    auto const& input_value = std::get<1>(awaited);
    prepare_output(mutable_output, reduction_output_extents(input_value, axes));
    auto output_descriptor = mdspec_of(mutable_output);
    auto input_descriptor = mdspec_of(input_value);
    co_await linalg::co_dispatch_kernel(selector, linalg::sum_reduction_op<InputRank, ReducedRank>{.axes = axes},
                                        output_descriptor, input_descriptor);
  }
  else
  {
    auto output_storage = output.storage();
    auto awaited = co_await async::all(output_storage, input);
    auto& storage = std::get<0>(awaited);
    auto const& input_value = std::get<1>(awaited);
#if UNI20_BACKEND_CUDA
    if constexpr (StreamAllocatableCudaTensor<OutputTensor>)
    {
      auto const extents =
          convert_tensor_extents<tensor_extents_t<OutputTensor>>(reduction_output_extents(input_value, axes));
      if (!storage.constructed() || !tensor_extents_equal(storage->extents(), extents))
        co_await co_allocate_cuda_output(storage, extents, cuda_output_resources(storage, input_value));
    }
    else
#endif
      prepare_async_sum_output(storage, input_value, axes);
    auto output_descriptor = mdspec_of(*storage);
    auto input_descriptor = mdspec_of(input_value);
    co_await linalg::co_dispatch_kernel(selector, linalg::sum_reduction_op<InputRank, ReducedRank>{.axes = axes},
                                        output_descriptor, input_descriptor);
  }
  co_return;
}

template <class BackendSelector, TensorView InputTensor>
async::AsyncTask co_sum_host(BackendSelector const selector, async::WriteBuffer<tensor_element_t<InputTensor>> output,
                             async::ReadBuffer<InputTensor> input)
{
  auto output_storage = output.storage();
  auto awaited = co_await async::all(output_storage, input);
  auto& storage = std::get<0>(awaited);
  auto const& input_value = std::get<1>(awaited);
  constexpr auto rank = tensor_mdspec_t<InputTensor>::rank();
  auto descriptor = mdspec_of(input_value);
  tensor_element_t<InputTensor> result{};
  co_await linalg::co_dispatch_kernel(
      selector, linalg::sum_reduction_op<rank, rank>{.axes = linalg::all_reduction_axes<rank>()}, result, descriptor);
  storage.emplace(std::move(result));
  co_return;
}

template <class BackendSelector, TensorView LhsTensor, TensorView RhsTensor>
async::AsyncTask co_inner_product_host(BackendSelector const selector,
                                       async::WriteBuffer<tensor_element_t<LhsTensor>> output,
                                       async::ReadBuffer<LhsTensor> lhs, async::ReadBuffer<RhsTensor> rhs)
{
  auto output_storage = output.storage();
  auto awaited = co_await async::all(output_storage, lhs, rhs);
  auto& storage = std::get<0>(awaited);
  auto const& lhs_value = std::get<1>(awaited);
  auto const& rhs_value = std::get<2>(awaited);

  require_reduction_extents(lhs_value, rhs_value);
  tensor_element_t<LhsTensor> result{};
  auto lhs_descriptor = mdspec_of(lhs_value);
  auto rhs_descriptor = mdspec_of(rhs_value);
  co_await linalg::co_dispatch_kernel(selector, linalg::inner_product_op{}, result, lhs_descriptor, rhs_descriptor);
  storage.emplace(std::move(result));
  co_return;
}

template <class BackendSelector, class Op, TensorView InputTensor>
async::AsyncTask co_real_reduction_host(BackendSelector const selector, Op op,
                                        async::WriteBuffer<make_real_t<tensor_element_t<InputTensor>>> output,
                                        async::ReadBuffer<InputTensor> input)
{
  auto output_storage = output.storage();
  auto awaited = co_await async::all(output_storage, input);
  auto& storage = std::get<0>(awaited);
  auto const& input_value = std::get<1>(awaited);

  make_real_t<tensor_element_t<InputTensor>> result{};
  auto descriptor = mdspec_of(input_value);
  co_await linalg::co_dispatch_kernel(selector, op, result, descriptor);
  storage.emplace(std::move(result));
  co_return;
}

template <class BackendSelector, class Op, AsyncTensorOutput OutputTensor, TensorView InputTensor, TensorView... Rest>
async::AsyncTask co_scalar_reduction_output(BackendSelector selector, Op op, async::WriteBuffer<OutputTensor> output,
                                            async::ReadBuffer<InputTensor> input, async::ReadBuffer<Rest>... rest)
{
  auto output_awaiter = mutable_async_tensor_awaiter(output);
  auto awaited = co_await async::all(output_awaiter, input, rest...);
  auto& dest = std::get<0>(awaited);
  auto const& first = std::get<1>(awaited);
  if constexpr (std::same_as<Op, linalg::inner_product_op>) require_reduction_extents(first, std::get<2>(awaited));

  if constexpr (!async::is_async_alias_v<OutputTensor>)
  {
#if UNI20_BACKEND_CUDA
    if constexpr (StreamAllocatableCudaTensor<OutputTensor>)
    {
      if (!dest.constructed())
        co_await co_allocate_cuda_output(dest, tensor_extents_t<OutputTensor>{}, cuda_output_resources(dest, first));
    }
    else
#endif
      (void)prepare_async_scalar_output<OutputTensor>(dest);
  }
  decltype(auto) output_value = mutable_async_tensor_value<OutputTensor>(dest);
  auto out = mdspec_of(output_value);
  auto in = mdspec_of(first);
  if constexpr (std::same_as<Op, linalg::inner_product_op>)
  {
    auto rhs = mdspec_of(std::get<2>(awaited));
    co_await linalg::co_dispatch_kernel(selector, op, out, in, rhs);
  }
  else
    co_await linalg::co_dispatch_kernel(selector, op, out, in);
}

template <class BackendSelector, AsyncTensorOutput OutputTensor, TensorView InputTensor, std::size_t InputRank,
          std::size_t ReducedRank>
void schedule_async_sum(BackendSelector selector, async::Async<OutputTensor>& output,
                        async::Async<InputTensor> const& input, linalg::ReductionAxes<InputRank, ReducedRank> axes)
{
  validate_async_reduction_aliasing(output, input);
  auto task = co_sum(std::move(selector), output.write(), input.read(), std::move(axes));
  task.debug_name("sum");
  async::schedule(std::move(task));
}

template <class BackendSelector, TensorView InputTensor>
[[nodiscard]] auto schedule_async_sum_host(BackendSelector selector, async::Async<InputTensor> const& input)
{
  async::Async<tensor_element_t<InputTensor>> output;
  output.debug_name("sum_host.result");
  auto task = co_sum_host(std::move(selector), output.write(), input.read());
  task.debug_name("sum_host");
  async::schedule(std::move(task));
  return output;
}

template <class BackendSelector, TensorView LhsTensor, TensorView RhsTensor>
[[nodiscard]] auto schedule_async_inner_product(BackendSelector selector, async::Async<LhsTensor> const& lhs,
                                                async::Async<RhsTensor> const& rhs)
{
  using result_type = std::remove_cvref_t<decltype(uni20::inner_product(std::declval<LhsTensor const&>(),
                                                                        std::declval<RhsTensor const&>()))>;
  async::Async<result_type> output;
  output.debug_name("inner_product.result");
  auto task = co_scalar_reduction_output(std::move(selector), linalg::inner_product_op{}, output.write(), lhs.read(),
                                         rhs.read());
  task.debug_name("inner_product");
  async::schedule(std::move(task));
  return output;
}

template <class BackendSelector, TensorView LhsTensor, TensorView RhsTensor>
[[nodiscard]] auto schedule_async_inner_product_host(BackendSelector selector, async::Async<LhsTensor> const& lhs,
                                                     async::Async<RhsTensor> const& rhs)
{
  async::Async<tensor_element_t<LhsTensor>> output;
  output.debug_name("inner_product_host.result");
  auto task = co_inner_product_host(std::move(selector), output.write(), lhs.read(), rhs.read());
  task.debug_name("inner_product_host");
  async::schedule(std::move(task));
  return output;
}

template <class Op, class BackendSelector, TensorView InputTensor>
[[nodiscard]] auto schedule_async_real_reduction(BackendSelector selector, async::Async<InputTensor> const& input)
{
  using result_type = ScalarTensor<make_real_t<tensor_element_t<InputTensor>>, reduction_result_storage_t<InputTensor>>;
  async::Async<result_type> output;
  output.debug_name(std::string(Op::name) + ".result");
  auto task = co_scalar_reduction_output(std::move(selector), Op{}, output.write(), input.read());
  task.debug_name(std::string(Op::name));
  async::schedule(std::move(task));
  return output;
}

template <class Op, class BackendSelector, TensorView InputTensor>
[[nodiscard]] auto schedule_async_real_reduction_host(BackendSelector selector, async::Async<InputTensor> const& input)
{
  using result_type = make_real_t<tensor_element_t<InputTensor>>;
  async::Async<result_type> output;
  output.debug_name(std::string(Op::name) + "_host.result");
  auto task = co_real_reduction_host(std::move(selector), Op{}, output.write(), input.read());
  task.debug_name(std::string(Op::name) + "_host");
  async::schedule(std::move(task));
  return output;
}

template <class BackendSelector, AsyncTensorOutput OutputTensor, TensorView LhsTensor, TensorView RhsTensor>
void schedule_async_inner_product_output(BackendSelector selector, async::Async<OutputTensor>& output,
                                         async::Async<LhsTensor> const& lhs, async::Async<RhsTensor> const& rhs)
{
  auto const* const output_queue = std::addressof(output.queue());
  ERROR_IF(output_queue == std::addressof(lhs.queue()) || output_queue == std::addressof(rhs.queue()),
           "async inner-product output must not share an epoch queue with an input");
  auto task = co_scalar_reduction_output(std::move(selector), linalg::inner_product_op{}, output.write(), lhs.read(),
                                         rhs.read());
  task.debug_name("inner_product");
  async::schedule(std::move(task));
}

template <class Op, class BackendSelector, AsyncTensorOutput OutputTensor, TensorView InputTensor>
void schedule_async_real_reduction_output(BackendSelector selector, async::Async<OutputTensor>& output,
                                          async::Async<InputTensor> const& input)
{
  validate_async_reduction_aliasing(output, input);
  auto task = co_scalar_reduction_output(std::move(selector), Op{}, output.write(), input.read());
  task.debug_name(std::string(Op::name));
  async::schedule(std::move(task));
}

} // namespace detail

/// \brief Schedule a full sum into an explicit async scalar tensor.
/// \details Axis normalization is compile-time for the full reduction. Shape
///          preparation and backend dispatch occur after the input is readable.
/// \pre The output must not share an epoch queue with the input.
template <linalg::KernelBackendSelector BackendSelector, AsyncTensorOutput OutputTensor, TensorView InputTensor>
  requires MutableScalarTensorView<OutputTensor> && RealOrComplex<tensor_element_t<InputTensor>> &&
           std::same_as<tensor_element_t<OutputTensor>, tensor_element_t<InputTensor>>
void sum(BackendSelector selector, async::Async<OutputTensor>& output, async::Async<InputTensor> const& input)
{
  constexpr std::size_t input_rank = tensor_mdspec_t<InputTensor>::rank();
  detail::schedule_async_sum(std::move(selector), output, input, linalg::all_reduction_axes<input_rank>());
}

/// \brief Schedule a full sum into an explicit async scalar tensor using storage policy.
/// \pre The output must not share an epoch queue with the input.
template <AsyncTensorOutput OutputTensor, TensorView InputTensor>
  requires MutableScalarTensorView<OutputTensor> && RealOrComplex<tensor_element_t<InputTensor>> &&
           std::same_as<tensor_element_t<OutputTensor>, tensor_element_t<InputTensor>>
void sum(async::Async<OutputTensor>& output, async::Async<InputTensor> const& input)
{
  constexpr std::size_t input_rank = tensor_mdspec_t<InputTensor>::rank();
  auto axes = linalg::all_reduction_axes<input_rank>();
  auto operation = linalg::sum_reduction_op<input_rank, input_rank>{.axes = axes};
  auto selector = linalg::select_backend_for<OutputTensor, InputTensor>(operation);
  detail::schedule_async_sum(std::move(selector), output, input, std::move(axes));
}

/// \brief Schedule an axis-selective sum into an explicit async output.
/// \details Negative axes are accepted. Axis errors are reported before task
///          submission; output shape validation or resizing occurs in the task.
/// \pre The output must not share an epoch queue with the input.
template <linalg::KernelBackendSelector BackendSelector, AsyncTensorOutput OutputTensor, TensorView InputTensor,
          linalg::ReductionAxis FirstAxis, linalg::ReductionAxis... RestAxes>
  requires RealOrComplex<tensor_element_t<InputTensor>> &&
           std::same_as<tensor_element_t<OutputTensor>, tensor_element_t<InputTensor>> &&
           (1 + sizeof...(RestAxes) <= tensor_mdspec_t<InputTensor>::rank()) &&
           (mutable_tensor_mdspec_t<OutputTensor>::rank() + 1 + sizeof...(RestAxes) ==
            tensor_mdspec_t<InputTensor>::rank())
void sum(BackendSelector selector, async::Async<OutputTensor>& output, async::Async<InputTensor> const& input,
         FirstAxis first_axis, RestAxes... rest_axes)
{
  constexpr std::size_t input_rank = tensor_mdspec_t<InputTensor>::rank();
  auto axes = linalg::make_reduction_axes<input_rank>(first_axis, rest_axes...);
  detail::schedule_async_sum(std::move(selector), output, input, std::move(axes));
}

/// \brief Schedule an axis-selective sum into an explicit async output using storage policy.
/// \pre The output must not share an epoch queue with the input.
template <AsyncTensorOutput OutputTensor, TensorView InputTensor, linalg::ReductionAxis FirstAxis,
          linalg::ReductionAxis... RestAxes>
  requires RealOrComplex<tensor_element_t<InputTensor>> &&
           std::same_as<tensor_element_t<OutputTensor>, tensor_element_t<InputTensor>> &&
           (1 + sizeof...(RestAxes) <= tensor_mdspec_t<InputTensor>::rank()) &&
           (mutable_tensor_mdspec_t<OutputTensor>::rank() + 1 + sizeof...(RestAxes) ==
            tensor_mdspec_t<InputTensor>::rank())
void sum(async::Async<OutputTensor>& output, async::Async<InputTensor> const& input, FirstAxis first_axis,
         RestAxes... rest_axes)
{
  constexpr std::size_t input_rank = tensor_mdspec_t<InputTensor>::rank();
  constexpr std::size_t reduced_rank = 1 + sizeof...(RestAxes);
  auto axes = linalg::make_reduction_axes<input_rank>(first_axis, rest_axes...);
  auto operation = linalg::sum_reduction_op<input_rank, reduced_rank>{.axes = axes};
  auto selector = linalg::select_backend_for<OutputTensor, InputTensor>(operation);
  detail::schedule_async_sum(std::move(selector), output, input, std::move(axes));
}

/// \brief Return an async storage-preserving full Tensor sum through an explicit selector.
template <linalg::KernelBackendSelector BackendSelector, TensorView InputTensor>
  requires RealOrComplex<tensor_element_t<InputTensor>> &&
           detail::ReductionResultAvailable<tensor_element_t<InputTensor>, InputTensor>
[[nodiscard]] auto sum(BackendSelector selector, async::Async<InputTensor> const& input)
{
  constexpr std::size_t input_rank = tensor_mdspec_t<InputTensor>::rank();
  using result_type = detail::sum_reduction_result_t<InputTensor, input_rank>;
  async::Async<result_type> output;
  output.debug_name("sum.result");
  detail::schedule_async_sum(std::move(selector), output, input, linalg::all_reduction_axes<input_rank>());
  return output;
}

/// \brief Return an async storage-preserving full Tensor sum using storage policy.
template <TensorView InputTensor>
  requires RealOrComplex<tensor_element_t<InputTensor>> &&
           detail::ReductionResultAvailable<tensor_element_t<InputTensor>, InputTensor>
[[nodiscard]] auto sum(async::Async<InputTensor> const& input)
{
  constexpr std::size_t input_rank = tensor_mdspec_t<InputTensor>::rank();
  auto axes = linalg::all_reduction_axes<input_rank>();
  auto operation = linalg::sum_reduction_op<input_rank, input_rank>{.axes = axes};
  auto selector = linalg::select_backend_for<InputTensor>(operation);
  return sum(std::move(selector), input);
}

/// \brief Return an async storage-preserving sum over selected axes.
/// \details Negative axes are accepted and surviving axes retain logical order.
template <linalg::KernelBackendSelector BackendSelector, TensorView InputTensor, linalg::ReductionAxis FirstAxis,
          linalg::ReductionAxis... RestAxes>
  requires RealOrComplex<tensor_element_t<InputTensor>> &&
           (1 + sizeof...(RestAxes) <= tensor_mdspec_t<InputTensor>::rank()) &&
           detail::ReductionResultAvailable<tensor_element_t<InputTensor>, InputTensor>
[[nodiscard]] auto sum(BackendSelector selector, async::Async<InputTensor> const& input, FirstAxis first_axis,
                       RestAxes... rest_axes)
{
  constexpr std::size_t input_rank = tensor_mdspec_t<InputTensor>::rank();
  constexpr std::size_t reduced_rank = 1 + sizeof...(RestAxes);
  auto axes = linalg::make_reduction_axes<input_rank>(first_axis, rest_axes...);
  using result_type = detail::sum_reduction_result_t<InputTensor, reduced_rank>;
  async::Async<result_type> output;
  output.debug_name("sum.result");
  detail::schedule_async_sum(std::move(selector), output, input, std::move(axes));
  return output;
}

/// \brief Return an async storage-preserving sum over selected axes using storage policy.
template <TensorView InputTensor, linalg::ReductionAxis FirstAxis, linalg::ReductionAxis... RestAxes>
  requires RealOrComplex<tensor_element_t<InputTensor>> &&
           (1 + sizeof...(RestAxes) <= tensor_mdspec_t<InputTensor>::rank()) &&
           detail::ReductionResultAvailable<tensor_element_t<InputTensor>, InputTensor>
[[nodiscard]] auto sum(async::Async<InputTensor> const& input, FirstAxis first_axis, RestAxes... rest_axes)
{
  constexpr std::size_t input_rank = tensor_mdspec_t<InputTensor>::rank();
  constexpr std::size_t reduced_rank = 1 + sizeof...(RestAxes);
  auto axes = linalg::make_reduction_axes<input_rank>(first_axis, rest_axes...);
  auto operation = linalg::sum_reduction_op<input_rank, reduced_rank>{.axes = axes};
  auto selector = linalg::select_backend_for<InputTensor>(operation);
  return sum(std::move(selector), input, first_axis, rest_axes...);
}

/// \brief Return a nonblocking async host C++ scalar sum through an explicit selector.
/// \pre CUDA submission requires a CUDA-aware scheduler that accepts the input device.
template <linalg::KernelBackendSelector BackendSelector, TensorView InputTensor>
  requires RealOrComplex<tensor_element_t<InputTensor>>
[[nodiscard]] auto sum_host(BackendSelector selector, async::Async<InputTensor> const& input)
{
  return detail::schedule_async_sum_host(std::move(selector), input);
}

/// \brief Return a nonblocking async host C++ scalar sum using storage policy.
/// \pre CUDA submission requires a CUDA-aware scheduler that accepts the input device.
template <TensorView InputTensor>
  requires RealOrComplex<tensor_element_t<InputTensor>>
[[nodiscard]] auto sum_host(async::Async<InputTensor> const& input)
{
  constexpr std::size_t input_rank = tensor_mdspec_t<InputTensor>::rank();
  auto operation = linalg::sum_reduction_op<input_rank, input_rank>{.axes = linalg::all_reduction_axes<input_rank>()};
  auto selector = linalg::select_backend_for<InputTensor>(operation);
  return detail::schedule_async_sum_host(std::move(selector), input);
}

/// \brief Schedule an inner product into an explicit async scalar Tensor.
/// \pre The output must not share an epoch queue with either input.
template <linalg::KernelBackendSelector BackendSelector, AsyncTensorOutput OutputTensor, TensorView LhsTensor,
          TensorView RhsTensor>
  requires MutableScalarTensorView<OutputTensor> && detail::CompatibleInnerProductTensors<LhsTensor, RhsTensor> &&
           std::same_as<tensor_element_t<OutputTensor>, tensor_element_t<LhsTensor>>
void inner_product(BackendSelector selector, async::Async<OutputTensor>& output, async::Async<LhsTensor> const& lhs,
                   async::Async<RhsTensor> const& rhs)
{
  detail::schedule_async_inner_product_output(std::move(selector), output, lhs, rhs);
}

/// \brief Schedule an inner product into an explicit async scalar Tensor using storage policy.
/// \pre The output must not share an epoch queue with either input.
template <AsyncTensorOutput OutputTensor, TensorView LhsTensor, TensorView RhsTensor>
  requires MutableScalarTensorView<OutputTensor> && detail::CompatibleInnerProductTensors<LhsTensor, RhsTensor> &&
           std::same_as<tensor_element_t<OutputTensor>, tensor_element_t<LhsTensor>>
void inner_product(async::Async<OutputTensor>& output, async::Async<LhsTensor> const& lhs,
                   async::Async<RhsTensor> const& rhs)
{
  auto selector = linalg::select_backend_for<OutputTensor, LhsTensor, RhsTensor>(linalg::inner_product_op{});
  detail::schedule_async_inner_product_output(std::move(selector), output, lhs, rhs);
}

/// \brief Return an async storage-preserving Tensor inner product through an explicit selector.
template <linalg::KernelBackendSelector BackendSelector, TensorView LhsTensor, TensorView RhsTensor>
  requires detail::CompatibleInnerProductTensors<LhsTensor, RhsTensor> &&
           detail::ReductionResultAvailable<tensor_element_t<LhsTensor>, LhsTensor, RhsTensor>
[[nodiscard]] auto inner_product(BackendSelector selector, async::Async<LhsTensor> const& lhs,
                                 async::Async<RhsTensor> const& rhs)
{
  return detail::schedule_async_inner_product(std::move(selector), lhs, rhs);
}

/// \brief Return an async storage-preserving Tensor inner product using static Tensor policy.
template <TensorView LhsTensor, TensorView RhsTensor>
  requires detail::CompatibleInnerProductTensors<LhsTensor, RhsTensor> &&
           detail::ReductionResultAvailable<tensor_element_t<LhsTensor>, LhsTensor, RhsTensor>
[[nodiscard]] auto inner_product(async::Async<LhsTensor> const& lhs, async::Async<RhsTensor> const& rhs)
{
  auto selector = linalg::select_backend_for<LhsTensor, RhsTensor>(linalg::inner_product_op{});
  return detail::schedule_async_inner_product(std::move(selector), lhs, rhs);
}

/// \brief Return a nonblocking async host C++ scalar inner product through an explicit selector.
/// \pre CUDA submission requires a CUDA-aware scheduler that accepts the input device.
template <linalg::KernelBackendSelector BackendSelector, TensorView LhsTensor, TensorView RhsTensor>
  requires detail::CompatibleInnerProductTensors<LhsTensor, RhsTensor>
[[nodiscard]] auto inner_product_host(BackendSelector selector, async::Async<LhsTensor> const& lhs,
                                      async::Async<RhsTensor> const& rhs)
{
  return detail::schedule_async_inner_product_host(std::move(selector), lhs, rhs);
}

/// \brief Return a nonblocking async host C++ scalar inner product using static Tensor policy.
/// \pre CUDA submission requires a CUDA-aware scheduler that accepts the input device.
template <TensorView LhsTensor, TensorView RhsTensor>
  requires detail::CompatibleInnerProductTensors<LhsTensor, RhsTensor>
[[nodiscard]] auto inner_product_host(async::Async<LhsTensor> const& lhs, async::Async<RhsTensor> const& rhs)
{
  auto selector = linalg::select_backend_for<LhsTensor, RhsTensor>(linalg::inner_product_op{});
  return detail::schedule_async_inner_product_host(std::move(selector), lhs, rhs);
}

/// \brief Schedule a Euclidean norm into an explicit async scalar Tensor.
/// \pre The output must not share an epoch queue with the input.
template <linalg::KernelBackendSelector BackendSelector, AsyncTensorOutput OutputTensor, TensorView InputTensor>
  requires MutableScalarTensorView<OutputTensor> && RealOrComplex<tensor_element_t<InputTensor>> &&
           std::same_as<tensor_element_t<OutputTensor>, make_real_t<tensor_element_t<InputTensor>>>
void norm(BackendSelector selector, async::Async<OutputTensor>& output, async::Async<InputTensor> const& input)
{
  detail::schedule_async_real_reduction_output<linalg::norm_op>(std::move(selector), output, input);
}

/// \brief Schedule a Euclidean norm into an explicit async scalar Tensor using storage policy.
/// \pre The output must not share an epoch queue with the input.
template <AsyncTensorOutput OutputTensor, TensorView InputTensor>
  requires MutableScalarTensorView<OutputTensor> && RealOrComplex<tensor_element_t<InputTensor>> &&
           std::same_as<tensor_element_t<OutputTensor>, make_real_t<tensor_element_t<InputTensor>>>
void norm(async::Async<OutputTensor>& output, async::Async<InputTensor> const& input)
{
  auto selector = linalg::select_backend_for<OutputTensor, InputTensor>(linalg::norm_op{});
  detail::schedule_async_real_reduction_output<linalg::norm_op>(std::move(selector), output, input);
}

/// \brief Return an async storage-preserving real Tensor norm through an explicit selector.
template <linalg::KernelBackendSelector BackendSelector, TensorView InputTensor>
  requires RealOrComplex<tensor_element_t<InputTensor>> &&
           detail::ReductionResultAvailable<make_real_t<tensor_element_t<InputTensor>>, InputTensor>
[[nodiscard]] auto norm(BackendSelector selector, async::Async<InputTensor> const& input)
{
  return detail::schedule_async_real_reduction<linalg::norm_op>(std::move(selector), input);
}

/// \brief Return an async storage-preserving real Tensor norm using static Tensor policy.
template <TensorView InputTensor>
  requires RealOrComplex<tensor_element_t<InputTensor>> &&
           detail::ReductionResultAvailable<make_real_t<tensor_element_t<InputTensor>>, InputTensor>
[[nodiscard]] auto norm(async::Async<InputTensor> const& input)
{
  auto selector = linalg::select_backend_for<InputTensor>(linalg::norm_op{});
  return detail::schedule_async_real_reduction<linalg::norm_op>(std::move(selector), input);
}

/// \brief Return a nonblocking async host C++ scalar norm through an explicit selector.
/// \pre CUDA submission requires a CUDA-aware scheduler that accepts the input device.
template <linalg::KernelBackendSelector BackendSelector, TensorView InputTensor>
  requires RealOrComplex<tensor_element_t<InputTensor>>
[[nodiscard]] auto norm_host(BackendSelector selector, async::Async<InputTensor> const& input)
{
  return detail::schedule_async_real_reduction_host<linalg::norm_op>(std::move(selector), input);
}

/// \brief Return a nonblocking async host C++ scalar norm using static Tensor policy.
/// \pre CUDA submission requires a CUDA-aware scheduler that accepts the input device.
template <TensorView InputTensor>
  requires RealOrComplex<tensor_element_t<InputTensor>>
[[nodiscard]] auto norm_host(async::Async<InputTensor> const& input)
{
  auto selector = linalg::select_backend_for<InputTensor>(linalg::norm_op{});
  return detail::schedule_async_real_reduction_host<linalg::norm_op>(std::move(selector), input);
}

/// \brief Schedule a maximum modulus into an explicit async scalar Tensor.
/// \pre The output must not share an epoch queue with the input.
template <linalg::KernelBackendSelector BackendSelector, AsyncTensorOutput OutputTensor, TensorView InputTensor>
  requires MutableScalarTensorView<OutputTensor> && RealOrComplex<tensor_element_t<InputTensor>> &&
           std::same_as<tensor_element_t<OutputTensor>, make_real_t<tensor_element_t<InputTensor>>>
void max_abs(BackendSelector selector, async::Async<OutputTensor>& output, async::Async<InputTensor> const& input)
{
  detail::schedule_async_real_reduction_output<linalg::max_abs_op>(std::move(selector), output, input);
}

/// \brief Schedule a maximum modulus into an explicit async scalar Tensor using storage policy.
/// \pre The output must not share an epoch queue with the input.
template <AsyncTensorOutput OutputTensor, TensorView InputTensor>
  requires MutableScalarTensorView<OutputTensor> && RealOrComplex<tensor_element_t<InputTensor>> &&
           std::same_as<tensor_element_t<OutputTensor>, make_real_t<tensor_element_t<InputTensor>>>
void max_abs(async::Async<OutputTensor>& output, async::Async<InputTensor> const& input)
{
  auto selector = linalg::select_backend_for<OutputTensor, InputTensor>(linalg::max_abs_op{});
  detail::schedule_async_real_reduction_output<linalg::max_abs_op>(std::move(selector), output, input);
}

/// \brief Return an async storage-preserving real Tensor maximum modulus through an explicit selector.
template <linalg::KernelBackendSelector BackendSelector, TensorView InputTensor>
  requires RealOrComplex<tensor_element_t<InputTensor>> &&
           detail::ReductionResultAvailable<make_real_t<tensor_element_t<InputTensor>>, InputTensor>
[[nodiscard]] auto max_abs(BackendSelector selector, async::Async<InputTensor> const& input)
{
  return detail::schedule_async_real_reduction<linalg::max_abs_op>(std::move(selector), input);
}

/// \brief Return an async storage-preserving real Tensor maximum modulus using static Tensor policy.
template <TensorView InputTensor>
  requires RealOrComplex<tensor_element_t<InputTensor>> &&
           detail::ReductionResultAvailable<make_real_t<tensor_element_t<InputTensor>>, InputTensor>
[[nodiscard]] auto max_abs(async::Async<InputTensor> const& input)
{
  auto selector = linalg::select_backend_for<InputTensor>(linalg::max_abs_op{});
  return detail::schedule_async_real_reduction<linalg::max_abs_op>(std::move(selector), input);
}

/// \brief Return a nonblocking async host C++ scalar maximum modulus through an explicit selector.
/// \pre CUDA submission requires a CUDA-aware scheduler that accepts the input device.
template <linalg::KernelBackendSelector BackendSelector, TensorView InputTensor>
  requires RealOrComplex<tensor_element_t<InputTensor>>
[[nodiscard]] auto max_abs_host(BackendSelector selector, async::Async<InputTensor> const& input)
{
  return detail::schedule_async_real_reduction_host<linalg::max_abs_op>(std::move(selector), input);
}

/// \brief Return a nonblocking async host C++ scalar maximum modulus using static Tensor policy.
/// \pre CUDA submission requires a CUDA-aware scheduler that accepts the input device.
template <TensorView InputTensor>
  requires RealOrComplex<tensor_element_t<InputTensor>>
[[nodiscard]] auto max_abs_host(async::Async<InputTensor> const& input)
{
  auto selector = linalg::select_backend_for<InputTensor>(linalg::max_abs_op{});
  return detail::schedule_async_real_reduction_host<linalg::max_abs_op>(std::move(selector), input);
}

} // namespace uni20
