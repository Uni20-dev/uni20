#pragma once

/**
 * \file transform.hpp
 * \ingroup linalg
 * \brief CUDA reference backend for registered elementwise transforms.
 */

#include <uni20/backend/cuda/buffer.hpp>
#include <uni20/linalg/backends/cuda/coordinate_transform.hpp>
#include <uni20/linalg/backends/cuda/copy.hpp>
#include <uni20/linalg/backends/cuda/elementwise_arithmetic.hpp>
#include <uni20/linalg/backends/cuda/elementwise_scale.hpp>
#include <uni20/linalg/backends/cuda/mdspec_traits.hpp>
#include <uni20/linalg/dispatch.hpp>
#include <uni20/linalg/elementwise_functions.hpp>
#include <uni20/linalg/operation_tags.hpp>
#include <uni20/mdspan/concepts.hpp>
#include <uni20/mdspan/iteration_plan.hpp>
#include <uni20/storage/cuda_storage.hpp>
#include <uni20/tensor/cuda_access.hpp>

#include <array>
#include <concepts>
#include <cstddef>
#include <limits>
#include <memory>
#include <optional>
#include <tuple>
#include <type_traits>
#include <utility>

namespace uni20::linalg
{
namespace detail::cuda_reference
{

template <class Mdspec> using transform_scalar_t = std::remove_cv_t<typename std::remove_cvref_t<Mdspec>::element_type>;

template <class Spec>
concept ElementwiseLayout =
    uni20::StridedMdspecLike<Spec> ||
    (std::remove_cvref_t<Spec>::rank() == 0 && std::integral<typename std::remove_cvref_t<Spec>::offset_type>);

template <class S>
concept ArithmeticCudaInput =
    is_raw_const_cuda_mdspec<S> || (is_conjugated_cuda_mdspan<S> && (std::same_as<transform_scalar_t<S>, cfloat> ||
                                                                     std::same_as<transform_scalar_t<S>, cdouble>));

template <class OutputMdspec, class... InputMdspecs>
concept ArithmeticCudaBuffers =
    uni20::MutableMdspecLike<OutputMdspec> && (uni20::MdspecLike<InputMdspecs> && ...) &&
    is_raw_mutable_cuda_mdspec<OutputMdspec> && (ArithmeticCudaInput<InputMdspecs> && ...) &&
    uni20::detail::StorageSpanMapping<typename std::remove_cvref_t<OutputMdspec>::mapping_type> &&
    (uni20::detail::StorageSpanMapping<typename std::remove_cvref_t<InputMdspecs>::mapping_type> && ...) &&
    ((std::remove_cvref_t<OutputMdspec>::rank() == std::remove_cvref_t<InputMdspecs>::rank()) && ...) &&
    (std::same_as<transform_scalar_t<OutputMdspec>, transform_scalar_t<InputMdspecs>> && ...);

template <class Out, class... In>
concept RawCudaOverwriteBuffers = ArithmeticCudaBuffers<Out, In...> && (is_raw_const_cuda_mdspec<In> && ...);

template <class Out, class... In>
concept AffineArithmeticOperands =
    ArithmeticCudaBuffers<Out, In...> && ElementwiseLayout<Out> && (ElementwiseLayout<In> && ...);

template <class Out, class... In>
concept RawCudaOverwriteMdspecs = AffineArithmeticOperands<Out, In...> && (is_raw_const_cuda_mdspec<In> && ...);

template <class Out, class... In>
concept CoordinateOperands = RawCudaOverwriteBuffers<Out, In...> && CoordinateMatrices<Out, In...> &&
                             supports_elementwise_arithmetic<transform_scalar_t<Out>>;

template <class OutputMdspec, class Value>
concept SupportedFillMdspec = AffineArithmeticOperands<OutputMdspec> &&
                              std::same_as<transform_scalar_t<OutputMdspec>, std::remove_cvref_t<Value>> &&
                              supports_elementwise_arithmetic<transform_scalar_t<OutputMdspec>>;

template <class OutputMdspec, class InputMdspec, class Function>
concept SupportedStatelessUnaryMdspecs =
    AffineArithmeticOperands<OutputMdspec, InputMdspec> && RegisteredStatelessUnary<Function> &&
    supports_elementwise_arithmetic<transform_scalar_t<OutputMdspec>>;

template <class OutputMdspec, class InputMdspec, class Factor>
concept SupportedScaleMdspecs =
    AffineArithmeticOperands<OutputMdspec, InputMdspec> &&
    supports_elementwise_scale<transform_scalar_t<OutputMdspec>, std::remove_cvref_t<Factor>>;

template <class OutputMdspec, class LhsMdspec, class RhsMdspec, class Function>
concept SupportedBinaryMdspecs = AffineArithmeticOperands<OutputMdspec, LhsMdspec, RhsMdspec> &&
                                 CompiledBinaryTransform<Function, transform_scalar_t<OutputMdspec>>;

template <class OutputMdspec, class Factor>
concept SupportedInplaceScaleMdspec =
    AffineArithmeticOperands<OutputMdspec> &&
    supports_elementwise_scale<transform_scalar_t<OutputMdspec>, std::remove_cvref_t<Factor>>;

template <class OutputMdspec, class InputMdspec, class Function>
concept SupportedInplaceStatelessBinaryMdspecs =
    AffineArithmeticOperands<OutputMdspec, InputMdspec> && RegisteredStatelessBinary<Function> &&
    supports_elementwise_arithmetic<transform_scalar_t<OutputMdspec>>;

template <class OutputMdspec, class InputMdspec, class Factor>
concept SupportedAddScaledMdspecs =
    AffineArithmeticOperands<OutputMdspec, InputMdspec> &&
    supports_elementwise_scale<transform_scalar_t<OutputMdspec>, std::remove_cvref_t<Factor>>;

template <class Scalar, std::size_t InputCount, std::size_t MaximumRank,
          class Traversal = LoweredStridedElementwisePlan<InputCount + 1, MaximumRank>>
struct OverwriteTransformPlan
{
    using scalar_type = Scalar;
    static constexpr std::size_t input_count = InputCount;
    static constexpr std::size_t maximum_rank = MaximumRank;

    KernelAttempt attempt = KernelAttempt::unsupported_instance;
    uni20::cuda::CudaBuffer<Scalar>* output_buffer = nullptr;
    std::array<uni20::cuda::CudaBuffer<Scalar> const*, InputCount> input_buffers{};
    std::size_t output_offset = 0;
    std::array<std::size_t, InputCount> input_offsets{};
    Traversal elementwise_plan;
    bool has_work = false;
};

template <class Scalar> using FillPlan = OverwriteTransformPlan<Scalar, 0, elementwise_arithmetic_maximum_rank>;

template <class Scalar>
using UnaryArithmeticPlan = OverwriteTransformPlan<Scalar, 1, elementwise_arithmetic_maximum_rank>;

template <class Scalar, class Factor>
struct ScalePlan : OverwriteTransformPlan<Scalar, 1, elementwise_scale_maximum_rank>
{
    Factor factor{};
};

template <class Scalar>
using BinaryArithmeticPlan = OverwriteTransformPlan<Scalar, 2, elementwise_arithmetic_maximum_rank>;

template <class Scalar, class Factor>
struct InplaceScalePlan : OverwriteTransformPlan<Scalar, 0, elementwise_arithmetic_maximum_rank>
{
    Factor factor{};
};

template <class Scalar>
using InplaceBinaryPlan = OverwriteTransformPlan<Scalar, 1, elementwise_arithmetic_maximum_rank>;

template <class Scalar, class Factor>
struct AddScaledPlan : OverwriteTransformPlan<Scalar, 1, elementwise_arithmetic_maximum_rank>
{
    Factor factor{};
};

template <std::size_t MaximumRank, class OutputMdspec, class... InputMdspecs>
  requires uni20::MutableMdspecLike<OutputMdspec> && (uni20::MdspecLike<InputMdspecs> && ...) &&
           ((std::remove_cvref_t<OutputMdspec>::rank() == std::remove_cvref_t<InputMdspecs>::rank()) && ...) &&
           (ElementwiseLayout<OutputMdspec> && (ElementwiseLayout<InputMdspecs> && ...))
[[nodiscard]] bool try_make_elementwise_transform_plan(
    OutputMdspec const& output, LoweredStridedElementwisePlan<sizeof...(InputMdspecs) + 1, MaximumRank>& plan,
    InputMdspecs const&... inputs)
{
  auto host_plan = make_multi_iteration_plan(std::tuple{output.mapping(), inputs.mapping()...});
  return try_lower_strided_elementwise_plan<MaximumRank>(host_plan, plan);
}

template <class Mdspec> [[nodiscard]] auto required_span_size(Mdspec const& mdspec) -> std::optional<std::size_t>
{
  auto const required = mdspec.mapping().required_span_size();
  if (std::cmp_less(required, 0) || std::cmp_greater(required, std::numeric_limits<std::size_t>::max()))
    return std::nullopt;
  return static_cast<std::size_t>(required);
}

template <class Plan, class OutputMdspec, class... InputMdspecs>
  requires ArithmeticCudaBuffers<OutputMdspec, InputMdspecs...> && (Plan::input_count == sizeof...(InputMdspecs))
[[nodiscard]] auto prepare_overwrite_transform(Plan plan, OutputMdspec& output, InputMdspecs&... inputs)
{
  using output_type = std::remove_cvref_t<OutputMdspec>;

  if constexpr (sizeof...(InputMdspecs) > 0)
  {
    bool extents_match = true;
    auto check_extents = [&](auto const& input) {
      for (std::size_t axis = 0; axis < output_type::rank(); ++axis)
      {
        if (output.extent(axis) != input.extent(axis)) extents_match = false;
      }
    };
    (check_extents(inputs), ...);
    if (!extents_match)
    {
      plan.attempt = KernelAttempt::unsupported_shape;
      return plan;
    }
  }

  if (!output.mapping().is_unique() ||
      !try_make_elementwise_transform_plan<Plan::maximum_rank>(output, plan.elementwise_plan, inputs...))
  {
    plan.attempt = KernelAttempt::unsupported_layout;
    return plan;
  }

  plan.has_work = plan.elementwise_plan.element_count() != 0;
  if (!plan.has_work)
  {
    plan.attempt = KernelAttempt::success;
    return plan;
  }

  auto const output_span_size = required_span_size(output);
  if (!output_span_size)
  {
    plan.attempt = KernelAttempt::unsupported_shape;
    return plan;
  }
  auto output_descriptor = output.data_descriptor();
  plan.output_buffer = std::addressof(output_descriptor.buffer());
  plan.output_offset = output_descriptor.element_offset();
  uni20::detail::validate_cuda_mapping_range(*output_span_size, plan.output_offset, plan.output_buffer->size());

  if constexpr (sizeof...(InputMdspecs) > 0)
  {
    std::size_t input_index = 0;
    auto capture_input = [&](auto& input) {
      auto const input_span_size = required_span_size(input);
      if (!input_span_size) return false;

      auto input_descriptor = input.data_descriptor();
      auto const* input_buffer = std::addressof(input_descriptor.buffer());
      auto const input_offset = input_descriptor.element_offset();
      uni20::detail::validate_cuda_mapping_range(*input_span_size, input_offset, input_buffer->size());

      plan.input_buffers[input_index] = input_buffer;
      plan.input_offsets[input_index] = input_offset;
      ++input_index;
      return true;
    };
    if (!(capture_input(inputs) && ...))
    {
      plan.attempt = KernelAttempt::unsupported_shape;
      return plan;
    }
  }

  for (std::size_t input = 0; input < Plan::input_count; ++input)
  {
    if (plan.output_buffer->device() != plan.input_buffers[input]->device())
    {
      plan.attempt = KernelAttempt::incompatible_devices;
      return plan;
    }
    if (plan.output_buffer == plan.input_buffers[input] && plan.output_offset == plan.input_offsets[input])
    {
      plan.attempt = KernelAttempt::unsupported_instance;
      return plan;
    }
  }

  plan.attempt = KernelAttempt::success;
  return plan;
}

template <class Function, class OutputMdspec, class InputMdspec>
  requires SupportedStatelessUnaryMdspecs<OutputMdspec, InputMdspec, Function>
[[nodiscard]] auto prepare_stateless_unary(OutputMdspec& output, InputMdspec& input)
{
  using scalar_type = transform_scalar_t<OutputMdspec>;
  return prepare_overwrite_transform(UnaryArithmeticPlan<scalar_type>{}, output, input);
}

template <class OutputMdspec, class Value>
  requires SupportedFillMdspec<OutputMdspec, Value>
[[nodiscard]] auto prepare_fill(OutputMdspec& output)
{
  using scalar_type = transform_scalar_t<OutputMdspec>;
  return prepare_overwrite_transform(FillPlan<scalar_type>{}, output);
}

template <class OutputMdspec, class InputMdspec, class Factor>
  requires SupportedScaleMdspecs<OutputMdspec, InputMdspec, Factor>
[[nodiscard]] auto prepare_scale(OutputMdspec& output, InputMdspec& input, Factor factor)
{
  using scalar_type = transform_scalar_t<OutputMdspec>;
  using factor_type = std::remove_cvref_t<Factor>;
  ScalePlan<scalar_type, factor_type> plan;
  plan.factor = std::move(factor);
  return prepare_overwrite_transform(std::move(plan), output, input);
}

template <class OutputMdspec, class Factor>
  requires SupportedInplaceScaleMdspec<OutputMdspec, Factor>
[[nodiscard]] auto prepare_inplace_scale(OutputMdspec& output, Factor factor)
{
  using scalar_type = transform_scalar_t<OutputMdspec>;
  using factor_type = std::remove_cvref_t<Factor>;
  InplaceScalePlan<scalar_type, factor_type> plan;
  plan.factor = std::move(factor);
  return prepare_overwrite_transform(std::move(plan), output);
}

template <class Function, class OutputMdspec, class InputMdspec>
  requires SupportedInplaceStatelessBinaryMdspecs<OutputMdspec, InputMdspec, Function>
[[nodiscard]] auto prepare_inplace_stateless_binary(OutputMdspec& output, InputMdspec& input)
{
  using scalar_type = transform_scalar_t<OutputMdspec>;
  return prepare_overwrite_transform(InplaceBinaryPlan<scalar_type>{}, output, input);
}

template <class OutputMdspec, class InputMdspec, class Factor>
  requires SupportedAddScaledMdspecs<OutputMdspec, InputMdspec, Factor>
[[nodiscard]] auto prepare_add_scaled(OutputMdspec& output, InputMdspec& input, Factor factor)
{
  using scalar_type = transform_scalar_t<OutputMdspec>;
  using factor_type = std::remove_cvref_t<Factor>;
  AddScaledPlan<scalar_type, factor_type> plan;
  plan.factor = std::move(factor);
  return prepare_overwrite_transform(std::move(plan), output, input);
}

template <class Function, class OutputMdspec, class LhsMdspec, class RhsMdspec>
  requires SupportedBinaryMdspecs<OutputMdspec, LhsMdspec, RhsMdspec, Function>
[[nodiscard]] auto prepare_binary(OutputMdspec& output, LhsMdspec& lhs, RhsMdspec& rhs)
{
  using scalar_type = transform_scalar_t<OutputMdspec>;
  return prepare_overwrite_transform(BinaryArithmeticPlan<scalar_type>{}, output, lhs, rhs);
}

// Hold one guard per distinct buffer through submission and completion publication.
template <class Buffer, std::size_t N, class Write, class Read, class Submit>
void with_transform_buffer_access(Buffer& output, std::array<Buffer const*, N> const& inputs, Write write, Read read,
                                  Submit submit)
{
  auto writer = write(output);
  std::array<std::optional<std::invoke_result_t<Read, Buffer const&>>, N> readers;
  using scalar_type = std::remove_pointer_t<decltype(writer.data())>;
  std::array<scalar_type const*, N> bases{};
  for (std::size_t i = 0; i < N; ++i)
  {
    if (inputs[i] == std::addressof(output))
    {
      bases[i] = writer.data();
      continue;
    }
    std::size_t prior = 0;
    while (prior < i && inputs[prior] != inputs[i])
      ++prior;
    if (prior == i)
      bases[i] = readers[i].emplace(read(*inputs[i])).data();
    else
      bases[i] = bases[prior];
  }
  submit(writer, readers, bases);
}

template <class Plan, class Launch>
void execute_overwrite_transform(Plan const& plan, cuda::Stream const& stream, Launch&& launch)
{
  CHECK(kernel_attempt_succeeded(plan.attempt));
  if (!plan.has_work) return;
  CHECK(plan.output_buffer != nullptr);
  for (auto const* input_buffer : plan.input_buffers)
    CHECK(input_buffer != nullptr);

  int const device = plan.output_buffer->device().ordinal();
  CHECK_EQUAL(stream.device(), device);
  uni20::cuda::ScopedDevice guard(device);

  with_transform_buffer_access(
      *plan.output_buffer, plan.input_buffers, [&](auto& buffer) { return buffer.write_synchronized_with(stream); },
      [&](auto const& buffer) { return buffer.read_synchronized_with(stream); },
      [&](auto& writer, auto& readers, auto input_data) {
        for (std::size_t i = 0; i < Plan::input_count; ++i)
          input_data[i] += plan.input_offsets[i];
        std::forward<Launch>(launch)(writer.data() + plan.output_offset, input_data, stream.native_handle(), device);
        uni20::cuda::AccessCompletion completion(stream);
        completion.release(writer);
        for (auto& reader : readers)
          if (reader) completion.release(*reader);
      });
}

template <class Admission, class Plan, class Submit>
auto admit_transform(Admission admission, Plan plan, Submit submit) -> typename Admission::result_type
{
  if (!kernel_attempt_succeeded(plan.attempt) || !plan.has_work) return admission.complete(plan.attempt);
  auto& pool = plan.output_buffer->resources().streams();
  return admission(
      pool, [plan = std::move(plan), submit = std::move(submit)](cuda::Stream const& stream) { submit(plan, stream); });
}

template <class Scalar, RegisteredStatelessUnary Function>
void execute_stateless_unary(UnaryArithmeticPlan<Scalar> const& plan, Function function, cuda::Stream const& lease)
{
  execute_overwrite_transform(plan, lease, [&](Scalar* output, auto const& inputs, cudaStream_t stream, int device) {
    if constexpr (supports_elementwise_arithmetic<Scalar>)
    {
      plan.elementwise_plan.visit([&](auto const& elementwise_plan) {
        enqueue_elementwise_unary(output, inputs[0], function, elementwise_plan, stream, device);
      });
    }
    else
    {
      PANIC("unsupported scalar reached CUDA reference unary arithmetic");
    }
  });
}

template <class Scalar> void execute_fill(FillPlan<Scalar> const& plan, Scalar value, cuda::Stream const& lease)
{
  execute_overwrite_transform(plan, lease, [&](Scalar* output, auto const&, cudaStream_t stream, int device) {
    if constexpr (supports_elementwise_arithmetic<Scalar>)
    {
      plan.elementwise_plan.visit([&](auto const& elementwise_plan) {
        enqueue_elementwise_fill(output, value, elementwise_plan, stream, device);
      });
    }
    else
    {
      PANIC("unsupported scalar reached CUDA reference elementwise fill");
    }
  });
}

template <class Scalar, class Factor>
void execute_scale(ScalePlan<Scalar, Factor> const& plan, cuda::Stream const& lease)
{
  execute_overwrite_transform(plan, lease, [&](Scalar* output, auto const& inputs, cudaStream_t stream, int device) {
    if constexpr (supports_elementwise_scale<Scalar, Factor>)
    {
      plan.elementwise_plan.visit([&](auto const& elementwise_plan) {
        enqueue_elementwise_scale(output, inputs[0], plan.factor, elementwise_plan, stream, device);
      });
    }
    else
    {
      PANIC("unsupported scalar reached CUDA reference elementwise scaling");
    }
  });
}

template <class Scalar, class Function>
  requires CompiledBinaryTransform<Function, Scalar>
void execute_binary(BinaryArithmeticPlan<Scalar> const& plan, Function function, cuda::Stream const& lease)
{
  execute_overwrite_transform(plan, lease, [&](Scalar* output, auto const& inputs, cudaStream_t stream, int device) {
    plan.elementwise_plan.visit([&](auto const& elementwise_plan) {
      enqueue_elementwise_binary(output, inputs[0], inputs[1], function, elementwise_plan, stream, device);
    });
  });
}

template <class Scalar, class Factor>
void execute_inplace_scale(InplaceScalePlan<Scalar, Factor> const& plan, cuda::Stream const& lease)
{
  execute_overwrite_transform(plan, lease, [&](Scalar* output, auto const&, cudaStream_t stream, int device) {
    if constexpr (supports_elementwise_scale<Scalar, Factor>)
    {
      plan.elementwise_plan.visit([&](auto const& elementwise_plan) {
        enqueue_elementwise_inplace_scale(output, plan.factor, elementwise_plan, stream, device);
      });
    }
    else
    {
      PANIC("unsupported scalar reached CUDA reference in-place scaling");
    }
  });
}

template <class Scalar, RegisteredStatelessBinary Function>
void execute_inplace_stateless_binary(InplaceBinaryPlan<Scalar> const& plan, Function function,
                                      cuda::Stream const& lease)
{
  execute_overwrite_transform(plan, lease, [&](Scalar* output, auto const& inputs, cudaStream_t stream, int device) {
    if constexpr (supports_elementwise_arithmetic<Scalar>)
    {
      plan.elementwise_plan.visit([&](auto const& elementwise_plan) {
        enqueue_elementwise_inplace_binary(output, inputs[0], function, elementwise_plan, stream, device);
      });
    }
    else
    {
      PANIC("unsupported scalar reached CUDA reference in-place binary arithmetic");
    }
  });
}

template <class Scalar, class Factor>
void execute_add_scaled(AddScaledPlan<Scalar, Factor> const& plan, cuda::Stream const& lease)
{
  execute_overwrite_transform(plan, lease, [&](Scalar* output, auto const& inputs, cudaStream_t stream, int device) {
    if constexpr (supports_elementwise_scale<Scalar, Factor>)
    {
      plan.elementwise_plan.visit([&](auto const& elementwise_plan) {
        enqueue_elementwise_add_scaled(output, inputs[0], plan.factor, elementwise_plan, stream, device);
      });
    }
    else
    {
      PANIC("unsupported scalar reached CUDA reference add-scaled update");
    }
  });
}

// The host lowers each known input accessor to a conjugation bit before launch.
template <bool ReadsOutput, class Admission, class F, class Out, class... In>
typename Admission::result_type admit_conjugating_transform(Admission admission, F function, Out& out, In&... in)
{
  using S = transform_scalar_t<Out>;
  auto plan = prepare_overwrite_transform(
      OverwriteTransformPlan<S, sizeof...(In), elementwise_arithmetic_maximum_rank>{}, out, in...);
  return admit_transform(admission, std::move(plan), [function](auto const& prepared, cuda::Stream const& lease) {
    constexpr std::array conjugated{is_conjugated_cuda_mdspan<In>...};
    execute_overwrite_transform(prepared, lease, [&](S* dst, auto const& inputs, cudaStream_t stream, int device) {
      prepared.elementwise_plan.visit([&](auto const& payload) {
        enqueue_conjugating_transform<ReadsOutput>(dst, inputs, conjugated, function, payload, stream, device);
      });
    });
  });
}

template <class Admission, class F, class Out, class... In>
typename Admission::result_type admit_coordinate_transform(Admission admission, F function, Out& out, In&... in)
{
  using S = transform_scalar_t<Out>;
  using Plan = OverwriteTransformPlan<S, sizeof...(In), 2, LoweredCoordinatePlan<1 + sizeof...(In)>>;
  auto plan = prepare_overwrite_transform(Plan{}, out, in...);
  return admit_transform(admission, std::move(plan), [function](auto const& prepared, cuda::Stream const& lease) {
    execute_overwrite_transform(prepared, lease, [&](S* dst, auto const& inputs, cudaStream_t stream, int device) {
      prepared.elementwise_plan.visit(
          [&](auto const& payload) { enqueue_coordinate_transform(dst, inputs, function, payload, stream, device); });
    });
  });
}

} // namespace detail::cuda_reference

/// \brief Report CUDA eligibility for a retained-value fill transform.
template <class Value, uni20::MutableMdspecLike OutputMdspec>
consteval auto kernel_accepts_types(CudaReferenceBackend const&, transform_op<constant<Value>> const&, OutputMdspec&)
{
  if constexpr (detail::cuda_reference::SupportedFillMdspec<OutputMdspec, Value>)
    return kernel_types_maybe;
  else
    return kernel_types_no;
}

/// \brief Fill a CUDA mdspec with one retained scalar value.
template <class Admission, class Value, class OutputMdspec>
typename Admission::result_type prepare_kernel(Admission admission, CudaReferenceBackend,
                                               transform_op<constant<Value>> const& operation, OutputMdspec& output)
{
  auto preparation = detail::cuda_reference::prepare_fill<OutputMdspec, Value>(output);
  return detail::cuda_reference::admit_transform(
      admission, std::move(preparation), [function = operation.function](auto const& plan, cuda::Stream const& stream) {
        detail::cuda_reference::execute_fill(plan, function.value, stream);
      });
}

/// \brief Report CUDA eligibility for a registered stateless unary transform.
template <detail::cuda_reference::RegisteredStatelessUnary Function, uni20::MutableMdspecLike OutputMdspec,
          uni20::MdspecLike InputMdspec>
consteval auto kernel_accepts_types(CudaReferenceBackend const&, transform_op<Function> const&, OutputMdspec&,
                                    InputMdspec&)
{
  using namespace detail::cuda_reference;
  if constexpr (SupportedStatelessUnaryMdspecs<OutputMdspec, InputMdspec, Function> ||
                CoordinateOperands<OutputMdspec, InputMdspec>)
    return kernel_types_maybe;
  else
    return kernel_types_no;
}

/// \brief Apply a registered stateless unary transform to CUDA mdspec operands.
template <class Admission, class Function, class OutputMdspec, class InputMdspec>
typename Admission::result_type prepare_kernel(Admission admission, CudaReferenceBackend,
                                               transform_op<Function> const& operation, OutputMdspec& output,
                                               InputMdspec& input)
{
  if constexpr (detail::cuda_reference::is_conjugated_cuda_mdspan<InputMdspec>)
    return detail::cuda_reference::admit_conjugating_transform<false>(admission, operation.function, output, input);
  else if constexpr (detail::cuda_reference::CoordinateMatrices<OutputMdspec, InputMdspec>)
    return detail::cuda_reference::admit_coordinate_transform(admission, operation.function, output, input);
  else
  {
    auto preparation = detail::cuda_reference::prepare_stateless_unary<Function>(output, input);
    return detail::cuda_reference::admit_transform(
        admission, std::move(preparation), [function = operation.function](auto const& plan, cuda::Stream const& stream) {
          detail::cuda_reference::execute_stateless_unary(plan, function, stream);
        });
  }
}

/// \brief Report CUDA eligibility for a registered unary scale transform.
template <class Factor, uni20::MutableMdspecLike OutputMdspec, uni20::MdspecLike InputMdspec>
consteval auto kernel_accepts_types(CudaReferenceBackend const&, transform_op<scale<Factor>> const&, OutputMdspec&,
                                    InputMdspec&)
{
  if constexpr (detail::cuda_reference::SupportedScaleMdspecs<OutputMdspec, InputMdspec, Factor>)
    return kernel_types_maybe;
  else
    return kernel_types_no;
}

/// \brief Apply a registered unary scale transform to CUDA mdspec operands.
template <class Admission, class Factor, class OutputMdspec, class InputMdspec>
typename Admission::result_type prepare_kernel(Admission admission, CudaReferenceBackend,
                                               transform_op<scale<Factor>> const& operation, OutputMdspec& output,
                                               InputMdspec& input)
{
  if (operation.function.factor == Factor{1})
  {
    auto const& src = input.data_descriptor();
    auto const& dst = output.data_descriptor();
    if (src && dst && src.buffer().device() != dst.buffer().device())
      return admission.complete(KernelAttempt::incompatible_devices);
    if (src && dst && std::addressof(src.buffer()) == std::addressof(dst.buffer()) &&
        src.element_offset() == dst.element_offset() && output.mapping().required_span_size() != 0)
      return admission.complete(KernelAttempt::unsupported_instance);
    if constexpr (detail::cuda_reference::SupportedCopyMdspans<OutputMdspec, InputMdspec>)
      return prepare_kernel(admission, CudaReferenceBackend{}, copy_op{}, output, input);
    else
    {
      auto scalar_output = detail::cuda_reference::forward_scalar_mdspec(output);
      auto scalar_input = detail::cuda_reference::forward_scalar_mdspec(input);
      return prepare_kernel(admission, CudaReferenceBackend{}, copy_op{}, scalar_output, scalar_input);
    }
  }
  if constexpr (detail::cuda_reference::is_conjugated_cuda_mdspan<InputMdspec>)
    return detail::cuda_reference::admit_conjugating_transform<false>(admission, scale{operation.function.factor},
                                                                      output, input);
  auto preparation = detail::cuda_reference::prepare_scale(output, input, operation.function.factor);
  return detail::cuda_reference::admit_transform(
      admission, std::move(preparation),
      [](auto const& plan, cuda::Stream const& stream) { detail::cuda_reference::execute_scale(plan, stream); });
}

/// \brief Report CUDA eligibility for a registered binary transform.
template <class Function, uni20::MutableMdspecLike OutputMdspec, uni20::MdspecLike LhsMdspec,
          uni20::MdspecLike RhsMdspec>
consteval auto kernel_accepts_types(CudaReferenceBackend const&, transform_op<Function> const&, OutputMdspec&,
                                    LhsMdspec&, RhsMdspec&)
{
  using namespace detail::cuda_reference;
  if constexpr (SupportedBinaryMdspecs<OutputMdspec, LhsMdspec, RhsMdspec, Function> ||
                (RegisteredStatelessBinary<Function> && CoordinateOperands<OutputMdspec, LhsMdspec, RhsMdspec>))
    return kernel_types_maybe;
  else
    return kernel_types_no;
}

/// \brief Apply a registered binary transform to CUDA mdspec operands.
template <class Admission, class Function, class OutputMdspec, class LhsMdspec, class RhsMdspec>
typename Admission::result_type prepare_kernel(Admission admission, CudaReferenceBackend,
                                               transform_op<Function> const& operation, OutputMdspec& output,
                                               LhsMdspec& lhs, RhsMdspec& rhs)
{
  if constexpr (detail::cuda_reference::is_conjugated_cuda_mdspan<LhsMdspec> ||
                detail::cuda_reference::is_conjugated_cuda_mdspan<RhsMdspec>)
    return detail::cuda_reference::admit_conjugating_transform<false>(admission, operation.function, output, lhs, rhs);
  else if constexpr (detail::cuda_reference::CoordinateMatrices<OutputMdspec, LhsMdspec, RhsMdspec>)
    return detail::cuda_reference::admit_coordinate_transform(admission, operation.function, output, lhs, rhs);
  else
  {
    auto preparation = detail::cuda_reference::prepare_binary<Function>(output, lhs, rhs);
    return detail::cuda_reference::admit_transform(
        admission, std::move(preparation), [function = operation.function](auto const& plan, cuda::Stream const& stream) {
          detail::cuda_reference::execute_binary(plan, function, stream);
        });
  }
}

/// \brief Accept multiply-add on three independently mapped CUDA inputs.
template <class Out, class X, class Y, class Z>
consteval auto kernel_accepts_types(CudaReferenceBackend, transform_op<multiply_add> const&, Out&, X&, Y&, Z&)
{
  using namespace detail::cuda_reference;
  if constexpr (AffineArithmeticOperands<Out, X, Y, Z> && supports_elementwise_arithmetic<transform_scalar_t<Out>>)
    return kernel_types_maybe;
  else
    return kernel_types_no;
}

template <class Admission, class Out, class X, class Y, class Z>
typename Admission::result_type prepare_kernel(Admission admission, CudaReferenceBackend,
                                               transform_op<multiply_add> const&, Out& out, X& x, Y& y, Z& z)
{
  using namespace detail::cuda_reference;
  if constexpr (is_conjugated_cuda_mdspan<X> || is_conjugated_cuda_mdspan<Y> || is_conjugated_cuda_mdspan<Z>)
    return admit_conjugating_transform<false>(admission, multiply_add{}, out, x, y, z);
  using S = transform_scalar_t<Out>;
  auto plan =
      prepare_overwrite_transform(OverwriteTransformPlan<S, 3, elementwise_arithmetic_maximum_rank>{}, out, x, y, z);
  return admit_transform(admission, std::move(plan), [](auto const& prepared, cuda::Stream const& lease) {
    execute_overwrite_transform(prepared, lease, [&](S* dest, auto const& inputs, cudaStream_t stream, int device) {
      prepared.elementwise_plan.visit([&](auto const& strides) {
        enqueue_elementwise_multiply_add(dest, inputs[0], inputs[1], inputs[2], strides, stream, device);
      });
    });
  });
}

/// \brief Report CUDA eligibility for in-place scaling.
template <class Factor, uni20::MutableMdspecLike OutputMdspec>
consteval auto kernel_accepts_types(CudaReferenceBackend const&, transform_inplace_op<scale<Factor>> const&,
                                    OutputMdspec&)
{
  if constexpr (detail::cuda_reference::SupportedInplaceScaleMdspec<OutputMdspec, Factor>)
    return kernel_types_maybe;
  else
    return kernel_types_no;
}

/// \brief Scale a CUDA mdspec in place.
template <class Admission, class Factor, class OutputMdspec>
typename Admission::result_type prepare_kernel(Admission admission, CudaReferenceBackend,
                                               transform_inplace_op<scale<Factor>> const& operation,
                                               OutputMdspec& output)
{
  auto preparation = detail::cuda_reference::prepare_inplace_scale(output, operation.function.factor);
  return detail::cuda_reference::admit_transform(admission, std::move(preparation),
                                                 [](auto const& plan, cuda::Stream const& stream) {
                                                   detail::cuda_reference::execute_inplace_scale(plan, stream);
                                                 });
}

/// \brief Report CUDA eligibility for a registered in-place binary transform.
template <detail::cuda_reference::RegisteredStatelessBinary Function, uni20::MutableMdspecLike OutputMdspec,
          uni20::MdspecLike InputMdspec>
consteval auto kernel_accepts_types(CudaReferenceBackend const&, transform_inplace_op<Function> const&, OutputMdspec&,
                                    InputMdspec&)
{
  if constexpr (detail::cuda_reference::SupportedInplaceStatelessBinaryMdspecs<OutputMdspec, InputMdspec, Function>)
    return kernel_types_maybe;
  else
    return kernel_types_no;
}

/// \brief Apply a registered in-place binary transform to CUDA mdspecs.
template <class Admission, class Function, class OutputMdspec, class InputMdspec>
typename Admission::result_type prepare_kernel(Admission admission, CudaReferenceBackend,
                                               transform_inplace_op<Function> const& operation, OutputMdspec& output,
                                               InputMdspec& input)
{
  if constexpr (detail::cuda_reference::is_conjugated_cuda_mdspan<InputMdspec>)
    return detail::cuda_reference::admit_conjugating_transform<true>(admission, operation.function, output, input);
  auto preparation = detail::cuda_reference::prepare_inplace_stateless_binary<Function>(output, input);
  return detail::cuda_reference::admit_transform(
      admission, std::move(preparation), [function = operation.function](auto const& plan, cuda::Stream const& stream) {
        detail::cuda_reference::execute_inplace_stateless_binary(plan, function, stream);
      });
}

/// \brief Report CUDA eligibility for an in-place add-scaled transform.
template <class Factor, uni20::MutableMdspecLike OutputMdspec, uni20::MdspecLike InputMdspec>
consteval auto kernel_accepts_types(CudaReferenceBackend const&, transform_inplace_op<add_scaled<Factor>> const&,
                                    OutputMdspec&, InputMdspec&)
{
  if constexpr (detail::cuda_reference::SupportedAddScaledMdspecs<OutputMdspec, InputMdspec, Factor>)
    return kernel_types_maybe;
  else
    return kernel_types_no;
}

/// \brief Accumulate a scaled CUDA mdspec into another.
template <class Admission, class Factor, class OutputMdspec, class InputMdspec>
typename Admission::result_type prepare_kernel(Admission admission, CudaReferenceBackend,
                                               transform_inplace_op<add_scaled<Factor>> const& operation,
                                               OutputMdspec& output, InputMdspec& input)
{
  if constexpr (detail::cuda_reference::is_conjugated_cuda_mdspan<InputMdspec>)
    return detail::cuda_reference::admit_conjugating_transform<true>(admission, add_scaled{operation.function.factor},
                                                                     output, input);
  auto preparation = detail::cuda_reference::prepare_add_scaled(output, input, operation.function.factor);
  return detail::cuda_reference::admit_transform(
      admission, std::move(preparation),
      [](auto const& plan, cuda::Stream const& stream) { detail::cuda_reference::execute_add_scaled(plan, stream); });
}

template <class Factor, class Out, class In>
consteval auto kernel_accepts_types(CudaReferenceBackend, transform_inplace_op<axpby<Factor>> const&, Out&, In&)
{
  if constexpr (detail::cuda_reference::SupportedAddScaledMdspecs<Out, In, Factor>)
    return kernel_types_maybe;
  else
    return kernel_types_no;
}

template <class Admission, class Factor, class Out, class In>
typename Admission::result_type prepare_kernel(Admission admission, CudaReferenceBackend backend,
                                               transform_inplace_op<axpby<Factor>> const& op, Out& out, In& in)
{
  auto const [alpha, beta] = op.function;
  if (beta == Factor{}) return prepare_kernel(admission, backend, transform_op{scale{alpha}}, out, in);
  if (beta == Factor{1}) return prepare_kernel(admission, backend, transform_inplace_op{add_scaled{alpha}}, out, in);
  using namespace detail::cuda_reference;
  if constexpr (is_conjugated_cuda_mdspan<In>)
    return admit_conjugating_transform<true>(admission, axpby{alpha, beta}, out, in);
  using S = typename Out::value_type;
  auto plan = prepare_overwrite_transform(InplaceBinaryPlan<S>{}, out, in);
  return admit_transform(
      admission, std::move(plan), [function = axpby{alpha, beta}](auto const& prepared, cuda::Stream const& lease) {
        execute_overwrite_transform(prepared, lease, [&](S* dest, auto const& src, cudaStream_t stream, int device) {
          prepared.elementwise_plan.visit(
              [&](auto const& strides) { enqueue_elementwise_axpby(dest, src[0], function, strides, stream, device); });
        });
      });
}
} // namespace uni20::linalg
