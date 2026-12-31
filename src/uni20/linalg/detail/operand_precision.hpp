#pragma once

#include <uni20/linalg/operation_scalar.hpp>
#include <uni20/linalg/precision.hpp>
#include <uni20/tensor/output.hpp>
#include <uni20/tensor/precision.hpp>

namespace uni20::linalg::detail
{
template <class S> void require_coefficient_precision(S const& value, Precision p, char const* argument)
{
  if constexpr (has_runtime_precision_v<S>)
    if (value.initialized()) uni20::detail::require_rounding(value, p, argument);
}

// Keep the mark until the other operands have selected the precision.
// Fixed destinations already know their precision at compile time.
template <class S, class V> auto product_argument(V const& value)
{
  if constexpr (!AssumedExactScalar<V>)
    return uni20::detail::operation_value<S>(value);
  else if constexpr (has_runtime_precision_v<S>)
    return value;
  else
    return scalar_at_precision<S>(value, native_precision<S>());
}

template <class S, class V> S product_coefficient(V const& value, Precision p)
{
  if constexpr (AssumedExactScalar<V>)
    return scalar_at_precision<S>(value, p);
  else
    return uni20::detail::operation_value<S>(value);
}

// Test beta before rounding. Its stored value decides whether the old
// output participates, and that output can supply the only finite default.
template <class Out, class Alpha, class Beta>
auto product_coefficients(Out const& output, Alpha const& alpha, Beta const& beta, Precision& p, bool infer,
                          char const* alpha_name, char const* beta_name)
{
  using S = tensor_element_t<Out>;
  auto beta_scalar = [&] {
    if constexpr (AssumedExactScalar<Beta> && has_runtime_precision_v<S>)
    {
      if (infer && beta.value() != typename Beta::assumed_scalar_type{}) p = common_precision(p, precision_of(output));
      return scalar_at_precision<S>(beta, p);
    }
    else
    {
      auto value = product_argument<S>(beta);
      if (infer && value != S{}) p = common_precision(p, precision_of(output));
      return value;
    }
  }();
  auto alpha_scalar = product_coefficient<S>(alpha, p);
  require_coefficient_precision(alpha_scalar, p, alpha_name);
  require_coefficient_precision(beta_scalar, p, beta_name);
  if constexpr (has_runtime_precision_v<S>)
    if (!infer && beta_scalar != S{}) uni20::detail::require_tensor_precision(output, p, "output");
  return std::pair{std::move(alpha_scalar), std::move(beta_scalar)};
}

template <class Output, class Input>
concept MatrixProductInput =
    uni20::detail::TensorPrecisionFor<Input, Output> &&
    (std::same_as<tensor_element_t<Output>, tensor_element_t<Input>> ||
     (uni20::detail::FixedFloating<tensor_element_t<Output>> && !has_runtime_precision_v<tensor_element_t<Input>> &&
      uni20::detail::ScalarCastableTo<tensor_element_t<Input>, tensor_element_t<Output>>));

template <class Output, class A, class B>
concept CompatibleMatrixProductTensors = MatrixProductInput<Output, A> && MatrixProductInput<Output, B>;

template <class S, class A, class B>
Precision product_precision(A const& a, B const& b, std::optional<Precision> requested)
{
  if (requested) return *requested;
  if constexpr (has_runtime_precision_v<S>)
    return common_default_precision(a, b);
  else
    return native_precision<S>();
}
template <class Op, class Selector, class Out, class Alpha, class A, class B, class Beta>
void update_product(Selector&& selector, Op op, Out& output, Alpha const& alpha, A const& lhs, B const& rhs,
                    Beta const& beta, std::optional<Precision> requested, char const* alpha_name, char const* beta_name)
{
  using scalar_type = tensor_element_t<Out>;
  auto output_span = uni20::mdspec_of(output);
  auto p = detail::product_precision<scalar_type>(lhs, rhs, requested);
  if (requested)
  {
    uni20::detail::require_tensor_precision(lhs, p, "left operand");
    uni20::detail::require_tensor_precision(rhs, p, "right operand");
  }
  auto [alpha_scalar, beta_scalar] =
      detail::product_coefficients(output, alpha, beta, p, !requested, alpha_name, beta_name);
  auto lhs_span = uni20::detail::operand_at_precision(lhs, p);
  auto rhs_span = uni20::detail::operand_at_precision(rhs, p);
  uni20::detail::declare_output_precision(
      output, p, beta_scalar == scalar_type{} ? uni20::OutputValues::Overwritten : uni20::OutputValues::Read);
  detail::dispatch_at_precision<scalar_type>(std::forward<Selector>(selector), op, p, output_span, alpha_scalar,
                                             lhs_span, rhs_span, beta_scalar);
}
} // namespace uni20::linalg::detail
