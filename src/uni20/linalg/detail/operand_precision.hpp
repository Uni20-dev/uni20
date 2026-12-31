#pragma once

#include <uni20/linalg/operation_scalar.hpp>
#include <uni20/tensor/precision.hpp>

#include <stdexcept>
#include <string>

namespace uni20::linalg::detail
{
// The tensor defaults or the LU factors have already selected the precision.
// A wider argument can be rounded, but widening cannot recover missing digits.
inline void require_operand_precision(Precision supplied, Precision operation, char const* argument, char const* remedy)
{
  if (!operation.is_exact() && !supplied.is_exact() && supplied.bit_count() < operation.bit_count())
    throw std::invalid_argument(std::string(argument) + " has " + std::to_string(supplied.bit_count()) +
                                " bits but the operation uses " + std::to_string(operation.bit_count()) + " bits. " +
                                remedy);
}

template <class S> void require_coefficient_precision(S const& value, Precision p, char const* argument)
{
  if constexpr (has_runtime_precision_v<S>)
    if (value.initialized())
      require_operand_precision(precision_of(value), p, argument,
                                "Compute the coefficient at the operation precision or pass an explicit precision.");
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
  if (infer)
  {
    require_coefficient_precision(alpha_scalar, p, alpha_name);
    require_coefficient_precision(beta_scalar, p, beta_name);
  }
  return std::pair{std::move(alpha_scalar), std::move(beta_scalar)};
}
} // namespace uni20::linalg::detail
