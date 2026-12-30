#pragma once

#include <uni20/core/runtime_precision.hpp>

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
} // namespace uni20::linalg::detail
