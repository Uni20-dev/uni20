#pragma once

/**
 * \file operation_scalar.hpp
 * \ingroup linalg
 * \brief Numeric coefficient sources shared by synchronous and asynchronous operations.
 */

#include <uni20/core/operation_value.hpp>
#if UNI20_HAS_MPREAL
#include <uni20/core/exact_rational.hpp>
#endif

#include <concepts>

namespace uni20::linalg
{
/// \brief Numeric argument that an operation can convert to its scalar type.
/// \details Runtime-precision scalars also accept explicit construction from
///          exact numeric sources, but not from precision or storage tags.
template <class Value, class Scalar>
concept OperationScalar =
    std::convertible_to<Value, Scalar>
#if UNI20_HAS_MPREAL
    || (has_runtime_precision_v<Scalar> && ExactRationalSource<Value> && std::constructible_from<Scalar, Value>)
#endif
    ;

/// \brief Coefficient for a product that resolves marked inputs at its operation precision.
template <class Value, class S>
concept ProductScalar =
    uni20::detail::use_integer_or_mp_literal_or_assume_exact_or_destination_type<Value, S> &&
    (OperationScalar<Value, S> ||
     (uni20::detail::FixedFloating<S> && (std::same_as<std::remove_cvref_t<Value>, decimal_literal>
#if UNI20_HAS_MPREAL
                                          || ExactRationalSource<Value>
#endif
                                          || (RealOrComplex<Value> && uni20::detail::ScalarCastableTo<Value, S>))) ||
     (AssumedExactScalar<Value> && requires(Value const& v, Precision p) { scalar_at_precision<S>(v, p); }));
} // namespace uni20::linalg
