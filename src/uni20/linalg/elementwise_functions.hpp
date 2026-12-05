#pragma once

/**
 * \file elementwise_functions.hpp
 * \ingroup linalg
 * \brief Named backend-neutral function objects for elementwise transforms.
 */

#include <uni20/core/compiler_attributes.hpp>
#include <uni20/core/math.hpp>
#include <uni20/core/scalar_traits.hpp>
#include <uni20/core/types.hpp>

#include <cmath>
#include <concepts>
#include <type_traits>
#include <utility>

namespace uni20::linalg
{

/// \brief Nullary elementwise function that returns one retained value.
/// \tparam Value Stored value type.
template <class Value> struct constant
{
    [[no_unique_address]] Value value;

    [[nodiscard]] UNI20_HOST_DEVICE constexpr auto operator()() const -> Value { return value; }
};

template <class Value> constant(Value) -> constant<std::decay_t<Value>>;

/// \brief Return the additive inverse of one element value.
/// \details The named type permits precompiled backends to register an explicit
///          lowering while the same object remains usable by generic host code.
struct negate
{
    template <class Value>
    [[nodiscard]] UNI20_HOST_DEVICE constexpr auto operator()(Value value) const noexcept(noexcept(-value))
        -> decltype(-value)
    {
      return -value;
    }
};

/// \brief Return the product of one element value with itself.
struct square
{
    template <class Value>
    [[nodiscard]] UNI20_HOST_DEVICE constexpr auto operator()(Value value) const noexcept(noexcept(value * value))
        -> decltype(value * value)
    {
      return value * value;
    }
};

/// \brief Return the multiplicative inverse of one element value.
struct reciprocal
{
    template <class Value>
    [[nodiscard]] UNI20_HOST_DEVICE constexpr auto operator()(Value value) const noexcept(noexcept(Value{1} / value))
        -> decltype(Value{1} / value)
    {
      return Value{1} / value;
    }
};

/// \brief Invert the square root of a positive value above a relative cutoff, returning zero otherwise.
/// \details The ratio avoids underflow from forming reference * tolerance for a tiny spectrum.
template <class R> struct relative_inverse_sqrt
{
    R tolerance;
    [[nodiscard]] UNI20_HOST_DEVICE R operator()(R const& value, R const& reference) const
    {
      if (value > R{0} && reference > R{0} && value / reference > tolerance)
      {
#ifdef __CUDA_ARCH__
        return R{1} / std::sqrt(value);
#else
        return R{1} / math::sqrt(value);
#endif
      }
      if constexpr (has_runtime_precision_v<R>)
        return scalar_like(tolerance, 0);
      else
        return R{0};
    }
};

namespace detail
{
template <class F> concept CoefficientValue = std::is_object_v<F> && std::same_as<F, std::remove_cvref_t<F>>;

template <class Element, class Factor>
concept UnitScaleIsCopy =
    (std::floating_point<Element> || std::same_as<Element, cfloat> || std::same_as<Element, cdouble>) &&
    (std::same_as<Factor, Element> || std::same_as<Factor, make_real_t<Element>>);
} // namespace detail

/// \brief Multiply one element value by a retained scalar factor.
/// \details The factor is part of the operation payload carried through
///          dispatch. Precompiled backends explicitly register supported
///          factor and element-type combinations.
template <detail::CoefficientValue Factor> struct scale
{
    Factor factor;

    template <class Value>
    [[nodiscard]] UNI20_HOST_DEVICE constexpr auto operator()(Value value) const noexcept(noexcept(factor * value))
        -> decltype(factor * value)
    {
      return factor * value;
    }
};

/// \brief Deduce a scaling operation that owns a decayed factor value.
template <class Factor> scale(Factor) -> scale<std::decay_t<Factor>>;

/// \brief Add one retained scalar multiple to an existing element value.
/// \details The first argument is the existing output value and the second is
///          the input value, giving `output + factor * input`.
template <detail::CoefficientValue Factor> struct add_scaled
{
    Factor factor;

    template <class Output, class Input>
    [[nodiscard]] UNI20_HOST_DEVICE constexpr auto operator()(Output output, Input input) const
        noexcept(noexcept(output + factor * input)) -> decltype(output + factor * input)
    {
      return output + factor * input;
    }
};

/// \brief Deduce an add-scaled operation that owns a decayed factor value.
template <class Factor> add_scaled(Factor) -> add_scaled<std::decay_t<Factor>>;

/// \brief Form alpha * input + beta * output in an elementwise update.
/// \details A zero beta in transform_inplace overwrites the destination without reading it.
template <detail::CoefficientValue Factor> struct axpby
{
    Factor alpha;
    Factor beta;

    template <class Output, class Input>
    [[nodiscard]] UNI20_HOST_DEVICE constexpr auto
    operator()(Output output, Input input) const -> decltype(alpha * input + beta * output)
    {
      return alpha * input + beta * output;
    }
};

/// \brief Return the sum of two element values.
struct add
{
    template <class Left, class Right>
    [[nodiscard]] UNI20_HOST_DEVICE constexpr auto operator()(Left left, Right right) const
        noexcept(noexcept(left + right)) -> decltype(left + right)
    {
      return left + right;
    }
};

/// \brief Return the difference of two element values.
struct subtract
{
    template <class Left, class Right>
    [[nodiscard]] UNI20_HOST_DEVICE constexpr auto operator()(Left left, Right right) const
        noexcept(noexcept(left - right)) -> decltype(left - right)
    {
      return left - right;
    }
};

/// \brief Return the product of two element values.
struct multiply
{
    template <class Left, class Right>
    [[nodiscard]] UNI20_HOST_DEVICE constexpr auto operator()(Left left, Right right) const
        noexcept(noexcept(left * right)) -> decltype(left * right)
    {
      return left * right;
    }
};

/// \brief Compute x * y + z elementwise using ordinary scalar multiplication and addition.
struct multiply_add
{
    template <class X, class Y, class Z>
    [[nodiscard]] UNI20_HOST_DEVICE constexpr auto operator()(X x, Y y, Z z) const
        noexcept(noexcept(x * y + z)) -> decltype(x * y + z)
    {
      return x * y + z;
    }
};

/// \brief Return the quotient of two element values.
struct divide
{
    template <class Left, class Right>
    [[nodiscard]] UNI20_HOST_DEVICE constexpr auto operator()(Left left, Right right) const
        noexcept(noexcept(left / right)) -> decltype(left / right)
    {
      return left / right;
    }
};

} // namespace uni20::linalg
