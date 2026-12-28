#pragma once

/**
 * \file product_arithmetic.hpp
 * \brief Scalar reads and accumulation shared by CPU reference products.
 */

#include <uni20/core/runtime_precision.hpp>

#include <concepts>
#include <type_traits>
#include <utility>

namespace uni20::linalg::cpu::detail
{

// Fixed types use the original scalar expressions, including accessor conversions.
template <class S> struct ProductArithmetic
{
    static S zero() { return S{}; }
    static S read(auto&& value) { return static_cast<S>(std::forward<decltype(value)>(value)); }

    static void add_product(S& sum, auto&& a, auto&& b)
    {
      sum += read(std::forward<decltype(a)>(a)) * read(std::forward<decltype(b)>(b));
    }
};

template <class S>
  requires has_runtime_precision_v<S>
class ProductArithmetic<S> {
  public:
    ProductArithmetic() = default;
    explicit ProductArithmetic(Precision p) : p_(p), term_(p) {}

    S zero() const { return S(p_); }

    S read(auto&& value) const
    {
      if constexpr (std::same_as<std::remove_cvref_t<decltype(value)>, S>)
        return p_.is_exact() ? S(value) : S(value, p_);
      else
        return this->read(static_cast<S>(std::forward<decltype(value)>(value)));
    }

    void add_product(S& sum, auto&& a, auto&& b)
    {
      if (p_.is_exact())
      {
        sum += static_cast<S>(std::forward<decltype(a)>(a)) * static_cast<S>(std::forward<decltype(b)>(b));
        return;
      }

      // Reuse one finite product and the accumulator when both elements
      // already have the working precision. Round before multiplying.
      if constexpr (std::same_as<std::remove_cvref_t<decltype(a)>, S> &&
                    std::same_as<std::remove_cvref_t<decltype(b)>, S>)
      {
        if (a.precision() == p_)
          term_ = a;
        else
          term_ = a.at(p_);
        if (b.precision() == p_)
          term_ *= b;
        else
          term_ *= b.at(p_);
      }
      else
      {
        term_ = this->read(std::forward<decltype(a)>(a));
        term_ *= this->read(std::forward<decltype(b)>(b));
      }
      sum += term_;
    }

  private:
    Precision p_ = Precision::exact();
    S term_{};
};

} // namespace uni20::linalg::cpu::detail
