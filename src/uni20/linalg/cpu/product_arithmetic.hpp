#pragma once

/**
 * \file product_arithmetic.hpp
 * \brief Scalar reads and accumulation shared by CPU dot products.
 */

#include <uni20/core/runtime_precision.hpp>

#if UNI20_HAS_MPREAL
#include <uni20/core/assume_exact.hpp>
#include <uni20/core/mpcomplex.hpp>
#endif

#include <concepts>
#include <type_traits>
#include <utility>

namespace uni20::linalg::cpu::detail
{

// Fixed types use the original scalar expressions, including accessor conversions.
template <class S, bool InPlace = false> struct ProductArithmetic
{
    static S zero() { return S{}; }
    static void finish_dot(S&) {}
    static S read(auto&& value) { return static_cast<S>(std::forward<decltype(value)>(value)); }
    static bool is_unit(S const& value) { return value == S{1}; }

    static void add_product(S& sum, auto&& a, auto&& b)
    {
      sum += read(std::forward<decltype(a)>(a)) * read(std::forward<decltype(b)>(b));
    }
};

template <class S, bool InPlace>
  requires has_runtime_precision_v<S>
class ProductArithmetic<S, InPlace> {
    static constexpr bool fused = InPlace || !is_complex_v<S>;
#if UNI20_HAS_MPREAL
    using Access = std::conditional_t<is_complex_v<S>, uni20::detail::mpcomplex_access, uni20::detail::mpreal_access>;
#endif

  public:
    ProductArithmetic() = default;
    explicit ProductArithmetic(Precision p) : p_(p), term_(p), right_(p) {}

    S zero() const { return S(p_); }

    static void finish_dot(S& sum)
    {
#if UNI20_HAS_MPREAL
      if constexpr (InPlace && is_complex_v<S>) Access::finish_dot(sum);
#endif
    }

    S read(auto&& value) const
    {
      if constexpr (std::same_as<std::remove_cvref_t<decltype(value)>, S>)
        return p_.is_exact() ? S(value) : S(value, p_);
      else
        return this->read(static_cast<S>(std::forward<decltype(value)>(value)));
    }

    // In exact mode, multiplying by an approximate one must still produce
    // an approximation so that an exact output rejects it.
    bool is_unit(S const& value) const { return (!p_.is_exact() || value.is_exact()) && value == S{1}; }

#if UNI20_HAS_MPREAL
    // A row panel can reuse the same right-hand entry for several dots.
    // The reference expires when the next right-hand entry is rounded.
    S const& right_factor(S const& value)
      requires fused
    {
      return value.is_exact() ? value : Access::product_factor(value, right_);
    }
#endif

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
#if UNI20_HAS_MPREAL
        if constexpr (fused)
        {
          if (!a.is_exact() && !b.is_exact())
          {
            return Access::add_product(sum, Access::product_factor(a, term_), Access::product_factor(b, right_));
          }
          // Retain the separate product and sum for rational inputs.
          term_ = uni20::detail::stored_at_precision<S>(a, p_);
          term_ *= uni20::detail::stored_at_precision<S>(b, p_);
          sum += term_;
          return;
        }
#endif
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
        // Materialize proxies before applying the scalar precision rules.
        if constexpr (!std::same_as<std::remove_cvref_t<decltype(a)>, S>)
          return this->add_product(sum, static_cast<S>(std::forward<decltype(a)>(a)), std::forward<decltype(b)>(b));
        else
          return this->add_product(sum, std::forward<decltype(a)>(a), static_cast<S>(std::forward<decltype(b)>(b)));
      }
      sum += term_;
    }

  private:
    Precision p_ = Precision::exact();
    S term_{};
    struct NoScratch
    {
        NoScratch() = default;
        explicit NoScratch(Precision) {}
    };
    [[no_unique_address]] std::conditional_t<fused, S, NoScratch> right_{};
};

} // namespace uni20::linalg::cpu::detail
