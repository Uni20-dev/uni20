/**
 * \file exact_symbol.hpp
 * \brief Exact real symmetry coefficients.
 */
#pragma once

#include <uni20/core/runtime_precision.hpp>
#if UNI20_HAS_MPREAL
#include <uni20/core/exact_rational.hpp>
#endif

namespace uni20::detail
{
template <class T>
concept SymbolReal = std::same_as<T, float> || std::same_as<T, double> || std::same_as<T, long double>
#if UNI20_HAS_FLOAT128
                     || std::same_as<T, float128>
#endif
#if UNI20_HAS_MPREAL
                     || std::same_as<T, mpreal>
#endif
    ;

/// \brief A sign (including zero) or, with MPFR, a signed square root of an exact rational.
class ExactSymbol {
  public:
    /// \brief Construct an integer coefficient. A build without MPFR admits only 0 and ±1.
    explicit ExactSymbol(std::int64_t value = 0);

    int sign() const { return sign_; }

#if UNI20_HAS_MPREAL
    /// \brief Construct sign times the square root of a nonnegative rational.
    static auto root(int sign, exact_rational square) -> ExactSymbol;
    /// \brief Squared magnitude in lowest terms.
    auto square() const -> exact_rational const& { return square_; }
#endif

    bool operator==(ExactSymbol const&) const = default;
    friend auto operator*(ExactSymbol const& lhs, ExactSymbol const& rhs) -> ExactSymbol;

    /// \brief Round directly to the target binary format, nearest with ties to even.
    template <SymbolReal T> auto at(Precision p = native_precision<T>()) const -> T;

  private:
    int sign_;
#if UNI20_HAS_MPREAL
    exact_rational square_;
#endif
};
} // namespace uni20::detail
