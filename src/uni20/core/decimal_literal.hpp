#pragma once

#include "precision.hpp"
#include "types.hpp"
#include <charconv>
#include <cstdlib>
#include <locale.h>
#if defined(__APPLE__)
#include <xlocale.h>
#endif
#include <stdexcept>
#include <string>
#include <string_view>

namespace uni20
{
class decimal_literal;
namespace literals
{
constexpr decimal_literal operator""_mp(char const* text);
}

namespace detail
{
// Some standard libraries report result_out_of_range even for nonzero
// subnormals. Read the original digits in the destination format in that
// case, and for binary128 where from_chars has no portable overload.
template <class R> R parse_literal_range(std::string const& text)
{
  struct decimal_locale
  {
      locale_t value = newlocale(LC_NUMERIC_MASK, "C", nullptr);
      ~decimal_locale()
      {
        if (value) freelocale(value);
      }
  };
  static decimal_locale const locale;
  if (!locale.value) throw std::runtime_error("decimal literal requires the C numeric locale");
  char* end = nullptr;
  R result;
  if constexpr (std::same_as<R, float>)
    result = ::strtof_l(text.c_str(), &end, locale.value);
  else if constexpr (std::same_as<R, double>)
    result = ::strtod_l(text.c_str(), &end, locale.value);
#if UNI20_HAS_FLOAT128 && defined(MPLAPACK_BINARY128_MODE) &&                                                          \
    (MPLAPACK_BINARY128_MODE == MPLAPACK_BINARY128_MODE_FLOAT128)
  else if constexpr (std::same_as<R, float128>)
    result = ::strtof128_l(text.c_str(), &end, locale.value);
#endif
  else
    result = ::strtold_l(text.c_str(), &end, locale.value);
  if (end != text.c_str() + text.size()) throw std::invalid_argument("invalid decimal literal");
  return result;
}

template <class R> R parse_literal(std::string_view digits)
{
  std::string cleaned;
  if (digits.find('\'') != std::string_view::npos)
  {
    for (char c : digits)
      if (c != '\'') cleaned += c;
    digits = cleaned;
  }
  if (digits.empty() || digits.find_first_not_of("0123456789.eE+-") != std::string_view::npos)
    throw std::invalid_argument("_mp requires decimal digits");
#if UNI20_HAS_FLOAT128
  if constexpr (std::same_as<R, float128>)
    return parse_literal_range<R>(std::string(digits));
  else
#endif
  {
    R value;
    auto last = digits.data() + digits.size();
    auto [end, status] = std::from_chars(digits.data(), last, value);
    if (end != last || status == std::errc::invalid_argument) throw std::invalid_argument("invalid decimal literal");
    if (status == std::errc::result_out_of_range) return parse_literal_range<R>(std::string(digits));
    return value;
  }
}
} // namespace detail

/// \brief Exact decimal digits with a sign, rounded only when a destination is chosen.
class decimal_literal {
  public:
#if UNI20_HAS_MPREAL
    /// \brief Materialize the literal with one rounding to the requested precision.
    mpreal at(Precision precision) const;
#endif
    constexpr bool is_exact() const noexcept { return true; }
    constexpr Precision precision() const noexcept { return Precision::exact(); }
    /// \brief Original unsigned spelling, including any digit separators.
    constexpr std::string_view spelling() const noexcept { return spelling_; }
    constexpr bool negative() const noexcept { return negative_; }
    constexpr decimal_literal operator+() const noexcept { return *this; }
    constexpr decimal_literal operator-() const noexcept
    {
      auto result = *this;
      result.negative_ = !negative_;
      return result;
    }

    /// \brief Round directly to a native real format without passing through double.
    template <class R>
      requires(std::same_as<R, float> || std::same_as<R, double> || std::same_as<R, long double>
#if UNI20_HAS_FLOAT128
               || std::same_as<R, float128>
#endif
               )
    explicit operator R() const
    {
      auto value = detail::parse_literal<R>(spelling_);
      return negative_ ? -value : value;
    }

  private:
    friend constexpr decimal_literal literals::operator""_mp(char const* text);
    explicit constexpr decimal_literal(char const* text) : spelling_(text) {}
    std::string_view spelling_;
    bool negative_ = false;
};

namespace literals
{
/// \brief Preserve decimal source digits without conversion through a machine float.
constexpr decimal_literal operator""_mp(char const* text) { return decimal_literal(text); }
} // namespace literals
} // namespace uni20
