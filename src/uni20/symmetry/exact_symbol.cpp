#include <uni20/symmetry/exact_symbol.hpp>

namespace uni20::detail
{
ExactSymbol::ExactSymbol(std::int64_t value) : sign_((value > 0) - (value < 0))
{
#if UNI20_HAS_MPREAL
  square_ = mpreal(value) * mpreal(value);
#else
  if (value != sign_) throw std::invalid_argument("only sign symbols are available without MPFR");
#endif
}

#if UNI20_HAS_MPREAL
auto ExactSymbol::root(int sign, mpreal square) -> ExactSymbol
{
  if ((sign != 1 && sign != -1) || !square.is_exact() || square < 0)
    throw std::invalid_argument("expected a sign and a nonnegative exact square");
  ExactSymbol result;
  if (square != 0) result.sign_ = sign;
  result.square_ = std::move(square);
  return result;
}
#endif

auto operator*(ExactSymbol const& lhs, ExactSymbol const& rhs) -> ExactSymbol
{
  ExactSymbol result(lhs.sign_ * rhs.sign_);
#if UNI20_HAS_MPREAL
  result.square_ = lhs.square_ * rhs.square_;
#endif
  return result;
}

#if UNI20_HAS_MPREAL
namespace
{
// In the subnormal interval the spacing is fixed. Use the exponent of
// the exact radicand to request only the bits above that spacing. At or
// below half a unit in the last place, ties round to zero.
template <class T> auto native_root(mpreal const& square) -> T
{
  using L = numeric_limits<T>;
  constexpr int spacing = L::min_exponent - L::digits();
  auto const exponent = uni20::ilogb(square);
  if (exponent < 2 * spacing) return square <= uni20::ldexp(mpreal(1), 2 * (spacing - 1)) ? T(0) : L::denorm_min();

  auto p = native_precision<T>();
  if (exponent < 2 * (L::min_exponent - 1)) p = Precision::bits(1 + (exponent - 2 * spacing) / 2);
  return static_cast<T>(uni20::rootn(square, 2, p));
}
} // namespace
#endif

template <SymbolReal T> auto ExactSymbol::at(Precision p) const -> T
{
  require_precision<T>(p);
#if UNI20_HAS_MPREAL
  if (p.is_exact()) throw std::invalid_argument("symbol conversion requires finite precision");
  if (sign_ && square_ != 1)
  {
    // rootn on an exact input rounds the root once. sqrt(x,p) would
    // round the input to p before taking its square root.
    if constexpr (has_runtime_precision_v<T>)
    {
      auto value = uni20::rootn(square_, 2, p);
      return sign_ < 0 ? -value : value;
    }
    else
    {
      auto const value = native_root<T>(square_);
      return sign_ < 0 ? -value : value;
    }
  }
#endif
  return scalar_at_precision<T>(sign_, p);
}

template float ExactSymbol::at<float>(Precision) const;
template double ExactSymbol::at<double>(Precision) const;
template long double ExactSymbol::at<long double>(Precision) const;
#if UNI20_HAS_FLOAT128
template float128 ExactSymbol::at<float128>(Precision) const;
#endif
#if UNI20_HAS_MPREAL
template mpreal ExactSymbol::at<mpreal>(Precision) const;
#endif
} // namespace uni20::detail
