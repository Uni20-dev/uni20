#include <uni20/symmetry/su2.hpp>
#if UNI20_HAS_MPREAL
#include <uni20/core/mpreal.hpp>

#include <algorithm>
#include <array>

namespace uni20::detail
{
// DLMF 34.4.2 with the phase and dimension factors of the Uni20 associator.
// Codes are twice spins.
auto FactorSymbols<symmetry::SU2>::exact_F_code(Code a, Code b, Code c, Code d, Code e, Code f) const -> Symbol
{
  auto triangle = [](Code x, Code y, Code z) -> Code {
    Code const sum = x + y + z;
    // If three 63-bit codes wrap, sum / 2 is below 2^62 and the largest code is above 2^62.
    if (sum % 2 || sum / 2 < std::max({x, y, z})) throw std::invalid_argument("inadmissible SU(2) triangle");
    return sum / 2;
  };
  std::array const lower{triangle(a, b, e), triangle(a, d, f), triangle(c, b, f), triangle(c, d, e)};
  std::array const upper{lower[0] + lower[3] - e, lower[0] + lower[1] - a, lower[0] + lower[2] - b};

  auto fac = [](Code n) { return uni20::factorial(n, Precision::exact()); };
  mpreal sum{0};
  for (Code z = std::ranges::max(lower); z <= std::ranges::min(upper); ++z)
  {
    auto term = fac(z + 1);
    for (auto t : lower)
      term /= fac(z - t);
    for (auto t : upper)
      term /= fac(t - z);
    if (z % 2)
      sum -= term;
    else
      sum += term;
  }
  if (sum == 0) return Symbol(0);

  auto triangle_square = [&](Code t, Code x, Code y, Code z) {
    return fac(t - x) * fac(t - y) * fac(t - z) / fac(t + 1);
  };
  auto square = sum * sum * mpreal(e + 1) * mpreal(f + 1);
  square *= triangle_square(lower[0], a, b, e);
  square *= triangle_square(lower[1], a, d, f);
  square *= triangle_square(lower[2], c, b, f);
  square *= triangle_square(lower[3], c, d, e);
  int const sign = sum < 0 ? -1 : 1;
  return Symbol::root(upper[0] % 2 ? -sign : sign, std::move(square));
}
} // namespace uni20::detail
#endif
