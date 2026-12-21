#include <uni20/symmetry/su2.hpp>
#if UNI20_HAS_MPREAL
#include <uni20/core/mpreal.hpp>

#include <algorithm>
#include <array>

namespace uni20::detail
{
// DLMF 34.4.2 with the phase and dimension factors of the Uni20 associator.
// Codes are twice spins. Four 63-bit codes fit in the wide sum, and every
// factorial argument (including z+1) fits in an unsigned long on LP64.
auto FactorSymbols<symmetry::SU2>::exact_F_code(Code a, Code b, Code c, Code d, Code e, Code f) const -> Symbol
{
  static_assert(sizeof(unsigned long) >= sizeof(Code));
  auto triangle = [](Code x, Code y, Code z) -> Code {
    auto const sum = __uint128_t(x) + y + z;
    if (sum % 2 || sum / 2 < std::max({x, y, z})) throw std::invalid_argument("inadmissible SU(2) triangle");
    return Code(sum / 2);
  };
  std::array const lower{triangle(a, b, e), triangle(a, d, f), triangle(c, b, f), triangle(c, d, e)};
  std::array const upper{Code((__uint128_t(a) + b + c + d) / 2), Code((__uint128_t(b) + e + d + f) / 2),
                         Code((__uint128_t(e) + a + f + c) / 2)};

  mp_integer sum, term, work;
  auto divide_factorial = [&](mpz_ptr n, Code k) {
    mpz_fac_ui(work.value, k);
    mpz_divexact(n, n, work.value);
  };
  for (Code z = std::ranges::max(lower); z <= std::ranges::min(upper); ++z)
  {
    // The seven divisor arguments sum to z. Each term is (z+1) times
    // an integer multinomial, so all intermediate divisions are exact.
    mpz_fac_ui(term.value, z + 1);
    for (auto t : lower)
      divide_factorial(term.value, z - t);
    for (auto t : upper)
      divide_factorial(term.value, t - z);
    if (z % 2)
      mpz_sub(sum.value, sum.value, term.value);
    else
      mpz_add(sum.value, sum.value, term.value);
  }
  if (!mpz_sgn(sum.value)) return Symbol(0);
  auto square = mpreal_access::rational_result([&](mpq_ptr q) {
    auto n = mpq_numref(q), den = mpq_denref(q);
    mpz_mul(n, sum.value, sum.value);
    mpz_mul_ui(n, n, e + 1);
    mpz_mul_ui(n, n, f + 1);
    // Each inverse squared triangle factor is another integer multinomial times t+1.
    auto include_triangle = [&](Code t, Code x, Code y, Code z) {
      mpz_fac_ui(term.value, t + 1);
      for (auto spin : {x, y, z})
        divide_factorial(term.value, t - spin);
      mpz_mul(den, den, term.value);
    };
    include_triangle(lower[0], a, b, e);
    include_triangle(lower[1], a, d, f);
    include_triangle(lower[2], c, b, f);
    include_triangle(lower[3], c, d, e);
  });
  return Symbol::root(upper[0] % 2 ? -mpz_sgn(sum.value) : mpz_sgn(sum.value), std::move(square));
}
} // namespace uni20::detail
#endif
