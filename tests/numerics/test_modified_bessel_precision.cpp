#include "precision_registry.hpp"

#include <array>
#include <functional>

namespace uni20::test
{
TEST(ModifiedBessel, OperationsCanBePassedToInvoke)
{
  EXPECT_EQ(std::invoke(math::bessel_i, 0, 0.), 1.);
  EXPECT_EQ(std::invoke(math::bessel_i_scaled, 0, 0.), 1.);
  std::array<double, 3> values{-1., -1., -1.};
  std::invoke(math::bessel_i_scaled_sequence, 1, 0., values);
  EXPECT_EQ(values, (std::array{1., 0., -1.}));
}

UNI20_PRECISION_TEST(NumericalScalar, ModifiedBesselIdentities)
{
  using C = TypeParam;
  using R = typename C::real_type;
  this->RecordProperty("backend", "scalar_math");
  auto one = C::real(1), zero = C::real(0);
  EXPECT_EQ(math::bessel_i(0, zero), one);
  EXPECT_EQ(math::bessel_i_scaled(2, -zero), zero);
  EXPECT_TRUE(math::signbit(math::bessel_i(3, -zero)));
  EXPECT_EQ(math::bessel_i(std::numeric_limits<std::int64_t>::min(), zero), zero);
  EXPECT_THROW(math::bessel_i(std::uint64_t(-1), one), std::out_of_range);
  auto nan = math::sqrt(-one), inf = one / zero;
  EXPECT_TRUE(math::isnan(math::bessel_i_scaled(1, nan)));
  EXPECT_EQ(math::bessel_i(3, -inf), -inf);
  EXPECT_TRUE(math::signbit(math::bessel_i_scaled(3, -inf)));
  std::array<R, 97> values;
  EXPECT_THROW(math::bessel_i_scaled_sequence(97, one, values), std::invalid_argument);
  EXPECT_THROW(math::bessel_i_scaled_sequence(-1, one, values), std::invalid_argument);
  for (auto const& x : {one / 4, C::real(4), C::real(200), C::real(10000)})
  {
    values.back() = -one;
    math::bessel_i_scaled_sequence(95, x, values);
    EXPECT_EQ(values.back(), -one);
    for (int k = 1; k < 63; ++k)
    {
      auto expected = values[k + 1] + (C::real(2 * k) / x) * values[k];
      expect_error_at_most(values[k - 1], expected, 64 * C::epsilon() * values[0]);
    }
    for (int k : {0, 1, 8, 31})
    {
      C::expect_precision(values[k]);
      auto signed_value = math::bessel_i_scaled(-k, -x);
      auto expected = k % 2 ? -values[k] : values[k];
      expect_error_at_most(signed_value, expected, 64 * C::epsilon() * values[0]);
    }
    if (x <= 4)
    {
      auto sum = values[0];
      for (int k = 1; k <= 95; ++k)
        sum += 2 * values[k];
      expect_error_at_most(sum, one, 32 * C::epsilon());
    }
  }
}

TEST(ModifiedBessel, ExtremeBinary32ArgumentAndOrder)
{
  // 4*n*n exceeds FLT_MAX. The fixed-order expansion uses the coefficient divided by x.
  float x = numeric_limits<float>::max();
  auto n = std::numeric_limits<std::int64_t>::min();
  float actual = math::bessel_i_scaled(n, x);
  double reference = math::bessel_i_scaled(n, static_cast<double>(x));
  EXPECT_NEAR(actual / reference, 1., 8 * numeric_limits<float>::epsilon());
}

TEST(ModifiedBessel, KeepsIntegerOrderBitsAtLargeOrderTransition)
{
  // z=x/n is next to the zero of the uniform exponent. Reference values
  // use 110-decimal arithmetic; the first Debye correction is below 1e-19.
  auto n = std::int64_t{1} << 62;
  double a = math::bessel_i(n, 0x1.53531aff7ce6dp+61);
  double b = math::bessel_i(n + 1, 0x1.53531aff7ce6dp+61);
  EXPECT_NEAR(a / 4.5985242470793411e-40, 1., 1e-13);
  EXPECT_NEAR(b / 1.3854940570375291e-40, 1., 1e-13);
}

#if UNI20_HAS_MPREAL
TEST(ModifiedBessel, ExactAndExplicitPrecision)
{
  auto p = Precision::bits(137);
  mpreal exact(1), zero(0);
  EXPECT_TRUE(math::bessel_i(0, zero).is_exact());
  EXPECT_THROW(math::bessel_i(2, exact), std::logic_error);
  EXPECT_THROW(math::bessel_i_scaled(2, exact, Precision::exact()), std::logic_error);
  EXPECT_EQ(std::invoke(math::bessel_i, 3, exact, p), math::bessel_i(3, exact.at(p)));
  EXPECT_EQ(std::invoke(math::bessel_i_scaled, 3, exact, p), math::bessel_i_scaled(3, exact.at(p)));
  std::array<mpreal, 4> sequence;
  std::invoke(math::bessel_i_scaled_sequence, 3, exact, sequence, p);
  EXPECT_EQ(sequence[3].precision(), p);
  EXPECT_LE(math::abs(sequence[3] - math::bessel_i_scaled(3, exact, p)), numeric_limits<mpreal>::epsilon(p));
}

namespace
{
// Independent positive defining series. MPFR's exponent range contains the
// intermediate e^10000, and extra significand bits absorb summation roundoff.
mpreal i_series(unsigned n, mpreal const& x)
{
  auto p = precision_of(x);
  auto half = x / 2;
  auto term = mpreal(1, p);
  for (unsigned k = 1; k <= n; ++k)
    term *= half / k;
  auto sum = term;
  for (unsigned j = 1;; ++j)
  {
    term *= (half * half) / (mpreal(j, p) * (n + j));
    auto next = sum + term;
    if (next == sum) return sum;
    sum = std::move(next);
  }
}
} // namespace
UNI20_PRECISION_TEST(NumericalScalar, ModifiedBesselAccuracy)
{
  using C = TypeParam;
  using R = typename C::real_type;
  this->RecordProperty("backend", "scalar_math");
  for (auto [n, argument] : {std::pair{3, 1},
                             {7, 35},
                             {2, 200},
                             {31, 10000},
                             {128, 10000},
                             {170, 90},
                             {1500, 720},
                             {2048, 10000},
                             {2100, 2200}})
  {
    auto x = C::real(argument);
    auto high = widen(x).at(Precision::bits(C::digits() + 128));
    auto reference = i_series(n, high);
    for (bool scaled : {false, true})
    {
      auto expected = scaled ? reference * math::exp(-high) : reference;
      auto actual = scaled ? math::bessel_i_scaled(n, x) : math::bessel_i(n, x);
      C::expect_precision(actual);
      if constexpr (!C::runtime)
      {
        if (expected > widen(numeric_limits<R>::max()))
        {
          EXPECT_TRUE(math::isinf(actual));
          continue;
        }
        if (expected < widen(numeric_limits<R>::min()))
        {
          EXPECT_LE(widen(actual), widen(numeric_limits<R>::min()));
          continue;
        }
      }
      auto relative = math::abs(widen(actual).at(precision_of(high)) / expected - 1);
      EXPECT_TRUE(relative < widen(C::epsilon()).at(precision_of(high)) * (n > 2048 ? 8192 : 128))
          << "n=" << n << " x=" << argument << " scaled=" << scaled << " relative error=" << relative;
    }
  }
}
#endif
} // namespace uni20::test
