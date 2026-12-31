#include "precision_registry.hpp"

#include <array>
#include <functional>

namespace uni20::test
{
TEST(ModifiedBessel, OperationsCanBePassedToInvoke)
{
  static_assert(!std::invocable<decltype(math::bessel_i), int, double, Precision>);
  static_assert(!std::invocable<decltype(math::bessel_i_scaled_sequence), int, double, std::span<double const>>);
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
  R const relative = 64 * C::epsilon();
  for (auto const& x : {one / 4, C::real(4), C::real(200), C::real(10000)})
  {
    SCOPED_TRACE("x=" + format_scalar(x));
    auto tolerance = [&](R const& value, int recurrence_order = 0) {
      if constexpr (!C::runtime)
      {
        // Allow half a subnormal step per rounded term. The recurrence
        // weights the middle term by 2k/x, so the three halves sum to
        // (1 + k/x) steps. The two scalar/sequence terms need one step.
        if (value < numeric_limits<R>::min()) return math::next_up(zero) * (one + C::real(recurrence_order) / x);
      }
      return relative * value;
    };
    values.back() = -one;
    math::bessel_i_scaled_sequence(95, x, values);
    EXPECT_EQ(values.back(), -one);
    for (int k = 1; k < 95; ++k)
    {
      SCOPED_TRACE(k);
      auto expected = values[k + 1] + (C::real(2 * k) / x) * values[k];
      expect_error_at_most(values[k - 1], expected, tolerance(values[k - 1], k));
    }
    for (int k : {0, 1, 8, 20, 31, 63, 64, 95})
    {
      SCOPED_TRACE(k);
      C::expect_precision(values[k]);
      // Scalar calls share the magnitude calculation. The sequence can round differently.
      auto positive = math::bessel_i_scaled(k, x);
      auto signed_value = math::bessel_i_scaled(-k, -x);
      expect_equal(signed_value, k % 2 ? -positive : positive);
      auto expected = k % 2 ? -values[k] : values[k];
      expect_error_at_most(signed_value, expected, tolerance(values[k]));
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

TEST(ModifiedBessel, Binary64SaddleExponent)
{
  // Independent defining series at 85 decimal digits, rounded to binary64.
  constexpr double reference = 3.2932993806434885429191381674011661e-298;
  double actual = math::bessel_i(2089, 1044.5);
  EXPECT_NEAR(actual / reference, 1., 16 * numeric_limits<double>::epsilon());
}

TEST(ModifiedBessel, Binary64MillerScalarAndPrefix)
{
  // Independent 110-decimal-digit values at the exact binary64 input.
  constexpr double x = 8192. / 5;
  double const tolerance = 128 * numeric_limits<double>::epsilon();
  EXPECT_NEAR(math::bessel_i(2048, x) / 1.43955035889224131381420186676677e205, 1., tolerance);
  std::vector<double> out(2050);
  math::bessel_i_scaled_sequence(2049, x, out);
  EXPECT_NEAR(out[1566] / 5.42630606268137145301438800881017e-308, 1., tolerance);
  // In units of the least subnormal these entries are 0.9821 and 0.4119.
  EXPECT_EQ(out[1609], std::numeric_limits<double>::denorm_min());
  EXPECT_EQ(out[1610], 0.);
  EXPECT_EQ(math::bessel_i_scaled(1609, x), out[1609]);
  EXPECT_EQ(math::bessel_i_scaled(1610, x), out[1610]);
}

TEST(ModifiedBessel, HighArgumentScaledSequence)
{
  // For integer k, DLMF 10.32.3 gives the scaled Fourier integral of
  // exp(-2*x*sin(theta/2)^2)*cos(k*theta)/pi. These values use 85-digit
  // quadrature with y=sqrt(x)*theta in [0,32]; the omitted tail is <1e-90.
  std::vector<float> floats(25001);
  math::bessel_i_scaled_sequence(25000, 1e9f, floats);
  for (auto [k, expected] :
       {std::pair{0, 1.2615662611677758068e-5}, {12500, 1.1667580593902325741e-5}, {25000, 9.2298159349293226819e-6}})
    EXPECT_NEAR(floats[k] / expected, 1., 8 * numeric_limits<float>::epsilon()) << k;

  std::vector<double> doubles(80001);
  math::bessel_i_scaled_sequence(80000, 1e10, doubles);
  EXPECT_NEAR(doubles.back() / 2.8969155276096322459e-6, 1., 16 * numeric_limits<double>::epsilon());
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

template <Real R> void check_miller_cutoff(unsigned cutoff, R const& x, bool scaled, unsigned prefix_order)
{
  auto const p = precision_of(x);
  auto const oracle_precision = Precision::bits(p.bit_count() + 256);
  auto widen_input = [&](R const& v) {
    if constexpr (has_runtime_precision_v<R>)
      return assume_exact(v).at(oracle_precision);
    else
      return widen(v).at(oracle_precision);
  };
  auto high = widen_input(x);
  auto scale = math::exp(-high);
  auto epsilon = widen_input(numeric_limits<R>::epsilon(x));
  auto check = [&](unsigned n, R const& actual, bool is_scaled) {
    EXPECT_EQ(precision_of(actual), p);
    auto expected = i_series(n, high);
    if (is_scaled) expected *= scale;
    auto error = math::abs(widen_input(actual) / expected - 1) / epsilon;
    EXPECT_LE(error, 128) << "order=" << n << " bits=" << p.bit_count() << " scaled=" << is_scaled;
  };
  for (auto n : {cutoff - 1, cutoff, cutoff + 1})
    check(n, scaled ? math::bessel_i_scaled(n, x) : math::bessel_i(n, x), scaled);
  std::vector<R> out(cutoff + 2);
  math::bessel_i_scaled_sequence(cutoff + 1, x, out);
  check(prefix_order, out[prefix_order], true);
}

TEST(ModifiedBessel, ThousandBitMillerCutoff)
{
  auto const p = Precision::bits(1000);
  auto log_argument = (1500 * math::log(mpreal(2, Precision::bits(1500)))).at(p);
  for (auto const& x : {mpreal(512, p) / 25, log_argument})
    check_miller_cutoff(8000, x, true, 8000);
}
} // namespace
TEST(ModifiedBessel, ScaledSequenceAtMpfrExponentFloor)
{
  auto p = Precision::bits(128);
  auto x = mpreal(2, p), high = assume_exact(x).at(Precision::bits(256));
  // Two blocks straddle the exponent floor. Their upper endpoint rounds
  // either to zero or to the smallest positive MPFR value.
  for (auto [emin, k] : {std::pair{-20000, 2085}, {-20276, 2109}})
  {
    auto expected = (i_series(k, high) * math::exp(-high)).at(p);
    struct RestoreRange
    {
        mpfr_exp_t saved = mpfr_get_emin();
        mpfr_flags_t flags = mpfr_flags_save();
        ~RestoreRange()
        {
          mpfr_set_emin(saved);
          mpfr_flags_restore(flags, MPFR_FLAGS_ALL);
        }
    } restore;
    ASSERT_EQ(mpfr_set_emin(emin), 0);
    std::vector<mpreal> out(2112);
    math::bessel_i_scaled_sequence(2111, x, out);
    EXPECT_EQ(precision_of(out.back()), p);
    EXPECT_LE(math::abs(out[k] / expected - 1), 16 * numeric_limits<mpreal>::epsilon(p));
    EXPECT_EQ(out.back(), emin == -20000 ? mpreal(0, p) : math::next_up(mpreal(0, p)));
  }
}

UNI20_PRECISION_TEST(NumericalScalar, ModifiedBesselAccuracy)
{
  using C = TypeParam;
  using R = typename C::real_type;
  this->RecordProperty("backend", "scalar_math");
  for (auto [n, argument] : {std::pair{3, 1.0},
                             {7, 35},
                             {2, 200},
                             {31, 10000},
                             {128, 10000},
                             {170, 90},
                             {1500, 720},
                             {2048, 10000},
                             {2100, 2200},
                             {2089, 1044.5},
                             {2100, 4524.3125},
                             {2100, 10},
                             {3000, 94.875},
                             {5000, 500},
                             {10000, 3162.25}})
  {
    auto x = scalar_at_precision<R>(assume_exact(argument), C::precision());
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
      EXPECT_TRUE(relative < widen(C::epsilon()).at(precision_of(high)) * 128)
          << "n=" << n << " x=" << argument << " scaled=" << scaled << " relative error=" << relative;
    }
  }
  // Round each rational in the tested type before evaluating its reference.
  if constexpr (C::kind == PrecisionKind::float32)
    check_miller_cutoff(2048, C::real(4096) / 3, false, 300);
  else if constexpr (C::kind == PrecisionKind::float64)
    check_miller_cutoff(2048, C::real(8192) / 5, false, 1566);
  else if constexpr (C::kind == PrecisionKind::float80)
    check_miller_cutoff(2048, C::real(512) / 25, false, 1900);
  else if constexpr (C::kind == PrecisionKind::float128)
    check_miller_cutoff(2048, C::real(512) / 5, false, 1900);
  else
    check_miller_cutoff(2048, C::real(2048) / 25, true, 2048);

  if constexpr (!C::runtime && C::digits() >= 64)
  {
    // Both orders share an exactly representable x near the saddle root.
    // DLMF 10.41.3 at 140 decimals including U1 and U2 (next term O(n^-3)).
    auto x = scalar_at_precision<R>(6112729121634759755ULL, C::precision());
    for (auto [n, reference] :
         {std::pair{std::numeric_limits<std::int64_t>::min(), "8.05946686887335400996233256453688293615458333283e-11"},
          {std::numeric_limits<std::int64_t>::max(), "2.67497746574908899564432063989170940767879505939e-10"}})
    {
      auto expected = mpreal(reference, Precision::bits(200));
      auto actual = widen(math::bessel_i(n, x)).at(precision_of(expected));
      EXPECT_LE(math::abs(actual / expected - 1), 16 * widen(C::epsilon()).at(precision_of(expected))) << n;
    }
  }
}
#endif
} // namespace uni20::test
