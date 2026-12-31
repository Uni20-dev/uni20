#pragma once

#include "scalar_assertions.hpp"
#include "scalar_precision_context.hpp"

#include <gtest/gtest.h>
#include <uni20/core/math.hpp>
#include <uni20/core/scalar_io.hpp>
#include <uni20/tensor/tensor.hpp>

#include <string>
#include <type_traits>

namespace uni20::test
{
template <class R, bool IsComplex, int Bits = 0> struct PrecisionContext : ScalarPrecisionContext<R, IsComplex, Bits>
{
    using Context = ScalarPrecisionContext<R, IsComplex, Bits>;

    static auto matrix(index_type rows, index_type cols)
    {
      return DenseMatrix<typename Context::scalar_type>(rows, cols, Context::precision());
    }
};

enum class PrecisionKind
{
  float32,
  float64,
  float80,
  float128,
  mp128,
  mp256
};

template <PrecisionKind Kind, bool IsComplex> struct CaseInfo
{
    static constexpr PrecisionKind kind = Kind;
    // Explicit expected coverage, not inferred from the production concepts:
    // accidentally removing a supported scalar must fail compilation/testing.
    static constexpr bool projected_lapack = Kind == PrecisionKind::float32 || Kind == PrecisionKind::float64 ||
                                             (Kind == PrecisionKind::float128 && UNI20_HAS_MPLAPACK_FLOAT128);
    // Hermitian Lanczos uses a real projection even for complex vectors.
    static constexpr bool tridiagonal_eigen = projected_lapack ||
        (Kind == PrecisionKind::float80 && UNI20_HAS_MPLAPACK_FLOAT80) ||
        ((Kind == PrecisionKind::mp128 || Kind == PrecisionKind::mp256) && UNI20_HAS_MPLAPACK_MPREAL);
    // GEMM/solve provider coverage can grow independently of projected solvers.
    static constexpr bool binary80_provider = Kind == PrecisionKind::float80;

    static std::string name()
    {
      char const* names[] = {"Float32", "Float64", "Float80", "Float128", "Mp128", "Mp256"};
      return std::string(IsComplex ? "Complex" : "Real") + names[static_cast<int>(Kind)];
    }
};

// Keep unavailable cases in the coverage registry. They appear in the report,
// while only configured, applicable probes become executable tests.
template <PrecisionKind Kind, bool IsComplex> struct PrecisionCase : CaseInfo<Kind, IsComplex>
{
    static constexpr bool available = false;
};

#define UNI20_TEST_PRECISION_CASE(kind, real, bits)                                                                    \
  template <bool C>                                                                                                    \
  struct PrecisionCase<PrecisionKind::kind, C> : CaseInfo<PrecisionKind::kind, C>, PrecisionContext<real, C, bits>     \
  {}

UNI20_TEST_PRECISION_CASE(float32, float, 0);
UNI20_TEST_PRECISION_CASE(float64, double, 0);
#if UNI20_HAS_FLOAT80
UNI20_TEST_PRECISION_CASE(float80, uni20::float80, 0);
#endif
#if UNI20_HAS_FLOAT128
#if !defined(MPLAPACK_BINARY128_MODE) || MPLAPACK_BINARY128_MODE != MPLAPACK_BINARY128_MODE_LDBL
UNI20_TEST_PRECISION_CASE(float128, uni20::float128, 0);
#endif
#endif
#if UNI20_HAS_MPREAL
template <PrecisionKind K>
  requires(K == PrecisionKind::mp128 || K == PrecisionKind::mp256)
struct PrecisionCase<K, false> : CaseInfo<K, false>,
                                 PrecisionContext<mpreal, false, K == PrecisionKind::mp128 ? 128 : 256>
{};
#if UNI20_HAS_MPREAL
template <PrecisionKind K>
  requires(K == PrecisionKind::mp128 || K == PrecisionKind::mp256)
struct PrecisionCase<K, true> : CaseInfo<K, true>, PrecisionContext<mpreal, true, K == PrecisionKind::mp128 ? 128 : 256>
{};
#endif
#endif
#undef UNI20_TEST_PRECISION_CASE

using PrecisionCases =
    testing::Types<PrecisionCase<PrecisionKind::float32, false>, PrecisionCase<PrecisionKind::float32, true>,
                   PrecisionCase<PrecisionKind::float64, false>, PrecisionCase<PrecisionKind::float64, true>,
                   PrecisionCase<PrecisionKind::float80, false>, PrecisionCase<PrecisionKind::float80, true>,
                   PrecisionCase<PrecisionKind::float128, false>, PrecisionCase<PrecisionKind::float128, true>,
                   PrecisionCase<PrecisionKind::mp128, false>, PrecisionCase<PrecisionKind::mp128, true>,
                   PrecisionCase<PrecisionKind::mp256, false>, PrecisionCase<PrecisionKind::mp256, true>>;

template <class C> class PrecisionTest : public testing::Test {
  protected:
    void SetUp() override
    {
      this->RecordProperty("scalar", C::name());
      if constexpr (C::available) this->RecordProperty("bits", C::digits());
    }
};

#if UNI20_HAS_MPREAL
// Measure the error of a lower precision in the oracle's arithmetic.
template <class S> S round_trip(S const& reference, Precision lower)
{
  return assume_exact(reference.at(lower)).at(precision_of(reference));
}

// Transfer the native binary value exactly into a wider independent oracle.
// Decimal round trips and casts through double would contaminate the oracle.
template <class R> mpreal widen(R value)
{
  auto p = Precision::bits(512);
  if constexpr (std::same_as<R, mpreal>)
    return assume_exact(value).at(p);
  else
  {
    // The significand reconstruction below handles finite nonzero values.
    // Preserve signs/classes explicitly: fraction < 0 cannot detect -0.
    if (value == 0) return mpreal(math::signbit(value) ? "-0" : "0", p);
    if (math::isnan(value)) return mpreal("nan", p);
    if (math::isinf(value)) return mpreal(math::signbit(value) ? "-inf" : "inf", p);
    int exponent = 0;
    using std::frexp;
    R fraction = frexp(value, &exponent);
    bool const negative = fraction < R(0);
    if (negative) fraction = -fraction;
    mpreal significand(0, p);
    for (int bit = 0; bit < numeric_limits<R>::digits(); ++bit)
    {
      fraction *= R(2);
      significand *= 2;
      if (fraction >= R(1))
      {
        significand += 1;
        fraction -= R(1);
      }
    }
    auto result = significand * pow(mpreal(2, p), mpreal(exponent - numeric_limits<R>::digits(), p));
    return negative ? -result : result;
  }
}

template <class C> void expect_rational_accuracy(typename C::real_type component, int numerator, int denominator)
{
  auto check = Precision::bits(512);
  int const bits = C::digits();
  int const previous_bits = bits <= 24    ? 12
                            : bits <= 53  ? 24
                            : bits <= 64  ? 53
                            : bits <= 113 ? 64
                            : bits <= 128 ? 113
                                          : 128;
  auto lower = Precision::bits(previous_bits);
  mpreal const reference = mpreal(numerator, check) / mpreal(denominator, check);
  mpreal const low = mpreal(numerator, lower) / mpreal(denominator, lower);
  auto const error = abs(widen(component) - reference);
  auto const low_error = abs(assume_exact(low).at(check) - reference);
  EXPECT_GT(error, 0); // These non-dyadic references are not exactly representable.
  EXPECT_LE(error, widen(C::epsilon()));
  EXPECT_LT(error * 16, low_error);
}
#endif
} // namespace uni20::test
