#pragma once

#include <gtest/gtest.h>
#include <uni20/core/math.hpp>

namespace uni20::test
{
template <class R, bool C> struct TestScalar
{
    using type = R;
};
template <class R> struct TestScalar<R, true>
{
    using type = uni20::complex<R>;
};
// A case is a test context, not a new production scalar type. In particular,
// both MPFR cases instantiate exactly the same runtime-precision algorithms.
template <class R, bool IsComplex, int Bits = 0> struct ScalarPrecisionContext
{
    using real_type = R;
    using scalar_type = typename TestScalar<R, IsComplex>::type;
    static constexpr bool available = true;
    static constexpr bool is_complex = IsComplex;
    static constexpr bool runtime = Bits != 0;

    static constexpr Precision precision() { return Precision::bits(digits()); }

    static R real(int n) { return scalar_at_precision<R>(n, precision()); }

    static constexpr int digits()
    {
      if constexpr (runtime)
        return Bits;
      else
        return numeric_limits<R>::digits();
    }

    static R epsilon() { return numeric_limits<R>::epsilon(real(1)); }

    static R power_of_two(int exponent)
    {
      R value = real(1);
      if (exponent == 0) return value;
      R const two = real(2);
      // Multiplication/division by two is exact in these modest test ranges.
      for (int i = 0; i < exponent; ++i)
        value *= two;
      for (int i = 0; i > exponent; --i)
        value /= two;
      return value;
    }

    // Leave enough guard bits for small dense algorithms, but exercise bits
    // beyond the immediately preceding scalar in the certification ladder.
    static R gap() { return power_of_two(8 - digits()); }

    static scalar_type scalar(R re, R im)
    {
      if constexpr (IsComplex)
        return scalar_type(re, im);
      else
        return re;
    }
    static scalar_type scalar(int re, int im = 0) { return scalar(real(re), real(im)); }

    template <class T> static void expect_precision(T const& value)
    {
#if UNI20_HAS_MPREAL
      if constexpr (runtime)
      {
        EXPECT_FALSE(value.is_exact());
        EXPECT_EQ(value.precision(), Precision::bits(Bits));
      }
#endif
    }
};
} // namespace uni20::test
