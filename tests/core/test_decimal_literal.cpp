#include <gtest/gtest.h>
#include <uni20/core/decimal_literal.hpp>
#if UNI20_HAS_MPREAL
#include <uni20/core/mpreal.hpp>
#endif
#include <cmath>
#include <type_traits>

namespace
{
using namespace uni20;
using namespace uni20::literals;

static_assert(!std::is_convertible_v<decimal_literal, double>);
static_assert(std::same_as<decltype(-0.1_mp), decimal_literal>);
static_assert((-0.1_mp).negative() && !(- -0.1_mp).negative());

TEST(DecimalLiteral, RoundsOnceInDestinationFormat)
{
  EXPECT_EQ(static_cast<float>(1.000000059604644775390625_mp), 1.f);
  // Passing through binary64 would round to the midpoint and then to one.
  EXPECT_EQ(static_cast<float>(1.000000059604644775390625000001_mp), std::nextafter(1.f, 2.f));
  EXPECT_EQ(static_cast<double>(-1'234.5e-0'1_mp), -123.45);
  EXPECT_EQ(static_cast<double>(5e-324_mp), std::numeric_limits<double>::denorm_min());
  EXPECT_EQ(static_cast<float>(1e-45_mp), std::numeric_limits<float>::denorm_min());
  EXPECT_TRUE(std::signbit(static_cast<double>(-1e-400_mp)));
  EXPECT_THROW((void)static_cast<double>(0x1_mp), std::invalid_argument);
}

#if UNI20_HAS_MPREAL
template <class R> void check_rounding()
{
  for (
      auto value :
      {0.1_mp, -0.1_mp, 1.000000059604644775390625_mp, 1.000000059604644775390625000001_mp,
       1.00000000000000011102230246251565404236316680908203125_mp,
       1.000000000000000111022302462515654042363166809082031251_mp,
       1.0000000000000000000542101086242752217003726400434970855712890625_mp,
       1.00000000000000000000000000000000009629649721936179265279889712924636592690508241076940976199693977832794189453125_mp,
       1e-45_mp, 5e-324_mp, 4e-4951_mp, 6e-4966_mp})
  {
    SCOPED_TRACE(value.spelling());
    auto const expected = static_cast<R>(mpreal(exact_rational(value)));
    EXPECT_TRUE(static_cast<R>(value) == expected);
  }
}

TEST(DecimalLiteral, MatchesExactRationalAtTiesAndSubnormals)
{
  check_rounding<float>();
  check_rounding<double>();
  check_rounding<long double>();
#if UNI20_HAS_FLOAT128
  check_rounding<float128>();
#endif
  EXPECT_EQ(mpreal(-0.1_mp), mpreal("-1/10", Precision::exact()));
}
#endif
} // namespace
