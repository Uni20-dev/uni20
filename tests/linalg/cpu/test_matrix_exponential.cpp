#include <gtest/gtest.h>

#include "../../numerics/matrix_exponential_cases.hpp"

#include <uni20/core/math_constants.hpp>
#include <uni20/core/scalar_concepts.hpp>
#include <uni20/linalg/backends/cpu/matrix_exponential.hpp>
#include <uni20/tensor/transform.hpp>

#include <algorithm>
#include <cmath>
#include <complex>
#include <type_traits>

namespace
{

namespace cpu_linalg = uni20::linalg::backends::cpu;

template <typename Scalar> using DenseMatrix = uni20::DenseMatrix<Scalar>;

template <class Scalar> using Case = uni20::test::PrecisionContext<uni20::make_real_t<Scalar>, uni20::Complex<Scalar>>;

template <class Scalar>
void ExpectMatrixNear(DenseMatrix<Scalar> const& actual, DenseMatrix<Scalar> const& expected, int epsilons = 16)
{
  using C = Case<Scalar>;
  ASSERT_EQ(actual.rows(), expected.rows());
  ASSERT_EQ(actual.cols(), expected.cols());
  auto const tolerance = C::real(epsilons) * C::epsilon();
  for (uni20::index_type i = 0; i < actual.rows(); ++i)
  {
    for (uni20::index_type j = 0; j < actual.cols(); ++j)
    {
      SCOPED_TRACE(::testing::Message() << "entry (" << i << ", " << j << ")");
      auto const magnitude = std::max(C::real(1), uni20::math::abs(expected[i, j]));
      uni20::test::expect_error_at_most(actual[i, j], expected[i, j], tolerance * magnitude);
    }
  }
}

template <typename Scalar> void ExpectFiniteBounded(Scalar const& value, uni20::make_real_t<Scalar> bound)
{
  EXPECT_TRUE(uni20::isfinite(value)) << "value=" << value;
  EXPECT_LT(uni20::math::abs(value), bound) << "value=" << value;
}

template <typename Scalar> DenseMatrix<Scalar> MakeIdentity(std::size_t order)
{
  using Real = uni20::make_real_t<Scalar>;
  DenseMatrix<Scalar> identity(order, order);
  for (std::size_t i = 0; i < order; ++i)
  {
    for (std::size_t j = 0; j < order; ++j)
    {
      identity[i, j] = (i == j) ? Scalar(Real{1}) : Scalar();
    }
  }
  return identity;
}

template <typename Scalar> DenseMatrix<Scalar> MakeZeroMatrix(std::size_t order)
{
  DenseMatrix<Scalar> result(order, order);
  uni20::fill(result, Scalar{});
  return result;
}

template <typename Scalar> Scalar MakeScalarValue()
{
  using Real = uni20::make_real_t<Scalar>;
  if constexpr (uni20::Complex<Scalar>)
  {
    return Scalar(Real{2.0}, Real{-0.5});
  }
  else
  {
    return Scalar(Real{2.0});
  }
}

template <typename Scalar> Scalar MakeLargeOffDiagonal()
{
  using Real = uni20::make_real_t<Scalar>;
  return Scalar(Real{1000.0});
}

template <typename Scalar> Scalar MakeLargeDiagonal()
{
  using Real = uni20::make_real_t<Scalar>;
  return Scalar(Real{10.0});
}

template <typename Scalar> Scalar MakeZero() { return Scalar(); }

template <typename Scalar> Scalar MakeOne()
{
  using Real = uni20::make_real_t<Scalar>;
  return Scalar(Real{1});
}

template <typename Scalar> Scalar MakeNegativeOne()
{
  using Real = uni20::make_real_t<Scalar>;
  return Scalar(Real{-1});
}

template <typename Scalar> Scalar MakeLargeNilpotent()
{
  using Real = uni20::make_real_t<Scalar>;
  return Scalar(Real{1.0e3});
}

} // namespace

template <typename Scalar> class MatrixExponentialTypedTest : public ::testing::Test {};

using MatrixExponentialTypes = ::testing::Types<
#if UNI20_HAS_FLOAT128 && defined(MPLAPACK_BINARY128_MODE) && (MPLAPACK_BINARY128_MODE != MPLAPACK_BINARY128_MODE_LDBL)
    uni20::float128, uni20::complex<uni20::float128>,
#endif
    float, double, long double, uni20::complex<float>, uni20::complex<double>, uni20::complex<long double>>;
TYPED_TEST_SUITE(MatrixExponentialTypedTest, MatrixExponentialTypes);

TYPED_TEST(MatrixExponentialTypedTest, ZeroMatrixReturnsIdentity)
{
  using Scalar = TypeParam;
  using Real = uni20::make_real_t<Scalar>;
  DenseMatrix<Scalar> const matrix = MakeZeroMatrix<Scalar>(3);

  DenseMatrix<Scalar> const result = cpu_linalg::matrix_exponential(matrix, Real{1});
  DenseMatrix<Scalar> const expected = MakeIdentity<Scalar>(3);

  ExpectMatrixNear(result, expected);
}

TYPED_TEST(MatrixExponentialTypedTest, RejectsNaNEntryBeforeZeroNormShortcut)
{
  using Scalar = TypeParam;
  using Real = uni20::make_real_t<Scalar>;
  DenseMatrix<Scalar> matrix = MakeZeroMatrix<Scalar>(2);
  matrix[0, 0] = Scalar(uni20::numeric_limits<Real>::quiet_NaN());

  EXPECT_THROW(cpu_linalg::matrix_exponential(matrix, Real{1}), std::overflow_error);
}

TYPED_TEST(MatrixExponentialTypedTest, ScalarMatrixMatchesScalarExponential)
{
  using Scalar = TypeParam;
  using Real = uni20::make_real_t<Scalar>;
  DenseMatrix<Scalar> matrix(1, 1);
  Scalar const entry = MakeScalarValue<Scalar>();
  matrix[0, 0] = entry;

  DenseMatrix<Scalar> const result = cpu_linalg::matrix_exponential(matrix, Real{1});

  Scalar const expected = uni20::math::exp(entry);
  uni20::test::expect_error_at_most(result[0, 0], expected,
                                    Real{16} * Case<Scalar>::epsilon() * uni20::math::abs(expected));
}

TYPED_TEST(MatrixExponentialTypedTest, ComplexTimeProducesComplexExponential)
{
  using C = Case<TypeParam>;
  using R = typename C::real_type;
  using Z = uni20::complex<R>;
  auto matrix = C::matrix(1, 1);
  matrix[0, 0] = C::scalar(R{1}, -R{1} / R{4});
  Z const time{R{1} / R{5}, -R{3} / R{10}};
  auto const result = cpu_linalg::matrix_exponential(matrix, time);
  static_assert(std::is_same_v<decltype(result), DenseMatrix<Z> const>);
  Z const expected = uni20::math::exp(time * matrix[0, 0]);
  uni20::test::expect_error_at_most(result[0, 0], expected, R{16} * C::epsilon());
}

TYPED_TEST(MatrixExponentialTypedTest, SpectralRadiusReachesOneNormAcrossPadeDegrees)
{
  using C = Case<TypeParam>;
  using R = typename C::real_type;
  using S = TypeParam;
  // The exchange matrix J has eigenvalues +/-1 and J^2 = I. For t = x or i*x,
  // both the spectral radius and the one-norm of t*J are x. These dyadic points
  // cover all five degrees and squaring for each precision, independently of
  // the implementation's table. Several sit just below the binary64 cutoffs.
  DenseMatrix<R> matrix(2, 2);
  matrix[0, 1] = matrix[1, 0] = R{1};
  for (R x : {R{1} / 131072, R{1} / 512, R{15} / 1024, R{1} / 32, R{1} / 8, R{15} / 64, R{1} / 2, R{7} / 8, R{3} / 2,
              R{2}, R{3}, R{5}, R{8}})
  {
    SCOPED_TRACE(uni20::format_scalar(x));
    auto expected = C::matrix(2, 2);
    S time;
    if constexpr (C::is_complex)
    {
      time = S{R{}, x};
      expected[0, 0] = expected[1, 1] = uni20::math::cos(x);
      expected[0, 1] = expected[1, 0] = S{R{}, uni20::math::sin(x)};
    }
    else
    {
      time = x;
      expected[0, 0] = expected[1, 1] = uni20::math::cosh(x);
      expected[0, 1] = expected[1, 0] = uni20::math::sinh(x);
    }
    auto const result = cpu_linalg::matrix_exponential(matrix, time);
    // Positive real time amplifies solve errors near the top of the unscaled range.
    int const epsilons = !C::is_complex && x > R{3} ? 128 : 16;
    ExpectMatrixNear(result, expected, x <= R{1} ? 8 : epsilons);
  }
}

TYPED_TEST(MatrixExponentialTypedTest, SkewSymmetricGeneratesRotation)
{
  using Scalar = TypeParam;
  using Real = uni20::make_real_t<Scalar>;
  DenseMatrix<Scalar> matrix(2, 2);
  matrix[0, 0] = MakeZero<Scalar>();
  matrix[0, 1] = MakeNegativeOne<Scalar>();
  matrix[1, 0] = MakeOne<Scalar>();
  matrix[1, 1] = MakeZero<Scalar>();

  Real const angle = uni20::pi<Real> / Real{2};
  DenseMatrix<Scalar> const result = cpu_linalg::matrix_exponential(matrix, angle);

  DenseMatrix<Scalar> expected(2, 2);
  Real const cosine = uni20::math::cos(angle);
  Real const sine = uni20::math::sin(angle);
  expected[0, 0] = Scalar(cosine);
  expected[0, 1] = Scalar(-sine);
  expected[1, 0] = Scalar(sine);
  expected[1, 1] = Scalar(cosine);

  ExpectMatrixNear(result, expected);
}

TYPED_TEST(MatrixExponentialTypedTest, ThreeDimensionalRotationRetainsAnglePrecision)
{
  using C = Case<TypeParam>;
  using R = typename C::real_type;
  // Rotation about (3,4,0)/5. The low bits in time change the result even
  // for formats wider than double.
  auto matrix = C::matrix(3, 3);
  matrix[0, 2] = C::scalar(4);
  matrix[2, 0] = C::scalar(-4);
  matrix[1, 2] = C::scalar(-3);
  matrix[2, 1] = C::scalar(3);
  R const time = R{1} / 8 + C::gap();
  R const c = uni20::math::cos(5 * time);
  R const s = uni20::math::sin(5 * time);
  auto expected = C::matrix(3, 3);
  expected[0, 0] = (9 + 16 * c) / 25;
  expected[1, 1] = (16 + 9 * c) / 25;
  expected[2, 2] = c;
  expected[0, 1] = expected[1, 0] = 12 * (1 - c) / 25;
  expected[0, 2] = 4 * s / 5;
  expected[1, 2] = -3 * s / 5;
  expected[2, 0] = -expected[0, 2];
  expected[2, 1] = -expected[1, 2];
  ExpectMatrixNear(cpu_linalg::matrix_exponential(matrix, time), expected);
}

TYPED_TEST(MatrixExponentialTypedTest, PrescalingPreservesNilpotentEntry)
{
  using C = Case<TypeParam>;
  using R = typename C::real_type;
  R const large = uni20::math::ldexp(R{1} + C::gap(), uni20::numeric_limits<R>::max_exponent - 2);
  ASSERT_TRUE(uni20::isfinite(large));
  auto matrix = C::matrix(2, 2);
  matrix[0, 1] = C::scalar(large, -large / 2);
  auto expected = MakeIdentity<TypeParam>(2);
  expected[0, 1] = matrix[0, 1];
  ExpectMatrixNear(cpu_linalg::matrix_exponential(matrix, R{1}), expected);
}

TYPED_TEST(MatrixExponentialTypedTest, HugeSkewSymmetricGeneratorMatchesAnalyticalRotation)
{
  using Scalar = TypeParam;
  uni20::test::expect_large_planar_rotations<Case<Scalar>>();
}

TYPED_TEST(MatrixExponentialTypedTest, ShiftedRotationRetainsExponentialGrowth)
{
  using Scalar = TypeParam;
  using Real = uni20::make_real_t<Scalar>;
  DenseMatrix<Scalar> matrix(2, 2);
  Real const shift = Real{0.25};
  Real const angle = Real{0.75};
  matrix[0, 0] = Scalar(shift);
  matrix[0, 1] = Scalar(-angle);
  matrix[1, 0] = Scalar(angle);
  matrix[1, 1] = Scalar(shift);

  auto const result = cpu_linalg::matrix_exponential(matrix, Real{1});
  Real const growth = uni20::math::exp(shift);
  DenseMatrix<Scalar> expected(2, 2);
  expected[0, 0] = expected[1, 1] = Scalar(growth * uni20::math::cos(angle));
  expected[1, 0] = Scalar(growth * uni20::math::sin(angle));
  expected[0, 1] = -expected[1, 0];
  ExpectMatrixNear(result, expected);
}

TEST(MatrixExponentialTest, ImaginaryTimeRotationGeneratesHyperbolicFunctions)
{
  DenseMatrix<double> matrix(2, 2);
  matrix[0, 1] = -1;
  matrix[1, 0] = 1;
  double const time = 0.75;
  auto const result = cpu_linalg::matrix_exponential(matrix, uni20::complex<double>{0, time});
  DenseMatrix<uni20::complex<double>> expected(2, 2);
  expected[0, 0] = expected[1, 1] = std::cosh(time);
  expected[0, 1] = {0, -std::sinh(time)};
  expected[1, 0] = {0, std::sinh(time)};
  ExpectMatrixNear(result, expected);
}

template <typename Scalar> void RunOverflowedOneNormSkewSymmetricGeneratorStaysFinite()
{
  using Real = uni20::make_real_t<Scalar>;
  Real const theta = Real{1.0e308};
  DenseMatrix<Scalar> matrix(3, 3);
  matrix[0, 0] = MakeZero<Scalar>();
  matrix[0, 1] = Scalar(-theta);
  matrix[0, 2] = Scalar(theta);
  matrix[1, 0] = Scalar(theta);
  matrix[1, 1] = MakeZero<Scalar>();
  matrix[1, 2] = Scalar(-theta);
  matrix[2, 0] = Scalar(-theta);
  matrix[2, 1] = Scalar(theta);
  matrix[2, 2] = MakeZero<Scalar>();

  DenseMatrix<Scalar> const result = cpu_linalg::matrix_exponential(matrix, Real{1});

  for (uni20::index_type i = 0; i < result.rows(); ++i)
  {
    for (uni20::index_type j = 0; j < result.cols(); ++j)
    {
      ExpectFiniteBounded(result[i, j], 2.0);
    }
  }
}

TEST(MatrixExponentialTest, OverflowedOneNormSkewSymmetricGeneratorStaysFinite)
{
  RunOverflowedOneNormSkewSymmetricGeneratorStaysFinite<double>();
  RunOverflowedOneNormSkewSymmetricGeneratorStaysFinite<uni20::complex<double>>();
}

TYPED_TEST(MatrixExponentialTypedTest, HighNormJordanBlockMatchesAnalyticSolution)
{
  using Scalar = TypeParam;
  using Real = uni20::make_real_t<Scalar>;
  DenseMatrix<Scalar> matrix(2, 2);
  Scalar const diag = MakeLargeDiagonal<Scalar>();
  Scalar const off = MakeLargeOffDiagonal<Scalar>();
  matrix[0, 0] = diag;
  matrix[0, 1] = off;
  matrix[1, 0] = MakeZero<Scalar>();
  matrix[1, 1] = diag;

  DenseMatrix<Scalar> const result = cpu_linalg::matrix_exponential(matrix, Real{1});

  Scalar const exp_diag = uni20::math::exp(diag);
  DenseMatrix<Scalar> expected(2, 2);
  expected[0, 0] = exp_diag;
  expected[0, 1] = exp_diag * off;
  expected[1, 0] = MakeZero<Scalar>();
  expected[1, 1] = exp_diag;

  ExpectMatrixNear(result, expected, 128);
}

TYPED_TEST(MatrixExponentialTypedTest, NilpotentChainMatchesSeries)
{
  using Scalar = TypeParam;
  using Real = uni20::make_real_t<Scalar>;
  DenseMatrix<Scalar> matrix(3, 3);
  Scalar const large = MakeLargeNilpotent<Scalar>();
  matrix[0, 0] = MakeZero<Scalar>();
  matrix[0, 1] = large;
  matrix[0, 2] = MakeZero<Scalar>();
  matrix[1, 0] = MakeZero<Scalar>();
  matrix[1, 1] = MakeZero<Scalar>();
  matrix[1, 2] = large;
  matrix[2, 0] = MakeZero<Scalar>();
  matrix[2, 1] = MakeZero<Scalar>();
  matrix[2, 2] = MakeZero<Scalar>();

  DenseMatrix<Scalar> const result = cpu_linalg::matrix_exponential(matrix, Real{1});

  DenseMatrix<Scalar> expected = MakeIdentity<Scalar>(3);
  expected[0, 1] = large;
  expected[1, 2] = large;
  expected[0, 2] = Scalar{Real{0.5}} * large * large;

  ExpectMatrixNear(result, expected, 128);
}
