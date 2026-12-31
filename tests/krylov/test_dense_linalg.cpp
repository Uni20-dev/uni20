#include <uni20/krylov/dense_linalg.hpp>

#include "krylov_precision.hpp"

#include <uni20/common/gtest.hpp>

#include <gtest/gtest.h>

#include <cmath>
#include <complex>
#include <limits>
#include <span>
#include <type_traits>
#include <vector>

namespace
{

template <typename Scalar>
void expect_vector_equal(std::vector<Scalar> const& actual, std::vector<Scalar> const& expected)
{
  ASSERT_EQ(actual.size(), expected.size());
  for (std::size_t index = 0; index < expected.size(); ++index)
  {
    expect_equal(actual[index], expected[index]);
  }
}

template <typename Scalar> std::span<Scalar const> const_span(std::vector<Scalar> const& vector)
{
  return std::span<Scalar const>(vector.data(), vector.size());
}

template <typename Scalar> std::span<Scalar> span(std::vector<Scalar>& vector)
{
  return std::span<Scalar>(vector.data(), vector.size());
}

UNI20_PRECISION_TEST_FOR(KrylovDenseLinalg, CopiesScalesAndAddsVectors, KrylovCases::All)
{
  using C = TypeParam;
  using Scalar = typename C::scalar_type;

  std::vector<Scalar> x{C::scalar(1), C::scalar(2), C::scalar(3)};
  std::vector<Scalar> y(3);

  uni20::krylov::copy(span(y), const_span(x));
  expect_vector_equal(y, x);

  uni20::krylov::scal(C::scalar(2), span(y));
  expect_vector_equal(y, std::vector<Scalar>{C::scalar(2), C::scalar(4), C::scalar(6)});

  uni20::krylov::axpy(span(y), C::scalar(-1), const_span(x));
  expect_vector_equal(y, x);
}

UNI20_PRECISION_TEST_FOR(KrylovDenseLinalg, ComputesVectorProducts, KrylovCases::All)
{
  using C = TypeParam;
  using Scalar = typename C::scalar_type;

  std::vector<Scalar> x{C::scalar(1), C::scalar(2), C::scalar(3)};
  std::vector<Scalar> y{C::scalar(4), C::scalar(5), C::scalar(6)};

  expect_equal(uni20::krylov::dotu(const_span(x), const_span(y)), C::scalar(32));
}

UNI20_PRECISION_TEST_FOR(KrylovDenseLinalg, ComputesConjugatedVectorProduct, KrylovCases::All)
{
  using C = TypeParam;
  using Scalar = typename C::scalar_type;

  std::vector<Scalar> x{C::scalar(1), C::scalar(2), C::scalar(3)};
  std::vector<Scalar> y{C::scalar(4), C::scalar(5), C::scalar(6)};

  expect_equal(uni20::krylov::dotc(const_span(x), const_span(y)), C::scalar(32));
}

UNI20_PRECISION_TEST_FOR(KrylovDenseLinalg, ComputesComplexConjugatedDotProduct, KrylovCases::Complex)
{
  using C = TypeParam;
  using Scalar = typename C::scalar_type;

  std::vector<Scalar> x{C::scalar(1, 2), C::scalar(3, -1)};
  std::vector<Scalar> y{C::scalar(2, -1), C::scalar(C::real(-4), C::real(1) / C::real(2))};

  expect_equal(uni20::krylov::dotu(const_span(x), const_span(y)),
               (C::scalar(C::real(-15) / C::real(2), C::real(17) / C::real(2))));
  expect_equal(uni20::krylov::dotc(const_span(x), const_span(y)),
               (C::scalar(C::real(-25) / C::real(2), C::real(-15) / C::real(2))));
}

UNI20_PRECISION_TEST_FOR(KrylovDenseLinalg, SetsAndCopiesMatrixRegions, KrylovCases::All)
{
  using C = TypeParam;
  using Scalar = typename C::scalar_type;

  uni20::DenseMatrix<Scalar> matrix(3, 3, C::precision());
  uni20::krylov::laset(matrix, C::scalar(1), C::scalar(-2), uni20::krylov::MatrixFill::All);

  for (uni20::index_type col = 0; col < matrix.cols(); ++col)
  {
    for (uni20::index_type row = 0; row < matrix.rows(); ++row)
    {
      expect_equal(matrix[row, col], row == col ? C::scalar(1) : C::scalar(-2));
    }
  }

  uni20::DenseMatrix<Scalar> upper(3, 3, C::precision());
  uni20::krylov::laset(upper, C::scalar(0), C::scalar(0), uni20::krylov::MatrixFill::All);
  uni20::krylov::lacpy(upper, matrix, uni20::krylov::MatrixFill::Upper);

  for (uni20::index_type col = 0; col < upper.cols(); ++col)
  {
    for (uni20::index_type row = 0; row < upper.rows(); ++row)
    {
      Scalar const expected = row <= col ? matrix[row, col] : C::scalar(0);
      expect_equal(upper[row, col], expected);
    }
  }
}

UNI20_PRECISION_TEST_FOR(KrylovDenseLinalg, StoresRightMatrixRowMajor, KrylovCases::All)
{
  using C = TypeParam;
  using Scalar = typename C::scalar_type;

  uni20::krylov::RightMatrix<Scalar> right(2, 3, C::precision());
  right[0, 0] = C::scalar(1);
  right[0, 1] = C::scalar(2);
  right[0, 2] = C::scalar(3);
  right[1, 0] = C::scalar(4);
  right[1, 1] = C::scalar(5);
  right[1, 2] = C::scalar(6);

  expect_vector_equal(
      std::vector<Scalar>(right.storage().data(), right.storage().data() + right.size()),
      std::vector<Scalar>{C::scalar(1), C::scalar(2), C::scalar(3), C::scalar(4), C::scalar(5), C::scalar(6)});

  auto span = uni20::krylov::right_mdspan(right);
  expect_equal((span[0, 2]), C::scalar(3));
  expect_equal((span[1, 0]), C::scalar(4));
}

UNI20_PRECISION_TEST_FOR(KrylovDenseLinalg, CopiesRowAndColumnMajorLayouts, KrylovCases::All)
{
  using C = TypeParam;
  using Scalar = typename C::scalar_type;

  uni20::krylov::RightMatrix<Scalar> right(2, 3, C::precision());
  right[0, 0] = C::scalar(1);
  right[0, 1] = C::scalar(2);
  right[0, 2] = C::scalar(3);
  right[1, 0] = C::scalar(4);
  right[1, 1] = C::scalar(5);
  right[1, 2] = C::scalar(6);

  uni20::DenseMatrix<Scalar> left = uni20::krylov::copy_right_to_left(right);
  EXPECT_EQ(uni20::precision_of(left), C::precision());
  expect_vector_equal(
      std::vector<Scalar>(left.storage().data(), left.storage().data() + left.size()),
      std::vector<Scalar>{C::scalar(1), C::scalar(4), C::scalar(2), C::scalar(5), C::scalar(3), C::scalar(6)});

  uni20::krylov::RightMatrix<Scalar> round_trip = uni20::krylov::copy_left_to_right(left);
  EXPECT_EQ(uni20::precision_of(round_trip), C::precision());
  expect_vector_equal(std::vector<Scalar>(round_trip.storage().data(), round_trip.storage().data() + round_trip.size()),
                      std::vector<Scalar>(right.storage().data(), right.storage().data() + right.size()));
}

UNI20_PRECISION_TEST_FOR(KrylovDenseLinalg, ComputesMatrixVectorProducts, KrylovCases::All)
{
  using C = TypeParam;
  using Scalar = typename C::scalar_type;

  uni20::DenseMatrix<Scalar> matrix(2, 3, C::precision());
  matrix[0, 0] = C::scalar(1);
  matrix[1, 0] = C::scalar(2);
  matrix[0, 1] = C::scalar(3);
  matrix[1, 1] = C::scalar(4);
  matrix[0, 2] = C::scalar(5);
  matrix[1, 2] = C::scalar(6);

  std::vector<Scalar> x{C::scalar(1), C::scalar(2), C::scalar(3)};
  Scalar const nan = C::scalar(quiet_nan<C>(), C::real(0));
  std::vector<Scalar> y{nan, nan};

  uni20::krylov::gemv(span(y), C::scalar(1), matrix, const_span(x), C::scalar(0));
  expect_vector_equal(y, std::vector<Scalar>{C::scalar(22), C::scalar(28)});

  std::vector<Scalar> xt{C::scalar(1), C::scalar(-1)};
  std::vector<Scalar> yt{C::scalar(10), C::scalar(20), C::scalar(30)};
  uni20::krylov::gemv(span(yt), C::scalar(1), matrix, const_span(xt), C::scalar(0),
                      uni20::krylov::MatrixTranspose::Transpose);
  expect_vector_equal(yt, std::vector<Scalar>{C::scalar(-1), C::scalar(-1), C::scalar(-1)});
}

UNI20_PRECISION_TEST_FOR(KrylovDenseLinalg, ComputesComplexConjugateTransposeMatrixVectorProduct, KrylovCases::Complex)
{
  using C = TypeParam;
  using Scalar = typename C::scalar_type;

  uni20::DenseMatrix<Scalar> matrix(2, 1, C::precision());
  matrix[0, 0] = C::scalar(1, 2);
  matrix[1, 0] = C::scalar(3, -1);

  std::vector<Scalar> x{C::scalar(2, -1), C::scalar(1, 4)};
  std::vector<Scalar> y{C::scalar(0)};
  uni20::krylov::gemv(span(y), C::scalar(1), matrix, const_span(x), C::scalar(0),
                      uni20::krylov::MatrixTranspose::ConjugateTranspose);

  expect_equal(y[0], (C::scalar(-1, 8)));
}

UNI20_PRECISION_TEST_FOR(KrylovDenseLinalg, AppliesRankOneUpdates, KrylovCases::All)
{
  using C = TypeParam;
  using Scalar = typename C::scalar_type;

  uni20::DenseMatrix<Scalar> matrix(2, 2, C::precision());
  uni20::krylov::laset(matrix, C::scalar(0), C::scalar(0), uni20::krylov::MatrixFill::All);
  std::vector<Scalar> x{C::scalar(1), C::scalar(2)};
  std::vector<Scalar> y{C::scalar(3), C::scalar(4)};

  uni20::krylov::geru(matrix, C::scalar(2), const_span(x), const_span(y));

  expect_equal(matrix[0, 0], C::scalar(6));
  expect_equal(matrix[1, 0], C::scalar(12));
  expect_equal(matrix[0, 1], C::scalar(8));
  expect_equal(matrix[1, 1], C::scalar(16));
}

UNI20_PRECISION_TEST_FOR(KrylovDenseLinalg, AppliesComplexConjugatedRankOneUpdate, KrylovCases::Complex)
{
  using C = TypeParam;
  using Scalar = typename C::scalar_type;

  uni20::DenseMatrix<Scalar> matrix(1, 2, C::precision());
  uni20::krylov::laset(matrix, C::scalar(0), C::scalar(0), uni20::krylov::MatrixFill::All);
  std::vector<Scalar> x{C::scalar(2, 1)};
  std::vector<Scalar> y{C::scalar(1, -1), C::scalar(3, 2)};

  uni20::krylov::gerc(matrix, C::scalar(1), const_span(x), const_span(y));

  expect_equal((matrix[0, 0]), (C::scalar(1, 3)));
  expect_equal((matrix[0, 1]), (C::scalar(8, -1)));
}

UNI20_PRECISION_TEST_FOR(KrylovDenseLinalg, LocalProductsRetainSmallIncrements, KrylovCases::Real)
{
  using C = TypeParam;
  using R = typename C::real_type;
  auto const gap = C::gap();
  auto const one = C::real(1);
  std::vector<R> const x{one + gap, -one}, ones{one, one};
  expect_equal(uni20::krylov::dot(const_span(x), const_span(ones)), gap);

  std::vector<R> const increment{gap};
  std::vector<R> y{one};
  uni20::krylov::axpy(span(y), one, const_span(increment));
  expect_equal(y[0], one + gap);

  uni20::DenseMatrix<R> a(1, 2, C::precision());
  a[0, 0] = x[0];
  a[0, 1] = x[1];
  uni20::krylov::gemv(span(y), one, a, const_span(ones), C::real(0));
  expect_equal(y[0], gap);

  uni20::DenseMatrix<R> rank_one(2, 2, C::precision());
  uni20::krylov::geru(rank_one, one, const_span(x), const_span(ones));
  expect_equal(rank_one[0, 0], one + gap);
}

TEST(KrylovDenseLinalg, RejectsMismatchedVectorSizes)
{
  std::vector<double> x{1.0, 2.0};
  std::vector<double> y{0.0};

  EXPECT_THROW(uni20::krylov::copy(span(y), const_span(x)), std::invalid_argument);
  EXPECT_THROW(uni20::krylov::axpy(span(y), 1.0, const_span(x)), std::invalid_argument);
  EXPECT_THROW(uni20::krylov::dot(const_span(x), const_span(y)), std::invalid_argument);
}

} // namespace
