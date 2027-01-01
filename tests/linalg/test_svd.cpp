#include <uni20/common/trace.hpp>
#include <uni20/core/types.hpp>
#include <uni20/linalg/dispatch_diagnostics.hpp>
#include <uni20/linalg/ops/svd.hpp>
#include <uni20/linalg/ops/truncated_svd.hpp>
#include <uni20/linalg/svd_errors.hpp>
#include <uni20/tensor/tensor.hpp>

#include "deferred_host_tensor.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <type_traits>
#include <typeinfo>
#include <utility>
#include <vector>

namespace
{
struct NormalOnlySvdBackend
{
    static constexpr std::string_view name = "normal_only_svd";
};

template <uni20::MutableRankedMdspecLike<1> SingularValueMdspan, uni20::MutableRankedMdspecLike<2> LeftMdspan,
          uni20::MutableRankedMdspecLike<2> MatrixMdspan>
  requires uni20::HostWritableMdspec<SingularValueMdspan> && uni20::HostWritableMdspec<LeftMdspan> &&
           uni20::HostWritableMdspec<MatrixMdspan>
consteval auto kernel_accepts_types(NormalOnlySvdBackend const&, uni20::linalg::svd_left_op const&,
                                    SingularValueMdspan&, LeftMdspan&, MatrixMdspan&)
{
  return uni20::linalg::kernel_types_maybe;
}

template <class SingularValueMdspan, class LeftMdspan, class MatrixMdspan>
uni20::linalg::KernelAttempt try_kernel(NormalOnlySvdBackend, uni20::linalg::svd_left_op const& operation,
                                        SingularValueMdspan& singular_values, LeftMdspan& left_singular_vectors,
                                        MatrixMdspan& matrix_work)
{
  return uni20::linalg::try_kernel(uni20::linalg::LapackBackend{}, operation, singular_values, left_singular_vectors,
                                   matrix_work);
}

template <uni20::MutableRankedMdspecLike<1> SingularValueMdspan, uni20::MutableRankedMdspecLike<2> LeftMdspan,
          uni20::MutableRankedMdspecLike<2> RightAdjointMdspan, uni20::MutableRankedMdspecLike<2> MatrixMdspan>
  requires uni20::HostWritableMdspec<SingularValueMdspan> && uni20::HostWritableMdspec<LeftMdspan> &&
           uni20::HostWritableMdspec<RightAdjointMdspan> && uni20::HostWritableMdspec<MatrixMdspan>
consteval auto kernel_accepts_types(NormalOnlySvdBackend const&, uni20::linalg::svd_op const&, SingularValueMdspan&,
                                    LeftMdspan&, RightAdjointMdspan&, MatrixMdspan&)
{
  return uni20::linalg::kernel_types_maybe;
}

template <class SingularValueMdspan, class LeftMdspan, class RightAdjointMdspan, class MatrixMdspan>
uni20::linalg::KernelAttempt try_kernel(NormalOnlySvdBackend, uni20::linalg::svd_op const& operation,
                                        SingularValueMdspan& singular_values, LeftMdspan& left_singular_vectors,
                                        RightAdjointMdspan& right_singular_vectors_adjoint, MatrixMdspan& matrix_work)
{
  return uni20::linalg::try_kernel(uni20::linalg::LapackBackend{}, operation, singular_values, left_singular_vectors,
                                   right_singular_vectors_adjoint, matrix_work);
}

struct DecliningSvdBackend
{
    static constexpr std::string_view name = "declining_svd";
    uni20::linalg::SvdDriver* observed = nullptr;
};

template <class Operation>
  requires std::same_as<std::remove_cvref_t<Operation>, uni20::linalg::svd_op>
consteval auto kernel_accepts_types(DecliningSvdBackend const&, Operation const&, auto&...)
{
  return uni20::linalg::kernel_types_maybe;
}

template <class Operation>
uni20::linalg::KernelAttempt try_kernel(DecliningSvdBackend backend, Operation const& op, auto&&...)
{
  if (backend.observed) *backend.observed = op.driver;
  return uni20::linalg::KernelAttempt::unsupported_layout;
}

class ErrorModeGuard {
  public:
    ErrorModeGuard() : previous_(tracer::get_formatting_options().errors_abort())
    {
      tracer::get_formatting_options().set_errors_abort(false);
    }

    ~ErrorModeGuard() { tracer::get_formatting_options().set_errors_abort(previous_); }

  private:
    bool previous_;
};

template <class Scalar> double scalar_error(Scalar const& actual, Scalar const& expected)
{
  return static_cast<double>(std::abs(actual - expected));
}

// Runs the one-sided operations through LAPACK and records the driver each one asked for.
struct RecordingSvdBackend
{
    static constexpr std::string_view name = "recording_svd";
    std::vector<uni20::linalg::SvdDriver>* drivers;
};

template <class Operation>
concept OneSidedSvdOperation =
    std::same_as<Operation, uni20::linalg::svd_left_op> || std::same_as<Operation, uni20::linalg::svd_right_op>;

template <OneSidedSvdOperation Operation, uni20::MutableRankedMdspecLike<1> SingularValueMdspan,
          uni20::MutableRankedMdspecLike<2> FactorMdspan, uni20::MutableRankedMdspecLike<2> MatrixMdspan>
  requires uni20::HostWritableMdspec<SingularValueMdspan> && uni20::HostWritableMdspec<FactorMdspan> &&
           uni20::HostWritableMdspec<MatrixMdspan>
consteval auto kernel_accepts_types(RecordingSvdBackend const&, Operation const&, SingularValueMdspan&, FactorMdspan&,
                                    MatrixMdspan&)
{
  return uni20::linalg::kernel_types_maybe;
}

// Overload resolution: record only the one-sided operations, then forward them to LAPACK.
template <OneSidedSvdOperation Operation, class SingularValueMdspan, class FactorMdspan, class MatrixMdspan>
uni20::linalg::KernelAttempt try_kernel(RecordingSvdBackend backend, Operation const& operation,
                                        SingularValueMdspan& singular_values, FactorMdspan& factor,
                                        MatrixMdspan& matrix_work)
{
  backend.drivers->push_back(operation.driver);
  return uni20::linalg::try_kernel(uni20::linalg::LapackBackend{}, operation, singular_values, factor, matrix_work);
}

// A requested precision must not slide into the driver's parameter position.
template <class Matrix, class Argument>
concept SvdLeftTakesAfterExtent = requires {
  uni20::linalg::svd_left(std::declval<Matrix>(), uni20::linalg::SvdVectorExtent::Reduced, std::declval<Argument>());
};
template <class Matrix, class Argument>
concept SvdRightTakesAfterExtent = requires {
  uni20::linalg::svd_right(std::declval<Matrix>(), uni20::linalg::SvdVectorExtent::Reduced, std::declval<Argument>());
};
static_assert(SvdLeftTakesAfterExtent<uni20::DenseMatrix<double> const&, uni20::linalg::SvdDriver>);
static_assert(SvdRightTakesAfterExtent<uni20::DenseMatrix<double> const&, uni20::linalg::SvdDriver>);
static_assert(!SvdLeftTakesAfterExtent<uni20::DenseMatrix<double> const&, std::optional<uni20::Precision>>);
static_assert(!SvdRightTakesAfterExtent<uni20::DenseMatrix<double> const&, std::optional<uni20::Precision>>);
static_assert(!SvdLeftTakesAfterExtent<uni20::DenseMatrix<double> const&, uni20::Precision>);
static_assert(!SvdRightTakesAfterExtent<uni20::DenseMatrix<double> const&, uni20::Precision>);
static_assert(!SvdLeftTakesAfterExtent<uni20::DenseMatrix<double>&&, std::optional<uni20::Precision>>);
static_assert(!SvdRightTakesAfterExtent<uni20::DenseMatrix<double>&&, std::optional<uni20::Precision>>);

template <class Matrix> void zero_storage(Matrix& matrix)
{
  std::ranges::fill(matrix.storage(), typename Matrix::value_type{});
}

TEST(SvdTest, DestructiveSvdAcquiresNormalizedDeferredOperands)
{
  uni20::test::DeferredHostTensor<double, 2> matrix(2, 2);
  uni20::test::DeferredHostTensor<double, 1> values(2);
  uni20::test::DeferredHostTensor<double, 2> left(2, 2);
  uni20::test::DeferredHostTensor<double, 2> right(2, 2);
  matrix.storage() = {3.0, 0.0, 0.0, 2.0};

  uni20::linalg::singular_value_decomposition(uni20::linalg::LapackBackend{}, values, left, right, matrix);

  EXPECT_NEAR(values.storage()[0], 3.0, 1.0e-13);
  EXPECT_NEAR(values.storage()[1], 2.0, 1.0e-13);
}

template <class Matrix, class Result>
void expect_svd_reconstruction(Matrix const& original, Result const& result, double tolerance)
{
  using scalar_type = typename Matrix::value_type;
  std::size_t const rank = static_cast<std::size_t>(result.singular_values.extent(0));
  for (uni20::index_type row = 0; row < original.rows(); ++row)
  {
    for (uni20::index_type column = 0; column < original.cols(); ++column)
    {
      scalar_type reconstructed{};
      for (std::size_t inner = 0; inner < rank; ++inner)
      {
        auto const index = static_cast<uni20::index_type>(inner);
        reconstructed += result.left_singular_vectors[row, index] * result.singular_values[index] *
                         result.right_singular_vectors_adjoint[index, column];
      }
      EXPECT_LE(scalar_error(reconstructed, original[row, column]), tolerance);
    }
  }
}

template <class Matrix> void expect_orthonormal_columns(Matrix const& matrix, double tolerance)
{
  using scalar_type = typename Matrix::value_type;
  for (uni20::index_type lhs = 0; lhs < matrix.cols(); ++lhs)
  {
    for (uni20::index_type rhs = 0; rhs < matrix.cols(); ++rhs)
    {
      scalar_type inner{};
      for (uni20::index_type row = 0; row < matrix.rows(); ++row)
        inner += uni20::conj(matrix[row, lhs]) * matrix[row, rhs];
      scalar_type const expected = lhs == rhs ? scalar_type{1} : scalar_type{};
      EXPECT_LE(scalar_error(inner, expected), tolerance);
    }
  }
}

template <class Matrix> void expect_orthonormal_rows(Matrix const& matrix, double tolerance)
{
  using scalar_type = typename Matrix::value_type;
  for (uni20::index_type lhs = 0; lhs < matrix.rows(); ++lhs)
  {
    for (uni20::index_type rhs = 0; rhs < matrix.rows(); ++rhs)
    {
      scalar_type inner{};
      for (uni20::index_type column = 0; column < matrix.cols(); ++column)
        inner += matrix[lhs, column] * uni20::conj(matrix[rhs, column]);
      scalar_type const expected = lhs == rhs ? scalar_type{1} : scalar_type{};
      EXPECT_LE(scalar_error(inner, expected), tolerance);
    }
  }
}

template <class Matrix> void expect_identity(Matrix const& matrix)
{
  using scalar_type = typename Matrix::value_type;
  ASSERT_EQ(matrix.rows(), matrix.cols());
  for (uni20::index_type row = 0; row < matrix.rows(); ++row)
    for (uni20::index_type column = 0; column < matrix.cols(); ++column)
      EXPECT_EQ((matrix[row, column]), row == column ? scalar_type{1} : scalar_type{});
}

template <class Matrix, class Left, class SingularValues>
void expect_left_singular_equations(Matrix const& matrix, Left const& left, SingularValues const& singular_values,
                                    double tolerance)
{
  using scalar_type = typename Matrix::value_type;
  for (uni20::index_type index = 0; index < singular_values.extent(0); ++index)
  {
    for (uni20::index_type row = 0; row < matrix.rows(); ++row)
    {
      scalar_type transformed{};
      for (uni20::index_type column = 0; column < matrix.cols(); ++column)
      {
        scalar_type projected{};
        for (uni20::index_type inner = 0; inner < matrix.rows(); ++inner)
          projected += uni20::conj(matrix[inner, column]) * left[inner, index];
        transformed += matrix[row, column] * projected;
      }
      auto const expected = singular_values[index] * singular_values[index] * left[row, index];
      EXPECT_LE(scalar_error(transformed, expected), tolerance);
    }
  }
}

template <class Matrix, class SingularValues, class RightAdjoint>
void expect_right_singular_equations(Matrix const& matrix, SingularValues const& singular_values,
                                     RightAdjoint const& right_adjoint, double tolerance)
{
  using scalar_type = typename Matrix::value_type;
  for (uni20::index_type index = 0; index < singular_values.extent(0); ++index)
  {
    for (uni20::index_type column = 0; column < matrix.cols(); ++column)
    {
      scalar_type transformed{};
      for (uni20::index_type row = 0; row < matrix.rows(); ++row)
      {
        scalar_type projected{};
        for (uni20::index_type inner = 0; inner < matrix.cols(); ++inner)
          projected += matrix[row, inner] * uni20::conj(right_adjoint[index, inner]);
        transformed += uni20::conj(matrix[row, column]) * projected;
      }
      auto const expected = singular_values[index] * singular_values[index] * uni20::conj(right_adjoint[index, column]);
      EXPECT_LE(scalar_error(transformed, expected), tolerance);
    }
  }
}
// Full rank and well conditioned at the shapes used in this file (7 x 5, 5 x 7 and 4 x 3), real and complex: the
// smallest singular value exceeds 0.15 times the largest.
template <class Scalar> uni20::DenseMatrix<Scalar> make_full_rank_matrix(uni20::index_type rows, uni20::index_type cols)
{
  using Real = uni20::make_real_t<Scalar>;
  auto const entry = [](uni20::index_type n) {
    return static_cast<Real>(static_cast<double>((n * n * 7919 + 13) % 104729) / 104729.0 - 0.5);
  };
  uni20::DenseMatrix<Scalar> matrix(rows, cols);
  for (uni20::index_type row = 0; row < rows; ++row)
  {
    for (uni20::index_type column = 0; column < cols; ++column)
    {
      auto const n = row + rows * column;
      if constexpr (std::same_as<Scalar, Real>)
        matrix[row, column] = entry(n);
      else
        matrix[row, column] = Scalar{entry(n), entry(n + 1000)};
    }
  }
  return matrix;
}

// Error bounds of the driver comparisons; single precision follows its own epsilon.
struct DriverTolerances
{
    double values;   // relative
    double unitary;  // factor orthonormality
    double space;    // projector difference
    double equation; // singular equations
};

template <class Scalar> DriverTolerances driver_tolerances()
{
  using Real = uni20::make_real_t<Scalar>;
  if constexpr (std::same_as<Real, double>)
    return {.values = 1.0e-12, .unitary = 1.0e-12, .space = 1.0e-10, .equation = 1.0e-10};
  else
  {
    double const eps = std::numeric_limits<Real>::epsilon();
    return {.values = 100 * eps, .unitary = 100 * eps, .space = 1000 * eps, .equation = 1000 * eps};
  }
}

template <class Expected, class Actual>
void expect_same_values(Expected const& expected, Actual const& actual, double tolerance)
{
  ASSERT_EQ(expected.extent(0), actual.extent(0));
  for (uni20::index_type index = 0; index < expected.extent(0); ++index)
    EXPECT_NEAR(actual[index], expected[index], tolerance * expected[index]);
}

// Both matrices have orthonormal columns: compare the projectors U U^H.
template <class Expected, class Actual>
void expect_same_column_space(Expected const& expected, Actual const& actual, double tolerance)
{
  using scalar_type = typename Expected::value_type;
  ASSERT_EQ(expected.rows(), actual.rows());
  ASSERT_EQ(expected.cols(), actual.cols());
  for (uni20::index_type lhs = 0; lhs < expected.rows(); ++lhs)
  {
    for (uni20::index_type rhs = 0; rhs < expected.rows(); ++rhs)
    {
      scalar_type difference{};
      for (uni20::index_type index = 0; index < expected.cols(); ++index)
        difference += actual[lhs, index] * uni20::conj(actual[rhs, index]) -
                      expected[lhs, index] * uni20::conj(expected[rhs, index]);
      EXPECT_LE(scalar_error(difference, scalar_type{}), tolerance);
    }
  }
}

// Both matrices have orthonormal rows: compare the projectors Vh^H Vh.
template <class Expected, class Actual>
void expect_same_row_space(Expected const& expected, Actual const& actual, double tolerance)
{
  using scalar_type = typename Expected::value_type;
  ASSERT_EQ(expected.rows(), actual.rows());
  ASSERT_EQ(expected.cols(), actual.cols());
  for (uni20::index_type lhs = 0; lhs < expected.cols(); ++lhs)
  {
    for (uni20::index_type rhs = 0; rhs < expected.cols(); ++rhs)
    {
      scalar_type difference{};
      for (uni20::index_type index = 0; index < expected.rows(); ++index)
        difference += uni20::conj(actual[index, lhs]) * actual[index, rhs] -
                      uni20::conj(expected[index, lhs]) * expected[index, rhs];
      EXPECT_LE(scalar_error(difference, scalar_type{}), tolerance);
    }
  }
}

template <class Scalar> void check_one_sided_divide_and_conquer(uni20::index_type rows, uni20::index_type cols)
{
  using uni20::linalg::SvdVectorExtent;
  auto const dc = uni20::linalg::SvdDriver::DivideAndConquer;
  auto const matrix = make_full_rank_matrix<Scalar>(rows, cols);
  auto const tolerance = driver_tolerances<Scalar>();
  for (auto extent : {SvdVectorExtent::Reduced, SvdVectorExtent::Full})
  {
    SCOPED_TRACE(testing::Message() << rows << " x " << cols << (extent == SvdVectorExtent::Full ? " full" : ""));
    auto [left0, left_values0] = uni20::linalg::svd_left(matrix, extent);
    auto [left1, left_values1] = uni20::linalg::svd_left(matrix, extent, dc);
    auto [right_values0, right0] = uni20::linalg::svd_right(matrix, extent);
    auto [right_values1, right1] = uni20::linalg::svd_right(matrix, extent, dc);

    ASSERT_GT(left_values0[left_values0.extent(0) - 1], 0.05 * left_values0[0])
        << "the driver comparison needs a well-conditioned matrix";
    expect_same_values(left_values0, left_values1, tolerance.values);
    expect_same_values(right_values0, right_values1, tolerance.values);
    if (extent == SvdVectorExtent::Reduced)
    {
      expect_same_column_space(left0, left1, tolerance.space);
      expect_same_row_space(right0, right1, tolerance.space);
    }
    else
    {
      ASSERT_EQ(left1.rows(), rows);
      ASSERT_EQ(left1.cols(), rows);
      ASSERT_EQ(right1.rows(), cols);
      ASSERT_EQ(right1.cols(), cols);
      expect_orthonormal_columns(left1, tolerance.unitary);
      expect_orthonormal_rows(right1, tolerance.unitary);
      expect_left_singular_equations(matrix, left1, left_values1, tolerance.equation);
      expect_right_singular_equations(matrix, right_values1, right1, tolerance.equation);
    }
  }
}

// Entrywise, for two runs of one driver on the same values.
template <class Expected, class Actual>
void expect_matching_factor(Expected const& expected, Actual const& actual, double tolerance)
{
  ASSERT_EQ(expected.rows(), actual.rows());
  ASSERT_EQ(expected.cols(), actual.cols());
  for (uni20::index_type row = 0; row < expected.rows(); ++row)
    for (uni20::index_type column = 0; column < expected.cols(); ++column)
      EXPECT_LE(scalar_error(actual[row, column], expected[row, column]), tolerance);
}

template <class Scalar>
void check_consuming_one_sided_divide_and_conquer(uni20::index_type rows, uni20::index_type cols)
{
  using uni20::linalg::SvdVectorExtent;
  auto const dc = uni20::linalg::SvdDriver::DivideAndConquer;
  auto const matrix = make_full_rank_matrix<Scalar>(rows, cols);
  auto const tolerance = driver_tolerances<Scalar>();
  for (auto extent : {SvdVectorExtent::Reduced, SvdVectorExtent::Full})
  {
    SCOPED_TRACE(testing::Message() << rows << " x " << cols << (extent == SvdVectorExtent::Full ? " full" : ""));

    auto [left0, left_values0] = uni20::linalg::svd_left(matrix, extent, dc);
    auto [right_values0, right0] = uni20::linalg::svd_right(matrix, extent, dc);
    auto left_input = matrix;
    auto right_input = matrix;
    auto const* left_storage = left_input.mdspan().data_handle();
    auto const* right_storage = right_input.mdspan().data_handle();
    auto [left1, left_values1] = uni20::linalg::svd_left(std::move(left_input), extent, dc);
    auto [right_values1, right1] = uni20::linalg::svd_right(std::move(right_input), extent, dc);

    ASSERT_GT(left_values0[left_values0.extent(0) - 1], 0.05 * left_values0[0])
        << "the driver comparison needs a well-conditioned matrix";
    expect_same_values(left_values0, left_values1, tolerance.values);
    expect_same_values(right_values0, right_values1, tolerance.values);
    expect_matching_factor(left0, left1, tolerance.values);
    expect_matching_factor(right0, right1, tolerance.values);
    // Only the Default driver adopts the input allocation.
    EXPECT_NE(left1.mdspan().data_handle(), left_storage);
    EXPECT_NE(right1.mdspan().data_handle(), right_storage);
  }
}

template <class Expected, class Actual> void expect_same_factor(Expected const& expected, Actual const& actual)
{
  ASSERT_EQ(expected.rows(), actual.rows());
  ASSERT_EQ(expected.cols(), actual.cols());
  for (uni20::index_type row = 0; row < expected.rows(); ++row)
    for (uni20::index_type column = 0; column < expected.cols(); ++column)
      EXPECT_EQ((actual[row, column]), (expected[row, column]));
}
} // namespace

TEST(SvdTest, OneSidedDivideAndConquerMatchesDefault)
{
  check_one_sided_divide_and_conquer<double>(7, 5);
  check_one_sided_divide_and_conquer<double>(5, 7);
  check_one_sided_divide_and_conquer<uni20::complex<double>>(7, 5);
  check_one_sided_divide_and_conquer<uni20::complex<double>>(5, 7);
  check_one_sided_divide_and_conquer<float>(7, 5);
  check_one_sided_divide_and_conquer<float>(5, 7);
  check_one_sided_divide_and_conquer<uni20::complex<float>>(7, 5);
  check_one_sided_divide_and_conquer<uni20::complex<float>>(5, 7);
}

TEST(SvdTest, OneSidedDivideAndConquerOnEmptyInputMatchesDefault)
{
  using uni20::linalg::SvdVectorExtent;
  auto const dc = uni20::linalg::SvdDriver::DivideAndConquer;
  for (auto [rows, cols] : {std::pair{0, 3}, std::pair{3, 0}})
  {
    uni20::DenseMatrix<double> const matrix(rows, cols);
    for (auto extent : {SvdVectorExtent::Reduced, SvdVectorExtent::Full})
    {
      SCOPED_TRACE(testing::Message() << rows << " x " << cols << (extent == SvdVectorExtent::Full ? " full" : ""));
      auto [left0, left_values0] = uni20::linalg::svd_left(matrix, extent);
      auto [left1, left_values1] = uni20::linalg::svd_left(matrix, extent, dc);
      auto [right_values0, right0] = uni20::linalg::svd_right(matrix, extent);
      auto [right_values1, right1] = uni20::linalg::svd_right(matrix, extent, dc);
      EXPECT_EQ(left_values1.extent(0), left_values0.extent(0));
      EXPECT_EQ(right_values1.extent(0), right_values0.extent(0));
      expect_same_factor(left0, left1);
      expect_same_factor(right0, right1);

      auto [consumed_left0, consumed_left_values0] =
          uni20::linalg::svd_left(uni20::DenseMatrix<double>(matrix), extent);
      auto [consumed_left1, consumed_left_values1] =
          uni20::linalg::svd_left(uni20::DenseMatrix<double>(matrix), extent, dc);
      auto [consumed_right_values0, consumed_right0] =
          uni20::linalg::svd_right(uni20::DenseMatrix<double>(matrix), extent);
      auto [consumed_right_values1, consumed_right1] =
          uni20::linalg::svd_right(uni20::DenseMatrix<double>(matrix), extent, dc);
      EXPECT_EQ(consumed_left_values1.extent(0), consumed_left_values0.extent(0));
      EXPECT_EQ(consumed_right_values1.extent(0), consumed_right_values0.extent(0));
      expect_same_factor(consumed_left0, consumed_left1);
      expect_same_factor(consumed_right0, consumed_right1);
    }
  }
}

TEST(SvdTest, ConsumingOneSidedDivideAndConquerMatchesDefault)
{
  check_consuming_one_sided_divide_and_conquer<double>(7, 5);
  check_consuming_one_sided_divide_and_conquer<double>(5, 7);
  check_consuming_one_sided_divide_and_conquer<uni20::complex<double>>(7, 5);
  check_consuming_one_sided_divide_and_conquer<uni20::complex<double>>(5, 7);
}

// LAPACK's two drivers agree numerically, so only the operation can show that the driver arrived.
TEST(SvdTest, OneSidedDriverReachesTheExplicitBackend)
{
  using uni20::linalg::SvdDriver;
  using uni20::linalg::SvdVectorExtent;
  auto const matrix = make_full_rank_matrix<double>(4, 3);
  std::vector<SvdDriver> drivers;
  RecordingSvdBackend const backend{&drivers};
  auto const dc = SvdDriver::DivideAndConquer;
  auto const p = uni20::Precision::bits(53);

  (void)uni20::linalg::svd_left(backend, matrix, SvdVectorExtent::Reduced, dc);
  (void)uni20::linalg::svd_right(backend, matrix, SvdVectorExtent::Reduced, dc);
  (void)uni20::linalg::svd_left(backend, uni20::DenseMatrix<double>(matrix), SvdVectorExtent::Reduced, dc);
  (void)uni20::linalg::svd_right(backend, uni20::DenseMatrix<double>(matrix), SvdVectorExtent::Reduced, dc);
  (void)uni20::linalg::svd_left(backend, matrix, p, SvdVectorExtent::Reduced, dc);
  (void)uni20::linalg::svd_right(backend, matrix, p, SvdVectorExtent::Reduced, dc);

  EXPECT_EQ(drivers, std::vector<SvdDriver>(6, dc));
}

TEST(SvdTest, ReducedValueApiPreservesRealRowMajorInput)
{
  uni20::DenseMatrix<double, uni20::RowMajor> matrix(3, 2);
  matrix[0, 0] = 3.0;
  matrix[0, 1] = 1.0;
  matrix[1, 0] = -2.0;
  matrix[1, 1] = 4.0;
  matrix[2, 0] = 0.5;
  matrix[2, 1] = -1.0;
  auto const original = matrix;

  auto result = uni20::linalg::svd(matrix);

  static_assert(std::same_as<typename decltype(result.left_singular_vectors)::layout_type, uni20::ColumnMajor>);
  static_assert(
      std::same_as<typename decltype(result.right_singular_vectors_adjoint)::layout_type, uni20::ColumnMajor>);
  ASSERT_EQ(result.left_singular_vectors.rows(), 3);
  ASSERT_EQ(result.left_singular_vectors.cols(), 2);
  ASSERT_EQ(result.singular_values.extent(0), 2);
  ASSERT_EQ(result.right_singular_vectors_adjoint.rows(), 2);
  ASSERT_EQ(result.right_singular_vectors_adjoint.cols(), 2);
  EXPECT_GE(result.singular_values[0], result.singular_values[1]);
  EXPECT_GE(result.singular_values[1], 0.0);
  expect_svd_reconstruction(original, result, 1.0e-12);
  expect_orthonormal_columns(result.left_singular_vectors, 1.0e-12);
  expect_orthonormal_rows(result.right_singular_vectors_adjoint, 1.0e-12);
  for (uni20::index_type row = 0; row < matrix.rows(); ++row)
    for (uni20::index_type column = 0; column < matrix.cols(); ++column)
      EXPECT_DOUBLE_EQ((matrix[row, column]), (original[row, column]));
}

TEST(SvdTest, ComplexValueApiReturnsConjugateTransposedRightVectors)
{
  using scalar_type = uni20::complex<double>;
  uni20::DenseMatrix<scalar_type> matrix(2, 3);
  matrix[0, 0] = scalar_type{1.0, 2.0};
  matrix[0, 1] = scalar_type{-3.0, 0.5};
  matrix[0, 2] = scalar_type{0.0, -1.0};
  matrix[1, 0] = scalar_type{2.0, -1.0};
  matrix[1, 1] = scalar_type{0.5, 4.0};
  matrix[1, 2] = scalar_type{-2.0, 3.0};

  auto result = uni20::linalg::svd(matrix);

  static_assert(std::same_as<typename decltype(result.singular_values)::value_type, double>);
  ASSERT_EQ(result.left_singular_vectors.rows(), 2);
  ASSERT_EQ(result.left_singular_vectors.cols(), 2);
  ASSERT_EQ(result.right_singular_vectors_adjoint.rows(), 2);
  ASSERT_EQ(result.right_singular_vectors_adjoint.cols(), 3);
  expect_svd_reconstruction(matrix, result, 2.0e-12);
  expect_orthonormal_columns(result.left_singular_vectors, 2.0e-12);
  expect_orthonormal_rows(result.right_singular_vectors_adjoint, 2.0e-12);
}

TEST(SvdTest, FullLeftAndRightExtentsAreIndependent)
{
  uni20::DenseMatrix<double> tall(3, 2);
  zero_storage(tall);
  tall[0, 0] = 1.0;
  tall[1, 1] = 2.0;
  tall[2, 0] = 3.0;
  auto full_left = uni20::linalg::svd(tall, uni20::linalg::SvdOptions{.left = uni20::linalg::SvdVectorExtent::Full});

  EXPECT_EQ(full_left.left_singular_vectors.rows(), 3);
  EXPECT_EQ(full_left.left_singular_vectors.cols(), 3);
  EXPECT_EQ(full_left.right_singular_vectors_adjoint.rows(), 2);
  EXPECT_EQ(full_left.right_singular_vectors_adjoint.cols(), 2);
  expect_svd_reconstruction(tall, full_left, 1.0e-12);
  expect_orthonormal_columns(full_left.left_singular_vectors, 1.0e-12);

  uni20::DenseMatrix<double> wide(2, 3);
  zero_storage(wide);
  wide[0, 0] = 1.0;
  wide[0, 2] = -2.0;
  wide[1, 1] = 3.0;
  auto full_right = uni20::linalg::svd(wide, uni20::linalg::SvdOptions{.right = uni20::linalg::SvdVectorExtent::Full});

  EXPECT_EQ(full_right.left_singular_vectors.rows(), 2);
  EXPECT_EQ(full_right.left_singular_vectors.cols(), 2);
  EXPECT_EQ(full_right.right_singular_vectors_adjoint.rows(), 3);
  EXPECT_EQ(full_right.right_singular_vectors_adjoint.cols(), 3);
  expect_svd_reconstruction(wide, full_right, 1.0e-12);
  expect_orthonormal_rows(full_right.right_singular_vectors_adjoint, 1.0e-12);
}

TEST(SvdTest, AcceptsSingletonRowColumnMajorMatrix)
{
  uni20::DenseMatrix<double> matrix(1, 2);
  matrix[0, 0] = 3.0;
  matrix[0, 1] = 4.0;
  ASSERT_DOUBLE_EQ((matrix[0, 0]), 3.0);
  ASSERT_DOUBLE_EQ((matrix[0, 1]), 4.0);

  auto copy = uni20::make_tensor<uni20::ColumnMajor>(matrix);
  ASSERT_DOUBLE_EQ((copy[0, 0]), 3.0);
  ASSERT_DOUBLE_EQ((copy[0, 1]), 4.0);
  auto provider = uni20::linalg::blas::try_lapack_writable_matrix(copy.mdspan());
  ASSERT_TRUE(provider);
  EXPECT_EQ(provider->rows, 1);
  EXPECT_EQ(provider->cols, 2);
  EXPECT_EQ(provider->leading_dimension, 1);
  EXPECT_DOUBLE_EQ(provider->data[0], 3.0);
  EXPECT_DOUBLE_EQ(provider->data[1], 4.0);

  auto result = uni20::linalg::svd(matrix);

  ASSERT_EQ(result.singular_values.extent(0), 1);
  EXPECT_DOUBLE_EQ(result.singular_values[0], 5.0);
  expect_svd_reconstruction(matrix, result, 1.0e-12);
}

TEST(SvdTest, ValuesOnlyAndOneSidedApisComputeOnlyRequestedFactors)
{
  using scalar_type = uni20::complex<double>;
  uni20::DenseMatrix<scalar_type> matrix(3, 2);
  matrix[0, 0] = scalar_type{3.0, 1.0};
  matrix[0, 1] = scalar_type{1.0, -2.0};
  matrix[1, 0] = scalar_type{-2.0, 0.5};
  matrix[1, 1] = scalar_type{4.0, 1.0};
  matrix[2, 0] = scalar_type{0.5, -1.0};
  matrix[2, 1] = scalar_type{-1.0, 2.0};

  auto values = uni20::linalg::singular_values(matrix);
  auto [left, left_values] = uni20::linalg::svd_left(matrix);
  auto [right_values, right_adjoint] = uni20::linalg::svd_right(matrix);

  ASSERT_EQ(values.extent(0), 2);
  ASSERT_EQ(left.rows(), 3);
  ASSERT_EQ(left.cols(), 2);
  ASSERT_EQ(right_adjoint.rows(), 2);
  ASSERT_EQ(right_adjoint.cols(), 2);
  for (uni20::index_type index = 0; index < values.extent(0); ++index)
  {
    EXPECT_NEAR(values[index], left_values[index], 1.0e-12);
    EXPECT_NEAR(values[index], right_values[index], 1.0e-12);
  }
  expect_orthonormal_columns(left, 2.0e-12);
  expect_orthonormal_rows(right_adjoint, 2.0e-12);
  expect_left_singular_equations(matrix, left, left_values, 1.0e-10);
  expect_right_singular_equations(matrix, right_values, right_adjoint, 1.0e-10);
}

TEST(SvdTest, OneSidedFullFactorsHaveIndependentExtentPolicies)
{
  uni20::DenseMatrix<double> tall(3, 2);
  zero_storage(tall);
  tall[0, 0] = 1.0;
  tall[1, 1] = 2.0;
  tall[2, 0] = 3.0;
  auto [left, left_values] = uni20::linalg::svd_left(tall, uni20::linalg::SvdVectorExtent::Full);
  EXPECT_EQ(left.rows(), 3);
  EXPECT_EQ(left.cols(), 3);
  EXPECT_EQ(left_values.extent(0), 2);
  expect_orthonormal_columns(left, 1.0e-12);

  uni20::DenseMatrix<double> wide(2, 3);
  zero_storage(wide);
  wide[0, 0] = 1.0;
  wide[0, 2] = -2.0;
  wide[1, 1] = 3.0;
  auto [right_values, right_adjoint] = uni20::linalg::svd_right(wide, uni20::linalg::SvdVectorExtent::Full);
  EXPECT_EQ(right_values.extent(0), 2);
  EXPECT_EQ(right_adjoint.rows(), 3);
  EXPECT_EQ(right_adjoint.cols(), 3);
  expect_orthonormal_rows(right_adjoint, 1.0e-12);
}

TEST(SvdTest, GesvdUsesTheRightFactorByteStride)
{
  using uni20::linalg::lapack_detail::gesvd_padded_stride;
  EXPECT_FALSE(gesvd_padded_stride<double>(127, 128, 127, 128));
  EXPECT_FALSE(gesvd_padded_stride<double>(128, 256, 128, 128));
  EXPECT_FALSE(gesvd_padded_stride<double>(128, 128, 128, 136));
  EXPECT_FALSE(gesvd_padded_stride<float>(128, 128, 128, 128));
#if defined(UNI20_BLAS_VENDOR_OPENBLAS) || defined(UNI20_BLAS_VENDOR_BLIS)
  EXPECT_EQ(gesvd_padded_stride<double>(128, 128, 128, 128), 136);
  EXPECT_EQ(gesvd_padded_stride<double>(128, 249, 249, 256), 264);
  EXPECT_EQ(gesvd_padded_stride<float>(128, 128, 128, 256), 144);
  EXPECT_EQ(gesvd_padded_stride<uni20::complex<double>>(128, 137, 137, 256), 140);
#else
  EXPECT_FALSE(gesvd_padded_stride<double>(512, 512, 512, 512));
#endif
#if defined(UNI20_BLAS_VENDOR_OPENBLAS)
  EXPECT_FALSE(gesvd_padded_stride<uni20::complex<double>>(128, 128, 128, 128));
#endif
}

TEST(SvdTest, PaddedGesvdReturnsReducedRightFactorInConsumedStorage)
{
  // The right singular vectors are coordinate vectors, up to sign.
  uni20::DenseMatrix<double> matrix(128, 137);
  for (uni20::index_type i = 0; i < 128; ++i)
    matrix[i, i + 9] = 128 - i;
  auto one_sided = matrix;
  auto* storage = one_sided.mdspan().data_handle();
  auto [values, right] = uni20::linalg::svd_right(std::move(one_sided));
  EXPECT_EQ(right.mdspan().data_handle(), storage);
  EXPECT_EQ(right.mapping().stride(1), 128);
  storage = matrix.mdspan().data_handle();
  auto both = uni20::linalg::svd(std::move(matrix));
  EXPECT_EQ(both.right_singular_vectors_adjoint.mdspan().data_handle(), storage);
  for (uni20::index_type i = 0; i < 128; ++i)
  {
    EXPECT_NEAR(values[i], 128 - i, 1.e-12);
    EXPECT_NEAR(std::abs(right[i, i + 9]), 1, 1.e-12);
    auto const entry =
        both.left_singular_vectors[i, i] * both.singular_values[i] * both.right_singular_vectors_adjoint[i, i + 9];
    EXPECT_NEAR(entry, 128 - i, 1.e-12);
  }
}

TEST(SvdTest, PaddedGesvdCopiesFullComplexRightFactorToCallerStride)
{
  using namespace uni20::linalg;
  using C = uni20::complex<double>;
  uni20::DenseMatrix<C> matrix(128, 137);
  for (uni20::index_type i = 0; i < 128; ++i)
    matrix[i, i + 9] = C(0, 128 - i);
  uni20::Tensor<double, 1> values(128);
  using Factor = uni20::StridedTensor<C, 2>;
  Factor right(Factor::extents_type{137, 137}, std::array<uni20::index_type, 2>{1, 256});
  auto s = values.mdspan();
  auto vt = right.mdspan();
  auto a = matrix.mdspan();
  ASSERT_TRUE(try_dispatch_kernel(LapackBackend{}, svd_right_op{.right = SvdVectorExtent::Full}, s, vt, a));
  for (uni20::index_type i = 0; i < 128; ++i)
    EXPECT_NEAR(std::abs(right[i, i + 9]), 1, 1.e-12);
  // Full VT also contains an orthonormal basis of the nine-dimensional null space.
  for (uni20::index_type i = 128; i < 137; ++i)
  {
    double norm = 0;
    for (uni20::index_type j = 0; j < 9; ++j)
      norm += std::norm(right[i, j]);
    EXPECT_NEAR(norm, 1, 1.e-12);
  }
}

TEST(SvdTest, ConsumingReducedFactorsAdoptInputStorage)
{
  uni20::DenseMatrix<double> tall(3, 2);
  zero_storage(tall);
  tall[0, 0] = 3.0;
  tall[1, 1] = 2.0;
  tall[2, 0] = 1.0;
  auto* tall_storage = tall.mdspan().data_handle();
  auto [left, left_values] = uni20::linalg::svd_left(std::move(tall));
  EXPECT_EQ(left.mdspan().data_handle(), tall_storage);
  EXPECT_EQ(left.mapping().stride(0), 1);
  EXPECT_EQ(left.mapping().stride(1), 3);
  expect_orthonormal_columns(left, 1.0e-12);
  EXPECT_EQ(left_values.extent(0), 2);

  uni20::DenseMatrix<double> wide(2, 3);
  zero_storage(wide);
  wide[0, 0] = 4.0;
  wide[0, 2] = -1.0;
  wide[1, 1] = 2.0;
  auto* wide_storage = wide.mdspan().data_handle();
  auto [right_values, right_adjoint] = uni20::linalg::svd_right(std::move(wide));
  EXPECT_EQ(right_adjoint.mdspan().data_handle(), wide_storage);
  EXPECT_EQ(right_adjoint.mapping().stride(0), 1);
  EXPECT_EQ(right_adjoint.mapping().stride(1), 2);
  expect_orthonormal_rows(right_adjoint, 1.0e-12);
  EXPECT_EQ(right_values.extent(0), 2);
}

TEST(SvdTest, ConsumingExplicitBackendMayDeclineOverwriteOptimizationAtCompileTime)
{
  uni20::DenseMatrix<double> matrix(3, 2);
  zero_storage(matrix);
  matrix[0, 0] = 3.0;
  matrix[1, 1] = 2.0;
  matrix[2, 0] = 1.0;
  auto* input_storage = matrix.mdspan().data_handle();

  auto [left, singular_values] = uni20::linalg::svd_left(NormalOnlySvdBackend{}, std::move(matrix));

  EXPECT_NE(left.mdspan().data_handle(), input_storage);
  EXPECT_EQ(left.rows(), 3);
  EXPECT_EQ(left.cols(), 2);
  EXPECT_EQ(singular_values.extent(0), 2);
  expect_orthonormal_columns(left, 1.0e-12);
}

TEST(SvdTest, ConsumingCompleteSvdFallsBackWhenExplicitBackendHasNoOverwriteSignature)
{
  uni20::DenseMatrix<double> matrix(3, 2);
  matrix[0, 0] = 3.0;
  matrix[0, 1] = -1.0;
  matrix[1, 0] = 2.0;
  matrix[1, 1] = 4.0;
  matrix[2, 0] = 0.5;
  matrix[2, 1] = -2.0;
  auto const original = matrix;
  auto* input_storage = matrix.mdspan().data_handle();

  auto result = uni20::linalg::svd(NormalOnlySvdBackend{}, std::move(matrix));

  EXPECT_NE(result.left_singular_vectors.mdspan().data_handle(), input_storage);
  EXPECT_NE(result.right_singular_vectors_adjoint.mdspan().data_handle(), input_storage);
  expect_svd_reconstruction(original, result, 1.0e-12);
}

TEST(SvdTest, ConsumingCompleteSvdPreservesPaddedLeadingDimension)
{
  using matrix_type = uni20::StridedTensor<double, 2>;
  using extents_type = typename matrix_type::extents_type;
  matrix_type matrix(extents_type{3, 2}, std::array<uni20::index_type, 2>{1, 5});
  matrix[0, 0] = 3.0;
  matrix[0, 1] = 1.0;
  matrix[1, 0] = -2.0;
  matrix[1, 1] = 4.0;
  matrix[2, 0] = 0.5;
  matrix[2, 1] = -1.0;
  auto const original = matrix;
  auto* storage = matrix.mdspan().data_handle();
  auto result = uni20::linalg::svd(std::move(matrix));

  EXPECT_EQ(result.left_singular_vectors.mdspan().data_handle(), storage);
  EXPECT_EQ(result.left_singular_vectors.mapping().stride(0), 1);
  EXPECT_EQ(result.left_singular_vectors.mapping().stride(1), 5);
  expect_svd_reconstruction(original, result, 1.0e-12);
}

TEST(SvdTest, ConsumingCompleteSvdCanOverwriteEitherReducedFactor)
{
  uni20::DenseMatrix<double> wide(2, 3);
  zero_storage(wide);
  wide[0, 0] = 3.0;
  wide[0, 2] = 1.0;
  wide[1, 1] = 2.0;
  auto const wide_original = wide;
  auto* wide_storage = wide.mdspan().data_handle();
  auto wide_result = uni20::linalg::svd(std::move(wide));
  EXPECT_EQ(wide_result.right_singular_vectors_adjoint.mdspan().data_handle(), wide_storage);
  expect_svd_reconstruction(wide_original, wide_result, 1.0e-12);

  uni20::DenseMatrix<double> tall(3, 2);
  zero_storage(tall);
  tall[0, 0] = 3.0;
  tall[1, 1] = 2.0;
  tall[2, 0] = 1.0;
  auto const tall_original = tall;
  auto* tall_storage = tall.mdspan().data_handle();
  auto tall_result =
      uni20::linalg::svd(std::move(tall), uni20::linalg::SvdOptions{.left = uni20::linalg::SvdVectorExtent::Full});
  EXPECT_EQ(tall_result.right_singular_vectors_adjoint.mdspan().data_handle(), tall_storage);
  EXPECT_EQ(tall_result.left_singular_vectors.cols(), 3);
  expect_svd_reconstruction(tall_original, tall_result, 1.0e-12);
}

TEST(SvdTest, ConsumingRowMajorInputMaterializesCompatibleWorkStorage)
{
  uni20::DenseMatrix<double, uni20::RowMajor> matrix(3, 2);
  matrix[0, 0] = 3.0;
  matrix[0, 1] = 1.0;
  matrix[1, 0] = -2.0;
  matrix[1, 1] = 4.0;
  matrix[2, 0] = 0.5;
  matrix[2, 1] = -1.0;
  auto const original = matrix;
  auto* input_storage = matrix.mdspan().data_handle();

  auto result = uni20::linalg::svd(std::move(matrix));

  EXPECT_NE(result.left_singular_vectors.mdspan().data_handle(), input_storage);
  EXPECT_NE(result.right_singular_vectors_adjoint.mdspan().data_handle(), input_storage);
  expect_svd_reconstruction(original, result, 1.0e-12);
}

TEST(SvdTest, DestructiveApiResizesOutputs)
{
  uni20::DenseMatrix<double> matrix_work(2, 2);
  zero_storage(matrix_work);
  matrix_work[0, 0] = 4.0;
  matrix_work[1, 1] = 2.0;
  uni20::Tensor<double, 1> singular_values;
  uni20::DenseMatrix<double> left_singular_vectors;
  uni20::DenseMatrix<double> right_singular_vectors_adjoint;

  uni20::linalg::singular_value_decomposition(singular_values, left_singular_vectors, right_singular_vectors_adjoint,
                                              matrix_work);

  ASSERT_EQ(singular_values.extent(0), 2);
  EXPECT_NEAR(singular_values[0], 4.0, 1.0e-13);
  EXPECT_NEAR(singular_values[1], 2.0, 1.0e-13);
  EXPECT_EQ(left_singular_vectors.rows(), 2);
  EXPECT_EQ(left_singular_vectors.cols(), 2);
  EXPECT_EQ(right_singular_vectors_adjoint.rows(), 2);
  EXPECT_EQ(right_singular_vectors_adjoint.cols(), 2);
}

TEST(SvdTest, DirectLapackBackendDeclinesRowMajorBeforeMutation)
{
  uni20::DenseMatrix<double, uni20::RowMajor> matrix_work(2, 2);
  matrix_work[0, 0] = 4.0;
  matrix_work[0, 1] = 1.0;
  matrix_work[1, 0] = -2.0;
  matrix_work[1, 1] = 3.0;
  auto const original_matrix = matrix_work;

  uni20::Tensor<double, 1> singular_values(2);
  singular_values[0] = -1.0;
  singular_values[1] = -2.0;
  uni20::DenseMatrix<double, uni20::RowMajor> left_singular_vectors(2, 2);
  uni20::DenseMatrix<double, uni20::RowMajor> right_singular_vectors_adjoint(2, 2);
  for (uni20::index_type row = 0; row < 2; ++row)
  {
    for (uni20::index_type column = 0; column < 2; ++column)
    {
      left_singular_vectors[row, column] = 7.0;
      right_singular_vectors_adjoint[row, column] = 9.0;
    }
  }

  auto singular_value_span = singular_values.mdspan();
  auto left_span = left_singular_vectors.mdspan();
  auto right_span = right_singular_vectors_adjoint.mdspan();
  auto matrix_span = matrix_work.mdspan();
  EXPECT_FALSE(uni20::linalg::try_dispatch_kernel(uni20::linalg::LapackBackend{}, uni20::linalg::svd_op{},
                                                  singular_value_span, left_span, right_span, matrix_span));

  EXPECT_EQ(singular_values[0], -1.0);
  EXPECT_EQ(singular_values[1], -2.0);
  for (uni20::index_type row = 0; row < 2; ++row)
  {
    for (uni20::index_type column = 0; column < 2; ++column)
    {
      EXPECT_EQ((left_singular_vectors[row, column]), 7.0);
      EXPECT_EQ((right_singular_vectors_adjoint[row, column]), 9.0);
      EXPECT_EQ((matrix_work[row, column]), (original_matrix[row, column]));
    }
  }
}

TEST(SvdTest, ZeroExtentFullFactorsUseIdentityCompletion)
{
  uni20::DenseMatrix<double> no_rows(0, 3);
  auto right_completion =
      uni20::linalg::svd(no_rows, uni20::linalg::SvdOptions{.right = uni20::linalg::SvdVectorExtent::Full});

  EXPECT_EQ(right_completion.left_singular_vectors.rows(), 0);
  EXPECT_EQ(right_completion.left_singular_vectors.cols(), 0);
  EXPECT_EQ(right_completion.singular_values.extent(0), 0);
  expect_identity(right_completion.right_singular_vectors_adjoint);

  uni20::DenseMatrix<double> no_columns(3, 0);
  auto left_completion =
      uni20::linalg::svd(no_columns, uni20::linalg::SvdOptions{.left = uni20::linalg::SvdVectorExtent::Full});

  expect_identity(left_completion.left_singular_vectors);
  EXPECT_EQ(left_completion.singular_values.extent(0), 0);
  EXPECT_EQ(left_completion.right_singular_vectors_adjoint.rows(), 0);
  EXPECT_EQ(left_completion.right_singular_vectors_adjoint.cols(), 0);
}

TEST(SvdTest, DivideAndConquerChecksWorkspaceBeforeQuery)
{
  using uni20::linalg::lapack_detail::try_gesdd_workspace;
  using Complex = uni20::complex<float>;
  constexpr auto max_work = static_cast<std::size_t>(std::numeric_limits<uni20::blas_int>::max());
  EXPECT_TRUE(try_gesdd_workspace<float>(true, 1, max_work - 10).has_value());
  EXPECT_FALSE(try_gesdd_workspace<float>(true, 1, max_work - 9).has_value());
  EXPECT_TRUE(try_gesdd_workspace<Complex>(false, 1, max_work / 2 - 1).has_value());
  EXPECT_FALSE(try_gesdd_workspace<Complex>(false, 1, max_work / 2).has_value());

  if constexpr (std::numeric_limits<uni20::blas_int>::digits == 31)
  {
    EXPECT_TRUE(try_gesdd_workspace<float>(false, 23169, 23169).has_value());
    EXPECT_FALSE(try_gesdd_workspace<float>(false, 23170, 23170).has_value());
    EXPECT_TRUE(try_gesdd_workspace<Complex>(false, 20723, 20723).has_value());
    EXPECT_FALSE(try_gesdd_workspace<Complex>(false, 20724, 20724).has_value());
  }
}

TEST(SvdTest, DivideAndConquerChecksWorkspaceBeforeScratch)
{
  using uni20::linalg::lapack_detail::try_gesdd_scratch;
  constexpr auto max_work = static_cast<std::size_t>(std::numeric_limits<uni20::blas_int>::max());
  // A std::vector of this size throws std::length_error, so a refused shape must be refused before it is asked for.
  constexpr auto unallocatable = std::numeric_limits<std::size_t>::max() / 2;
  EXPECT_FALSE(try_gesdd_scratch<float>(true, 1, max_work - 9, unallocatable, 1).has_value());

  auto const scratch = try_gesdd_scratch<float>(false, 2, 3, 2, 3);
  ASSERT_TRUE(scratch.has_value());
  EXPECT_EQ(scratch->size(), 6u);
}

TEST(SvdTest, DivideAndConquerReconstructsComplexRectangularInput)
{
  using namespace uni20::linalg;
  using Scalar = uni20::complex<double>;
  uni20::DenseMatrix<Scalar> matrix(2, 3);
  matrix[0, 0] = Scalar{0, 2};
  matrix[1, 1] = 3;
  matrix[1, 2] = Scalar{1, 1};
  auto const result = svd(matrix, {.driver = SvdDriver::DivideAndConquer});
  EXPECT_EQ(result.left_singular_vectors.extent(1), 2);
  EXPECT_EQ(result.right_singular_vectors_adjoint.extent(0), 2);
  expect_svd_reconstruction(matrix, result, 1e-13);

  auto const full = svd(
      matrix, {.left = SvdVectorExtent::Full, .right = SvdVectorExtent::Full, .driver = SvdDriver::DivideAndConquer});
  EXPECT_EQ(full.right_singular_vectors_adjoint.extent(0), 3);
  expect_svd_reconstruction(matrix, full, 1e-13);
}

TEST(SvdTest, DivideAndConquerWithRvalueUsesSeparateFactors)
{
  using namespace uni20::linalg;
  uni20::DenseMatrix<double> matrix(3, 2);
  matrix[0, 0] = 4;
  matrix[1, 1] = 2;
  auto const original = matrix;
  auto const result = svd(std::move(matrix), {.driver = SvdDriver::DivideAndConquer});
  EXPECT_NEAR(result.singular_values[0], 4, 1e-13);
  EXPECT_NEAR(result.singular_values[1], 2, 1e-13);
  expect_svd_reconstruction(original, result, 1e-13);
}

#if UNI20_HAS_MPLAPACK_FLOAT128
TEST(SvdTest, DivideAndConquerSupportsBinary128)
{
  using namespace uni20::linalg;
  using Real = uni20::float128;
  uni20::DenseMatrix<Real> matrix(2, 2);
  matrix[0, 0] = Real{2};
  matrix[1, 1] = Real{4};
  auto result = svd(matrix, {.driver = SvdDriver::DivideAndConquer});
  EXPECT_TRUE(result.singular_values[0] == Real{4});
  EXPECT_TRUE(result.singular_values[1] == Real{2});
}

TEST(SvdTest, OneSidedDivideAndConquerSupportsBinary128)
{
  using namespace uni20::linalg;
  using Real = uni20::float128;
  uni20::DenseMatrix<Real> matrix(2, 2);
  matrix[0, 0] = Real{2};
  matrix[1, 1] = Real{4};
  auto [left, left_values] = svd_left(matrix, SvdVectorExtent::Reduced, SvdDriver::DivideAndConquer);
  auto [right_values, right_adjoint] = svd_right(matrix, SvdVectorExtent::Reduced, SvdDriver::DivideAndConquer);
  EXPECT_TRUE(left_values[0] == Real{4});
  EXPECT_TRUE(left_values[1] == Real{2});
  EXPECT_TRUE(right_values[0] == Real{4});
  EXPECT_TRUE(right_values[1] == Real{2});
}
#endif

TEST(SvdTest, DefaultDriverDispatchFailureStaysGeneral)
{
  using namespace uni20::linalg;
  ErrorModeGuard const throwing;
  uni20::DenseMatrix<double> const m(4, 3);
  SvdDriver observed = SvdDriver::Default;
  try
  {
    (void)svd(DecliningSvdBackend{&observed}, m);
    FAIL() << "a declining backend ran";
  }
  catch (KernelDispatchError const& e)
  {
    EXPECT_TRUE(typeid(e) != typeid(SvdDriverDispatchError));
    EXPECT_EQ(std::string_view(e.what()),
              "kernel dispatch failed for operation 'svd': all runtime candidates declined");
  }
  try
  {
    (void)svd(DecliningSvdBackend{&observed}, m, {.driver = SvdDriver::DivideAndConquer});
    FAIL() << "a declining backend ran";
  }
  catch (SvdDriverDispatchError const& e)
  {
    EXPECT_EQ(e.driver(), SvdDriver::DivideAndConquer);
    EXPECT_EQ(std::string_view(e.what()), "kernel dispatch failed for operation 'svd' with SVD driver "
                                          "'DivideAndConquer': all runtime candidates declined");
  }
  EXPECT_EQ(observed, SvdDriver::DivideAndConquer);
}

TEST(SvdTest, RefusedDriverStillEmitsTheDispatchDiagnostic)
{
  using namespace uni20::linalg;
  ErrorModeGuard const throwing;
  uni20::DenseMatrix<double> const m(4, 3);
  SvdDriver observed = SvdDriver::Default;
  std::vector<dispatch_diagnostics::event> events;
  {
    dispatch_diagnostics::scoped_sink capture(
        [&](dispatch_diagnostics::event const& diagnostic) { events.push_back(diagnostic); });
    EXPECT_THROW((void)svd(DecliningSvdBackend{&observed}, m, {.driver = SvdDriver::DivideAndConquer}),
                 SvdDriverDispatchError);
  }
  if constexpr (!UNI20_ENABLE_DISPATCH_DIAGNOSTICS)
  {
    EXPECT_TRUE(events.empty());
    return;
  }
  ASSERT_EQ(events.size(), 1u);
  EXPECT_EQ(events[0].operation, "svd");
  EXPECT_FALSE(events[0].succeeded());
}

TEST(SvdTest, RowMajorWorkspaceWithDivideAndConquerNamesTheDriverAndKeepsTheLayoutDecline)
{
  using namespace uni20::linalg;
  ErrorModeGuard const throwing;
  uni20::DenseMatrix<double, uni20::RowMajor> matrix_work(2, 2);
  matrix_work[0, 0] = 4.0;
  matrix_work[0, 1] = 1.0;
  matrix_work[1, 0] = -2.0;
  matrix_work[1, 1] = 3.0;
  uni20::Tensor<double, 1> singular_values(2);
  uni20::DenseMatrix<double, uni20::RowMajor> left_singular_vectors(2, 2);
  uni20::DenseMatrix<double, uni20::RowMajor> right_singular_vectors_adjoint(2, 2);

  try
  {
    singular_value_decomposition(LapackBackend{}, singular_values, left_singular_vectors,
                                 right_singular_vectors_adjoint, matrix_work, {.driver = SvdDriver::DivideAndConquer});
    FAIL() << "a row-major workspace was accepted";
  }
  catch (SvdDriverDispatchError const& e)
  {
    EXPECT_EQ(e.driver(), SvdDriver::DivideAndConquer);
    EXPECT_EQ(std::string_view(e.what()), "kernel dispatch failed for operation 'svd' with SVD driver "
                                          "'DivideAndConquer': all runtime candidates declined");
    ASSERT_FALSE(e.backend_attempts().empty());
    EXPECT_EQ(e.backend_attempts()[0].runtime_result, KernelAttempt::unsupported_layout);
  }
}

TEST(SvdTest, DriverNamesAreTheEnumerators)
{
  using uni20::linalg::SvdDriver;
  EXPECT_EQ(uni20::linalg::svd_driver_name(SvdDriver::Default), "Default");
  EXPECT_EQ(uni20::linalg::svd_driver_name(SvdDriver::DivideAndConquer), "DivideAndConquer");
  EXPECT_EQ(uni20::linalg::svd_driver_name(SvdDriver::Jacobi), "Jacobi");
}

TEST(SvdTest, JacobiIsRefusedOnTheHost)
{
  using namespace uni20::linalg;
  ErrorModeGuard const throwing;
  auto const m = make_full_rank_matrix<double>(4, 3);
  uni20::DenseMatrix<double> const empty(0, 3);
  auto const jacobi = SvdDriver::Jacobi;
  auto expect_refusal = [](auto const& call) {
    try
    {
      call();
      FAIL() << "a refused SVD driver ran";
    }
    catch (SvdDriverDispatchError const& e)
    {
      EXPECT_EQ(e.driver(), SvdDriver::Jacobi);
      EXPECT_NE(std::string_view(e.what()).find("Jacobi"), std::string_view::npos);
    }
  };

  expect_refusal([&] { (void)svd(m, {.driver = jacobi}); });
  expect_refusal([&] { (void)svd(uni20::DenseMatrix<double>(m), {.driver = jacobi}); });
  expect_refusal([&] { (void)svd(empty, {.driver = jacobi}); });
  expect_refusal([&] { (void)truncated_svd(m, {}, {.driver = jacobi}); });
  expect_refusal([&] { (void)svd(m, std::array{0}, std::array{1}, {.driver = jacobi}); });
  expect_refusal([&] { (void)svd_left(m, SvdVectorExtent::Reduced, jacobi); });
  expect_refusal([&] { (void)svd_right(m, SvdVectorExtent::Reduced, jacobi); });
}

TEST(SvdTest, JacobiNotConvergedErrorStatesSweepsAndResidual)
{
  using namespace uni20::linalg;
  JacobiNotConvergedError const error(JacobiConvergence{.residual = 0.5, .sweeps = 7, .converged = false});
  EXPECT_STREQ(error.what(), "cuSOLVER Jacobi SVD did not converge in 7 sweeps (residual 0.5)");
  EXPECT_EQ(error.convergence().sweeps, 7);
  EXPECT_EQ(error.convergence().residual, 0.5);
  EXPECT_FALSE(error.convergence().converged);
}

TEST(SvdTest, CudaDriverValidatorLetsDefaultAndJacobiThrough)
{
  using namespace uni20::linalg;
  EXPECT_NO_THROW(detail::validate_cuda_svd_driver({.driver = SvdDriver::Default}));
  EXPECT_NO_THROW(detail::validate_cuda_svd_driver({.driver = SvdDriver::Jacobi}));
  try
  {
    detail::validate_cuda_svd_driver({.driver = SvdDriver::DivideAndConquer});
    FAIL() << "a refused SVD driver was accepted";
  }
  catch (std::invalid_argument const& error)
  {
    EXPECT_STREQ(error.what(), "CUDA SVD does not support SvdDriver::DivideAndConquer");
  }
}
