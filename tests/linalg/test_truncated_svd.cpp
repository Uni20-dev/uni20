#include <uni20/core/math.hpp>
#include <uni20/linalg/ops/truncated_svd.hpp>
#include <uni20/tensor/tensor.hpp>

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <utility>

namespace
{
uni20::DenseMatrix<double> make_diagonal_matrix()
{
  uni20::DenseMatrix<double> matrix(4, 4);
  std::ranges::fill(matrix.storage(), 0.0);
  matrix[0, 0] = 4.0;
  matrix[1, 1] = 3.0;
  matrix[2, 2] = 1.0;
  matrix[3, 3] = 0.5;
  return matrix;
}

template <class Matrix, class Result> double relative_reconstruction_error(Matrix const& matrix, Result const& result)
{
  double error_squared = 0.0;
  double norm_squared = 0.0;
  for (uni20::index_type row = 0; row < matrix.rows(); ++row)
  {
    for (uni20::index_type column = 0; column < matrix.cols(); ++column)
    {
      typename Matrix::value_type reconstructed{};
      for (uni20::index_type inner = 0; inner < result.singular_values.extent(0); ++inner)
      {
        reconstructed += result.left_singular_vectors[row, inner] * result.singular_values[inner] *
                         result.right_singular_vectors_adjoint[inner, column];
      }
      error_squared += std::norm(reconstructed - matrix[row, column]);
      norm_squared += std::norm(matrix[row, column]);
    }
  }
  return norm_squared == 0.0 ? 0.0 : error_squared / norm_squared;
}
} // namespace

TEST(TruncatedSvdTest, DefaultPolicyReturnsExactReducedDecomposition)
{
  auto const matrix = make_diagonal_matrix();
  auto result = uni20::linalg::truncated_svd(matrix);

  ASSERT_EQ(result.singular_values.extent(0), 4);
  EXPECT_EQ(result.left_singular_vectors.rows(), 4);
  EXPECT_EQ(result.left_singular_vectors.cols(), 4);
  EXPECT_EQ(result.right_singular_vectors_adjoint.rows(), 4);
  EXPECT_EQ(result.right_singular_vectors_adjoint.cols(), 4);
  EXPECT_EQ(result.truncation.available_rank, 4);
  EXPECT_EQ(result.truncation.retained_rank, 4);
  EXPECT_DOUBLE_EQ(result.truncation.original_squared_norm, 26.25);
  EXPECT_DOUBLE_EQ(result.truncation.discarded_weight, 0.0);
  ASSERT_TRUE(result.truncation.smallest_retained_singular_value);
  EXPECT_DOUBLE_EQ(*result.truncation.smallest_retained_singular_value, 0.5);
  EXPECT_FALSE(result.truncation.largest_discarded_singular_value);
  EXPECT_LE(relative_reconstruction_error(matrix, result), 1.0e-28);
}

TEST(TruncatedSvdTest, CutoffsAndDiscardedWeightSelectExpectedRank)
{
  auto const matrix = make_diagonal_matrix();

  auto absolute =
      uni20::linalg::truncated_svd(matrix, uni20::linalg::SvdTruncationPolicy<double>{.singular_value_cutoff = 3.0});
  EXPECT_EQ(absolute.truncation.retained_rank, 2);

  auto normalized = uni20::linalg::truncated_svd(
      matrix, uni20::linalg::SvdTruncationPolicy<double>{.normalized_squared_singular_value_cutoff = 0.1});
  EXPECT_EQ(normalized.truncation.retained_rank, 2);

  auto discarded = uni20::linalg::truncated_svd(
      matrix, uni20::linalg::SvdTruncationPolicy<double>{.maximum_discarded_weight = 0.05});
  EXPECT_EQ(discarded.truncation.retained_rank, 2);
  EXPECT_NEAR(discarded.truncation.discarded_weight, 1.25 / 26.25, 1.0e-15);
  EXPECT_NEAR(relative_reconstruction_error(matrix, discarded), discarded.truncation.discarded_weight, 1.0e-15);
  ASSERT_TRUE(discarded.truncation.smallest_retained_singular_value);
  ASSERT_TRUE(discarded.truncation.largest_discarded_singular_value);
  EXPECT_DOUBLE_EQ(*discarded.truncation.smallest_retained_singular_value, 3.0);
  EXPECT_DOUBLE_EQ(*discarded.truncation.largest_discarded_singular_value, 1.0);
}

TEST(TruncatedSvdTest, ExtentBoundsApplyAfterAccuracyCriteria)
{
  auto const matrix = make_diagonal_matrix();

  auto minimum = uni20::linalg::truncated_svd(
      matrix, uni20::linalg::SvdTruncationPolicy<double>{.minimum_retained_extent = 2, .singular_value_cutoff = 3.5});
  EXPECT_EQ(minimum.truncation.retained_rank, 2);

  auto maximum = uni20::linalg::truncated_svd(
      matrix,
      uni20::linalg::SvdTruncationPolicy<double>{.maximum_retained_extent = 1, .maximum_discarded_weight = 0.01});
  EXPECT_EQ(maximum.truncation.retained_rank, 1);
  EXPECT_GT(maximum.truncation.discarded_weight, 0.01);
}

TEST(TruncatedSvdTest, ClusterAdjustmentSizesFactorsAndStatistics)
{
  using namespace uni20::linalg;
  auto a = make_diagonal_matrix();
  a[2, 2] = 3;
  SvdTruncationPolicy<double> policy{.maximum_retained_extent = 2};
  auto keep = truncated_svd(a, policy);
  EXPECT_EQ(keep.left_singular_vectors.cols(), 3);
  EXPECT_EQ(keep.singular_values.extent(0), 3);
  EXPECT_EQ(keep.right_singular_vectors_adjoint.rows(), 3);
  EXPECT_EQ(keep.truncation.cluster_adjustment, 1);
  EXPECT_EQ(keep.truncation.largest_discarded_singular_value, 0.5);
  EXPECT_DOUBLE_EQ(keep.truncation.discarded_weight, 1.0 / 137);

  policy.clusters.mode = ClusterMode::Drop;
  auto drop = truncated_svd(a, policy);
  EXPECT_EQ(drop.truncation.cluster_adjustment, -1);
  EXPECT_EQ(drop.truncation.retained_rank, 1u);
  EXPECT_EQ(drop.truncation.smallest_retained_singular_value, 4);
  EXPECT_DOUBLE_EQ(drop.truncation.discarded_weight, 73.0 / 137);

  policy.clusters.mode = ClusterMode::Split;
  auto split = truncated_svd(a, policy);
  EXPECT_EQ(split.truncation.cluster_adjustment, 0);
  EXPECT_EQ(split.truncation.retained_rank, 2u);
  EXPECT_DOUBLE_EQ(split.truncation.discarded_weight, 37.0 / 137);
}

TEST(TruncatedSvdTest, MeasuresClusterFromTheCutAndLeavesNumericalZerosAlone)
{
  using namespace uni20::linalg;
  double const eps = uni20::numeric_limits<double>::epsilon();
  double const values[] = {8, 4, 3.75, 3.5, eps, eps, 0, 0};
  SvdTruncationPolicy<double> policy{.singular_value_cutoff = 4, .clusters = {.relative_tolerance = 1.0 / 8}};
  auto const info = select_svd_truncation<double>(values, policy);
  EXPECT_EQ(info.retained_rank, 4u);
  EXPECT_EQ(info.cluster_adjustment, 2);
  // Each neighbour is within the tolerance, but 3.5 is too far from the value at the cut.
  policy.clusters.relative_tolerance = 1.0 / 14;
  EXPECT_EQ(select_svd_truncation<double>(values, policy).retained_rank, 3u);
  policy.clusters.relative_tolerance = 0;
  EXPECT_EQ(select_svd_truncation<double>(values, policy).retained_rank, 2u);
  for (std::size_t rank : {5u, 7u})
  {
    auto const cut = select_svd_truncation<double>(values, {.maximum_retained_extent = rank});
    EXPECT_EQ(cut.retained_rank, rank);
    EXPECT_EQ(cut.cluster_adjustment, 0);
  }
  double const zeros[] = {0, 0, 0};
  EXPECT_EQ(select_svd_truncation<double>(zeros, {.maximum_retained_extent = 1}).retained_rank, 1u);
  double const tiny[] = {1e-200, 1e-200};
  EXPECT_EQ(select_svd_truncation<double>(tiny, {.maximum_retained_extent = 1}).retained_rank, 2u);
  EXPECT_EQ(
      select_svd_truncation<double>(tiny, {.maximum_discarded_weight = 0.5, .clusters = {.mode = ClusterMode::Drop}})
          .retained_rank,
      0u);
}

TEST(TruncatedSvdTest, DefaultClusterToleranceFollowsTheValueAtTheCut)
{
  using namespace uni20::linalg;
  auto kept = []<class R>(std::initializer_list<R> values, ClusterMode mode) {
    return select_svd_truncation<R>(std::vector<R>(values), {.maximum_retained_extent = 2, .clusters = {.mode = mode}})
        .retained_rank;
  };
  // The default is 1.3e-6 of the value at the cut in fp64 and 2.5e-3 in fp32.
  EXPECT_EQ(kept({1., 1e-4, 1e-4 * (1 - 5e-7), 1e-4 * (1 - 5e-6), 1e-6}, ClusterMode::Keep), 3u);
  EXPECT_EQ(kept({1., 1e-4, 1e-4 * (1 - 5e-7), 1e-4 * (1 - 5e-6), 1e-6}, ClusterMode::Drop), 1u);
  EXPECT_EQ(kept({1.f, 1e-2f, 0.999e-2f, 0.99e-2f, 1e-3f}, ClusterMode::Keep), 3u);
  // Far below the leading value, rounding relative to that value is wider.
  EXPECT_EQ(kept({1., 1e-10, 1e-10 - 5e-15, 1e-10 - 2e-14, 1e-11}, ClusterMode::Keep), 3u);
}

TEST(TruncatedSvdTest, GapWindowMovesTheCutToAWideGap)
{
  using namespace uni20::linalg;
  auto kept = [](std::vector<double> const& values, std::size_t rank, double window,
                 ClusterMode mode = ClusterMode::Keep) {
    return select_svd_truncation<double>(
               values, {.maximum_retained_extent = rank, .clusters = {.mode = mode, .gap_window = window}})
        .retained_rank;
  };
  std::vector<double> values{10, 9, 8.9, 8.8, 7, 6.5, 6.2, 6.1};
  for (auto& value : values)
    value *= value;
  // Differences of the square roots: 1, .1, .1, 1.8, .5, .3, .1.
  EXPECT_EQ(kept(values, 2, 0), 2u);
  EXPECT_EQ(kept(values, 2, 1), 4u);
  EXPECT_EQ(kept(values, 5, .4), 5u);
  EXPECT_EQ(kept(values, 5, .4, ClusterMode::Drop), 5u);
  EXPECT_EQ(kept(values, 3, 1, ClusterMode::Split), 3u);
  // The gap after four values is out of reach. Take the largest relative gap instead.
  EXPECT_EQ(kept(values, 2, .5), 3u);
  EXPECT_EQ(kept(values, 3, .6, ClusterMode::Drop), 1u);

  // A cut inside a cluster never qualifies, and a cluster longer than the window stays whole.
  EXPECT_EQ(kept({4, 1, 1 - 1e-9, .5, .2}, 2, .5), 3u);
  std::vector<double> const cluster{4, 1, 1 - 1e-9, 1 - 2e-9, 1 - 3e-9, .5, .1};
  EXPECT_EQ(kept(cluster, 2, .5), 5u);
  EXPECT_EQ(kept(cluster, 4, .25, ClusterMode::Drop), 1u);

  EXPECT_EQ(kept({4, 3, 2.9, 2.8}, 3, .5), 3u);
  EXPECT_EQ(kept({4, 3, 2.8, 2.8}, 3, .5), 4u);
  double const eps = uni20::numeric_limits<double>::epsilon();
  EXPECT_EQ(kept({4, 1, eps, 0}, 2, 1), 2u);
  EXPECT_EQ(kept({4, 1, eps, 0}, 3, 1), 3u);
}

// Rounding must not choose between equal gaps, so the cut nearest to the requested rank wins.
TEST(TruncatedSvdTest, GapWindowTakesTheNearestOfEqualGaps)
{
  using namespace uni20::linalg;
  auto kept = []<class R>(std::vector<R> const& values, std::size_t rank, ClusterMode mode) {
    return select_svd_truncation<R>(values,
                                    {.maximum_retained_extent = rank, .clusters = {.mode = mode, .gap_window = 1}})
        .retained_rank;
  };
  auto check = [&]<class R>(R eps) {
    for (R const shift : {-8 * eps, R{0}, 8 * eps})
    {
      SCOPED_TRACE(static_cast<double>(shift));
      // The square roots 5, 4, 3, 2 and 1 have equal gaps.
      std::vector<R> const even{25, 16 * (1 + shift), 9, 4 * (1 - shift), 1};
      EXPECT_EQ(kept(even, 2, ClusterMode::Keep), 2u);
      EXPECT_EQ(kept(even, 3, ClusterMode::Drop), 3u);
      // Cuts of one and of two values have the relative gap 1/4, and the wider gap after three values is out of reach.
      std::vector<R> const geometric{16, 12 * (1 + shift), 9, 1};
      EXPECT_EQ(kept(geometric, 1, ClusterMode::Keep), 1u);
      EXPECT_EQ(kept(geometric, 2, ClusterMode::Drop), 2u);
    }
  };
  check(uni20::numeric_limits<double>::epsilon());
  check(uni20::numeric_limits<float>::epsilon());
}

TEST(TruncatedSvdTest, PositiveCutoffCanReturnZeroRank)
{
  uni20::DenseMatrix<double> matrix(3, 2);
  std::ranges::fill(matrix.storage(), 0.0);
  auto result =
      uni20::linalg::truncated_svd(matrix, uni20::linalg::SvdTruncationPolicy<double>{.singular_value_cutoff = 1.0});

  EXPECT_EQ(result.left_singular_vectors.rows(), 3);
  EXPECT_EQ(result.left_singular_vectors.cols(), 0);
  EXPECT_EQ(result.singular_values.extent(0), 0);
  EXPECT_EQ(result.right_singular_vectors_adjoint.rows(), 0);
  EXPECT_EQ(result.right_singular_vectors_adjoint.cols(), 2);
  EXPECT_EQ(result.truncation.available_rank, 2);
  EXPECT_EQ(result.truncation.retained_rank, 0);
  EXPECT_DOUBLE_EQ(result.truncation.original_squared_norm, 0.0);
  EXPECT_DOUBLE_EQ(result.truncation.discarded_weight, 0.0);
  EXPECT_FALSE(result.truncation.smallest_retained_singular_value);
  ASSERT_TRUE(result.truncation.largest_discarded_singular_value);
  EXPECT_DOUBLE_EQ(*result.truncation.largest_discarded_singular_value, 0.0);
}

TEST(TruncatedSvdTest, HandlesComplexInputAndConsumingOwner)
{
  using scalar_type = uni20::complex<double>;
  uni20::DenseMatrix<scalar_type> matrix(2, 3);
  matrix[0, 0] = scalar_type{1.0, 2.0};
  matrix[0, 1] = scalar_type{-3.0, 0.5};
  matrix[0, 2] = scalar_type{0.0, -1.0};
  matrix[1, 0] = scalar_type{2.0, -1.0};
  matrix[1, 1] = scalar_type{0.5, 4.0};
  matrix[1, 2] = scalar_type{-2.0, 3.0};

  auto result = uni20::linalg::truncated_svd(std::move(matrix),
                                             uni20::linalg::SvdTruncationPolicy<double>{.maximum_retained_extent = 1});

  static_assert(std::same_as<typename decltype(result.singular_values)::value_type, double>);
  EXPECT_EQ(result.left_singular_vectors.rows(), 2);
  EXPECT_EQ(result.left_singular_vectors.cols(), 1);
  EXPECT_EQ(result.singular_values.extent(0), 1);
  EXPECT_EQ(result.right_singular_vectors_adjoint.rows(), 1);
  EXPECT_EQ(result.right_singular_vectors_adjoint.cols(), 3);
  EXPECT_EQ(result.truncation.available_rank, 2);
  EXPECT_EQ(result.truncation.retained_rank, 1);
  EXPECT_GT(result.truncation.discarded_weight, 0.0);
  EXPECT_LT(result.truncation.discarded_weight, 1.0);
}

TEST(TruncatedSvdTest, ScaledStatisticsAvoidIntermediateOverflow)
{
  uni20::DenseMatrix<double> matrix(2, 2);
  std::ranges::fill(matrix.storage(), 0.0);
  matrix[0, 0] = 1.0e200;
  matrix[1, 1] = 1.0e199;

  auto result =
      uni20::linalg::truncated_svd(matrix, uni20::linalg::SvdTruncationPolicy<double>{.maximum_retained_extent = 1});

  EXPECT_FALSE(uni20::isfinite(result.truncation.original_squared_norm));
  EXPECT_GT(result.truncation.original_squared_norm, 0.0);
  EXPECT_NEAR(result.truncation.discarded_weight, 1.0 / 101.0, 1.0e-15);
}

TEST(TruncatedSvdTest, ZeroAvailableRankReturnsEmptyFactors)
{
  uni20::DenseMatrix<double> matrix(0, 3);
  auto result = uni20::linalg::truncated_svd(matrix);

  EXPECT_EQ(result.left_singular_vectors.rows(), 0);
  EXPECT_EQ(result.left_singular_vectors.cols(), 0);
  EXPECT_EQ(result.singular_values.extent(0), 0);
  EXPECT_EQ(result.right_singular_vectors_adjoint.rows(), 0);
  EXPECT_EQ(result.right_singular_vectors_adjoint.cols(), 3);
  EXPECT_EQ(result.truncation.available_rank, 0);
  EXPECT_EQ(result.truncation.retained_rank, 0);
}
