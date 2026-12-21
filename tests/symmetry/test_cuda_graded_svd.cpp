#include <gtest/gtest.h>
#include <uni20/symmetry/block_tensor_svd.hpp>
#include <uni20/symmetry/block_tensor_transfer.hpp>
#include <uni20/symmetry/u1.hpp>

#include <array>
#include <cstdint>

namespace
{
using namespace uni20;
constexpr index_type order = 48;
constexpr index_type kept = 30;
constexpr BlockKey<2> key{{0, 0}};

// Two fixed Householder reflections hide the singular vectors. The leading
// 31 values descend geometrically from 1 to last, then halve at each step.
template <class T> auto graded_map(double last, bool phases)
{
  using R = make_real_t<T>;
  symmetry::Symmetry const sym{"N:U(1)"};
  BlockSpace const x(sym, {{symmetry::QNum::identity(sym), order}}, "x");
  using Map = BlockTensor<T, Codomain<BlockSpace>, Domain<BlockSpace>, PackedCompleteBlockStorage<>>;
  Map a(sym, Codomain{x}, Domain{x});
  auto block = a.block(key);
  std::uint64_t state = 7;
  auto next = [&] {
    state = state * 6364136223846793005ULL + 1442695040888963407ULL;
    return static_cast<double>(state >> 11) * 0x1p-53 - 0.5;
  };
  std::array<double, order> s{}, left{}, right{};
  double left_norm2 = 0, right_norm2 = 0;
  for (index_type i = 0; i < order; ++i)
  {
    s[i] = i <= kept ? math::pow(last, double(i) / kept) : last * math::pow(0.5, double(i - kept));
    left[i] = next();
    right[i] = next();
    left_norm2 += left[i] * left[i];
    right_norm2 += right[i] * right[i];
  }
  for (index_type i = 0; i < order; ++i)
    for (index_type j = 0; j < order; ++j)
    {
      double entry = 0;
      for (index_type k = 0; k < order; ++k)
      {
        double const u = (i == k) - 2 * left[i] * left[k] / left_norm2;
        double const v = (k == j) - 2 * right[k] * right[j] / right_norm2;
        entry += u * s[k] * v;
      }
      block[i, j] = T(R(entry));
      if constexpr (Complex<T>)
      {
        if (phases && j % 2) block[i, j] *= T{0, 1};
      }
    }
  return a;
}

// Measure both halves independently. The errors in U and Vh can cancel
// in the reconstructed product even when neither factor is an isometry.
template <class Factor> double gram_defect(Factor const& factor, bool columns)
{
  auto host = to_host(factor);
  auto b = host.block(key);
  double maximum = 0;
  for (index_type i = 0; i < kept; ++i)
    for (index_type j = 0; j <= i; ++j)
    {
      cdouble dot{};
      for (index_type t = 0; t < order; ++t)
      {
        cdouble const x(columns ? b[t, i] : b[i, t]);
        cdouble const y(columns ? b[t, j] : b[j, t]);
        dot += uni20::conj(x) * y;
      }
      double const error = math::abs(dot - cdouble(i == j));
      if (!uni20::isfinite(error))
      {
        ADD_FAILURE() << "Nonfinite Gram entry";
        return numeric_limits<double>::infinity();
      }
      maximum = std::max(maximum, error);
    }
  return maximum;
}

template <class T> class GradedCudaSvd : public ::testing::Test {};
using Scalars = ::testing::Types<float, cfloat, double, cdouble>;
TYPED_TEST_SUITE(GradedCudaSvd, Scalars);

TYPED_TEST(GradedCudaSvd, BothFactorsMatchFullDeviceOrthogonality)
{
  using T = TypeParam;
  using R = make_real_t<T>;
  int devices{};
  if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) GTEST_SKIP() << "CUDA device unavailable";
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}, .streams_per_device = 2});
  auto& resources = runtime.device_resources(0);
  auto check = [&](double last, bool phases) {
    SCOPED_TRACE(::testing::Message() << "last=" << last << " phases=" << phases);
    auto input = to_device(graded_map<T>(last, phases), resources);
    BlockSvdReport report;
    linalg::SvdTruncationPolicy<R> policy{.maximum_retained_extent = kept};
    auto [u, s, vh, info] = linalg::truncated_svd(input, policy, {}, &report);
    ASSERT_EQ(info.retained_rank, kept);
    ASSERT_EQ(report.size(), 1u);
    EXPECT_EQ(report.front().driver, BlockSvdDriver::SelectedEigh);
    EXPECT_EQ(report.front().computed_rank, kept + 1);
    // A normalized cutoff requires the whole spectrum. Zero preserves the same rank cap.
    policy.normalized_squared_singular_value_cutoff = R{};
    auto [left, values, right, reference] = linalg::truncated_svd(input, policy, {}, &report);
    ASSERT_EQ(reference.retained_rank, kept);
    ASSERT_EQ(report.size(), 1u);
    EXPECT_EQ(report.front().driver, BlockSvdDriver::Gesvd);
    // Allow one ulp at unity when comparing two rounded Gram matrices.
    double const eps = numeric_limits<R>::epsilon();
    EXPECT_LE(gram_defect(u, true), gram_defect(left, true) + eps);
    EXPECT_LE(gram_defect(vh, false), gram_defect(right, false) + eps);
    EXPECT_NEAR(info.discarded_weight, reference.discarded_weight, 32 * eps);
  };
  if constexpr (std::same_as<R, float>) check(1e-3, false);
  double const last = std::same_as<R, float> ? 4e-4 : 2e-8;
  check(last, false);
  if constexpr (Complex<T>) check(last, true);
}
} // namespace
