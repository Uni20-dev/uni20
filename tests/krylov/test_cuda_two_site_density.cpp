#include "two_site_density.hpp"
#include <uni20/async/debug_scheduler.hpp>
#include <uni20/backend/cuda/runtime.hpp>
#include <uni20/storage/cuda_storage.hpp>

namespace
{
using namespace uni20;
using namespace uni20::tensor_network;
using P = test::ScalarPrecisionContext<double, false>;
using Case = test::DensityCase<P, CudaStorage>;
using enum MpsSweepDirection;

class CudaTwoSiteDensity : public testing::Test {
  protected:
    void SetUp() override
    {
      int count = 0;
      if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) GTEST_SKIP() << "CUDA device unavailable";
    }
};

TEST_F(CudaTwoSiteDensity, ProjectsBothDirectionsAndKeepsNullVectors)
{
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}, .streams_per_device = 4});
  uni20::cuda::ScopedDevice guard(0);
  async::DebugScheduler scheduler;
  async::ScopedScheduler installed(&scheduler);
  Case{}.rectangular();
  Case{}.rank_deficient();
  test::DensityCase<test::ScalarPrecisionContext<double, true>, CudaStorage>{}.rectangular();
  test::DensityCase<test::ScalarPrecisionContext<float, false>, CudaStorage>{}.rectangular();
  test::DensityCase<test::ScalarPrecisionContext<float, true>, CudaStorage>{}.rectangular();
}

TEST_F(CudaTwoSiteDensity, AutomaticUsesTheMeasuredOrRequestedWeight)
{
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}, .streams_per_device = 4});
  uni20::cuda::ScopedDevice guard(0);
  async::DebugScheduler scheduler;
  async::ScopedScheduler installed(&scheduler);
  Case c;
  Case::Options options;
  options.truncation.maximum_retained_extent = 1;
  double const limit = 4096 * P::epsilon();
  for (auto direction : {left_to_right, right_to_left})
    for (int units : {4095, 4097})
    {
      double const tail = units * P::epsilon();
      auto input = c.diagonal(math::sqrt(tail), 0.0);
      auto result = c.solve(input, direction, options);
      EXPECT_EQ(result.densities, 1);
      EXPECT_EQ(result.svds, tail < limit ? 1 : 0);
      EXPECT_EQ(result.bond.truncation.retained_rank, 1);
      EXPECT_NEAR(result.bond.truncation.discarded_weight, tail / (1 + tail), 32 * P::epsilon() * tail);
      c.check_isometry(result.isometry, direction);
    }

  // The chosen tail lies below both the requested cutoff and the accuracy
  // limit. Only the request permits accepting the eigensolver here.
  auto input = c.diagonal(math::sqrt(4095 * P::epsilon()), 0.0);
  options.truncation.maximum_retained_extent = 3;
  options.truncation.maximum_discarded_weight = 1e-12;
  auto accepted = c.solve(input, left_to_right, options, math::sqrt(4095 * P::epsilon()));
  EXPECT_EQ(accepted.densities, 1);
  EXPECT_EQ(accepted.svds, 0);
  EXPECT_EQ(accepted.bond.truncation.retained_rank, 1);
  EXPECT_GT(accepted.bond.truncation.discarded_weight, 9e-13);
  EXPECT_LT(accepted.bond.truncation.discarded_weight, limit);

  options.truncation.maximum_discarded_weight = 1e-14;
  auto tight = c.solve(input, left_to_right, options);
  EXPECT_EQ(tight.densities, 0);
  EXPECT_EQ(tight.svds, 1);
  EXPECT_EQ(tight.bond.truncation.retained_rank, 2);

  options.truncation.maximum_retained_extent = 1;
  auto capped = c.solve(c.diagonal(0.25, 0.0), left_to_right, options);
  EXPECT_EQ(capped.densities, 1);
  EXPECT_EQ(capped.svds, 0);
  EXPECT_GT(capped.bond.truncation.discarded_weight, limit);

  // A tail that easily qualifies in fp64 can still need the SVD in fp32.
  using Single = test::DensityCase<test::ScalarPrecisionContext<float, false>, CudaStorage>;
  Single single;
  Single::Options fp32;
  fp32.truncation.maximum_retained_extent = 1;
  auto small = single.solve(single.diagonal(0.01f, 0.0f), right_to_left, fp32);
  EXPECT_EQ(small.densities, 1);
  EXPECT_EQ(small.svds, 1);
  EXPECT_GT(small.bond.truncation.discarded_weight, 9.0e-5f);
  auto large = single.solve(single.diagonal(0.04f, 0.0f), right_to_left, fp32);
  EXPECT_EQ(large.densities, 1);
  EXPECT_EQ(large.svds, 0);
  EXPECT_GT(large.bond.truncation.discarded_weight, 1.5e-3f);
}

TEST_F(CudaTwoSiteDensity, SmallCorrectionExcludesRankOnlyAndTightBudgetTrials)
{
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}, .streams_per_device = 4});
  uni20::cuda::ScopedDevice guard(0);
  async::DebugScheduler scheduler;
  async::ScopedScheduler installed(&scheduler);
  Case c;
  Case::Options options;
  options.truncation.maximum_retained_extent = 1;
  double const correction = math::sqrt(512 * P::epsilon());
  auto input = c.diagonal(correction, 0.0);
  auto direct = c.solve(input, left_to_right, options, correction);
  EXPECT_EQ(direct.densities, 0);
  EXPECT_EQ(direct.svds, 1);

  options.truncation.clusters.mode = linalg::ClusterMode::Drop;
  auto trial = c.solve(input, left_to_right, options, correction);
  EXPECT_EQ(trial.densities, 1);
  EXPECT_EQ(trial.svds, 1);
  EXPECT_EQ(direct.bond.truncation.discarded_weight, trial.bond.truncation.discarded_weight);

  options.truncation.clusters.mode = linalg::ClusterMode::Keep;
  options.truncation.maximum_discarded_weight = 1e-14;
  auto tight = c.solve(input, left_to_right, options, correction);
  EXPECT_EQ(tight.densities, 0);
  EXPECT_EQ(tight.svds, 1);
  EXPECT_GT(tight.bond.truncation.discarded_weight, 1e-14);
  EXPECT_EQ(tight.bond.truncation.discarded_weight, direct.bond.truncation.discarded_weight);
  auto uncertain = c.solve(input, left_to_right, options, 1.0);
  EXPECT_EQ(uncertain.densities, 1);
  EXPECT_EQ(uncertain.svds, 1);
  EXPECT_EQ(uncertain.bond.truncation.discarded_weight, tight.bond.truncation.discarded_weight);

  options.truncation.maximum_discarded_weight = 1e-12;
  auto accepted = c.solve(input, left_to_right, options, correction);
  EXPECT_EQ(accepted.densities, 1);
  EXPECT_EQ(accepted.svds, 0);
}

TEST_F(CudaTwoSiteDensity, AutomaticBypassesWhenNoCutIsPossibleOrADriverIsSpecified)
{
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}, .streams_per_device = 4});
  uni20::cuda::ScopedDevice guard(0);
  async::DebugScheduler scheduler;
  async::ScopedScheduler installed(&scheduler);
  Case c;
  auto input = c.diagonal(0.5, 0.25);
  Case::Options options;
  auto full = c.solve(input, right_to_left, options);
  EXPECT_EQ(full.densities, 0);
  EXPECT_EQ(full.svds, 1);
  EXPECT_EQ(full.bond.truncation.retained_rank, 3);

  options.truncation.maximum_retained_extent = 1;
  options.svd_driver = linalg::SvdDriver::Default;
  auto direct = c.solve(input, right_to_left, options);
  EXPECT_EQ(direct.densities, 0);
  EXPECT_EQ(direct.svds, 1);
  EXPECT_EQ(direct.bond.truncation.retained_rank, 1);
}
} // namespace
