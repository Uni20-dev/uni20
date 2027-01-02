#include "two_site_density.hpp"

namespace
{
using namespace uni20;
using namespace uni20::tensor_network;
using Case = test::DensityCase<test::ScalarPrecisionContext<double, false>>;

TEST(TwoSiteDensity, ProjectsRectangularChargeSectorsInBothDirections)
{
  Case{}.rectangular();
  test::DensityCase<test::ScalarPrecisionContext<double, true>>{}.rectangular();
  test::DensityCase<test::ScalarPrecisionContext<float, false>>{}.rectangular();
  test::DensityCase<test::ScalarPrecisionContext<float, true>>{}.rectangular();
}

TEST(TwoSiteDensity, RetainedNullVectorRemainsIsometric) { Case{}.rank_deficient(); }

TEST(TwoSiteDensity, HostDefaultsToSvdAndRejectsConflictingChoices)
{
  Case c;
  auto input = c.diagonal(0.5, 0.25);
  Case::Options options;
  options.truncation.maximum_retained_extent = 1;
  auto result = c.solve(input, MpsSweepDirection::left_to_right, options);
  EXPECT_EQ(result.svds, 1);
  EXPECT_EQ(result.densities, 0);
  options.truncation_method = DmrgTruncationMethod::Eigensolver;
  options.svd_driver = linalg::SvdDriver::Default;
  EXPECT_THROW(tensor_network::detail::validate_two_site_dmrg_options(options), std::invalid_argument);
}

TEST(TwoSiteDensity, SquaringCanHideANonzeroSchmidtValue)
{
  Case c;
  BlockSpace edge(c.sym, {{c.q0, 2}});
  LocalSpace physical(c.sym, {c.q0});
  Case::Center input(c.sym, Codomain{edge, physical, physical}, Domain{edge});
  auto block = input.block_by_ordinal(0);
  // T has singular values 1 and 2^-30. Every entry of T T^t rounds to 1/2.
  block[0, 0] = block[1, 1] = 0.5 + 0x1p-31;
  block[0, 1] = block[1, 0] = 0.5 - 0x1p-31;
  Case::Options options;
  options.truncation.maximum_retained_extent = 1;
  auto direct = c.solve(input, MpsSweepDirection::left_to_right, options);
  EXPECT_NEAR(direct.bond.truncation.discarded_weight, 0x1p-60, 0x1p-78);
  options.truncation_method = DmrgTruncationMethod::Eigensolver;
  auto result = c.solve(input, MpsSweepDirection::left_to_right, options);
  EXPECT_FALSE(tensor_network::detail::preserves_terminal_state(options.truncation_method, result.bond.truncation));
  uni20::axpy(result.reconstruction, -1.0, input);
  EXPECT_NEAR(uni20::norm_host(result.reconstruction), 0x1p-30, 0x1p-48);
}

TEST(TwoSiteDensity, HonorsEachClusterModeAtTheCut)
{
  Case c;
  Case::Options options;
  options.truncation.maximum_retained_extent = 2;
  // For 1/2 and 15/32 the relative gap is 1/16 in singular values and
  // 31/256 in their squares. Only the former ties at this tolerance.
  options.truncation.clusters.relative_tolerance = 3.0 / 32;
  using enum linalg::ClusterMode;
  for (double third : {0.5, 15.0 / 32})
    for (auto mode : {Keep, Split, Drop})
    {
      auto input = c.diagonal(0.5, third);
      options.truncation.clusters.mode = mode;
      options.truncation_method = DmrgTruncationMethod::Svd;
      auto direct = c.solve(input, MpsSweepDirection::right_to_left, options);
      options.truncation_method = DmrgTruncationMethod::Eigensolver;
      auto density = c.solve(input, MpsSweepDirection::right_to_left, options);
      EXPECT_EQ(density.bond.truncation.retained_rank, mode == Keep ? 3u : mode == Drop ? 1u : 2u);
      EXPECT_EQ(density.bond.truncation.retained_rank, direct.bond.truncation.retained_rank);
      EXPECT_EQ(density.bond.truncation.cluster_adjustment, direct.bond.truncation.cluster_adjustment);
      EXPECT_EQ(density.bond.truncation.discarded_weight, direct.bond.truncation.discarded_weight);
    }
}

#if UNI20_HAS_MPLAPACK_MPREAL
TEST(TwoSiteDensity, PreservesRuntimePrecision)
{
  using P = test::ScalarPrecisionContext<mpreal, false, 160>;
  EXPECT_EQ(tensor_network::detail::density_weight_limit<mpreal>(P::precision()), P::power_of_two(-147));
  test::DensityCase<P>{}.rectangular();
}
#endif
} // namespace
