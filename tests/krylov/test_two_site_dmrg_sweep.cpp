#include <uni20/tensor_network/two_site_dmrg.hpp>

#include <uni20/tensor/reshape.hpp>

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <utility>
#include <vector>

namespace
{

using Site = uni20::tensor_network::MpsSite<double, uni20::BlockSpace, uni20::LocalSpace, uni20::BlockSpace>;
using MpoSite = uni20::tensor_network::MpoSite<double, uni20::LocalSpace, uni20::LocalSpace, uni20::LocalSpace,
                                               uni20::LocalSpace, uni20::PackedSparseBlockStorage<>>;
using Mps = uni20::tensor_network::FiniteMps<double, uni20::BlockSpace, uni20::LocalSpace>;
using Mpo =
    uni20::tensor_network::FiniteMpo<double, uni20::LocalSpace, uni20::LocalSpace, uni20::PackedSparseBlockStorage<>>;
using Center = uni20::tensor_network::TwoSiteCenter<double, uni20::BlockSpace, uni20::LocalSpace, uni20::LocalSpace,
                                                    uni20::BlockSpace, uni20::PackedSparseBlockStorage<>>;
using SiteKey = typename Site::key_type;
using MpoKey = typename MpoSite::key_type;
using CenterKey = typename Center::key_type;
using EnvironmentStorage = uni20::SeparateSparseBlockStorage<>;
using EnvironmentCache = uni20::tensor_network::MpoEnvironmentCache<Mps, Mpo, EnvironmentStorage>;

template <class Storage>
concept CanOptimizeWithCenterStorage = requires(Mps& mps, Mpo const& mpo, EnvironmentCache& cache) {
  uni20::tensor_network::optimize_two_site_dmrg_bond(mps, mpo, cache, std::size_t{},
                                                     uni20::tensor_network::MpsSweepDirection::left_to_right,
                                                     uni20::tensor_network::TwoSiteDmrgOptions<double>{}, Storage{});
};

static_assert(CanOptimizeWithCenterStorage<uni20::PackedSparseBlockStorage<>>);
static_assert(CanOptimizeWithCenterStorage<uni20::PackedCompleteBlockStorage<>>);
static_assert(!CanOptimizeWithCenterStorage<uni20::AsyncSeparateSparseBlockStorage<>>);
static_assert(!CanOptimizeWithCenterStorage<uni20::PackedDiagonalBlockStorage<>>);

struct HeisenbergSpaces
{
    uni20::symmetry::Symmetry symmetry{"N:U(1)"};
    uni20::symmetry::QNum q0 = uni20::symmetry::QNum::identity(symmetry);
    uni20::symmetry::QNum q1 = uni20::symmetry::make_qnum(symmetry, {{"N", 1}});
    uni20::symmetry::QNum qminus1 = uni20::symmetry::make_qnum(symmetry, {{"N", -1}});
    uni20::BlockSpace left{symmetry, {{q0, 1}}, "left-boundary"};
    uni20::BlockSpace middle{symmetry, {{q0, 1}, {q1, 1}}, "middle-bond"};
    uni20::BlockSpace right{symmetry, {{q1, 1}}, "right-boundary"};
    uni20::LocalSpace physical{symmetry, {q0, q1}, "physical"};
    uni20::LocalSpace left_auxiliary{symmetry, {q0}, "left-mpo"};
    uni20::LocalSpace middle_auxiliary{symmetry, {q0, q1, qminus1}, "middle-mpo"};
    uni20::LocalSpace right_auxiliary{symmetry, {q0}, "right-mpo"};
};

auto make_heisenberg_mps(HeisenbergSpaces const& spaces) -> Mps
{
  Site first(spaces.symmetry, uni20::Codomain{spaces.left, spaces.physical}, uni20::Domain{spaces.middle},
             {SiteKey{{0, 0, 0}}});
  Site second(spaces.symmetry, uni20::Codomain{spaces.middle, spaces.physical}, uni20::Domain{spaces.right},
              {SiteKey{{0, 1, 0}}, SiteKey{{1, 0, 0}}});
  first.block(SiteKey{{0, 0, 0}})[0, 0] = 1.0;
  second.block(SiteKey{{0, 1, 0}})[0, 0] = 1.0;
  second.block(SiteKey{{1, 0, 0}})[0, 0] = 1.0;
  return Mps(std::vector<Site>{std::move(first), std::move(second)});
}

auto make_heisenberg_mpo(HeisenbergSpaces const& spaces) -> Mpo
{
  MpoSite first(spaces.symmetry, uni20::Codomain{spaces.left_auxiliary, spaces.physical},
                uni20::Domain{spaces.physical, spaces.middle_auxiliary},
                {MpoKey{{0, 0, 0, 0}}, MpoKey{{0, 1, 0, 1}}, MpoKey{{0, 1, 1, 0}}, MpoKey{{0, 0, 1, 2}}});
  first.block(MpoKey{{0, 0, 0, 0}})[] = 0.5;
  first.block(MpoKey{{0, 1, 1, 0}})[] = -0.5;
  first.block(MpoKey{{0, 1, 0, 1}})[] = 0.5;
  first.block(MpoKey{{0, 0, 1, 2}})[] = 0.5;

  MpoSite second(spaces.symmetry, uni20::Codomain{spaces.middle_auxiliary, spaces.physical},
                 uni20::Domain{spaces.physical, spaces.right_auxiliary},
                 {MpoKey{{0, 0, 0, 0}}, MpoKey{{0, 1, 1, 0}}, MpoKey{{1, 0, 1, 0}}, MpoKey{{2, 1, 0, 0}}});
  second.block(MpoKey{{0, 0, 0, 0}})[] = 0.5;
  second.block(MpoKey{{0, 1, 1, 0}})[] = -0.5;
  second.block(MpoKey{{1, 0, 1, 0}})[] = 1.0;
  second.block(MpoKey{{2, 1, 0, 0}})[] = 1.0;
  return Mpo(std::vector<MpoSite>{std::move(first), std::move(second)});
}

auto make_scalar_site(uni20::symmetry::Symmetry symmetry, uni20::BlockSpace const& left,
                      uni20::LocalSpace const& physical, uni20::BlockSpace const& right, double value) -> Site
{
  Site result(symmetry, uni20::Codomain{left, physical}, uni20::Domain{right}, {SiteKey{{0, 0, 0}}});
  result.block_by_ordinal(0)[0, 0] = value;
  return result;
}

auto make_scalar_mpo_site(uni20::symmetry::Symmetry symmetry, uni20::LocalSpace const& left,
                          uni20::LocalSpace const& physical, uni20::LocalSpace const& right) -> MpoSite
{
  MpoSite result(symmetry, uni20::Codomain{left, physical}, uni20::Domain{physical, right}, {MpoKey{{0, 0, 0, 0}}});
  result.block_by_ordinal(0)[] = 1.0;
  return result;
}

template <std::size_t Left, std::size_t Bond, std::size_t Right>
void expect_two_site_amplitudes(double const (&first)[Left][Bond], double const (&second)[Bond][Right],
                                double const (&expected)[Left][Right])
{
  using Storage = uni20::PackedCompleteBlockStorage<>;
  using CompleteSite =
      uni20::tensor_network::MpsSite<double, uni20::BlockSpace, uni20::LocalSpace, uni20::BlockSpace, Storage>;
  uni20::symmetry::Symmetry const symmetry{"N:U(1)"};
  auto const neutral = uni20::symmetry::QNum::identity(symmetry);
  uni20::BlockSpace const left_edge(symmetry, {{neutral, 1}}, "left edge");
  uni20::BlockSpace const bond(symmetry, {{neutral, Bond}}, "shared bond");
  uni20::BlockSpace const right_edge(symmetry, {{neutral, 1}}, "right edge");
  uni20::LocalSpace const left_spin(symmetry, std::vector(Left, neutral), "left spin");
  uni20::LocalSpace const right_spin(symmetry, std::vector(Right, neutral), "right spin");
  CompleteSite left(symmetry, uni20::Codomain{left_edge, left_spin}, uni20::Domain{bond});
  CompleteSite right(symmetry, uni20::Codomain{bond, right_spin}, uni20::Domain{right_edge});

  // Each site has one block per physical state. Its sole non-unit dense axis is the shared bond.
  for (std::size_t spin = 0; spin < Left; ++spin)
  {
    auto block = left.block_by_ordinal(spin);
    auto amplitudes = uni20::reshape_view_left(block, Bond);
    for (std::size_t k = 0; k < Bond; ++k)
      amplitudes[k] = first[spin][k];
  }
  for (std::size_t spin = 0; spin < Right; ++spin)
  {
    auto block = right.block_by_ordinal(spin);
    auto amplitudes = uni20::reshape_view_left(block, Bond);
    for (std::size_t k = 0; k < Bond; ++k)
      amplitudes[k] = second[k][spin];
  }

  auto center = uni20::tensor_network::detail::make_two_site_center<Storage>(left, right);
  ASSERT_EQ(center.codomain().template space<0>(), left_edge);
  ASSERT_EQ(center.codomain().template space<1>(), left_spin);
  ASSERT_EQ(center.codomain().template space<2>(), right_spin);
  ASSERT_EQ(center.domain().template space<0>(), right_edge);
  ASSERT_EQ(center.stored_block_count(), Left * Right);
  // Only the two physical occurrences vary in the sorted keys, in site order.
  for (std::size_t l = 0; l < Left; ++l)
    for (std::size_t r = 0; r < Right; ++r)
      EXPECT_DOUBLE_EQ((center.block_by_ordinal(l * Right + r)[0, 0]), expected[l][r]);
}

TEST(TwoSiteDmrgSweepTest, SelectsSectorDriverForTheCenter)
{
  using uni20::tensor_network::detail::dmrg_svd_driver;
  using enum uni20::linalg::SvdDriver;
  using Host = uni20::PackedCompleteBlockStorage<>;
  static_assert(dmrg_svd_driver<Host, double>({}) == DivideAndConquer);
  static_assert(dmrg_svd_driver<Host, uni20::complex<float>>({}) == DivideAndConquer);
  static_assert(dmrg_svd_driver<Host, double>(Default) == Default);
  EXPECT_THROW((dmrg_svd_driver<Host, double>(Jacobi)), std::invalid_argument);
#if UNI20_HAS_MPLAPACK_FLOAT128
  static_assert(dmrg_svd_driver<Host, uni20::float128>({}) == DivideAndConquer);
#endif
#if UNI20_HAS_MPLAPACK_FLOAT80
  static_assert(dmrg_svd_driver<Host, uni20::float80>({}) == Default);
  EXPECT_THROW((dmrg_svd_driver<Host, uni20::float80>(DivideAndConquer)), std::invalid_argument);
#endif
#if UNI20_HAS_MPLAPACK_MPREAL
  static_assert(dmrg_svd_driver<Host, uni20::mpreal>({}) == Default);
#endif
#if UNI20_BACKEND_CUDA
  using Device = uni20::ParallelPackedCompleteBlockStorage<uni20::CudaStorage>;
  static_assert(dmrg_svd_driver<Device, double>({}) == Default);
  EXPECT_THROW((dmrg_svd_driver<Device, double>(DivideAndConquer)), std::invalid_argument);
#endif
}

TEST(TwoSiteDmrgSweepTest, OnlyDetailedPhasesWaitForQueuedWork)
{
  using namespace uni20::tensor_network;
  using enum TwoSiteDmrgPerformanceEvent;
  struct Detailed : DetailedTwoSiteDmrgPerformanceMeasurements
  {
      int waits = 0;
      void synchronize_phase() { ++waits; }
  } detailed;
  struct Coarse : TwoSiteDmrgPerformanceMeasurements
  {
      int waits = 0;
      void synchronize_phase() { ++waits; }
  } coarse;

  detail::measure_dmrg_phase(detailed, effective_hamiltonian_application, [&] {
    EXPECT_EQ(detailed.waits, 1);
    EXPECT_EQ(detailed[effective_hamiltonian_application].count, 0U);
  });
  EXPECT_EQ(detailed.waits, 2);
  EXPECT_EQ(detailed[effective_hamiltonian_application].count, 1U);
  auto result = detail::measure_dmrg_phase(detailed, block_svd, [&] {
    EXPECT_EQ(detailed.waits, 3);
    return 42;
  });
  EXPECT_EQ(result, 42);
  EXPECT_EQ(detailed.waits, 4);
  EXPECT_EQ(detailed[block_svd].count, 1U);
  detail::measure_dmrg_phase(coarse, effective_hamiltonian_application, [] {});
  EXPECT_EQ(coarse.waits, 0);
  EXPECT_EQ(coarse[effective_hamiltonian_application].count, 1U);
}

TEST(TwoSiteDmrgSweepTest, ComposesRectangularSiteAmplitudesInPhysicalOrder)
{
  double const a[2][3] = {{1, 2, -1}, {-2, 0, 3}};
  double const b[3][2] = {{0, 2}, {1, -1}, {4, 0}};
  double const ab[2][2] = {{-2, 0}, {12, -4}};
  double const ba[3][3] = {{-4, 0, 6}, {3, 2, -4}, {4, 8, -4}};
  expect_two_site_amplitudes(a, b, ab);
  expect_two_site_amplitudes(b, a, ba);
}

TEST(TwoSiteDmrgSweepTest, FindsTheHeisenbergGroundStateAndRefreshesTheCompletedSide)
{
  HeisenbergSpaces spaces;
  using enum uni20::tensor_network::DmrgTruncationMethod;
  for (auto method : {Automatic, Eigensolver})
    for (auto const direction : {uni20::tensor_network::MpsSweepDirection::left_to_right,
                                 uni20::tensor_network::MpsSweepDirection::right_to_left})
    {
      Mps mps = make_heisenberg_mps(spaces);
      Mpo mpo = make_heisenberg_mpo(spaces);
      uni20::tensor_network::MpoEnvironmentCache cache(mps, mpo, 0, 0);
      auto sparse_center = uni20::contract_adjacent<1>(mps.site(0), mps.site(1));
      EXPECT_EQ(sparse_center.stored_block_count(), 1);
      EXPECT_EQ(sparse_center.legal_block_count(), 2);

      uni20::tensor_network::TwoSiteDmrgOptions<double> options;
      options.truncation_method = method;
      uni20::tensor_network::DetailedTwoSiteDmrgPerformanceMeasurements measurements;
      auto result =
          uni20::tensor_network::optimize_two_site_dmrg_bond(mps, mpo, cache, 0, direction, options, measurements);
      using enum uni20::tensor_network::TwoSiteDmrgPerformanceEvent;
      EXPECT_EQ(measurements[block_density].count, method == Eigensolver ? 1 : 0);
      EXPECT_EQ(measurements[block_svd].count, method == Eigensolver ? 0 : 1);
      auto batches = measurements.batches(method == Eigensolver ? density_sector_batch : svd_sector_batch);
      ASSERT_EQ(batches.size(), 1);
      EXPECT_EQ(batches.front().completed_items, 2);
      EXPECT_EQ(result.bond.singular_values.domain().template space<0>(), spaces.middle);
      EXPECT_EQ(result.first_site, 0);
      EXPECT_EQ(result.direction, direction);
      EXPECT_NEAR(result.local_energy, -0.75, 1.0e-12);
      EXPECT_LT(result.residual_bound, 1.0e-12);
      EXPECT_EQ(result.bond.truncation.available_rank, 2);
      EXPECT_EQ(result.bond.truncation.retained_rank, 2);
      EXPECT_EQ(mps.site(0).domain().template space<0>().label(), "middle-bond");

      auto center = uni20::contract_adjacent<1>(mps.site(0), mps.site(1));
      double const up_down = center.block(CenterKey{{0, 0, 1, 0}})[0, 0];
      double const down_up = center.block(CenterKey{{0, 1, 0, 0}})[0, 0];
      EXPECT_NEAR(up_down + down_up, 0.0, 1.0e-12);
      EXPECT_NEAR(std::abs(up_down), std::sqrt(0.5), 1.0e-12);

      EXPECT_TRUE(cache.left_cached(0));
      EXPECT_TRUE(cache.right_cached(2));
      if (direction == uni20::tensor_network::MpsSweepDirection::left_to_right)
      {
        EXPECT_TRUE(cache.left_cached(1));
        EXPECT_FALSE(cache.right_cached(1));
      }
      else
      {
        EXPECT_FALSE(cache.left_cached(1));
        EXPECT_TRUE(cache.right_cached(1));
      }
    }
}

TEST(TwoSiteDmrgSweepTest, RoundedZeroTailDoesNotCertifyATerminalDensityCut)
{
  using namespace uni20::tensor_network;
  using enum DmrgTruncationMethod;
  HeisenbergSpaces spaces;
  auto const mpo = make_heisenberg_mpo(spaces);
  // A single Krylov application leaves the product state unchanged. The
  // opposite spin pair is a legal second state with exactly zero weight.
  for (auto method : {Svd, Eigensolver})
    for (std::size_t cap : {1u, 2u})
    {
      auto mps = make_heisenberg_mps(spaces);
      MpoEnvironmentCache cache(mps, mpo, 0, 0);
      TwoSiteDmrgRunOptions<double> options;
      options.maximum_sweeps = 3;
      options.bond_options.local_solver.matvec_iterations = 1;
      options.bond_options.truncation_method = method;
      options.bond_options.truncation.maximum_retained_extent = cap;
      auto result = run_two_site_dmrg(mps, mpo, cache, options);
      bool const certified = method == Svd || cap == 2;
      EXPECT_EQ(result.converged, certified);
      EXPECT_EQ(result.sweeps.size(), certified ? 2 : 3);
      for (auto const& sweep : result.sweeps)
      {
        EXPECT_EQ(sweep.terminal_discarded_weight, 0.0);
        EXPECT_EQ(sweep.terminal_energy_is_global, certified);
      }
    }
}

TEST(TwoSiteDmrgSweepTest, TraversesEveryBondInBothDirectionsAndPreservesLabels)
{
  uni20::symmetry::Symmetry const symmetry{"N:U(1)"};
  auto const q0 = uni20::symmetry::QNum::identity(symmetry);
  uni20::LocalSpace const physical(symmetry, {q0}, "physical");
  std::array bonds{uni20::BlockSpace(symmetry, {{q0, 1}}, "b0"), uni20::BlockSpace(symmetry, {{q0, 1}}, "b1"),
                   uni20::BlockSpace(symmetry, {{q0, 1}}, "b2"), uni20::BlockSpace(symmetry, {{q0, 1}}, "b3")};
  std::array auxiliaries{uni20::LocalSpace(symmetry, {q0}, "a0"), uni20::LocalSpace(symmetry, {q0}, "a1"),
                         uni20::LocalSpace(symmetry, {q0}, "a2"), uni20::LocalSpace(symmetry, {q0}, "a3")};
  Mps mps(std::vector<Site>{make_scalar_site(symmetry, bonds[0], physical, bonds[1], 2.0),
                            make_scalar_site(symmetry, bonds[1], physical, bonds[2], 3.0),
                            make_scalar_site(symmetry, bonds[2], physical, bonds[3], 4.0)});
  Mpo mpo(std::vector<MpoSite>{make_scalar_mpo_site(symmetry, auxiliaries[0], physical, auxiliaries[1]),
                               make_scalar_mpo_site(symmetry, auxiliaries[1], physical, auxiliaries[2]),
                               make_scalar_mpo_site(symmetry, auxiliaries[2], physical, auxiliaries[3])});
  uni20::tensor_network::MpoEnvironmentCache cache(mps, mpo, 0, 0);

  auto rightward = uni20::tensor_network::sweep_two_site_dmrg(mps, mpo, cache,
                                                              uni20::tensor_network::MpsSweepDirection::left_to_right);
  ASSERT_EQ(rightward.size(), 2);
  EXPECT_EQ(rightward[0].first_site, 0);
  EXPECT_EQ(rightward[1].first_site, 1);
  EXPECT_EQ(mps.revision(0), 1);
  EXPECT_EQ(mps.revision(1), 2);
  EXPECT_EQ(mps.revision(2), 1);
  EXPECT_EQ(mps.site(0).domain().template space<0>().label(), "b1");
  EXPECT_EQ(mps.site(1).domain().template space<0>().label(), "b2");
  EXPECT_TRUE(cache.left_cached(0));
  EXPECT_TRUE(cache.left_cached(1));
  EXPECT_TRUE(cache.left_cached(2));
  EXPECT_TRUE(cache.right_cached(3));

  auto leftward = uni20::tensor_network::sweep_two_site_dmrg(mps, mpo, cache,
                                                             uni20::tensor_network::MpsSweepDirection::right_to_left);
  ASSERT_EQ(leftward.size(), 2);
  EXPECT_EQ(leftward[0].first_site, 1);
  EXPECT_EQ(leftward[1].first_site, 0);
  EXPECT_EQ(mps.revision(0), 2);
  EXPECT_EQ(mps.revision(1), 4);
  EXPECT_EQ(mps.revision(2), 2);
  EXPECT_EQ(mps.site(0).domain().template space<0>().label(), "b1");
  EXPECT_EQ(mps.site(1).domain().template space<0>().label(), "b2");
  EXPECT_TRUE(cache.left_cached(0));
  EXPECT_TRUE(cache.right_cached(1));
  EXPECT_TRUE(cache.right_cached(2));
  EXPECT_TRUE(cache.right_cached(3));
}

TEST(TwoSiteDmrgSweepTest, RejectsAChainMismatchedCacheBeforeMutation)
{
  HeisenbergSpaces spaces;
  Mps attached_mps = make_heisenberg_mps(spaces);
  Mps other_mps = make_heisenberg_mps(spaces);
  Mpo mpo = make_heisenberg_mpo(spaces);
  uni20::tensor_network::MpoEnvironmentCache cache(attached_mps, mpo, 0, 0);

  EXPECT_THROW((static_cast<void>(uni20::tensor_network::optimize_two_site_dmrg_bond(
                   other_mps, mpo, cache, 0, uni20::tensor_network::MpsSweepDirection::left_to_right))),
               std::invalid_argument);
  EXPECT_EQ(other_mps.revision(0), 0);
  EXPECT_EQ(other_mps.revision(1), 0);
}

} // namespace
