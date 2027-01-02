#include "../numerics/precision_cases.hpp"
#include <uni20/models/spin_half_heisenberg.hpp>
#include <uni20/tensor_network/two_site_dmrg.hpp>

#include <gtest/gtest.h>

#include <cstddef>
#include <stdexcept>

namespace
{
using namespace uni20;
using namespace uni20::models;
using namespace uni20::tensor_network;
using namespace uni20::test;

template <class S>
concept CanSweep =
    requires(SpinHalfU1Mps<S>& mps, SpinHalfU1Mpo<S> const& mpo,
             MpoEnvironmentCache<SpinHalfU1Mps<S>, SpinHalfU1Mpo<S>>& cache) { run_two_site_dmrg(mps, mpo, cache); };

#if UNI20_HAS_FLOAT80 && !UNI20_HAS_MPLAPACK_FLOAT80
static_assert(!CanSweep<float80>);
#endif
#if UNI20_HAS_FLOAT80 && !UNI20_HAS_MPLAPACK_FLOAT80_COMPLEX
static_assert(!CanSweep<uni20::complex<float80>>);
#endif
#if UNI20_HAS_MPREAL && !UNI20_HAS_MPLAPACK_MPREAL
static_assert(!CanSweep<mpreal>);
static_assert(!CanSweep<uni20::complex<mpreal>>);
#endif

template <class C, class Storage, class Center> void check_sweeps(DmrgTruncationMethod method)
{
  using S = typename C::scalar_type;
  using R = typename C::real_type;
  auto const p = C::precision();
  auto const local = make_spin_half_u1_site();
  auto mps = make_neel_product_mps<S, Storage>(4, local, p);
  auto const mpo = make_spin_half_heisenberg_mpo<S>(4, local, p);
  MpoEnvironmentCache cache(mps, mpo, 0, 0);
  EXPECT_EQ(precision_of(cache.left_environment(0)), p);
  EXPECT_EQ(precision_of(cache.right_environment(4)), p);

  TwoSiteDmrgRunOptions<R> options;
  options.maximum_sweeps = 12;
  options.bond_options.truncation_method = method;
  if constexpr (C::runtime && C::digits() == 128)
    options.energy_tolerance = (R{100} * C::epsilon()).at(Precision::bits(64));
  options.bond_options.truncation.maximum_retained_extent = 4;
  auto const result = run_two_site_dmrg(mps, mpo, cache, options, Center{});
  ASSERT_TRUE(result.converged);
  ASSERT_GE(result.sweeps.size(), 2u);
  for (auto const& sweep : result.sweeps)
  {
    EXPECT_EQ(sweep.direction,
              sweep.sweep_index % 2 == 0 ? MpsSweepDirection::left_to_right : MpsSweepDirection::right_to_left);
    C::expect_precision(sweep.terminal_local_energy);
    C::expect_precision(sweep.terminal_discarded_weight);
    C::expect_precision(sweep.maximum_discarded_weight);
    C::expect_precision(sweep.maximum_residual_bound);
    EXPECT_TRUE(sweep.terminal_energy_is_global);
    EXPECT_EQ(sweep.maximum_discarded_weight, R{});
  }
  ASSERT_TRUE(result.sweeps.back().energy_change.has_value());
  C::expect_precision(*result.sweeps.back().energy_change);
  // The open four-spin chain has a non-dyadic ground energy. Check both
  // the last solve and an independent contraction of the installed sites.
  R const energy = -(R{3} + R{2} * math::sqrt(C::real(3))) / R{4};
  R const tolerance = R{256} * C::epsilon();
  EXPECT_LE(math::abs(result.sweeps.back().terminal_local_energy - energy), tolerance);
  for (std::size_t site = 0; site < mps.size(); ++site)
    EXPECT_EQ(precision_of(mps.site(site)), p);
  auto const& expectation = cache.left_environment(4);
  EXPECT_EQ(precision_of(expectation), p);
  EXPECT_LE((math::abs(expectation.block_by_ordinal(0)[0, 0] - S{energy})), tolerance);
}

template <class C, class Storage = PackedSparseBlockStorage<>, class Center = Storage> void check_sweeps()
{
  check_sweeps<C, Storage, Center>(DmrgTruncationMethod::Svd);
  check_sweeps<C, Storage, Center>(DmrgTruncationMethod::Eigensolver);
}

#if UNI20_HAS_MPLAPACK_FLOAT80
TEST(TwoSiteDmrgPrecision, Binary80) { check_sweeps<PrecisionCase<PrecisionKind::float80, false>>(); }
#endif
#if UNI20_HAS_MPLAPACK_FLOAT80_COMPLEX
TEST(TwoSiteDmrgPrecision, ComplexBinary80) { check_sweeps<PrecisionCase<PrecisionKind::float80, true>>(); }
#endif
#if UNI20_HAS_MPLAPACK_MPREAL
TEST(TwoSiteDmrgPrecision, Mpfr128)
{
  check_sweeps<PrecisionCase<PrecisionKind::mp128, false>, SeparateSparseBlockStorage<>>();
}

TEST(TwoSiteDmrgPrecision, Mpfr256)
{
  check_sweeps<PrecisionCase<PrecisionKind::mp256, false>, SeparateSparseBlockStorage<>>();
}

TEST(TwoSiteDmrgPrecision, Mpc128)
{
  check_sweeps<PrecisionCase<PrecisionKind::mp128, true>, PackedSparseBlockStorage<>, PackedCompleteBlockStorage<>>();
}

TEST(TwoSiteDmrgPrecision, Mpc256)
{
  check_sweeps<PrecisionCase<PrecisionKind::mp256, true>, PackedSparseBlockStorage<>, PackedCompleteBlockStorage<>>();
}

TEST(TwoSiteDmrgPrecision, TruncatedNeelBondAt256Bits)
{
  using C = PrecisionCase<PrecisionKind::mp256, false>;
  using R = C::real_type;
  auto const p = C::precision();
  auto const local = make_spin_half_u1_site();
  auto mps = make_neel_product_mps<R, SeparateSparseBlockStorage<>>(3, local, p);
  auto const mpo = make_spin_half_heisenberg_mpo<R>(3, local, p);
  MpoEnvironmentCache cache(mps, mpo, 0, 0);
  TwoSiteDmrgRunOptions<R> options;
  options.maximum_sweeps = 2;
  // A stored 53-bit threshold alone must select rank one at 256 bits.
  options.bond_options.truncation.maximum_discarded_weight = R("0.3", Precision::bits(53));
  auto const result = run_two_site_dmrg(mps, mpo, cache, options);

  // With the outer spin up, each bond sees [[-1/2, 1/2], [1/2, 0]]
  // in the Neel and flipped basis. Rank one retains the Neel component.
  R const weight = (R{1} - R{1} / math::sqrt(C::real(5))) / R{2};
  ASSERT_EQ(result.sweeps.size(), 2u);
  EXPECT_FALSE(result.converged);
  for (auto const& sweep : result.sweeps)
  {
    EXPECT_EQ(sweep.maximum_bond_dimension, 1u);
    EXPECT_FALSE(sweep.terminal_energy_is_global);
    C::expect_precision(sweep.terminal_discarded_weight);
    EXPECT_LE(math::abs(sweep.terminal_discarded_weight - weight), R{64} * C::epsilon());
    EXPECT_LE(math::abs(sweep.maximum_discarded_weight - weight), R{64} * C::epsilon());
  }
}
#endif

#if UNI20_HAS_MPREAL
TEST(SpinHalfHeisenbergPrecision, RoundsCoefficientsOnceAndRefusesShortOperands)
{
  auto const local = make_spin_half_u1_site();
  auto const high = Precision::bits(320);
  auto const exchange = mpreal(1, high) / mpreal{3};
  auto const field = mpreal(1, high) / mpreal{7};
  for (auto const p : {Precision::bits(128), Precision::bits(256)})
  {
    auto const mpo = make_spin_half_heisenberg_mpo<mpreal>(3, local, exchange, field, p);
    auto const& bulk = mpo.site(1);
    EXPECT_EQ(precision_of(bulk), p);
    EXPECT_EQ((bulk.block(BlockKey<4>{{1, 1, 0, 4}})[]), exchange.at(p) / mpreal{2});
    EXPECT_EQ((bulk.block(BlockKey<4>{{0, 1, 1, 4}})[]), -field.at(p) / mpreal{2});
    auto const low = mpreal(1, Precision::bits(96));
    EXPECT_THROW((void)make_spin_half_heisenberg_mpo<mpreal>(3, local, low, field, p), std::invalid_argument);
    EXPECT_THROW((void)make_spin_half_heisenberg_mpo<mpreal>(3, local, exchange, low, p), std::invalid_argument);
  }
}
#endif
} // namespace
