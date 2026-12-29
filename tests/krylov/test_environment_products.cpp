#include "environment_products.hpp"
#include <uni20/async/tbb_scheduler.hpp>

namespace
{
template <class P> void check_orders()
{
  uni20::async::TbbScheduler scheduler(4);
  uni20::async::ScopedScheduler scoped(&scheduler);
  for (bool left : {false, true})
    for (bool bra_first : {false, true})
      uni20::test::check_environment_products<P>(left, bra_first);
}

TEST(EnvironmentProducts, SharingBreaksThePerTermTie)
{
  using namespace uni20;
  using namespace uni20::tensor_network;
  using Site = MpsSite<double, BlockSpace, LocalSpace, BlockSpace>;
  using Mpo = MpoSite<double, LocalSpace, LocalSpace, LocalSpace, LocalSpace>;
  symmetry::Symmetry const sym{"N:U(1)"};
  auto const q = symmetry::QNum::identity(sym);
  BlockSpace const bond(sym, {{q, 1}});
  LocalSpace const channels(sym, {q, q});
  auto e = make_identity_mpo_environment<double>(bond, channels, 0);
  Site site(sym, Codomain{bond, channels}, Domain{bond}, {BlockKey<3>{{0, 0, 0}}, BlockKey<3>{{0, 1, 0}}});
  Mpo mpo(sym, Codomain{channels, channels}, Domain{channels, channels},
          {BlockKey<4>{{0, 0, 0, 0}}, BlockKey<4>{{0, 1, 0, 0}}, BlockKey<4>{{0, 0, 0, 1}}, BlockKey<4>{{0, 1, 0, 1}}});
  for (int i = 0; i < 4; ++i)
    mpo.block_by_ordinal(i)[] = 1;
  // Four scalar terms. Ket first takes 1 + 4 products, bra first takes 2 + 2.
  using Direction = tensor_network::detail::EnvironmentUpdateDirection;
  auto plan = tensor_network::detail::make_environment_update_plan<Direction::left, SeparateSparseBlockStorage<>>(
      e, site, mpo, site);
  EXPECT_EQ(plan.terms.size(), 4);
  EXPECT_TRUE(plan.bra_first);
}

TEST(EnvironmentProducts, RealBothOrders) { check_orders<uni20::test::ScalarPrecisionContext<double, false>>(); }

TEST(EnvironmentProducts, ConjugatesOnlyBraInBothOrders)
{
  check_orders<uni20::test::ScalarPrecisionContext<double, true>>();
}
#if UNI20_HAS_MPREAL
TEST(EnvironmentProducts, FinitePrecision)
{
  check_orders<uni20::test::ScalarPrecisionContext<uni20::mpreal, false, 160>>();
  check_orders<uni20::test::ScalarPrecisionContext<uni20::mpreal, true, 160>>();
}
#endif
} // namespace
