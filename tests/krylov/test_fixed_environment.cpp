#include "../numerics/scalar_precision_context.hpp"
#include <uni20/async/tbb_scheduler.hpp>
#include <uni20/tensor_network/two_site_effective_hamiltonian.hpp>

#include <gtest/gtest.h>

namespace
{

template <class P> void check_fixed_environments()
{
  using namespace uni20;
  using namespace uni20::tensor_network;
  using S = typename P::scalar_type;
  using Storage = ParallelPackedSparseBlockStorage<>;
  using Center = TwoSiteCenter<S, BlockSpace, LocalSpace, LocalSpace, BlockSpace, Storage>;
  using Env = MpoEnvironment<S, BlockSpace, Dual<LocalSpace>, BlockSpace, Storage>;
  using Mpo = MpoSite<S, LocalSpace, LocalSpace, LocalSpace, LocalSpace>;
  async::TbbScheduler scheduler(4);
  async::ScopedScheduler scoped(&scheduler);
  symmetry::Symmetry const sym{"N:U(1)"};
  auto const q = symmetry::QNum::identity(sym);
  BlockSpace const bond(sym, {{q, 2}});
  LocalSpace const edge(sym, {q, q, q, q}), middle(sym, {q, q}), p(sym, {q, q}), s(sym, {q});
  Center b(sym, Codomain{bond, p, s}, Domain{bond}, {BlockKey<4>{{0, 0, 0, 0}}, BlockKey<4>{{0, 1, 0, 0}}},
           P::precision());
  Env a(sym, Codomain{bond, dual(edge)}, Domain{bond},
        {BlockKey<3>{{0, 0, 0}}, BlockKey<3>{{0, 1, 0}}, BlockKey<3>{{0, 2, 0}}, BlockKey<3>{{0, 3, 0}}},
        P::precision());
  auto c = a.allocate_like();
  for (int i = 0; i < 4; ++i)
  {
    a.block_by_ordinal(i)[0, 0] = P::scalar(i + 1, 1);
    a.block_by_ordinal(i)[1, 0] = P::scalar(2, -1);
    c.block_by_ordinal(i)[0, 0] = P::scalar(i == 1 ? 6 : 2, i == 1 ? 3 : 1);
    c.block_by_ordinal(i)[1, 0] = P::scalar(3 - i, -i);
  }

  // Two center blocks need the same two sums. A0 uses C0, C1 and C2.
  // A1 and A2 also use C2. Keep B*C2 shared and leave channel 3 unused.
  Mpo first(sym, Codomain{edge, p}, Domain{p, middle},
            {BlockKey<4>{{0, 0, 0, 0}}, BlockKey<4>{{1, 0, 0, 1}}, BlockKey<4>{{2, 0, 0, 1}}, BlockKey<4>{{0, 1, 1, 0}},
             BlockKey<4>{{1, 1, 1, 1}}, BlockKey<4>{{2, 1, 1, 1}}},
            P::precision());
  Mpo second(
      sym, Codomain{middle, s}, Domain{s, edge},
      {BlockKey<4>{{0, 0, 0, 0}}, BlockKey<4>{{0, 0, 0, 1}}, BlockKey<4>{{0, 0, 0, 2}}, BlockKey<4>{{1, 0, 0, 2}}},
      P::precision());
  using Key = typename Mpo::key_type;
  for (std::size_t i : {0U, 1U})
  {
    first.block(Key{{0, i, i, 0}})[] = P::scalar(1);
    first.block(Key{{1, i, i, 1}})[] = P::scalar(3, -1);
    first.block(Key{{2, i, i, 1}})[] = P::scalar(-3, 1);
  }
  second.block(Key{{0, 0, 0, 0}})[] = P::scalar(3);
  second.block(Key{{0, 0, 0, 1}})[] = P::scalar(-1);
  second.block(Key{{0, 0, 0, 2}})[] = P::scalar(1, 1);
  second.block(Key{{1, 0, 0, 2}})[] = P::scalar(1);
  auto prepared = make_two_site_effective_hamiltonian(b, a, first, second, c);
  auto op = std::move(prepared);
  EXPECT_EQ(op.term_count(), 10);
  EXPECT_EQ(op.combined_environment_count(), 2);
  EXPECT_EQ(op.prepared_intermediate_count(), 4);
  auto expected = b.allocate_like();
  auto actual = b.allocate_like();
  auto original = prepare_rabc_contract(expected, op.plan(), a, b, c);
  EXPECT_EQ(original.intermediate_count(), 6);
  for (int k : {1, 3})
  {
    b.block_by_ordinal(0)[0, 0] = P::scalar(k, 1);
    b.block_by_ordinal(1)[0, 0] = P::scalar(-k, 2);
    original(expected, a, b, c);
    op(actual, b);
    for (int i = 0; i < 2; ++i)
      for (int j = 0; j < 2; ++j)
        for (int l = 0; l < 2; ++l)
        {
          auto const value = actual.block_by_ordinal(i)[j, l];
          P::expect_precision(value);
          EXPECT_EQ(value, (expected.block_by_ordinal(i)[j, l]));
        }
  }
  // The generic prepared contraction must read replacement environments,
  // even for terms that the fixed operation can combine.
  auto zero = a.allocate_like();
  EXPECT_NE((expected.block_by_ordinal(0)[0, 1]), P::scalar(0));
  original(actual, zero, b, c);
  EXPECT_EQ((actual.block_by_ordinal(0)[0, 1]), P::scalar(0));
  original(actual, a, b, zero);
  EXPECT_EQ((actual.block_by_ordinal(0)[0, 1]), P::scalar(0));

  // The same C blocks with different weights require distinct sums.
  first.block(Key{{0, 1, 1, 0}})[] = P::scalar(2, 1);
  auto distinct = make_two_site_effective_hamiltonian(b, a, first, second, c);
  EXPECT_EQ(distinct.combined_environment_count(), 3);
  distinct(actual, b);
  auto reference = prepare_rabc_contract(expected, distinct.plan(), a, b, c);
  reference(expected, a, b, c);
  EXPECT_EQ((actual.block_by_ordinal(1)[0, 1]), (expected.block_by_ordinal(1)[0, 1]));
}

TEST(FixedEnvironment, CombinesBothSidesAndPreservesSharedProducts)
{
  check_fixed_environments<uni20::test::ScalarPrecisionContext<double, true>>();
}
#if UNI20_HAS_MPREAL
TEST(FixedEnvironment, FinitePrecision)
{
  check_fixed_environments<uni20::test::ScalarPrecisionContext<uni20::mpreal, false, 160>>();
}
#endif
} // namespace
