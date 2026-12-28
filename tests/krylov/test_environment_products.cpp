#include "../numerics/scalar_precision_context.hpp"
#include <uni20/async/tbb_scheduler.hpp>
#include <uni20/tensor_network/environment.hpp>

#include <gtest/gtest.h>

namespace
{

template <class P> void check_environment_products(bool left, bool bra_first)
{
  using namespace uni20;
  using namespace uni20::tensor_network;
  using S = typename P::scalar_type;
  using Storage = ParallelPackedSparseBlockStorage<>;
  using Site = MpsSite<S, BlockSpace, LocalSpace, BlockSpace>;
  using Env = MpoEnvironment<S, BlockSpace, Dual<LocalSpace>, BlockSpace>;
  using Mpo = MpoSite<S, LocalSpace, LocalSpace, LocalSpace, LocalSpace>;
  symmetry::Symmetry const sym{"N:U(1)"};
  auto const q = symmetry::QNum::identity(sym);
  LocalSpace const physical(sym, {q, q}), channels(sym, {q, q});

  // One site shrinks from 4 to 2 and the other grows from 2 to 3.
  // Four distinct products in each stage cost 112 vs 192 multiply-adds.
  int const m = bra_first ? 2 : 3, n = bra_first ? 3 : 2;
  int const u = bra_first ? 4 : 2, v = bra_first ? 2 : 4;
  BlockSpace const x(sym, {{q, static_cast<std::size_t>(u)}}), y(sym, {{q, static_cast<std::size_t>(v)}}),
      a(sym, {{q, static_cast<std::size_t>(m)}}), c(sym, {{q, static_cast<std::size_t>(n)}});
  std::vector<BlockKey<3>> keys{BlockKey<3>{{0, 0, 0}}, BlockKey<3>{{0, 1, 0}}};
  Env e(sym, Codomain{x, dual(channels)}, Domain{y}, keys, P::precision());
  Site bra(sym, Codomain{left ? x : a, physical}, Domain{left ? a : x}, keys, P::precision());
  Site ket(sym, Codomain{left ? y : c, physical}, Domain{left ? c : y}, keys, P::precision());
  std::vector<BlockKey<4>> w;
  for (std::size_t i = 0; i < 16; ++i)
    w.emplace_back(std::array<std::size_t, 4>{i / 8, i / 4 % 2, i / 2 % 2, i % 2});
  Mpo mpo(sym, Codomain{channels, physical}, Domain{physical, channels}, w, P::precision());
  for (int i = 0; i < 16; ++i)
    mpo.block_by_ordinal(i)[] = P::scalar(i - 6, 3 - i);
  for (int k = 0; k < 2; ++k)
  {
    for (int i = 0; i < u; ++i)
    {
      for (int j = 0; j < v; ++j)
        e.block_by_ordinal(k)[i, j] = P::scalar(1 + i - j, k - i);
      for (int r = 0; r < m; ++r)
        bra.block_by_ordinal(k)[left ? i : r, left ? r : i] = P::scalar(k + i, 2 - r);
    }
    for (int j = 0; j < v; ++j)
      for (int s = 0; s < n; ++s)
        ket.block_by_ordinal(k)[left ? j : s, left ? s : j] = P::scalar(1 + k - s, 1 + j);
  }
  using Direction = tensor_network::detail::EnvironmentUpdateDirection;
  auto const plan =
      left ? tensor_network::detail::make_environment_update_plan<Direction::left, Storage>(e, bra, mpo, ket)
           : tensor_network::detail::make_environment_update_plan<Direction::right, Storage>(e, bra, mpo, ket);
  EXPECT_EQ(plan.bra_first, bra_first);
  EXPECT_EQ(plan.terms.size(), 16);
  auto result =
      left ? extend_left_environment<Storage>(e, bra, mpo, ket) : extend_right_environment<Storage>(e, bra, mpo, ket);
  ASSERT_EQ(result.stored_block_count(), 2);
  EXPECT_EQ(precision_of(result), P::precision());
  for (int h = 0; h < 2; ++h)
    for (int r = 0; r < m; ++r)
      for (int s = 0; s < n; ++s)
      {
        auto expected = P::scalar(0);
        for (int k = 0; k < 2; ++k)
          for (int p = 0; p < 2; ++p)
            for (int t = 0; t < 2; ++t)
              for (int i = 0; i < u; ++i)
                for (int j = 0; j < v; ++j)
                {
                  auto const index = (left ? 8 * k + h : 8 * h + k) + 4 * p + 2 * t;
                  expected += P::scalar(index - 6, 3 - index) * P::scalar(p + i, r - 2) * P::scalar(1 + i - j, k - i) *
                              P::scalar(1 + t - s, 1 + j);
                }
        auto const actual = result.block_by_ordinal(h)[r, s];
        P::expect_precision(actual);
        EXPECT_EQ(actual, expected);
      }
}

template <class P> void check_orders()
{
  uni20::async::TbbScheduler scheduler(4);
  uni20::async::ScopedScheduler scoped(&scheduler);
  for (bool left : {false, true})
    for (bool bra_first : {false, true})
      check_environment_products<P>(left, bra_first);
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

TEST(EnvironmentProducts, ConjugatesOnlyBraInBothOrders)
{
  check_orders<uni20::test::ScalarPrecisionContext<double, true>>();
}
#if UNI20_HAS_MPREAL
TEST(EnvironmentProducts, FinitePrecision)
{
  check_orders<uni20::test::ScalarPrecisionContext<uni20::mpreal, false, 160>>();
}
#endif
} // namespace
