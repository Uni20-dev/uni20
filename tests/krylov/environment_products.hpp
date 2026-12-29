#pragma once

#include "../numerics/scalar_precision_context.hpp"
#include <uni20/tensor_network/environment.hpp>

#include <gtest/gtest.h>

#include <functional>

namespace uni20::test
{

template <class P, class Storage = ParallelPackedSparseBlockStorage<>, class Upload = std::identity,
          class Download = std::identity>
void check_environment_products(bool left, bool bra_first, Upload upload = {}, Download download = {})
{
  using namespace uni20;
  using namespace uni20::tensor_network;
  using S = typename P::scalar_type;
  using Site = MpsSite<S, BlockSpace, LocalSpace, BlockSpace>;
  using Env = MpoEnvironment<S, BlockSpace, Dual<LocalSpace>, BlockSpace>;
  using Mpo = MpoSite<S, LocalSpace, LocalSpace, LocalSpace, LocalSpace>;
  symmetry::Symmetry const sym{"N:U(1)"};
  auto const q = symmetry::QNum::identity(sym);
  LocalSpace const physical(sym, {q, q}), channels(sym, {q, q});

  // One site shrinks from 4 to 2 and the other grows from 2 to 3.
  // The two orders cost 112 vs 192 multiply-adds with host sums, or
  // 256 vs 480 when CUDA issues the second product per term.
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
  auto evaluate = [&](auto const& env, auto const& x_site, auto const& y_site) {
    auto const plan =
        left
            ? tensor_network::detail::make_environment_update_plan<Direction::left, Storage>(env, x_site, mpo, y_site)
            : tensor_network::detail::make_environment_update_plan<Direction::right, Storage>(env, x_site, mpo, y_site);
    EXPECT_EQ(plan.bra_first, bra_first);
    EXPECT_EQ(plan.terms.size(), 16);
    EXPECT_EQ(plan.product_count, 4);
    return left ? extend_left_environment<Storage>(env, x_site, mpo, y_site)
                : extend_right_environment<Storage>(env, x_site, mpo, y_site);
  };
  auto result = download(evaluate(upload(e), upload(bra), upload(ket)));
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

} // namespace uni20::test
