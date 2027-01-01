#include "../../examples/models/abelian_hotrg.hpp"
#include <uni20/symmetry/u1.hpp>
#include <uni20/symmetry/zn.hpp>

#include <gtest/gtest.h>

#include <algorithm>
#include <vector>

namespace
{
using namespace uni20;
using namespace uni20::symmetry;
namespace hotrg = uni20::examples::abelian_hotrg;
using Storage = PackedSparseBlockStorage<>;
using Site = hotrg::site_tensor<double, Storage>;
using Isometry = BlockTensor<double, Codomain<BlockSpace, BlockSpace>, Domain<BlockSpace>, Storage>;

template <class T> T filled(typename T::codomain_type codomain, typename T::domain_type domain, int seed)
{
  auto const& sym = codomain.template space<0>().symmetry();
  T empty(sym, codomain, domain, std::vector<typename T::key_type>{});
  T result(sym, codomain, domain, empty.legal_block_keys());
  for (auto& entry : result.storage().buffer())
  {
    seed = (seed * 17 + 7) % 97;
    entry = (seed - 48) / 51.;
  }
  return result;
}

void check_update(Site const& upper, Site const& lower, Isometry const& w)
{
  auto const expected = hotrg::apply_isometry(upper, lower, w);
  for (index_type width : {1, 2, 8})
  {
    SCOPED_TRACE(width);
    auto const actual = hotrg::apply_isometry(upper, lower, w, width);
    EXPECT_EQ(actual.codomain(), expected.codomain());
    EXPECT_EQ(actual.domain(), expected.domain());
    ASSERT_TRUE(std::ranges::equal(actual.stored_keys(), expected.stored_keys()));
    auto const& x = actual.storage().buffer();
    auto const& y = expected.storage().buffer();
    ASSERT_EQ(x.size(), y.size());
    for (std::size_t i = 0; i < x.size(); ++i)
      EXPECT_NEAR(x[i], y[i], 1e-12);
  }
}

void check_update(BlockSpace const& b, Isometry const& w)
{
  check_update(filled<Site>(Codomain{b, b}, Domain{b, b}, 1), filled<Site>(Codomain{b, b}, Domain{b, b}, 13), w);
}

void check_update(BlockSpace const& b) { check_update(b, filled<Isometry>(Codomain{b, b}, Domain{b}, 31)); }

TEST(HotrgPieces, TrivialSymmetryAndIntermediateSizes)
{
  auto sym = Symmetry::trivial();
  BlockSpace b(sym, {{QNum::identity(sym), 5}});
  check_update(b);
  auto const t = filled<Site>(Codomain{b, b}, Domain{b, b}, 7);
  auto const w = filled<Isometry>(Codomain{b, b}, Domain{b}, 11);
  auto const top =
      repartition<MorphismSide::Domain, BoundaryEnd::Left>(repartition<MorphismSide::Codomain, BoundaryEnd::Right>(t));
  auto const bottom = repartition<MorphismSide::Domain, BoundaryEnd::Left, 2>(t);
  for (index_type width : {1, 2, 8})
  {
    std::size_t largest = 0;
    auto result = contract_in_pieces(w, width, [&](auto const& piece) {
      auto const right = repartition<MorphismSide::Codomain, BoundaryEnd::Right>(piece);
      auto const x = contract_adjacent<1, BoundaryEnd::Left>(top, right);
      auto const y = contract_adjacent<2>(x, bottom);
      largest = std::max({largest, x.storage().buffer().size(), y.storage().buffer().size()});
      return contract_adjacent<2>(adjoint(w), repartition<MorphismSide::Codomain, BoundaryEnd::Left>(y));
    });
    EXPECT_EQ(result.storage().buffer().size(), 625u);
    EXPECT_EQ(largest, 625u * std::min<index_type>(width, 5));
  }
}

TEST(HotrgPieces, DistinctVerticalLegsAndUnequalHorizontalDimensions)
{
  Symmetry sym{"N:U(1)"};
  auto q = [&](int i) { return make_qnum(sym, {{"N", i}}); };
  BlockSpace const u(sym, {{q(0), 1}, {q(1), 2}}, "u");
  BlockSpace const s(sym, {{q(-1), 1}, {q(0), 3}, {q(1), 2}}, "s");
  BlockSpace const d(sym, {{q(0), 2}, {q(1), 2}}, "d");
  BlockSpace const a(sym, {{q(-1), 1}, {q(0), 1}}, "upper");
  BlockSpace const b(sym, {{q(0), 2}, {q(1), 3}}, "lower");
  BlockSpace const k(sym, {{q(-1), 1}, {q(0), 3}, {q(1), 1}}, "kept");
  check_update(filled<Site>(Codomain{a, s}, Domain{u, a}, 1), filled<Site>(Codomain{b, d}, Domain{s, b}, 13),
               filled<Isometry>(Codomain{a, b}, Domain{k}, 31));
}

TEST(HotrgPieces, CyclicCharges)
{
  Symmetry sym{"Z:Z(3)"};
  auto q = [&](int i) { return make_qnum(sym, {{"Z", Z(3)(i)}}); };
  BlockSpace b(sym, {{q(0), 3}, {q(1), 2}, {q(2), 1}});
  check_update(b);
  // Keep only the neutral block of W. Several legal output blocks now have no contributing path.
  Isometry sparse(sym, Codomain{b, b}, Domain{b}, {BlockKey<3>{{0, 0, 0}}});
  std::ranges::fill(sparse.storage().buffer(), 0.5);
  check_update(b, sparse);
  check_update(b, Isometry(sym, Codomain{b, b}, Domain{b}, std::vector<BlockKey<3>>{}));
}

TEST(HotrgPieces, IntegerCharges)
{
  Symmetry sym{"N:U(1)"};
  auto q = [&](int i) { return make_qnum(sym, {{"N", i}}); };
  check_update(BlockSpace(sym, {{q(-1), 2}, {q(0), 3}, {q(1), 1}}));
}
} // namespace
