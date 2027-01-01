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

template <class T> T filled(BlockSpace const& b, typename T::domain_type domain, int seed)
{
  T empty(b.symmetry(), Codomain{b, b}, domain, std::vector<typename T::key_type>{});
  T result(b.symmetry(), empty.codomain(), domain, empty.legal_block_keys());
  for (auto& entry : result.storage().buffer())
  {
    seed = (seed * 17 + 7) % 97;
    entry = (seed - 48) / 51.;
  }
  return result;
}

void check_update(BlockSpace const& b, Isometry const& w)
{
  auto const upper = filled<Site>(b, Domain{b, b}, 1);
  auto const lower = filled<Site>(b, Domain{b, b}, 13);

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

void check_update(BlockSpace const& b) { check_update(b, filled<Isometry>(b, Domain{b}, 31)); }

TEST(HotrgPieces, TrivialSymmetryAndIntermediateSizes)
{
  auto sym = Symmetry::trivial();
  BlockSpace b(sym, {{QNum::identity(sym), 5}});
  check_update(b);
  auto const t = filled<Site>(b, Domain{b, b}, 7);
  auto const w = filled<Isometry>(b, Domain{b}, 11);
  for (index_type width : {1, 2, 8})
  {
    std::size_t largest = 0;
    auto result = contract_in_pieces(w, width, [&](auto const& piece) {
      auto const x = contract_adjacent<1>(t, piece);
      auto const y = contract_adjacent<2, BoundaryEnd::Left>(t, x);
      largest = std::max({largest, x.storage().buffer().size(), y.storage().buffer().size()});
      return contract_adjacent<2>(adjoint(w), y);
    });
    EXPECT_EQ(result.storage().buffer().size(), 625u);
    EXPECT_EQ(largest, 625u * std::min<index_type>(width, 5));
  }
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
