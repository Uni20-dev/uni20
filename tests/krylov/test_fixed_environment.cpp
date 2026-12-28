#include "../numerics/scalar_precision_context.hpp"
#include <uni20/async/tbb_scheduler.hpp>
#include <uni20/tensor_network/two_site_effective_hamiltonian.hpp>

#include <gtest/gtest.h>

#include <vector>

namespace
{

template <class P>
void check_fixed_environments(uni20::Precision left = P::precision(), uni20::Precision right = P::precision(),
                              uni20::Precision weights = P::precision())
{
  using namespace uni20;
  using namespace uni20::tensor_network;
  SCOPED_TRACE(::testing::Message() << "Exact operands: left=" << left.is_exact() << ", right=" << right.is_exact()
                                    << ", MPO=" << weights.is_exact());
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
  std::vector<BlockKey<4>> const center_keys{BlockKey<4>{{0, 0, 0, 0}}, BlockKey<4>{{0, 1, 0, 0}}};
  Center b(sym, Codomain{bond, p, s}, Domain{bond}, center_keys, P::precision());
  std::vector<BlockKey<3>> const keys{BlockKey<3>{{0, 0, 0}}, BlockKey<3>{{0, 1, 0}}, BlockKey<3>{{0, 2, 0}},
                                      BlockKey<3>{{0, 3, 0}}};
  Env a(sym, Codomain{bond, dual(edge)}, Domain{bond}, keys, left);
  Env c(sym, Codomain{bond, dual(edge)}, Domain{bond}, keys, right);
  // Assign exact integers to real blocks so each tensor keeps its own precision.
  auto input = [](int re, int im = 0) {
    if constexpr (P::is_complex)
      return P::scalar(re, im);
    else
      return S(re);
  };
  for (int i = 0; i < 4; ++i)
  {
    a.block_by_ordinal(i)[0, 0] = input(i + 1, 1);
    a.block_by_ordinal(i)[1, 0] = input(2, -1);
    c.block_by_ordinal(i)[0, 0] = input(i == 1 ? 6 : 2, i == 1 ? 3 : 1);
    c.block_by_ordinal(i)[1, 0] = input(3 - i, -i);
  }

  // Two center blocks need the same two sums. A0 uses C0, C1 and C2.
  // A1 and A2 also use C2. Keep B*C2 shared and leave channel 3 unused.
  Mpo first(sym, Codomain{edge, p}, Domain{p, middle},
            {BlockKey<4>{{0, 0, 0, 0}}, BlockKey<4>{{1, 0, 0, 1}}, BlockKey<4>{{2, 0, 0, 1}}, BlockKey<4>{{0, 1, 1, 0}},
             BlockKey<4>{{1, 1, 1, 1}}, BlockKey<4>{{2, 1, 1, 1}}},
            weights);
  Mpo second(
      sym, Codomain{middle, s}, Domain{s, edge},
      {BlockKey<4>{{0, 0, 0, 0}}, BlockKey<4>{{0, 0, 0, 1}}, BlockKey<4>{{0, 0, 0, 2}}, BlockKey<4>{{1, 0, 0, 2}}},
      weights);
  using Key = typename Mpo::key_type;
  for (std::size_t i : {0U, 1U})
  {
    first.block(Key{{0, i, i, 0}})[] = input(1);
    first.block(Key{{1, i, i, 1}})[] = input(3, -1);
    first.block(Key{{2, i, i, 1}})[] = input(-3, 1);
  }
  second.block(Key{{0, 0, 0, 0}})[] = input(3);
  second.block(Key{{0, 0, 0, 1}})[] = input(-1);
  second.block(Key{{0, 0, 0, 2}})[] = input(1, 1);
  second.block(Key{{1, 0, 0, 2}})[] = input(1);
  auto prepared = make_two_site_effective_hamiltonian(b, a, first, second, c);
  auto op = std::move(prepared);
  bool const keep_terms = left.is_exact() && right.is_exact() && !weights.is_exact();
  EXPECT_EQ(op.term_count(), 10);
  EXPECT_EQ(op.combined_environment_count(), keep_terms ? 0 : 2);
  EXPECT_EQ(op.prepared_intermediate_count(), keep_terms ? 6 : 4);
  auto expected = b.allocate_like();
  auto actual = b.allocate_like();
  auto original = prepare_rabc_contract(expected, op.plan(), a, b, c);
  EXPECT_EQ(original.intermediate_count(), 6);
  auto expect_result = [&](Center const& result) {
    for (int i = 0; i < 2; ++i)
      for (int j = 0; j < 2; ++j)
        for (int l = 0; l < 2; ++l)
        {
          auto const value = result.block_by_ordinal(i)[j, l];
          P::expect_precision(value);
          EXPECT_EQ(value, (expected.block_by_ordinal(i)[j, l]));
        }
  };
  for (int k : {1, 3})
  {
    b.block_by_ordinal(0)[0, 0] = P::scalar(k, 1);
    b.block_by_ordinal(1)[0, 0] = P::scalar(-k, 2);
    original(expected, a, b, c);
    op(actual, b);
    expect_result(actual);
  }
  if constexpr (P::runtime)
  {
    // Only the prototype's structure matters, even when its precision is unset.
    auto check_prototype = [&](Center const& prototype) {
      auto fixed = make_two_site_effective_hamiltonian(prototype, a, first, second, c);
      EXPECT_EQ(fixed.combined_environment_count(), op.combined_environment_count());
      EXPECT_EQ(fixed.prepared_intermediate_count(), op.prepared_intermediate_count());
      auto applied = b.allocate_like();
      fixed(applied, b);
      expect_result(applied);
    };
    EXPECT_NO_THROW(check_prototype(Center(uninitialized, sym, b.codomain(), b.domain(), center_keys)));
    EXPECT_NO_THROW(check_prototype(Center(sym, b.codomain(), b.domain(), center_keys, Precision::bits(200))));
    EXPECT_NO_THROW(check_prototype(Center(sym, b.codomain(), b.domain(), center_keys, Precision::exact())));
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
  first.block(Key{{0, 1, 1, 0}})[] = input(2, 1);
  auto distinct = make_two_site_effective_hamiltonian(b, a, first, second, c);
  EXPECT_EQ(distinct.combined_environment_count(), keep_terms ? 0 : 3);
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
  using P = uni20::test::ScalarPrecisionContext<uni20::mpreal, false, 160>;
  auto const exact = uni20::Precision::exact();
  auto const finite = P::precision();
  check_fixed_environments<P>();
  check_fixed_environments<P>(finite, exact);
  check_fixed_environments<P>(exact, finite);
  check_fixed_environments<P>(exact, exact);
  check_fixed_environments<P>(exact, exact, exact);
  check_fixed_environments<P>(finite, finite, exact);
}
#endif
} // namespace
