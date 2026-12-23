#include <uni20/async/debug_scheduler.hpp>
#include <uni20/symmetry/block_tensor_join.hpp>
#include <uni20/symmetry/block_tensor_linear.hpp>
#include <uni20/symmetry/block_tensor_svd.hpp>
#include <uni20/symmetry/u1.hpp>
#include <uni20/symmetry/zn.hpp>

#if UNI20_BACKEND_CUDA
#include <uni20/storage/cuda_storage.hpp>
#endif

#include "block_tensor_test_indices.hpp"
#include <gtest/gtest.h>

#include <algorithm>
#include <bit>
#include <concepts>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace
{
using namespace uni20;
using namespace uni20::symmetry;
using Sparse = PackedSparseBlockStorage<>;
using Complete = PackedCompleteBlockStorage<>;
using Map = LegJoin<BlockSpace, BlockSpace>;
template <class T>
concept HasNorm = requires(T const& t) { norm_host(t); };
template <class T>
concept HasSvd = requires(T const& t) { linalg::svd(t); };
static_assert(!BlockTensorView<Map> && !HasNorm<Map> && !HasSvd<Map>);
static_assert(!BlockTensorView<decltype(adjoint(std::declval<Map>()))>);

template <class Storage>
using Three = BlockTensor<double, Codomain<BlockSpace>, Domain<BlockSpace, BlockSpace>, Storage>;
template <class In, class Out>
concept CanJoin = requires(Three<In> const& t, Map const& u) { contract<Out>(t, adjoint(u)); };
static_assert(CanJoin<Sparse, Complete>);
static_assert(!CanJoin<AsyncSeparateSparseBlockStorage<>, Sparse>);
static_assert(!CanJoin<Sparse, AsyncSeparateSparseBlockStorage<>>);
static_assert(!CanJoin<PackedDiagonalBlockStorage<>, Sparse>);
#if UNI20_BACKEND_CUDA
using DeviceSparse = PackedSparseBlockStorage<CudaStorage>;
static_assert(CanJoin<DeviceSparse, DeviceSparse>);
static_assert(!CanJoin<PackedDiagonalBlockStorage<CudaStorage>, DeviceSparse>);
#endif

template <class X, class Y> void expect_same_bits(X const& actual, Y const& expected)
{
  EXPECT_EQ(actual.codomain(), expected.codomain());
  EXPECT_EQ(actual.domain(), expected.domain());
  ASSERT_TRUE(std::ranges::equal(actual.stored_keys(), expected.stored_keys()));
  for (auto key : actual.stored_keys())
  {
    auto x = actual.block(key);
    auto y = expected.block(key);
    ASSERT_EQ(x.extents(), y.extents());
    test::for_each_block_index(
        x, [&](auto... i) { EXPECT_EQ(std::bit_cast<std::uint64_t>(x[i...]), std::bit_cast<std::uint64_t>(y[i...])); });
  }
}

struct Bonds
{
    Symmetry sym{"N:U(1)"};
    QNum zero = QNum::identity(sym), one = make_qnum(sym, {{"N", 1}});
    BlockSpace a{sym, {{zero, 2}, {one, 1}}, "a"};
    BlockSpace b{sym, {{zero, 3}, {one, 2}}, "b"};
    BlockSpace v{sym, {{zero, 1}, {one, 2}, {one + one, 1}}, "v"};
};

TEST(BlockTensorJoin, InputAndOutputCopiesAgreeWithTheStoredMap)
{
  Bonds s;
  auto const u = join_legs(s.a, s.b);
  auto const stored = materialize_join<double>(u);
  Three<Complete> t(s.sym, Codomain{s.v}, Domain{s.a, s.b});
  double next = 0;
  for (auto key : t.stored_keys())
  {
    auto block = t.block(key);
    test::for_each_block_index(block, [&](auto... i) { block[i...] = ++next; });
  }

  auto joined = contract(t, adjoint(u));
  static_assert(std::same_as<typename decltype(joined)::storage_policy, Sparse>);
  expect_same_bits(joined, contract(t, adjoint(stored)));
  expect_same_bits(contract(joined, u), t);
  auto outputs = contract(u, adjoint(t));
  expect_same_bits(outputs, contract(stored, adjoint(t)));
  expect_same_bits(contract(adjoint(u), outputs), adjoint(t));

  // Total charge one takes (0,1) before (1,0), the first leg fastest in each pair.
  auto block = joined.block(BlockKey<2>{{1, 1}});
  ASSERT_EQ(block.extent(1), 7);
  for (index_type i = 0; i < 2; ++i)
  {
    for (index_type j = 0; j < 2; ++j)
      for (index_type k = 0; k < 2; ++k)
        EXPECT_EQ((block[i, j + 2 * k]), (t.block(BlockKey<3>{{1, 0, 1}})[i, j, k]));
    for (index_type k = 0; k < 3; ++k)
      EXPECT_EQ((block[i, 4 + k]), (t.block(BlockKey<3>{{1, 1, 0}})[i, 0, k]));
  }
}

TEST(BlockTensorJoin, ParallelCopiesSubmitOneWorkItemPerTargetBlock)
{
  struct Scheduler : async::DebugScheduler
  {
      std::vector<std::size_t> sizes;
      void execute_batch_impl(async::LightweightTaskBatch const& batch) override
      {
        sizes.push_back(batch.size());
        for (std::size_t i = 0; i < batch.size(); ++i)
          batch(i);
      }
  } scheduler;
  async::ScopedScheduler scoped(&scheduler);
  Bonds s;
  auto const u = join_legs(s.a, s.b);
  Three<Complete> t(s.sym, Codomain{s.v}, Domain{s.a, s.b});
  t.block(BlockKey<3>{{1, 0, 1}})[1, 1, 0] = 3;
  t.block(BlockKey<3>{{1, 1, 0}})[0, 0, 2] = -5;

  // Four sources, but both charge-one fragments belong to one work item.
  auto const joined = contract<ParallelPackedSparseBlockStorage<>>(t, adjoint(u));
  EXPECT_EQ(scheduler.sizes, (std::vector<std::size_t>{3}));
  auto const split = contract<ParallelSeparateSparseBlockStorage<>>(joined, u);
  EXPECT_EQ(scheduler.sizes, (std::vector<std::size_t>{3, 4}));
  expect_same_bits(split, t);
}

TEST(BlockTensorJoin, SignedZeroAndNanPayloadsSurviveBothDirections)
{
  Bonds s;
  Three<Complete> t(s.sym, Codomain{s.v}, Domain{s.a, s.b});
  std::uint64_t bits = 0x7ff8000000000000ULL;
  for (auto key : t.stored_keys())
  {
    auto block = t.block(key);
    test::for_each_block_index(block, [&](auto... i) { block[i...] = std::bit_cast<double>(++bits); });
  }
  t.block(BlockKey<3>{{1, 1, 0}})[0, 0, 1] = -0.0;
  auto const u = join_legs(s.a, s.b);
  expect_same_bits(contract(contract(t, adjoint(u)), u), t);
  expect_same_bits(contract(adjoint(u), contract(u, adjoint(t))), adjoint(t));
}

TEST(BlockTensorJoin, HolesBecomeStoredZerosOnSplitting)
{
  Bonds s;
  BlockKey<3> const present{{1, 1, 0}}, missing{{1, 0, 1}};
  Three<Sparse> t(s.sym, Codomain{s.v}, Domain{s.a, s.b}, {present});
  t.block(present)[0, 0, 2] = -7;
  auto const u = join_legs(s.a, s.b);
  auto const joined = contract(t, adjoint(u));
  ASSERT_EQ(joined.stored_block_count(), 1u);
  auto back = contract<SeparateSparseBlockStorage<>>(joined, u);
  ASSERT_EQ(back.stored_block_count(), 2u);
  EXPECT_EQ((back.block(present)[0, 0, 2]), -7);
  auto zeros = back.block(missing);
  test::for_each_block_index(zeros, [&](auto... i) { EXPECT_EQ(zeros[i...], 0.0); });
  auto all = contract<Complete>(t, adjoint(u));
  EXPECT_EQ(all.stored_block_count(), 3u);
  EXPECT_EQ((all.block(BlockKey<2>{{0, 0}})[0, 0]), 0.0);
  EXPECT_EQ((all.block(BlockKey<2>{{2, 2}})[0, 1]), 0.0);
  auto const split = contract<Complete>(joined, u);
  EXPECT_EQ(split.stored_block_count(), 4u);
  EXPECT_EQ((split.block(BlockKey<3>{{0, 0, 0}})[0, 0, 0]), 0.0);
  EXPECT_FALSE(t.contains(missing));
}

TEST(BlockTensorJoin, CyclicDualAndRepeatedLocalStatesKeepTheirPositions)
{
  Symmetry sym{"Q:Z(3)"};
  auto q = [&](int i) { return make_qnum(sym, {{"Q", Z(3)(i)}}); };
  LocalSpace a(sym, {q(2), q(0), q(2)}, "site");
  BlockSpace b(sym, {{q(0), 2}, {q(1), 3}}, "bond");
  auto const u = join_legs(dual(a), b);
  auto const& w = u.joined_space();
  EXPECT_EQ(w.total_dim(), 15u);
  using T = BlockTensor<double, Codomain<BlockSpace>, Domain<Dual<LocalSpace>, BlockSpace>, Complete>;
  T t(sym, Codomain{w}, Domain{dual(a), b});
  double next = 0;
  for (auto key : t.stored_keys())
  {
    auto block = t.block(key);
    test::for_each_block_index(block, [&](auto... i) { block[i...] = ++next; });
  }
  auto const fused = contract(t, adjoint(u));
  auto const m = materialize_join<double>(u);
  expect_same_bits(fused, contract(t, adjoint(m)));
  expect_same_bits(contract(fused, u), t);
  expect_same_bits(contract(adjoint(u), contract(u, adjoint(t))), adjoint(t));
}

TEST(BlockTensorJoin, FixedProductChargesAndExtraLegs)
{
  Symmetry sym{"N:U(1),Q:Z(3)"};
  auto q = [&](int n, int k) { return make_qnum(sym, {{"N", n}, {"Q", Z(3)(k)}}); };
  QNumSpace a(q(4, 1)), b(q(1, 2));
  auto const u = join_legs(a, dual(b));
  static_assert(std::same_as<decltype(u.joined_space()), QNumSpace const&>);
  EXPECT_EQ(u.joined_space().qnum(), q(3, 2));
  BlockSpace left(sym, {{q(3, 2), 3}}), right(sym, {{q(0, 0), 2}});
  using T = BlockTensor<double, Codomain<BlockSpace>, Domain<BlockSpace, QNumSpace, Dual<QNumSpace>>, Complete>;
  T t(sym, Codomain{left}, Domain{right, a, dual(b)});
  t.block(BlockKey<2>{})[1, 1] = 3;
  auto const joined = contract_adjacent<2>(t, adjoint(u));
  auto const stored = materialize_join<double>(u);
  EXPECT_EQ(stored.block(BlockKey<0>{})[], 1.0);
  expect_same_bits(joined, contract_adjacent<2>(t, adjoint(stored)));
  expect_same_bits(contract_adjacent<1>(joined, u), t);
}

TEST(BlockTensorJoin, FixedAndDualBlockLegsRespectConjugatingViews)
{
  Bonds s;
  QNumSpace charge(s.one);
  auto const split = adjoint(join_legs(charge, dual(s.a)));
  auto const u = adjoint(split);
  static_assert(std::same_as<decltype(u.joined_space()), BlockSpace const&>);
  using T = BlockTensor<cdouble, Codomain<QNumSpace, Dual<BlockSpace>>, Domain<BlockSpace>, Complete>;
  T t(s.sym, Codomain{charge, dual(s.a)}, Domain{u.joined_space()});
  BlockKey<2> const key{{0, 1}};
  t.block(key)[1, 0] = cdouble(3, 5);
  auto const joined = contract(u, t);
  EXPECT_EQ((joined.block(BlockKey<2>{{1, 1}})[1, 0]), cdouble(3, 5));
  auto const conjugated = contract(adjoint(t), split);
  EXPECT_EQ((conjugated.block(BlockKey<2>{{1, 1}})[0, 1]), cdouble(3, -5));
  auto const back = contract(adjoint(joined), u);
  EXPECT_EQ((back.block(BlockKey<2>{{1, 0}})[0, 1]), cdouble(3, -5));
}

TEST(BlockTensorJoin, JoinedOutputsAndInputsKeepFreeDenseAxes)
{
  Bonds s;
  BlockSpace spectator(s.sym, {{s.zero, 3}});
  using T = BlockTensor<double, Codomain<BlockSpace, BlockSpace, BlockSpace>,
                        Domain<BlockSpace, BlockSpace, BlockSpace>, Complete>;
  T t(s.sym, Codomain{s.a, s.b, spectator}, Domain{spectator, s.a, s.b});
  double next = 0;
  for (auto key : t.stored_keys())
  {
    auto block = t.block(key);
    test::for_each_block_index(block, [&](auto... i) { block[i...] = ++next; });
  }
  auto const u = join_legs(s.a, s.b);
  auto inputs = contract_adjacent<2>(t, adjoint(u));
  auto both = contract_adjacent<2>(u, inputs);
  auto outputs = contract_adjacent<1>(both, u);
  expect_same_bits(contract_adjacent<1>(adjoint(u), outputs), t);
}

TEST(BlockTensorJoin, EmptySpacesAndBoundaryChecks)
{
  Bonds s;
  BlockSpace empty(s.sym);
  auto const u = join_legs(s.a, empty);
  EXPECT_TRUE(u.joined_space().empty());
  Three<Sparse> t(s.sym, Codomain{s.v}, Domain{s.a, empty}, {});
  auto const joined = contract(t, adjoint(u));
  EXPECT_EQ(joined.stored_block_count(), 0u);
  expect_same_bits(contract(joined, u), t);
  EXPECT_EQ(materialize_join<double>(u).stored_block_count(), 0u);
  empty.set_label("different");
  EXPECT_THROW(contract(t, adjoint(join_legs(s.a, empty))), std::invalid_argument);
  EXPECT_THROW((void)join_legs(s.a, BlockSpace(Symmetry{"Q:Z(3)"})), std::invalid_argument);
}

#if UNI20_HAS_MPREAL
TEST(BlockTensorJoin, LocalPairWithoutDenseAxesKeepsRuntimePrecision)
{
  Symmetry sym{"N:U(1)"};
  auto const q = QNum::identity(sym);
  LocalSpace a(sym, {q, q}), b(sym, {q, q});
  auto const u = join_legs(a, b);
  auto const p = Precision::bits(173);
  auto const stored = materialize_join<mpreal>(u, p);
  EXPECT_EQ(precision_of(stored), p);
  EXPECT_EQ(mpreal(stored.block(BlockKey<3>{{0, 1, 0}})[2]), (mpreal{1, p}));
  using T = BlockTensor<mpreal, Codomain<>, Domain<LocalSpace, LocalSpace>, Sparse>;
  BlockKey<2> key{{1, 0}};
  T t(sym, Codomain{}, Domain{a, b}, {key}, p);
  t.block(key)[] = mpreal{9, p};
  auto const joined = contract(t, adjoint(u));
  EXPECT_EQ(precision_of(joined), p);
  auto values = joined.block(BlockKey<1>{});
  for (index_type i = 0; i < 4; ++i)
  {
    EXPECT_EQ(mpreal(values[i]).precision(), p);
    EXPECT_EQ(mpreal(values[i]), (mpreal{i == 2 ? 9 : 0, p}));
  }
  auto const back = contract(joined, u);
  EXPECT_EQ(precision_of(back), p);
  EXPECT_EQ(back.stored_block_count(), 4u);
  for (auto k : back.stored_keys())
  {
    auto const value = mpreal(back.block(k)[]);
    EXPECT_EQ(value.precision(), p);
    EXPECT_EQ(value, (mpreal{k == key ? 9 : 0, p}));
  }
}
#endif
} // namespace
