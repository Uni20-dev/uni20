#include <uni20/symmetry/block_tensor_linear.hpp>
#include <uni20/symmetry/block_tensor_permute.hpp>

#include <uni20/async/debug_scheduler.hpp>
#include <uni20/core/math.hpp>

#include <gtest/gtest.h>

#include <bit>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <vector>

using namespace uni20;
using namespace uni20::symmetry;

template <class Output, class Input>
concept CanCopyBlockTensor = requires(Output& output, Input const& input) { uni20::copy(output, input); };

template <class Output, class Input, class V = double>
concept CanAssignScaleBlockTensor =
    requires(Output& output, Input const& input, V factor) { uni20::assign_scale(output, factor, input); };

template <class Output, class Lhs, class Rhs>
concept CanAddBlockTensor = requires(Output& output, Lhs const& lhs, Rhs const& rhs) { uni20::add(output, lhs, rhs); };

template <class Output, class Input>
concept CanAddInplaceBlockTensor = requires(Output& output, Input const& input) { uni20::add_inplace(output, input); };

template <class Output, class Input, class V = double>
concept CanAxpyBlockTensor =
    requires(Output& output, Input const& input, V factor) { uni20::axpy(output, factor, input); };

template <class Lhs, class Rhs>
concept CanDefaultAddBlockTensor = requires(Lhs const& lhs, Rhs const& rhs) { uni20::add(lhs, rhs); };

template <class Lhs, class Rhs>
concept CanDenseAddBlockTensor =
    requires(Lhs const& lhs, Rhs const& rhs) { uni20::add<PackedSparseBlockStorage<>>(lhs, rhs); };

template <class OutputStorage, class Lhs, class Rhs>
concept CanAddBlockTensorWithStorage =
    requires(Lhs const& lhs, Rhs const& rhs) { uni20::add<OutputStorage>(lhs, rhs); };

using ImmediateLinearConceptTensor =
    BlockTensor<double, Codomain<LocalSpace>, Domain<LocalSpace>, PackedSparseBlockStorage<>>;
using AsyncLinearConceptTensor =
    BlockTensor<double, Codomain<LocalSpace>, Domain<LocalSpace>, AsyncSeparateSparseBlockStorage<>>;

template <class Tensor, class V>
concept CanScale = requires(Tensor& t, V v) { uni20::scale(t, v); };

template <class Tensor, class V> consteval bool check_factor(bool expected)
{
  return CanScale<Tensor, V> == expected && CanAssignScaleBlockTensor<Tensor, Tensor, V> == expected &&
         CanAxpyBlockTensor<Tensor, Tensor, V> == expected;
}
template <class Tensor> consteval bool check_factors()
{
  return check_factor<Tensor, float>(false) && check_factor<Tensor, int>(true) && check_factor<Tensor, double>(true) &&
         check_factor<Tensor, long double>(true) && check_factor<Tensor, decimal_literal>(true) &&
         check_factor<Tensor, AssumedExact<float>>(true);
}
static_assert(check_factors<ImmediateLinearConceptTensor>());
static_assert(check_factors<AsyncLinearConceptTensor>());

static_assert(CanAddBlockTensorWithStorage<PackedSparseBlockStorage<>, ImmediateLinearConceptTensor,
                                           ImmediateLinearConceptTensor>);
static_assert(CanAddBlockTensorWithStorage<AsyncSeparateSparseBlockStorage<>, AsyncLinearConceptTensor,
                                           AsyncLinearConceptTensor>);
static_assert(!CanAddBlockTensorWithStorage<AsyncSeparateSparseBlockStorage<>, ImmediateLinearConceptTensor,
                                            ImmediateLinearConceptTensor>);
static_assert(
    !CanAddBlockTensorWithStorage<PackedSparseBlockStorage<>, AsyncLinearConceptTensor, AsyncLinearConceptTensor>);
static_assert(!CanAddBlockTensorWithStorage<PackedCompleteBlockStorage<>, ImmediateLinearConceptTensor,
                                            ImmediateLinearConceptTensor>);
static_assert(!CanAddBlockTensorWithStorage<PackedDiagonalBlockStorage<>, ImmediateLinearConceptTensor,
                                            ImmediateLinearConceptTensor>);

template <class Storage> class BlockTensorLinearTest : public ::testing::Test {};

using ImmediateLinearStorageTypes = ::testing::Types<SeparateSparseBlockStorage<>, ParallelSeparateSparseBlockStorage<>,
                                                     PackedSparseBlockStorage<>, ParallelPackedSparseBlockStorage<>>;
TYPED_TEST_SUITE(BlockTensorLinearTest, ImmediateLinearStorageTypes);

TYPED_TEST(BlockTensorLinearTest, AppliesLinearOperationsWithSparseZeroSemantics)
{
  Symmetry const sym{"N:U(1)"};
  auto const q0 = QNum::identity(sym);
  LocalSpace const rows(sym, {q0, q0}, "rows");
  LocalSpace const columns(sym, {q0, q0}, "columns");
  using Tensor = BlockTensor<double, Codomain<LocalSpace>, Domain<LocalSpace>, TypeParam>;
  using Key = typename Tensor::key_type;
  Key const key00{{0, 0}};
  Key const key01{{0, 1}};
  Key const key10{{1, 0}};
  Key const key11{{1, 1}};

  Tensor lhs(sym, Codomain{rows}, Domain{columns}, {key00, key10});
  Tensor rhs(sym, Codomain{rows}, Domain{columns}, {key00, key01});
  Tensor output(sym, Codomain{rows}, Domain{columns}, {key00, key01, key10, key11});
  lhs.block(key00)[] = 2.0;
  lhs.block(key10)[] = 3.0;
  rhs.block(key00)[] = 5.0;
  rhs.block(key01)[] = 7.0;
  for (Key const& key : output.stored_keys())
    output.block(key)[] = 9.0;

  copy(output, lhs);
  EXPECT_DOUBLE_EQ(output.block(key00)[], 2.0);
  EXPECT_DOUBLE_EQ(output.block(key01)[], 0.0);
  EXPECT_DOUBLE_EQ(output.block(key10)[], 3.0);
  EXPECT_DOUBLE_EQ(output.block(key11)[], 0.0);

  assign_scale(output, 2.0, lhs);
  EXPECT_DOUBLE_EQ(output.block(key00)[], 4.0);
  EXPECT_DOUBLE_EQ(output.block(key01)[], 0.0);
  EXPECT_DOUBLE_EQ(output.block(key10)[], 6.0);
  EXPECT_DOUBLE_EQ(output.block(key11)[], 0.0);

  add(output, lhs, rhs);
  EXPECT_DOUBLE_EQ(output.block(key00)[], 7.0);
  EXPECT_DOUBLE_EQ(output.block(key01)[], 7.0);
  EXPECT_DOUBLE_EQ(output.block(key10)[], 3.0);
  EXPECT_DOUBLE_EQ(output.block(key11)[], 0.0);

  add_inplace(output, lhs);
  EXPECT_DOUBLE_EQ(output.block(key00)[], 9.0);
  EXPECT_DOUBLE_EQ(output.block(key01)[], 7.0);
  EXPECT_DOUBLE_EQ(output.block(key10)[], 6.0);
  EXPECT_DOUBLE_EQ(output.block(key11)[], 0.0);

  axpy(output, -2.0, rhs);
  EXPECT_DOUBLE_EQ(output.block(key00)[], -1.0);
  EXPECT_DOUBLE_EQ(output.block(key01)[], -7.0);
  EXPECT_DOUBLE_EQ(output.block(key10)[], 6.0);
  EXPECT_DOUBLE_EQ(output.block(key11)[], 0.0);

  using namespace uni20::literals;
  scale(output, -0.5_mp);
  scale(output, assume_exact(-1.f));
  EXPECT_DOUBLE_EQ(output.block(key00)[], -0.5);
  EXPECT_DOUBLE_EQ(output.block(key01)[], -3.5);
  EXPECT_DOUBLE_EQ(output.block(key10)[], 3.0);

#if UNI20_HAS_MPREAL
  mpreal const low("0.1", Precision::bits(24));
  EXPECT_THROW(scale(output, low), std::invalid_argument);
  EXPECT_THROW(scale(output, uni20::numeric_limits<mpreal>::infinity(low.precision())), std::invalid_argument);
  EXPECT_THROW(assign_scale(output, low, lhs), std::invalid_argument);
  EXPECT_THROW(axpy(output, low, lhs), std::invalid_argument);
  EXPECT_DOUBLE_EQ(output.block(key00)[], -0.5);
#endif
  assign_scale(output, 0.1_mp, lhs);
  EXPECT_DOUBLE_EQ(output.block(key00)[], 0.2);
  axpy(output, assume_exact(0.1f), lhs);
  EXPECT_DOUBLE_EQ(output.block(key00)[], 0.2 + 2.0 * 0.1f);
  assign_scale(output, assume_exact(0.5f), output);
  axpy(output, 1_mp, output);
  EXPECT_DOUBLE_EQ(output.block(key00)[], 0.2 + 2.0 * 0.1f);

  auto sum = add(lhs, rhs);
  static_assert(std::same_as<typename decltype(sum)::storage_policy, TypeParam>);
  ASSERT_EQ(sum.stored_block_count(), 3);
  EXPECT_EQ(sum.stored_keys()[0], key00);
  EXPECT_EQ(sum.stored_keys()[1], key01);
  EXPECT_EQ(sum.stored_keys()[2], key10);
  EXPECT_DOUBLE_EQ(sum.block(key00)[], 7.0);
  EXPECT_DOUBLE_EQ(sum.block(key01)[], 7.0);
  EXPECT_DOUBLE_EQ(sum.block(key10)[], 3.0);

  set_zero(output);
  for (Key const& key : output.stored_keys())
    EXPECT_DOUBLE_EQ(output.block(key)[], 0.0);
}

TEST(BlockTensorLinearTest, PreservesGeneralizedDiagonalOutputRepresentation)
{
  Symmetry const sym{"N:U(1)"};
  auto const q0 = QNum::identity(sym);
  BlockSpace const space(sym, {{q0, 2}}, "space");
  using Dense = BlockTensor<double, Codomain<BlockSpace>, Domain<BlockSpace>, PackedSparseBlockStorage<>>;
  using Diagonal = BlockTensor<double, Codomain<BlockSpace>, Domain<BlockSpace>, PackedDiagonalBlockStorage<>>;
  using Key = typename Dense::key_type;

  static_assert(!DiagonalBlockTensorView<Dense>);
  static_assert(DiagonalBlockTensorView<Diagonal>);
  static_assert(CanCopyBlockTensor<Dense, Diagonal>);
  static_assert(CanCopyBlockTensor<Diagonal, Diagonal>);
  static_assert(!CanCopyBlockTensor<Diagonal, Dense>);
  static_assert(!CanAssignScaleBlockTensor<Diagonal, Dense>);
  static_assert(!CanAddBlockTensor<Diagonal, Diagonal, Dense>);
  static_assert(!CanAddInplaceBlockTensor<Diagonal, Dense>);
  static_assert(!CanAxpyBlockTensor<Diagonal, Dense>);
  static_assert(CanDefaultAddBlockTensor<Diagonal, Diagonal>);
  static_assert(!CanDefaultAddBlockTensor<Diagonal, Dense>);
  static_assert(CanDenseAddBlockTensor<Diagonal, Dense>);

  Key const key{{0, 0}};
  Diagonal diagonal(sym, Codomain{space}, Domain{space}, {key});
  Diagonal diagonal_copy(sym, Codomain{space}, Domain{space}, {key});
  Dense dense(sym, Codomain{space}, Domain{space}, {key});
  diagonal.diagonal_values(key)[0] = 2.0;
  diagonal.diagonal_values(key)[1] = 3.0;

  copy(diagonal_copy, diagonal);
  EXPECT_DOUBLE_EQ(diagonal_copy.diagonal_values(key)[0], 2.0);
  EXPECT_DOUBLE_EQ(diagonal_copy.diagonal_values(key)[1], 3.0);

  scale(diagonal_copy, std::numeric_limits<double>::infinity());
  EXPECT_TRUE(std::isinf(diagonal_copy.diagonal_values(key)[0]));
  EXPECT_TRUE(std::isinf(diagonal_copy.diagonal_values(key)[1]));

  copy(dense, diagonal);
  EXPECT_DOUBLE_EQ((dense.block(key)[0, 0]), 2.0);
  EXPECT_DOUBLE_EQ((dense.block(key)[0, 1]), 0.0);
  EXPECT_DOUBLE_EQ((dense.block(key)[1, 0]), 0.0);
  EXPECT_DOUBLE_EQ((dense.block(key)[1, 1]), 3.0);

  assign_scale(dense, std::numeric_limits<double>::infinity(), diagonal);
  EXPECT_TRUE(std::isinf(dense.block(key)[0, 0]));
  EXPECT_DOUBLE_EQ((dense.block(key)[0, 1]), 0.0);
  EXPECT_DOUBLE_EQ((dense.block(key)[1, 0]), 0.0);
  EXPECT_TRUE(std::isinf(dense.block(key)[1, 1]));

  dense.block(key)[0, 0] = 5.0;
  dense.block(key)[0, 1] = 7.0;
  dense.block(key)[1, 0] = 11.0;
  dense.block(key)[1, 1] = 13.0;
  axpy(dense, std::numeric_limits<double>::infinity(), diagonal);
  EXPECT_TRUE(std::isinf(dense.block(key)[0, 0]));
  EXPECT_DOUBLE_EQ((dense.block(key)[0, 1]), 7.0);
  EXPECT_DOUBLE_EQ((dense.block(key)[1, 0]), 11.0);
  EXPECT_TRUE(std::isinf(dense.block(key)[1, 1]));

  dense.block(key)[0, 0] = 5.0;
  dense.block(key)[0, 1] = std::numeric_limits<double>::infinity();
  dense.block(key)[1, 0] = -std::numeric_limits<double>::infinity();
  dense.block(key)[1, 1] = 13.0;
  EXPECT_DOUBLE_EQ(inner_product_host(diagonal, dense), 49.0);
  EXPECT_DOUBLE_EQ(inner_product_host(dense, diagonal), 49.0);
  EXPECT_DOUBLE_EQ(inner_product_host(diagonal, diagonal), 13.0);

  EXPECT_DOUBLE_EQ(norm_host(diagonal), std::sqrt(13.0));
}

TYPED_TEST(BlockTensorLinearTest, RejectsStructuralChangesBeforeModifyingOutput)
{
  Symmetry const sym{"N:U(1)"};
  auto const q0 = QNum::identity(sym);
  LocalSpace const rows(sym, {q0, q0}, "rows");
  LocalSpace const columns(sym, {q0, q0}, "columns");
  using Tensor = BlockTensor<double, Codomain<LocalSpace>, Domain<LocalSpace>, TypeParam>;
  using Key = typename Tensor::key_type;
  Key const key00{{0, 0}};
  Key const key01{{0, 1}};

  Tensor output(sym, Codomain{rows}, Domain{columns}, {key00});
  Tensor input(sym, Codomain{rows}, Domain{columns}, {key01});
  output.block(key00)[] = 11.0;
  input.block(key01)[] = 3.0;
  EXPECT_THROW(copy(output, input), std::invalid_argument);
  EXPECT_THROW(assign_scale(output, 2.0, input), std::invalid_argument);
  EXPECT_THROW(axpy(output, 1.0, input), std::invalid_argument);
  EXPECT_THROW(add(output, input, input), std::invalid_argument);
  EXPECT_DOUBLE_EQ(output.block(key00)[], 11.0);

  auto relabelled_columns = columns;
  relabelled_columns.set_label("other-columns");
  Tensor relabelled(sym, Codomain{rows}, Domain{relabelled_columns}, {key00});
  relabelled.block(key00)[] = 4.0;
  EXPECT_THROW(add_inplace(output, relabelled), std::invalid_argument);
  EXPECT_THROW(static_cast<void>(add(output, relabelled)), std::invalid_argument);
  EXPECT_THROW(static_cast<void>(inner_product_host(output, relabelled)), std::invalid_argument);
  EXPECT_DOUBLE_EQ(output.block(key00)[], 11.0);
}

namespace
{
void expect_three_sector_inner_product(async::DebugSchedulerOrder order)
{
  async::DebugScheduler scheduler({.order = order});
  async::ScopedScheduler scoped(&scheduler);
  Symmetry const sym{"N:U(1)"};
  BlockSpace const space(sym,
                         {{QNum::identity(sym), 1}, {make_qnum(sym, {{"N", 1}}), 1}, {make_qnum(sym, {{"N", 2}}), 1}});
  using Tensor = BlockTensor<double, Codomain<BlockSpace>, Domain<BlockSpace>, ParallelSeparateSparseBlockStorage<>>;
  Tensor::key_type const k0{{0, 0}}, k1{{1, 1}}, k2{{2, 2}};
  Tensor lhs(sym, Codomain{space}, Domain{space}, {k0, k1, k2});
  Tensor rhs(sym, Codomain{space}, Domain{space}, {k0, k1, k2});
  lhs.block(k0)[0, 0] = 1e16;
  lhs.block(k1)[0, 0] = -1e16;
  lhs.block(k2)[0, 0] = 1.0;
  for (auto const& key : {k0, k1, k2})
    rhs.block(key)[0, 0] = 1.0;

  // The compensated fold gives one in key order and zero in reverse key order.
  EXPECT_EQ(std::bit_cast<std::uint64_t>(inner_product_host(lhs, rhs)), std::bit_cast<std::uint64_t>(1.0));
}
} // namespace

TEST(BlockTensorInnerProductReplay, Fifo) { expect_three_sector_inner_product(async::DebugSchedulerOrder::fifo); }
TEST(BlockTensorInnerProductReplay, Reverse) { expect_three_sector_inner_product(async::DebugSchedulerOrder::reverse); }

TEST(BlockTensorLinearTest, RealFactorStaysRealWhenAxpyAliasesComplexInput)
{
  using namespace uni20::literals;
  Symmetry const sym{"N:U(1)"};
  LocalSpace const space(sym, {QNum::identity(sym)}, "space");
  using Tensor = BlockTensor<cdouble, Codomain<LocalSpace>, Domain<LocalSpace>, PackedSparseBlockStorage<>>;
  Tensor::key_type const key{{0, 0}};
  Tensor x(sym, Codomain{space}, Domain{space}, {key});
  auto const inf = uni20::numeric_limits<double>::infinity();
  x.block(key)[] = cdouble{2., inf};
  axpy(x, 0.5_mp, x);
  EXPECT_EQ(x.block(key)[], cdouble(3., inf));
}

TYPED_TEST(BlockTensorLinearTest, ComputesComplexInnerProductsAndNormsAcrossDenseBlocks)
{
  using Scalar = uni20::complex<double>;
  Symmetry const sym{"N:U(1)"};
  auto const q0 = QNum::identity(sym);
  auto const q1 = make_qnum(sym, {{"N", 1}});
  BlockSpace const space(sym, {{q0, 2}, {q1, 1}}, "space");
  using Tensor = BlockTensor<Scalar, Codomain<BlockSpace>, Domain<BlockSpace>, TypeParam>;
  using Key = typename Tensor::key_type;
  Key const key0{{0, 0}};
  Key const key1{{1, 1}};
  Tensor lhs(sym, Codomain{space}, Domain{space}, {key0, key1});
  Tensor rhs(sym, Codomain{space}, Domain{space}, {key0, key1});

  std::vector<Scalar> const lhs_values{{1.0, 2.0}, {3.0, -1.0}, {-2.0, 0.5}, {4.0, 0.0}, {5.0, -2.0}};
  std::vector<Scalar> const rhs_values{{2.0, -1.0}, {-1.0, 3.0}, {0.5, 2.0}, {3.0, 1.0}, {-2.0, 4.0}};
  auto lhs0 = lhs.block(key0);
  auto rhs0 = rhs.block(key0);
  std::size_t value = 0;
  for (std::size_t column = 0; column < 2; ++column)
    for (std::size_t row = 0; row < 2; ++row)
    {
      lhs0[row, column] = lhs_values[value];
      rhs0[row, column] = rhs_values[value++];
    }
  lhs.block(key1)[0, 0] = lhs_values[value];
  rhs.block(key1)[0, 0] = rhs_values[value];

  Scalar expected_inner{};
  double expected_squared_norm = 0.0;
  for (std::size_t index = 0; index < lhs_values.size(); ++index)
  {
    expected_inner += uni20::conj(lhs_values[index]) * rhs_values[index];
    expected_squared_norm += std::norm(lhs_values[index]);
  }

  EXPECT_NEAR(std::abs(inner_product_host(lhs, rhs) - expected_inner), 0.0, 1e-12);
  EXPECT_NEAR(norm_host(lhs), std::sqrt(expected_squared_norm), 1e-12);
  EXPECT_NEAR(std::abs(inner_product(lhs, rhs)[] - expected_inner), 0.0, 1e-12);
  EXPECT_NEAR(norm(lhs)[], std::sqrt(expected_squared_norm), 1e-12);

  Tensor rhs_sector_one(sym, Codomain{space}, Domain{space}, {key1});
  rhs_sector_one.block(key1)[0, 0] = rhs_values.back();
  EXPECT_NEAR(std::abs(inner_product_host(lhs, rhs_sector_one) - uni20::conj(lhs_values.back()) * rhs_values.back()),
              0.0, 1e-12);
}

TYPED_TEST(BlockTensorLinearTest, OperatesOnWritableAndReadableMappedViews)
{
  Symmetry const sym{"N:U(1)"};
  auto const q0 = QNum::identity(sym);
  LocalSpace const first(sym, {q0, q0}, "first");
  LocalSpace const second(sym, {q0, q0}, "second");
  using Tensor = BlockTensor<double, Codomain<LocalSpace, LocalSpace>, Domain<>, TypeParam>;
  using Key = typename Tensor::key_type;
  Key const source_key{{0, 1}};
  Key const permuted_key{{1, 0}};
  Tensor source(sym, Codomain{first, second}, Domain<>{}, {source_key});
  source.block(source_key)[] = 3.0;

  auto view = permute<1, 0>(source);
  Tensor output(sym, Codomain{second, first}, Domain<>{}, {permuted_key});
  copy(output, view);
  EXPECT_DOUBLE_EQ(output.block(permuted_key)[], 3.0);

  scale(view, 2.0);
  EXPECT_DOUBLE_EQ(source.block(source_key)[], 6.0);
  EXPECT_DOUBLE_EQ(norm_host(view), 6.0);
}

TYPED_TEST(BlockTensorLinearTest, PropagatesNonFiniteBlockReductionValues)
{
  Symmetry const sym{"N:U(1)"};
  auto const q0 = QNum::identity(sym);
  LocalSpace const rows(sym, {q0, q0}, "rows");
  LocalSpace const columns(sym, {q0, q0}, "columns");
  using Tensor = BlockTensor<double, Codomain<LocalSpace>, Domain<LocalSpace>, TypeParam>;
  using Key = typename Tensor::key_type;
  Key const key00{{0, 0}};
  Key const key11{{1, 1}};
  Tensor lhs(sym, Codomain{rows}, Domain{columns}, {key00, key11});
  Tensor rhs(sym, Codomain{rows}, Domain{columns}, {key00, key11});
  lhs.block(key00)[] = std::numeric_limits<double>::infinity();
  lhs.block(key11)[] = 2.0;
  rhs.block(key00)[] = 1.0;
  rhs.block(key11)[] = 3.0;

  EXPECT_TRUE(std::isinf(inner_product_host(lhs, rhs)));
  EXPECT_TRUE(std::isinf(norm_host(lhs)));

  lhs.block(key00)[] = std::numeric_limits<double>::quiet_NaN();
  EXPECT_TRUE(std::isnan(norm_host(lhs)));
}

TEST(BlockTensorLinearTest, AsyncStorageSchedulesLinearUpdatesAndSupportsBlockingReductions)
{
  Symmetry const sym{"N:U(1)"};
  auto const q0 = QNum::identity(sym);
  LocalSpace const rows(sym, {q0, q0}, "rows");
  LocalSpace const columns(sym, {q0, q0}, "columns");
  using Storage = AsyncSeparateSparseBlockStorage<>;
  using Tensor = BlockTensor<double, Codomain<LocalSpace>, Domain<LocalSpace>, Storage>;
  using Key = typename Tensor::key_type;
  Key const key00{{0, 0}};
  Key const key01{{0, 1}};
  Key const key10{{1, 0}};
  Tensor lhs(sym, Codomain{rows}, Domain{columns}, {key00, key10});
  Tensor rhs(sym, Codomain{rows}, Domain{columns}, {key00, key01});
  lhs.async_block(key00).unsafe_value_ref()[] = 2.0;
  lhs.async_block(key10).unsafe_value_ref()[] = 3.0;
  rhs.async_block(key00).unsafe_value_ref()[] = 5.0;
  rhs.async_block(key01).unsafe_value_ref()[] = 7.0;

  async::DebugScheduler scheduler;
  async::ScopedScheduler scoped(&scheduler);
  auto result = add(lhs, rhs);
  axpy(result, 2.0, lhs);
  scale(result, 0.5);

  EXPECT_DOUBLE_EQ(result.async_block(key00).get_wait(scheduler)[], 5.5);
  EXPECT_DOUBLE_EQ(result.async_block(key01).get_wait(scheduler)[], 3.5);
  EXPECT_DOUBLE_EQ(result.async_block(key10).get_wait(scheduler)[], 4.5);
  EXPECT_DOUBLE_EQ(inner_product_host(lhs, rhs), 10.0);
  EXPECT_DOUBLE_EQ(norm_host(lhs), std::sqrt(13.0));

  using namespace uni20::literals;
#if UNI20_HAS_MPREAL
  EXPECT_THROW(scale(result, mpreal("0.1", Precision::bits(24))), std::invalid_argument);
  EXPECT_DOUBLE_EQ(result.async_block(key00).get_wait(scheduler)[], 5.5);
#endif
  assign_scale(result, assume_exact(0.1f), lhs);
  axpy(result, 0.1_mp, lhs);
  EXPECT_DOUBLE_EQ(result.async_block(key00).get_wait(scheduler)[], 2.0 * 0.1f + 0.2);
  assign_scale(result, 0.5_mp, result);
  axpy(result, assume_exact(1.f), result);
  EXPECT_DOUBLE_EQ(result.async_block(key00).get_wait(scheduler)[], 2.0 * 0.1f + 0.2);

  set_zero(result);
  scheduler.run_all();
  EXPECT_DOUBLE_EQ(result.async_block(key00).get_wait(scheduler)[], 0.0);
  EXPECT_DOUBLE_EQ(result.async_block(key01).get_wait(scheduler)[], 0.0);
  EXPECT_DOUBLE_EQ(result.async_block(key10).get_wait(scheduler)[], 0.0);
}
