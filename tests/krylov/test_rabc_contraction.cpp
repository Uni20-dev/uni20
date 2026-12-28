#include <gtest/gtest.h>

#include <uni20/async/debug_scheduler.hpp>
#include <uni20/async/tbb_scheduler.hpp>
#include <uni20/linalg/dispatch.hpp>
#include <uni20/symmetry/block_tensor.hpp>
#include <uni20/symmetry/block_tensor_storage.hpp>
#include <uni20/symmetry/morphism_boundary.hpp>
#include <uni20/symmetry/u1.hpp>
#include <uni20/tensor_network/rabc_contraction.hpp>

#include "../numerics/scalar_precision_context.hpp"

#include <oneapi/tbb/task_arena.h>

#include <cstddef>
#include <string_view>
#include <utility>
#include <vector>

namespace
{

using MatrixBlocks = uni20::BlockTensor<double, uni20::Codomain<uni20::BlockSpace>, uni20::Domain<uni20::BlockSpace>,
                                        uni20::ParallelSeparateSparseBlockStorage<>>;
using Key = MatrixBlocks::key_type;
using Term = uni20::tensor_network::RabcTerm<double>;
using RabcPlan = uni20::tensor_network::RabcContractionPlan<double, Key, Key, Key, Key>;

template <class Scalar>
concept RabcCoefficient = requires { typename uni20::tensor_network::RabcTerm<Scalar>; };

static_assert(RabcCoefficient<double>);
static_assert(RabcCoefficient<uni20::complex<double>>);
static_assert(!RabcCoefficient<int>);

struct NoContractBackend
{
    static constexpr std::string_view name = "no_contract";
};

using UnsupportedRabcBackend = uni20::tensor_network::RightFirstRabcBackend<uni20::HostStorage, NoContractBackend>;
static_assert(
    uni20::linalg::probe_dispatch_kernel_types<UnsupportedRabcBackend, uni20::tensor_network::rabc_contract_op,
                                               MatrixBlocks&, RabcPlan const&, MatrixBlocks const&, MatrixBlocks const&,
                                               MatrixBlocks const&>() == uni20::linalg::KernelTypeAcceptance::no);

#if UNI20_HAS_MPREAL
// Only the precision-bearing dense contraction signature is available.
struct PrecisionOnlyBackend
{
    static constexpr std::string_view name = "precision_only";
};
template <class Out, class Lhs, class Rhs>
consteval auto kernel_accepts_types(PrecisionOnlyBackend, uni20::linalg::contract_op<2, 2, 1> const&, Out&,
                                    uni20::mpreal const&, Lhs&, Rhs&, uni20::mpreal const&, uni20::Precision)
{
  return uni20::linalg::kernel_types_yes;
}

template <class... Args> auto try_kernel(PrecisionOnlyBackend, Args&&...) -> uni20::linalg::KernelAttempt;

using RuntimeBlocks = uni20::BlockTensor<uni20::mpreal, uni20::Codomain<uni20::BlockSpace>,
                                         uni20::Domain<uni20::BlockSpace>, uni20::ParallelSeparateSparseBlockStorage<>>;
using RuntimePlan = uni20::tensor_network::RabcContractionPlan<uni20::mpreal, Key, Key, Key, Key>;
using RuntimeBackend = uni20::tensor_network::RightFirstRabcBackend<uni20::HostStorage, PrecisionOnlyBackend>;
static_assert(uni20::linalg::probe_dispatch_kernel_types<RuntimeBackend, uni20::tensor_network::rabc_contract_op,
                                                         RuntimeBlocks&, RuntimePlan const&, RuntimeBlocks const&,
                                                         RuntimeBlocks const&, RuntimeBlocks const&>() ==
              uni20::linalg::KernelTypeAcceptance::yes);
#endif

auto make_matrix_blocks(uni20::symmetry::Symmetry const& symmetry, uni20::BlockSpace const& space) -> MatrixBlocks
{
  return MatrixBlocks(symmetry, uni20::Codomain{space}, uni20::Domain{space}, {Key{{0, 0}}, Key{{1, 1}}});
}

auto matrix_keys() -> std::vector<Key> { return {Key{{0, 0}}, Key{{1, 1}}}; }

auto make_plan(std::vector<Term> terms) -> RabcPlan
{
  auto const keys = matrix_keys();
  return RabcPlan(keys, keys, keys, keys, std::move(terms));
}

void set_identity(auto block, double factor)
{
  for (uni20::index_type row = 0; row < block.extent(0); ++row)
  {
    for (uni20::index_type column = 0; column < block.extent(1); ++column)
      block[row, column] = row == column ? factor : 0.0;
  }
}

TEST(RabcContraction, CanonicalizesDuplicateSparseCoefficients)
{
  RabcPlan const plan =
      make_plan({{.r_key_index = 1, .a_key_index = 0, .b_key_index = 1, .c_key_index = 0, .coefficient = 2.0},
                 {.r_key_index = 0, .a_key_index = 1, .b_key_index = 0, .c_key_index = 1, .coefficient = 5.0},
                 {.r_key_index = 1, .a_key_index = 0, .b_key_index = 1, .c_key_index = 0, .coefficient = -0.5},
                 {.r_key_index = 0, .a_key_index = 1, .b_key_index = 0, .c_key_index = 1, .coefficient = -5.0}});

  ASSERT_EQ(plan.term_count(), 1);
  EXPECT_EQ(plan.terms()[0].r_key_index, 1);
  EXPECT_DOUBLE_EQ(plan.terms()[0].coefficient, 1.5);
}

TEST(RabcContraction, DispatchesRightFirstAndReusesSharedBcGroup)
{
  uni20::symmetry::Symmetry const symmetry{"N:U(1)"};
  auto const q0 = uni20::symmetry::QNum::identity(symmetry);
  auto const q1 = uni20::symmetry::make_qnum(symmetry, {{"N", uni20::symmetry::U1{1}}});
  uni20::BlockSpace const space(symmetry, {{q0, 2}, {q1, 2}}, "matrix-space");

  auto a = make_matrix_blocks(symmetry, space);
  auto b = make_matrix_blocks(symmetry, space);
  auto c = make_matrix_blocks(symmetry, space);
  auto output = make_matrix_blocks(symmetry, space);
  set_identity(a.block_by_ordinal(0), 1.0);
  set_identity(a.block_by_ordinal(1), 2.0);
  set_identity(c.block_by_ordinal(0), 1.0);
  auto b0 = b.block_by_ordinal(0);
  b0[0, 0] = 1.0;
  b0[0, 1] = 2.0;
  b0[1, 0] = 3.0;
  b0[1, 1] = 4.0;

  RabcPlan const plan =
      make_plan({{.r_key_index = 0, .a_key_index = 0, .b_key_index = 0, .c_key_index = 0, .coefficient = 1.0},
                 {.r_key_index = 1, .a_key_index = 1, .b_key_index = 0, .c_key_index = 0, .coefficient = 1.0}});

  auto selector = uni20::linalg::select_backend(uni20::tensor_network::rabc_contract_op{}, output);
  EXPECT_EQ(
      uni20::linalg::probe_dispatch_kernel(selector, uni20::tensor_network::rabc_contract_op{}, output, plan, a, b, c),
      uni20::linalg::KernelTypeAcceptance::yes);
  auto prepared = uni20::tensor_network::prepare_rabc_contract(output, plan, a, b, c);
  EXPECT_EQ(prepared.intermediate_count(), 1);
  prepared(output, a, b, c);

  auto r0 = output.block_by_ordinal(0);
  auto r1 = output.block_by_ordinal(1);
  for (uni20::index_type row = 0; row < 2; ++row)
  {
    for (uni20::index_type column = 0; column < 2; ++column)
    {
      EXPECT_DOUBLE_EQ((r0[row, column]), (b0[row, column]));
      EXPECT_DOUBLE_EQ((r1[row, column]), (2.0 * b0[row, column]));
    }
  }

  for (uni20::index_type row = 0; row < 2; ++row)
    for (uni20::index_type column = 0; column < 2; ++column)
      b0[row, column] *= 3.0;
  prepared(output, a, b, c);
  for (uni20::index_type row = 0; row < 2; ++row)
  {
    for (uni20::index_type column = 0; column < 2; ++column)
    {
      EXPECT_DOUBLE_EQ((r0[row, column]), (b0[row, column]));
      EXPECT_DOUBLE_EQ((r1[row, column]), (2.0 * b0[row, column]));
    }
  }
}

template <class C> void check_grouped_products()
{
  using S = typename C::scalar_type;
  using Blocks = uni20::BlockTensor<S, uni20::Codomain<uni20::BlockSpace>, uni20::Domain<uni20::BlockSpace>,
                                    uni20::ParallelSeparateSparseBlockStorage<>>;
  using Plan = uni20::tensor_network::RabcContractionPlan<S, Key, Key, Key, Key>;
  uni20::async::DebugScheduler scheduler;
  uni20::async::ScopedScheduler scoped(&scheduler);
  uni20::symmetry::Symmetry const symmetry{"N:U(1)"};
  auto const q0 = uni20::symmetry::QNum::identity(symmetry);
  auto const q1 = uni20::symmetry::make_qnum(symmetry, {{"N", uni20::symmetry::U1{1}}});
  // Each sum spans a full 8x8 block, large enough to use AXPY on
  // native types. The wide cases must still use their own arithmetic.
  uni20::BlockSpace const space(symmetry, {{q0, 8}, {q1, 8}});
  auto const keys = matrix_keys();
  auto make = [&] {
    if constexpr (C::runtime)
      return Blocks(symmetry, uni20::Codomain{space}, uni20::Domain{space}, keys, C::precision());
    else
      return Blocks(symmetry, uni20::Codomain{space}, uni20::Domain{space}, keys);
  };
  auto a = make();
  auto b = make();
  auto c = make();
  auto output = make();
  a.block_by_ordinal(0)[0, 0] = C::scalar(2);
  a.block_by_ordinal(1)[0, 0] = C::scalar(3);
  b.block_by_ordinal(0)[0, 0] = C::scalar(1);
  b.block_by_ordinal(1)[0, 0] = C::scalar(1);
  c.block_by_ordinal(0)[0, 0] = C::scalar(1);
  c.block_by_ordinal(1)[0, 0] = C::scalar(2);
  auto const factor = C::scalar(1, -1);
  // The plan may store weights at a higher precision than the operands.
  auto const weight = [&] {
    if constexpr (C::runtime)
      return uni20::scalar_at_precision<S>(factor, uni20::Precision::bits(224));
    else
      return factor;
  }();
  // A cancelling pair, followed by a singleton. R1 has a three-term sum
  // sharing two Y blocks with R0 and a complex weight on the third.
  Plan const plan(keys, keys, keys, keys,
                  {{0, 0, 0, 0, factor},
                   {0, 0, 1, 0, -weight},
                   {0, 1, 0, 1, C::scalar(-2, 1)},
                   {1, 0, 0, 0, C::scalar(1)},
                   {1, 1, 0, 0, factor},
                   {1, 1, 1, 0, -factor},
                   {1, 1, 0, 1, C::scalar(1, 2)}});
  auto prepared = uni20::tensor_network::prepare_rabc_contract(output, plan, a, b, c);
  EXPECT_EQ(prepared.intermediate_count(), 3);
  auto check = [&](S const& difference) {
    std::size_t products = 0;
    uni20::linalg::dispatch_diagnostics::scoped_sink capture([&](auto const& event) {
      if (event.operation == "contract") ++products;
    });
    prepared(output, a, b, c);
#if UNI20_ENABLE_DISPATCH_DIAGNOSTICS
    EXPECT_EQ(products, 7); // Three (B,C) products and four (R,A) products.
#endif
    auto const r0 = output.block_by_ordinal(0)[0, 0];
    auto const r1 = output.block_by_ordinal(1)[0, 0];
    C::expect_precision(r0);
    C::expect_precision(r1);
    EXPECT_TRUE(r0 == C::scalar(2) * difference + C::scalar(6) * C::scalar(-2, 1));
    EXPECT_TRUE(r1 == C::scalar(2) + C::scalar(3) * (difference + C::scalar(2) * C::scalar(1, 2)));
  };
  check(C::scalar(0));
  // Retain bits that a narrower accumulator would lose.
  auto const gap = C::scalar(C::gap(), C::real(0));
  b.block_by_ordinal(1)[0, 0] = C::scalar(1) - gap;
  check(factor * gap);
  check(factor * gap);
}

TEST(RabcContraction, Binary32Sums) { check_grouped_products<uni20::test::ScalarPrecisionContext<float, false>>(); }
TEST(RabcContraction, ComplexBinary32Sums)
{
  check_grouped_products<uni20::test::ScalarPrecisionContext<float, true>>();
}
TEST(RabcContraction, ComplexSumsAndSingleton)
{
  check_grouped_products<uni20::test::ScalarPrecisionContext<double, true>>();
}
#if UNI20_HAS_FLOAT80
TEST(RabcContraction, Binary80Sums)
{
  check_grouped_products<uni20::test::ScalarPrecisionContext<uni20::float80, false>>();
}
#endif
#if UNI20_HAS_FLOAT128
TEST(RabcContraction, Binary128Sums)
{
  check_grouped_products<uni20::test::ScalarPrecisionContext<uni20::float128, false>>();
}
#endif
#if UNI20_HAS_MPLAPACK_MPREAL
TEST(RabcContraction, MpfrSums)
{
  check_grouped_products<uni20::test::ScalarPrecisionContext<uni20::mpreal, false, 160>>();
}
TEST(RabcContraction, MpcSums)
{
  check_grouped_products<uni20::test::ScalarPrecisionContext<uni20::mpreal, true, 160>>();
}
#endif

#if UNI20_ENABLE_DISPATCH_DIAGNOSTICS
TEST(RabcContraction, SharedSingleBufferKeepsFinalProductsInSchedulerArena)
{
  uni20::symmetry::Symmetry const symmetry{"N:U(1)"};
  auto const q0 = uni20::symmetry::QNum::identity(symmetry);
  auto const q1 = uni20::symmetry::make_qnum(symmetry, {{"N", uni20::symmetry::U1{1}}});
  uni20::BlockSpace const space(symmetry, {{q0, 2}, {q1, 2}});
  auto a = make_matrix_blocks(symmetry, space);
  auto b = make_matrix_blocks(symmetry, space);
  auto c = make_matrix_blocks(symmetry, space);
  auto output = make_matrix_blocks(symmetry, space);
  auto const plan = make_plan({{0, 0, 0, 0, 1.0}, {0, 0, 1, 0, 2.0}, {1, 1, 0, 1, 1.0}, {1, 1, 1, 1, 2.0}});

  uni20::async::TbbScheduler scheduler{1};
  uni20::async::ScopedScheduler scoped(&scheduler);
  auto prepared = uni20::tensor_network::prepare_rabc_contract(output, plan, a, b, c);
  std::vector<int> widths;
  uni20::linalg::dispatch_diagnostics::scoped_sink capture([&](auto const& event) {
    if (event.operation == "contract") widths.push_back(oneapi::tbb::this_task_arena::max_concurrency());
  });

  // An explicit caller arena distinguishes a direct loop from a serial
  // scheduler batch even on machines with a single available CPU.
  oneapi::tbb::task_arena caller{2};
  caller.execute([&] { prepared(output, a, b, c); });
  EXPECT_EQ(widths, (std::vector<int>{1, 1, 1, 1, 1, 1}));
}
#endif

TEST(RabcContraction, ParallelOutputsReuseScratchAcrossRectangularShapes)
{
  uni20::symmetry::Symmetry const symmetry{"N:U(1)"};
  std::vector<Key> keys;
  std::vector<Term> terms;
  std::vector<uni20::BlockSector> rows, inner, shared, columns;
  for (std::size_t r = 0; r < 12; ++r)
  {
    // A pair shares the inner dimension. The larger Y blocks cross a
    // chunk boundary and end with a partial chunk.
    auto q = uni20::symmetry::make_qnum(symmetry, {{"N", static_cast<int>(r)}});
    rows.push_back({q, 2});
    inner.push_back({q, 31 + 6 * (r / 2)});
    shared.push_back({q, 1});
    columns.push_back({q, 43 + r});
    keys.push_back(Key{{r, r}});
    terms.push_back({r, r, r, r, 2.0});
    terms.push_back({r, r, r ^ 1U, r, -1.0});
  }
  auto make = [&](auto const& lhs, auto const& rhs) {
    return MatrixBlocks(symmetry, uni20::Codomain{uni20::BlockSpace(symmetry, lhs)},
                        uni20::Domain{uni20::BlockSpace(symmetry, rhs)}, keys);
  };
  auto a = make(rows, inner);
  auto b = make(inner, shared);
  auto c = make(columns, shared);
  auto output = make(rows, columns);
  for (std::size_t r = 0; r < keys.size(); ++r)
  {
    auto left = a.block_by_ordinal(r);
    left[0, 0] = 1;
    left[1, left.extent(1) - 1] = 2;
    auto center = b.block_by_ordinal(r);
    for (uni20::index_type i = 0; i < center.extent(0); ++i)
      center[i, 0] = static_cast<double>(r + 1) * (i + 1);
  }
  RabcPlan const plan(keys, keys, keys, keys, std::move(terms));
  uni20::async::TbbScheduler scheduler{4};
  uni20::async::ScopedScheduler scoped(&scheduler);
  auto prepared = uni20::tensor_network::prepare_rabc_contract(output, plan, a, b, c);
  EXPECT_EQ(prepared.intermediate_count(), 2 * keys.size());
  for (int scale : {1, -3, 1})
  {
    for (std::size_t r = 0; r < keys.size(); ++r)
    {
      auto right = c.block_by_ordinal(r);
      for (uni20::index_type j = 0; j < right.extent(0); ++j)
        right[j, 0] = static_cast<double>(scale) * (j + 1);
    }
    prepared(output, a, b, c);
    for (std::size_t r = 0; r < keys.size(); ++r)
    {
      auto block = output.block_by_ordinal(r);
      auto const k = a.block_by_ordinal(r).extent(1);
      double const factor = 2.0 * (r + 1) - ((r ^ 1U) + 1);
      for (uni20::index_type j = 0; j < block.extent(1); ++j)
      {
        double const expected = factor * scale * (j + 1);
        EXPECT_EQ((block[0, j]), expected);
        EXPECT_EQ((block[1, j]), 2 * k * expected);
      }
    }
  }
}

TEST(RabcContraction, ZerosOutputBlocksWithoutTerms)
{
  uni20::symmetry::Symmetry const symmetry{"N:U(1)"};
  auto const q0 = uni20::symmetry::QNum::identity(symmetry);
  auto const q1 = uni20::symmetry::make_qnum(symmetry, {{"N", uni20::symmetry::U1{1}}});
  uni20::BlockSpace const space(symmetry, {{q0, 2}, {q1, 2}}, "matrix-space");
  auto a = make_matrix_blocks(symmetry, space);
  auto b = make_matrix_blocks(symmetry, space);
  auto c = make_matrix_blocks(symmetry, space);
  auto output = make_matrix_blocks(symmetry, space);
  set_identity(a.block_by_ordinal(0), 1.0);
  set_identity(b.block_by_ordinal(0), 1.0);
  set_identity(c.block_by_ordinal(0), 1.0);
  set_identity(output.block_by_ordinal(1), 9.0);

  RabcPlan const plan =
      make_plan({{.r_key_index = 0, .a_key_index = 0, .b_key_index = 0, .c_key_index = 0, .coefficient = 1.0}});
  uni20::tensor_network::rabc_contract(output, plan, a, b, c);

  auto unused = output.block_by_ordinal(1);
  for (uni20::index_type row = 0; row < 2; ++row)
  {
    for (uni20::index_type column = 0; column < 2; ++column)
      EXPECT_DOUBLE_EQ((unused[row, column]), 0.0);
  }
}

TEST(RabcContraction, RejectsMissingLogicalKeysAndObviousCenterAliasing)
{
  uni20::symmetry::Symmetry const symmetry{"N:U(1)"};
  auto const q0 = uni20::symmetry::QNum::identity(symmetry);
  auto const q1 = uni20::symmetry::make_qnum(symmetry, {{"N", uni20::symmetry::U1{1}}});
  uni20::BlockSpace const space(symmetry, {{q0, 2}, {q1, 2}}, "matrix-space");
  auto a = make_matrix_blocks(symmetry, space);
  auto b = make_matrix_blocks(symmetry, space);
  auto c = make_matrix_blocks(symmetry, space);
  auto output = make_matrix_blocks(symmetry, space);

  auto invalid_r_keys = matrix_keys();
  invalid_r_keys.push_back(Key{{2, 2}});
  auto const keys = matrix_keys();
  RabcPlan const invalid_plan(
      std::move(invalid_r_keys), keys, keys, keys,
      {{.r_key_index = 2, .a_key_index = 0, .b_key_index = 0, .c_key_index = 0, .coefficient = 1.0}});
  EXPECT_THROW(uni20::tensor_network::rabc_contract(output, invalid_plan, a, b, c), std::invalid_argument);

  RabcPlan const aliasing_plan =
      make_plan({{.r_key_index = 0, .a_key_index = 0, .b_key_index = 0, .c_key_index = 0, .coefficient = 1.0}});
  EXPECT_THROW(uni20::tensor_network::rabc_contract(b, aliasing_plan, a, b, c), std::invalid_argument);
}

} // namespace
