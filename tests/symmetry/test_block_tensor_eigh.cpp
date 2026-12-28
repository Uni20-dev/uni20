#include <uni20/symmetry/block_tensor_eigh.hpp>
#include <uni20/symmetry/block_tensor_permute.hpp>
#include <uni20/symmetry/u1.hpp>

#include "../numerics/scalar_precision_context.hpp"
#include "../numerics/selected_eigh_case.hpp"

namespace
{
using namespace uni20;
using namespace uni20::symmetry;

template <class S> using Matrix = BlockTensor<S, Codomain<BlockSpace>, Domain<BlockSpace>, PackedSparseBlockStorage<>>;

template <class C> void compare_sectors()
{
  using S = typename C::scalar_type;
  using Key = typename Matrix<S>::key_type;
  auto const p = C::precision();
  Symmetry const sym{"N:U(1)"};
  auto const q0 = QNum::identity(sym);
  auto const q1 = make_qnum(sym, {{"N", 1}});
  BlockSpace const space(sym, {{q0, 3}, {q1, 2}}, "leg");
  Matrix<S> input(sym, Codomain{space}, Domain{space}, {Key{{0, 0}}}, p);
  auto block = input.block(Key{{0, 0}});
  DenseMatrix<S> dense(3, 3, p);
  dense[0, 0] = C::scalar(-6);
  dense[1, 1] = C::scalar(C::real(2) + C::gap(), C::real(0));
  dense[2, 2] = C::scalar(3);
  dense[0, 1] = C::scalar(1, 2);
  dense[1, 0] = C::scalar(1, -2);
  dense[1, 2] = C::scalar(1, -1);
  dense[2, 1] = C::scalar(1, 1);
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j)
      block[i, j] = dense[i, j];

  auto const expected = linalg::eigh(dense);
  auto const full = block_eigh(input);
  ASSERT_EQ(full.sectors().size(), 2u);
  ASSERT_EQ(full.spectrum().size(), 5u);
  EXPECT_EQ(full.spectrum()[2].eigenvalue, C::real(0));
  EXPECT_EQ(full.spectrum()[3].eigenvalue, C::real(0));
  EXPECT_LT(full.spectrum().back().eigenvalue, C::real(0));
  auto const selected = block_eigh(input, {.leading = 1});
  ASSERT_EQ(selected.spectrum().size(), 2u);
  typename C::real_type const tolerance = C::real(128) * C::epsilon();
  auto const [diagonal, isometry, info] =
      linalg::truncated_eigh(input, {.maximum_retained_extent = 1}, {.order = BlockEighOrder::Modulus});
  EXPECT_EQ(precision_of(diagonal), p);
  EXPECT_EQ(precision_of(isometry), p);
  C::expect_precision(info.discarded_weight);
  EXPECT_EQ(info.available_rank, 5u);
  EXPECT_EQ(info.retained_rank, 1u);
  auto const leading = expected.eigenvalues[0];
  auto const second = expected.eigenvalues[1];
  auto const third = expected.eigenvalues[2];
  auto const tail = second * second + third * third;
  EXPECT_LE(math::abs(info.discarded_weight - tail / (leading * leading + tail)), tolerance);
  EXPECT_LE(math::abs(diagonal.diagonal_values(Key{{0, 0}})[0] - leading), tolerance);
  for (auto const* result : {&full, &selected})
  {
    auto const factors = materialize_eigh(*result, select_eigh_states(*result), {.bond_label = "kept"});
    EXPECT_EQ(precision_of(factors.eigenvalues), p);
    EXPECT_EQ(precision_of(factors.eigenvectors), p);
    EXPECT_EQ(factors.eigenvectors.domain(), factors.eigenvalues.domain());
    for (std::size_t q = 0; q < 2; ++q)
    {
      auto const& sector = result->sectors()[q];
      EXPECT_EQ(sector.stored_source_keys.size(), q == 0 ? 1u : 0u);
      auto const n = q == 0 ? 3 : 2;
      int const count = result == &full ? n : 1;
      bool const compact = count + 1 < n && LapackScalar<S>;
      EXPECT_EQ(sector.used_selected_range, compact);
      EXPECT_EQ(sector.eigenvectors.extent(1), compact ? count + 1 : n);
      auto const vectors = factors.eigenvectors.block(Key{{q, q}});
      auto const values = factors.eigenvalues.diagonal_values(Key{{q, q}});
      ASSERT_EQ(values.size(), count);
      for (int k = 0; k < count; ++k)
      {
        auto const lambda = q == 0 ? expected.eigenvalues[n - 1 - k] : C::real(0);
        C::expect_precision(values[k]);
        EXPECT_LE(math::abs(values[k] - lambda), tolerance);
        for (int i = 0; i < n; ++i)
        {
          auto product = C::scalar(0);
          if (q == 0)
            for (int j = 0; j < n; ++j)
              product += dense[i, j] * vectors[j, k];
          EXPECT_LE(math::abs(product - lambda * vectors[i, k]), tolerance);
        }
        for (int j = 0; j < count; ++j)
        {
          auto inner = C::scalar(0);
          for (int i = 0; i < n; ++i)
            inner += uni20::conj(vectors[i, j]) * vectors[i, k];
          EXPECT_LE(math::abs(inner - C::scalar(j == k)), tolerance);
        }
      }
    }
  }
}

TEST(BlockEigh, Single) { compare_sectors<test::ScalarPrecisionContext<float, false>>(); }
TEST(BlockEigh, ComplexSingle) { compare_sectors<test::ScalarPrecisionContext<float, true>>(); }
TEST(BlockEigh, Real) { compare_sectors<test::ScalarPrecisionContext<double, false>>(); }
TEST(BlockEigh, Complex) { compare_sectors<test::ScalarPrecisionContext<double, true>>(); }
#if UNI20_HAS_MPLAPACK_FLOAT80
TEST(BlockEigh, Binary80) { compare_sectors<test::ScalarPrecisionContext<float80, false>>(); }
#endif
#if UNI20_HAS_MPLAPACK_FLOAT80_COMPLEX
TEST(BlockEigh, ComplexBinary80) { compare_sectors<test::ScalarPrecisionContext<float80, true>>(); }
#endif
#if UNI20_HAS_MPLAPACK_FLOAT128
TEST(BlockEigh, Binary128) { compare_sectors<test::ScalarPrecisionContext<float128, false>>(); }
TEST(BlockEigh, ComplexBinary128) { compare_sectors<test::ScalarPrecisionContext<float128, true>>(); }
#endif
#if UNI20_HAS_MPLAPACK_MPREAL
TEST(BlockEigh, Mpfr) { compare_sectors<test::ScalarPrecisionContext<mpreal, false, 128>>(); }
TEST(BlockEigh, Mpc) { compare_sectors<test::ScalarPrecisionContext<mpreal, true, 128>>(); }

TEST(BlockEigh, AlgebraicWeightUsesWorkingPrecision)
{
  using C = test::ScalarPrecisionContext<mpreal, false, 128>;
  Symmetry const sym{"N:U(1)"};
  BlockSpace const x(sym, {{QNum::identity(sym), 2}});
  BlockKey<2> const key{{0, 0}};
  Matrix<mpreal> input(sym, Codomain{x}, Domain{x}, {key}, C::precision());
  auto block = input.block(key);
  block[0, 0] = C::real(1);
  block[1, 1] = -C::epsilon();
  auto weight = [&] {
    return linalg::truncated_eigh(input, {.maximum_retained_extent = 1}).truncation.discarded_weight;
  };
  EXPECT_EQ(weight(), C::real(0));
  // Well above 128-bit roundoff but below double precision.
  block[1, 1] = -C::power_of_two(-90);
  auto const invalid = weight();
  EXPECT_TRUE(math::isnan(invalid));
  C::expect_precision(invalid);
}
#endif

TEST(BlockEigh, LeadingFourOfGradedGramMatrix)
{
  Symmetry const sym{"N:U(1)"};
  BlockSpace const space(sym, {{QNum::identity(sym), 5}});
  Matrix<float>::key_type const key{{0, 0}};
  Matrix<float> input(sym, Codomain{space}, Domain{space}, {key});
  auto block = input.block(key);
  for (auto const& dense : test::graded_gram_matrices())
  {
    for (int i = 0; i < 5; ++i)
      for (int j = 0; j < 5; ++j)
        block[i, j] = dense[i, j];

    // Cluster lookahead would request a fifth eigenpair and bypass the selected driver.
    auto const result = block_eigh(input, {.leading = 4, .clusters = {.mode = linalg::ClusterMode::Split}});
    ASSERT_EQ(result.sectors().size(), 1u);
    auto const& sector = result.sectors().front();
    ASSERT_TRUE(sector.used_selected_range);
    test::check_graded_gram_eigenpairs(dense, sector.eigenvalues, sector.eigenvectors);
  }
}

TEST(BlockEigh, SelectedDriverExtendsThroughOtherChargesAndSeveralProbeWindows)
{
  Symmetry const sym{"N:U(1)"};
  auto const q0 = QNum::identity(sym);
  auto const q1 = make_qnum(sym, {{"N", 1}});
  BlockSpace const space(sym, {{q0, 10}, {q1, 1}});
  using Key = Matrix<double>::key_type;
  Key const a{{0, 0}}, b{{1, 1}};
  Matrix<double> input(sym, Codomain{space}, Domain{space}, {a, b});
  input.block(a)[0, 0] = 8;
  for (int i = 1; i < 6; ++i)
    input.block(a)[i, i] = 7.5;
  input.block(b)[0, 0] = 7.75;
  BlockEighOptions<double> options{.leading = 1, .clusters = {.relative_tolerance = 0.07}};
  auto const result = block_eigh(input, options);
  auto const keep = select_eigh_states(result, 1);
  EXPECT_EQ(keep.state_ids().size(), 7u);
  auto const cut = linalg::truncated_eigh(input, {.maximum_retained_extent = 1, .clusters = options.clusters});
  EXPECT_EQ(cut.truncation.retained_rank, 7u);
  EXPECT_EQ(cut.truncation.cluster_adjustment, 6);
  EXPECT_EQ(cut.truncation.discarded_weight, 0.);
  auto const factors = materialize_eigh(result, keep);
  EXPECT_EQ(factors.eigenvalues.diagonal_values(a).size(), 6);
  EXPECT_EQ(factors.eigenvalues.diagonal_values(b).size(), 1);
  options.clusters.mode = linalg::ClusterMode::Drop;
  EXPECT_TRUE(select_eigh_states(block_eigh(input, options), 1).state_ids().empty());
  options.clusters.mode = linalg::ClusterMode::Split;
  auto const split = block_eigh(input, options);
  EXPECT_EQ(split.sectors()[0].eigenvectors.extent(1), 1);
  EXPECT_EQ(select_eigh_states(split, 1).state_ids().size(), 1u);

  options.clusters = {.gap_window = 1};
  EXPECT_THROW((void)block_eigh(input, options), std::invalid_argument);
  options.leading.reset();
  // The value at the cut is 7.5, inside a cluster of five.
  EXPECT_EQ(select_eigh_states(block_eigh(input, options), 3).state_ids().size(), 7u);
  auto const gap = linalg::truncated_eigh(input, {.maximum_retained_extent = 3, .clusters = options.clusters});
  EXPECT_EQ(gap.truncation.retained_rank, 7u);
  EXPECT_EQ(gap.truncation.cluster_adjustment, 4);
}

TEST(BlockEigh, TrimmingDoesNotReopenTheGlobalCluster)
{
  Symmetry const sym{"N:U(1)"};
  BlockSpace const space(sym, {{QNum::identity(sym), 2}, {make_qnum(sym, {{"N", 1}}), 1}});
  using Key = Matrix<double>::key_type;
  Key const a{{0, 0}}, b{{1, 1}};
  Matrix<double> input(sym, Codomain{space}, Domain{space}, {a, b});
  // The gap to -6 rounds one ulp above the tolerance. The gap to the next
  // more negative value rounds down to the tolerance when -6 is trimmed.
  input.block(a)[0, 0] = -0x1.0000000000002p+0;
  input.block(a)[1, 1] = -6;
  input.block(b)[0, 0] = -0x1.8000000000001p+2;
  BlockEighOptions<double> options{.clusters = {.relative_tolerance = 0x1.aaaaaaaaaaaaap-1}};
  for (auto mode : {linalg::ClusterMode::Keep, linalg::ClusterMode::Drop})
  {
    SCOPED_TRACE(mode == linalg::ClusterMode::Keep ? "Keep" : "Drop");
    options.clusters.mode = mode;
    options.leading.reset();
    auto const full = block_eigh(input, options);
    options.leading = 1;
    auto const limited = block_eigh(input, options);
    auto const expected = select_eigh_states(full, 1);
    ASSERT_EQ(expected.state_ids().size(), 1u);
    ASSERT_EQ(limited.spectrum().size(), 2u);
    auto const actual = select_eigh_states(limited, 1);
    EXPECT_TRUE(std::ranges::equal(actual.state_ids(), expected.state_ids()))
        << "Limited selection kept " << actual.state_ids().size() << " states";
  }
}

TEST(BlockEigh, GlobalAndArbitrarySelectionsPreserveSigns)
{
  Symmetry const sym{"N:U(1)"};
  auto const q0 = QNum::identity(sym);
  auto const q1 = make_qnum(sym, {{"N", 1}});
  BlockSpace const space(sym, {{q0, 3}, {q1, 1}});
  using Key = Matrix<double>::key_type;
  Key const a{{0, 0}}, b{{1, 1}};
  Matrix<double> input(sym, Codomain{space}, Domain{space}, {a, b});
  input.block(a)[0, 0] = -9;
  input.block(a)[1, 1] = 2;
  input.block(a)[2, 2] = 6;
  input.block(b)[0, 0] = 4;

  auto const full = block_eigh(input);
  auto top = select_eigh_states(full, 2);
  ASSERT_EQ(top.state_ids().size(), 2u);
  EXPECT_EQ(top.state_ids()[0].sector, q0);
  EXPECT_EQ(top.state_ids()[1].sector, q1);
  std::array requested{full.spectrum().back().id, full.spectrum().front().id};
  auto const choice = make_eigh_selection(full.spectrum(), requested);
  auto const factors = materialize_eigh(full, choice);
  EXPECT_EQ(factors.eigenvectors.stored_block_count(), 1u);
  auto values = factors.eigenvalues.diagonal_values(a);
  ASSERT_EQ(values.size(), 2);
  EXPECT_EQ(values[0], 6);
  EXPECT_EQ(values[1], -9);
  requested[0] = requested[1];
  EXPECT_THROW((void)make_eigh_selection(full.spectrum(), requested), std::invalid_argument);
  requested[0].index = 10;
  EXPECT_THROW((void)make_eigh_selection(full.spectrum(), requested), std::invalid_argument);
  auto const modulus = block_eigh(input, {.order = BlockEighOrder::Modulus, .leading = 1});
  EXPECT_FALSE(modulus.sectors()[0].used_selected_range);
  EXPECT_EQ(modulus.spectrum().front().eigenvalue, -9);
  auto const largest = materialize_eigh(modulus, select_eigh_states(modulus, 1));
  EXPECT_EQ(largest.eigenvalues.diagonal_values(a)[0], -9);
  EXPECT_DOUBLE_EQ((math::abs(largest.eigenvectors.block(a)[0, 0])), 1);
  EXPECT_THROW((void)materialize_eigh(modulus, choice), std::invalid_argument);
  input.block(b)[0, 0] = 9;
  auto const tied = block_eigh(input, {.order = BlockEighOrder::Modulus});
  EXPECT_EQ(tied.spectrum()[0].eigenvalue, 9);
  EXPECT_EQ(tied.spectrum()[1].eigenvalue, -9);
  EXPECT_EQ(select_eigh_states(tied, 1).state_ids().size(), 2u);
  EXPECT_EQ(select_eigh_states(block_eigh(input), 1).state_ids().size(), 1u);
  auto const empty = block_eigh(input, {.leading = 0});
  EXPECT_TRUE(empty.spectrum().empty());
  EXPECT_EQ(materialize_eigh(empty, select_eigh_states(empty)).eigenvectors.stored_block_count(), 0u);
}

TEST(BlockEigh, WeightsUseTheFullDimensionAndScaleBeforeSquaring)
{
  Symmetry const sym{"N:U(1)"};
  BlockSpace const x(sym, {{QNum::identity(sym), 4}});
  BlockKey<2> const key{{0, 0}};
  Matrix<double> a(sym, Codomain{x}, Domain{x}, {key});
  auto block = a.block(key);
  for (auto order : {BlockEighOrder::Algebraic, BlockEighOrder::Modulus})
  {
    auto const zero = linalg::truncated_eigh(a, {.maximum_retained_extent = 1}, {.order = order});
    EXPECT_EQ(zero.truncation.available_rank, 4u);
    EXPECT_EQ(zero.truncation.discarded_weight, 0.);
  }
  for (double scale : {1e-200, 1e200})
  {
    block[0, 0] = -4 * scale;
    block[1, 1] = 4 * scale;
    block[2, 2] = 2 * scale;
    block[3, 3] = -scale;
    auto const cut = linalg::truncated_eigh(a, {.maximum_retained_extent = 1}, {.order = BlockEighOrder::Modulus});
    EXPECT_EQ(cut.truncation.retained_rank, 2u);
    EXPECT_EQ(cut.truncation.cluster_adjustment, 1);
    EXPECT_NEAR(cut.truncation.discarded_weight, 5. / 37., 1e-14);
    auto const values = cut.eigenvalues.diagonal_values(key);
    ASSERT_EQ(values.size(), 2u);
    EXPECT_NEAR(values[0] / scale, 4., 1e-14);
    EXPECT_NEAR(values[1] / scale, -4., 1e-14);
  }
}

TEST(BlockEigh, RequiresEqualSpacesEvenWhenSectorDimensionsMatch)
{
  Symmetry const sym{"N:U(1)"};
  auto const q = QNum::identity(sym);
  BlockSpace const x(sym, {{q, 2}}, "x"), y(sym, {{q, 2}}, "y");
  Matrix<double> input(sym, Codomain{x}, Domain{y}, {});
  EXPECT_THROW((void)block_eigh(input), std::invalid_argument);
}

TEST(BlockEigh, PermutedGroupedAxesUseOneBasisForRowsAndColumns)
{
  Symmetry const sym{"N:U(1)"};
  auto const q = QNum::identity(sym);
  BlockSpace const a(sym, {{q, 2}}, "a"), b(sym, {{q, 3}}, "b");
  using Map = BlockTensor<double, Codomain<BlockSpace, BlockSpace>, Domain<BlockSpace, BlockSpace>,
                          PackedCompleteBlockStorage<>>;
  Map input(sym, Codomain{a, b}, Domain{a, b});
  auto block = input.block_by_ordinal(0);
  for (int i = 0; i < 6; ++i)
    block[i % 2, i / 2, i % 2, i / 2] = i + 1;
  block[0, 2, 1, 0] = block[1, 0, 0, 2] = 1;
  auto const view = permute<1, 0, 3, 2>(input);
  auto const result = block_eigh(view, {.driver = linalg::EighDriver::DivideAndConquer});
  auto const factors = materialize_eigh(result, select_eigh_states(result));
  auto const w = factors.eigenvectors.block_by_ordinal(0);
  auto const values = factors.eigenvalues.diagonal_values(BlockKey<2>{{0, 0}});
  for (int i = 0; i < 6; ++i)
    for (int j = 0; j < 6; ++j)
    {
      double sum = 0;
      for (int k = 0; k < 6; ++k)
        sum += w[i / 2, i % 2, k] * values[k] * w[j / 2, j % 2, k];
      EXPECT_NEAR(sum, (block[i % 2, i / 2, j % 2, j / 2]), 1e-13);
    }
}
} // namespace
