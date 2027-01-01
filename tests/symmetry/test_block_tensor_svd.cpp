#include <uni20/symmetry/block_tensor_contract.hpp>
#include <uni20/symmetry/block_tensor_repartition.hpp>
#include <uni20/symmetry/block_tensor_svd.hpp>
#include <uni20/symmetry/u1.hpp>

#include <uni20/async/debug_scheduler.hpp>

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace
{

using namespace uni20;
using namespace uni20::symmetry;

static_assert(!std::is_constructible_v<BlockSvdSelection<double>, std::vector<BlockSvdStateId>,
                                       linalg::SvdTruncationInfo<double>>);

class RecordingBatchScheduler : public async::DebugScheduler {
  public:
    std::size_t batch_calls = 0;
    std::vector<std::size_t> batch_sizes;

  private:
    void execute_batch_impl(async::LightweightTaskBatch const& batch) override
    {
      ++batch_calls;
      batch_sizes.push_back(batch.size());
      for (std::size_t index = 0; index < batch.size(); ++index)
        batch(index);
    }
};

auto sector_coordinate(BlockSpace const& space, QNum const& charge) -> std::size_t
{
  for (std::size_t sector = 0; sector < space.size(); ++sector)
  {
    if (space[sector].q == charge) return sector;
  }
  throw std::invalid_argument("charge is not present in the block space");
}

template <class Tensor> auto singular_value_bond(Tensor const& tensor) -> BlockSpace const&
{
  return tensor.domain().template space<0>();
}

template <class Tensor> auto singular_values_in_sector(Tensor& tensor, std::size_t sector)
{
  using key_type = typename std::remove_cvref_t<Tensor>::key_type;
  return tensor.diagonal_values(key_type{{sector, sector}});
}

template <class Tensor> void zero_dense_blocks(Tensor& tensor)
{
  for (std::size_t ordinal = 0; ordinal < tensor.stored_block_count(); ++ordinal)
  {
    auto block = tensor.block_by_ordinal(ordinal);
    for (index_type column = 0; column < block.extent(1); ++column)
      for (index_type row = 0; row < block.extent(0); ++row)
        block[row, column] = typename Tensor::element_type{};
  }
}

template <class Storage> class BlockTensorSvdStorageTest : public ::testing::Test {};

using ImmediateSvdStorageTypes = ::testing::Types<SeparateSparseBlockStorage<>, ParallelSeparateSparseBlockStorage<>,
                                                  PackedSparseBlockStorage<>, ParallelPackedSparseBlockStorage<>>;
TYPED_TEST_SUITE(BlockTensorSvdStorageTest, ImmediateSvdStorageTypes);

TEST(BlockTensorSvd, TrivialSymmetryPreservesStateMultiplicityInASingleSector)
{
  auto const symmetry = Symmetry::trivial();
  auto const q = QNum::identity(symmetry);
  EXPECT_TRUE(to_block_space(LocalSpace(symmetry)).empty());
  auto const leg = to_block_space(LocalSpace(symmetry, {q, q}));
  ASSERT_EQ(leg.size(), 1u);
  EXPECT_EQ(leg[0].dim, 2u);

  using Matrix = BlockTensor<double, Codomain<BlockSpace>, Domain<BlockSpace>, PackedCompleteBlockStorage<>>;
  Matrix matrix(symmetry, Codomain{leg}, Domain{leg});
  ASSERT_EQ(matrix.stored_block_count(), 1u);
  auto block = matrix.block_by_ordinal(0);
  block[0, 1] = 2;
  block[1, 0] = 3;
  auto const squared = contract_adjacent<1>(matrix, matrix);
  ASSERT_EQ(squared.stored_block_count(), 1u);
  auto const product = squared.block_by_ordinal(0);
  EXPECT_DOUBLE_EQ((product[0, 0]), 6.0);
  EXPECT_DOUBLE_EQ((product[0, 1]), 0.0);
  EXPECT_DOUBLE_EQ((product[1, 0]), 0.0);
  EXPECT_DOUBLE_EQ((product[1, 1]), 6.0);

  auto const decomposition = block_svd(matrix);
  auto const spectrum = decomposition.spectrum();
  ASSERT_EQ(spectrum.size(), 2u);
  EXPECT_EQ(spectrum[0].id.sector, q);
  EXPECT_EQ(spectrum[1].id.sector, q);
  EXPECT_DOUBLE_EQ(spectrum[0].singular_value, 3.0);
  EXPECT_DOUBLE_EQ(spectrum[1].singular_value, 2.0);
}

TEST(BlockTensorSvd, JacobiDriverIsRefused)
{
  auto const symmetry = Symmetry::trivial();
  auto const q = QNum::identity(symmetry);
  linalg::SvdOptions const jacobi{.driver = linalg::SvdDriver::Jacobi};
  auto expect_refusal = [](auto const& call) {
    try
    {
      call();
      FAIL() << "a refused SVD driver ran";
    }
    catch (std::invalid_argument const& error)
    {
      EXPECT_STREQ(error.what(), "BlockTensor SVD does not support SvdDriver::Jacobi");
    }
  };

  using Matrix = BlockTensor<double, Codomain<BlockSpace>, Domain<BlockSpace>, PackedCompleteBlockStorage<>>;
  // One sector, then none at all.
  for (BlockSpace const& leg : {BlockSpace(symmetry, {{q, 2}}), to_block_space(LocalSpace(symmetry))})
  {
    SCOPED_TRACE(testing::Message() << leg.size() << " sectors");
    Matrix matrix(symmetry, Codomain{leg}, Domain{leg});
    std::size_t factorizations = 0;
    auto count = [&](ColumnMajorTensor<double, 2>&& sector, linalg::SvdOptions options) {
      ++factorizations;
      return linalg::svd(std::move(sector), options);
    };
    performance::NoMeasurements measurements;

    expect_refusal([&] { (void)block_svd(matrix, jacobi); });
    expect_refusal([&] { (void)block_svd(matrix, jacobi, measurements, nullptr); });
    expect_refusal([&] { (void)block_svd(matrix, jacobi, measurements, nullptr, count); });
    expect_refusal([&] { (void)linalg::svd(matrix, jacobi); });
    expect_refusal([&] { (void)linalg::truncated_svd(matrix, {}, jacobi); });
    expect_refusal([&] { (void)linalg::truncated_svd(matrix, {.maximum_retained_extent = 1}, jacobi); });
    EXPECT_EQ(factorizations, 0u);
  }
}

TEST(BlockTensorSvd, FactorizerCanConsumeTheAssembledMatrixWithoutChangingTheInput)
{
  auto const sym = Symmetry::trivial();
  auto const q = QNum::identity(sym);
  BlockSpace const bond(sym, {{q, 2}});
  LocalSpace const site(sym, {q, q});
  using Matrix = BlockTensor<double, Codomain<BlockSpace, LocalSpace>, Domain<BlockSpace>, PackedSparseBlockStorage<>>;
  BlockKey<3> const key{{0, 1, 0}};
  Matrix input(sym, Codomain{bond, site}, Domain{bond}, {key});
  input.block(key)[0, 1] = 3.;
  input.block(key)[1, 0] = 4.;

  double const* storage = nullptr;
  auto consume = [&](ColumnMajorTensor<double, 2>&& matrix, linalg::SvdOptions options) {
    storage = matrix.mdspan().data_handle();
    for (index_type i = 0; i < 2; ++i)
      for (index_type j = 0; j < 2; ++j)
        EXPECT_EQ((matrix[i, j]), 0.);
    return linalg::svd(std::move(matrix), options);
  };
  performance::NoMeasurements measurements;
  auto const decomposition = block_svd(input, {}, measurements, nullptr, consume);
  ASSERT_EQ(decomposition.sectors().size(), 1u);
  auto const& sector = decomposition.sectors().front();
  EXPECT_EQ(sector.left_singular_vectors.mdspan().data_handle(), storage);
  EXPECT_EQ(sector.stored_source_keys, std::vector{key});
  EXPECT_EQ((input.block(key)[0, 1]), 3.);
  EXPECT_EQ((input.block(key)[1, 0]), 4.);
}

TYPED_TEST(BlockTensorSvdStorageTest, FactorizesEveryImmediateLocalStoragePolicy)
{
  Symmetry const symmetry{"N:U(1)"};
  auto const q0 = QNum::identity(symmetry);
  BlockSpace const input(symmetry, {{q0, 1}}, "input");
  BlockSpace const output(symmetry, {{q0, 1}}, "output");

  using Matrix = BlockTensor<double, Codomain<BlockSpace>, Domain<BlockSpace>, TypeParam>;
  using Key = typename Matrix::key_type;
  Matrix matrix(symmetry, Codomain{output}, Domain{input}, {Key{{0, 0}}});
  zero_dense_blocks(matrix);
  matrix.block(Key{{0, 0}})[0, 0] = 2.0;

  auto decomposition = block_svd(matrix);
  ASSERT_EQ(decomposition.spectrum().size(), 1);
  EXPECT_DOUBLE_EQ(decomposition.spectrum()[0].singular_value, 2.0);
}

TEST(BlockTensorSvd, ChoosesSectorDriverBeforeAllocatingGesddWorkspace)
{
  using enum linalg::SvdDriver;
  using uni20::detail::host_sector_svd_driver;
  using Complex = uni20::complex<double>;
  constexpr linalg::SvdOptions dc{.driver = DivideAndConquer};
  constexpr auto large = std::numeric_limits<uni20::blas_int>::digits == 31 ? Default : DivideAndConquer;
  EXPECT_EQ(host_sector_svd_driver<double>({}, 2, 2), Default);
  EXPECT_EQ(host_sector_svd_driver<double>(dc, 23169, 23169), DivideAndConquer);
  EXPECT_EQ(host_sector_svd_driver<double>(dc, 23170, 23170), large);
  EXPECT_EQ(host_sector_svd_driver<Complex>(dc, 20723, 20723), DivideAndConquer);
  EXPECT_EQ(host_sector_svd_driver<Complex>(dc, 20724, 20724), large);

  // The full basis on the longer axis adds the long extent to the workspace bound.
  constexpr linalg::SvdOptions full{
      .left = linalg::SvdVectorExtent::Full, .right = linalg::SvdVectorExtent::Full, .driver = DivideAndConquer};
  EXPECT_EQ(host_sector_svd_driver<double>(dc, 134390, 23169), DivideAndConquer);
  EXPECT_EQ(host_sector_svd_driver<double>(full, 134389, 23169), DivideAndConquer);
  EXPECT_EQ(host_sector_svd_driver<double>(full, 134390, 23169), large);
  EXPECT_EQ(host_sector_svd_driver<double>(full, 23169, 134390), large);
}

TEST(BlockTensorSvd, NonconvergedDivideAndConquerRebuildsOnlyTheFailedSector)
{
  Symmetry const symmetry{"N:U(1)"};
  auto const q0 = QNum::identity(symmetry);
  auto const q1 = make_qnum(symmetry, {{"N", 1}});
  BlockSpace const leg(symmetry, {{q0, 1}, {q1, 2}});
  using Matrix = BlockTensor<double, Codomain<BlockSpace>, Domain<BlockSpace>, PackedCompleteBlockStorage<>>;
  Matrix input(symmetry, Codomain{leg}, Domain{leg});
  input.block(Matrix::key_type{{0, 0}})[0, 0] = 7;
  auto failed = input.block(Matrix::key_type{{1, 1}});
  failed[0, 1] = 3;
  failed[1, 0] = 4;

  using enum linalg::SvdDriver;
  linalg::SvdOptions const options{.driver = DivideAndConquer};
  std::array<int, 2> calls{};
  auto inject = [&](ColumnMajorTensor<double, 2>&& matrix, linalg::SvdOptions requested) {
    ++calls[matrix.extent(0) - 1];
    if (matrix.extent(0) == 1)
      EXPECT_EQ(requested.driver, DivideAndConquer);
    else if (requested.driver == DivideAndConquer)
    {
      // The solve has overwritten A by the time it reports positive INFO.
      matrix[0, 1] = 99;
      linalg::lapack_detail::check_gesdd_solve(1, true);
    }
    else
    {
      EXPECT_EQ(requested.driver, Default);
      EXPECT_EQ((matrix[0, 1]), 3);
    }
    return linalg::svd(std::move(matrix), requested);
  };
  performance::NoMeasurements measurements;
  auto const result = block_svd(input, options, measurements, nullptr, inject);
  EXPECT_EQ(calls, (std::array{1, 2}));
  EXPECT_EQ(result.options().driver, DivideAndConquer);
  BlockSvdReport report;
  uni20::detail::append_exact_svd_report(report, result);
  ASSERT_EQ(report.size(), 2u);
  EXPECT_EQ(report[0].charge, q0);
  EXPECT_EQ(report[0].driver, BlockSvdDriver::Gesdd);
  EXPECT_EQ(report[1].charge, q1);
  EXPECT_EQ(report[1].driver, BlockSvdDriver::Gesvd);
  ASSERT_EQ(result.spectrum().size(), 3u);
  EXPECT_EQ(result.spectrum()[0].id.sector, q0);
  EXPECT_EQ(result.spectrum()[0].singular_value, 7);
  EXPECT_EQ(result.spectrum()[1].id.sector, q1);
  EXPECT_EQ(result.spectrum()[1].singular_value, 4);
  EXPECT_EQ(result.spectrum()[2].singular_value, 3);
  EXPECT_EQ((failed[0, 1]), 3);

  // A nonfinite original must never produce a successful retry.
  failed[0, 1] = std::numeric_limits<double>::quiet_NaN();
  calls = {};
  EXPECT_THROW((void)block_svd(input, options, measurements, nullptr, inject), std::runtime_error);
  EXPECT_EQ(calls[1], 1);
}

TEST(BlockTensorSvd, ParallelStorageBatchesChargeSectorsAndRetainsExecutionPolicy)
{
  Symmetry const symmetry{"N:U(1)"};
  auto const q0 = QNum::identity(symmetry);
  auto const q1 = make_qnum(symmetry, {{"N", 1}});
  auto const q2 = make_qnum(symmetry, {{"N", 2}});
  BlockSpace const input(symmetry, {{q0, 1}, {q1, 2}, {q2, 3}}, "input");
  BlockSpace const output(symmetry, {{q0, 1}, {q1, 2}, {q2, 3}}, "output");

  using Matrix = BlockTensor<double, Codomain<BlockSpace>, Domain<BlockSpace>, ParallelPackedSparseBlockStorage<>>;
  using Key = typename Matrix::key_type;
  Matrix matrix(symmetry, Codomain{output}, Domain{input}, {Key{{0, 0}}, Key{{1, 1}}, Key{{2, 2}}});
  zero_dense_blocks(matrix);
  for (std::size_t sector = 0; sector < input.size(); ++sector)
  {
    auto block = matrix.block(Key{{sector, sector}});
    for (uni20::index_type index = 0; index < block.extent(0); ++index)
      block[index, index] = static_cast<double>(10 * sector + static_cast<std::size_t>(index) + 1);
  }

  RecordingBatchScheduler scheduler;
  async::ScopedScheduler use_scheduler(&scheduler);
  auto decomposition = block_svd(matrix);
  static_assert(std::same_as<typename decltype(decomposition)::block_execution_policy, SchedulerBatchBlockExecution>);

  ASSERT_EQ(scheduler.batch_calls, 1);
  EXPECT_EQ(scheduler.batch_sizes, (std::vector<std::size_t>{3}));
  ASSERT_EQ(decomposition.sectors().size(), 3);
  EXPECT_EQ(decomposition.sectors()[0].charge, q0);
  EXPECT_EQ(decomposition.sectors()[1].charge, q1);
  EXPECT_EQ(decomposition.sectors()[2].charge, q2);
  ASSERT_EQ(decomposition.spectrum().size(), 6);
  EXPECT_DOUBLE_EQ(decomposition.spectrum()[0].singular_value, 23.0);
}

TEST(BlockTensorSvd, FactorizesARepartitionedThreeOneViewAsTwoTwo)
{
  Symmetry const symmetry{"N:U(1)"};
  auto const q0 = QNum::identity(symmetry);
  BlockSpace const left_bond(symmetry, {{q0, 1}}, "left-bond");
  LocalSpace const left_site(symmetry, {q0, q0}, "left-site");
  LocalSpace const right_site(symmetry, {q0, q0}, "right-site");
  BlockSpace const right_bond(symmetry, {{q0, 1}}, "right-bond");

  using Center =
      BlockTensor<double, Codomain<BlockSpace>, Domain<BlockSpace, LocalSpace, LocalSpace>, PackedSparseBlockStorage<>>;
  using Key = Center::key_type;
  Center center(symmetry, Codomain{right_bond}, Domain{left_bond, left_site, right_site},
                {Key{{0, 0, 0, 0}}, Key{{0, 0, 1, 1}}});
  zero_dense_blocks(center);
  center.block(Key{{0, 0, 0, 0}})[0, 0] = 4.0;
  center.block(Key{{0, 0, 1, 1}})[0, 0] = 1.0;

  auto matrix_view = repartition<MorphismSide::Domain, BoundaryEnd::Right>(center);
  static_assert(ImmediateBlockTensorView<decltype(matrix_view)>);
  static_assert(decltype(matrix_view)::domain_type::size() == 2);
  static_assert(decltype(matrix_view)::codomain_type::size() == 2);

  auto decomposition = block_svd(matrix_view);
  ASSERT_EQ(decomposition.spectrum().size(), 2);
  EXPECT_DOUBLE_EQ(decomposition.spectrum()[0].singular_value, 4.0);
  EXPECT_DOUBLE_EQ(decomposition.spectrum()[1].singular_value, 1.0);
}

TEST(BlockTensorSvd, SelectsAcrossSectorsAndMaterializesComplementIndependently)
{
  Symmetry const symmetry{"N:U(1)"};
  auto const q0 = QNum::identity(symmetry);
  auto const q1 = make_qnum(symmetry, {{"N", 1}});
  BlockSpace const input(symmetry, {{q0, 2}, {q1, 1}}, "input");
  BlockSpace const output(symmetry, {{q0, 2}, {q1, 2}}, "output");

  using Matrix = BlockTensor<double, Codomain<BlockSpace>, Domain<BlockSpace>, PackedSparseBlockStorage<>>;
  using Key = Matrix::key_type;
  Matrix matrix(symmetry, Codomain{output}, Domain{input}, {Key{{0, 0}}, Key{{1, 1}}});
  zero_dense_blocks(matrix);
  matrix.block(Key{{0, 0}})[0, 0] = 4.0;
  matrix.block(Key{{0, 0}})[1, 1] = 1.0;
  matrix.block(Key{{1, 1}})[0, 0] = 3.0;

  auto decomposition = block_svd(matrix);
  ASSERT_EQ(decomposition.spectrum().size(), 3);
  EXPECT_DOUBLE_EQ(decomposition.spectrum()[0].singular_value, 4.0);
  EXPECT_EQ(decomposition.spectrum()[0].id.sector, q0);
  EXPECT_DOUBLE_EQ(decomposition.spectrum()[1].singular_value, 3.0);
  EXPECT_EQ(decomposition.spectrum()[1].id.sector, q1);
  EXPECT_DOUBLE_EQ(decomposition.spectrum()[2].singular_value, 1.0);
  EXPECT_EQ(decomposition.spectrum()[2].id.sector, q0);

  auto kept =
      select_svd_states(decomposition.spectrum(), linalg::SvdTruncationPolicy<double>{.maximum_retained_extent = 2});
  auto discarded = complement_svd_selection(decomposition.spectrum(), kept);
  auto kept_factors = materialize_svd(decomposition, kept, {.bond_label = "kept"});
  auto discarded_factors = materialize_svd(decomposition, discarded, {.bond_label = "discarded"});

  auto const& kept_bond = singular_value_bond(kept_factors.singular_values);
  EXPECT_EQ(kept_bond.label(), "kept");
  ASSERT_EQ(kept_bond.size(), 2);
  EXPECT_EQ(kept_bond[sector_coordinate(kept_bond, q0)].dim, 1);
  EXPECT_EQ(kept_bond[sector_coordinate(kept_bond, q1)].dim, 1);
  EXPECT_EQ(kept.truncation().retained_rank, 2);
  EXPECT_NEAR(kept.truncation().discarded_weight, 1.0 / 26.0, 1.0e-14);

  auto const& discarded_bond = singular_value_bond(discarded_factors.singular_values);
  ASSERT_EQ(discarded_bond.size(), 1);
  EXPECT_EQ(discarded_bond[0].q, q0);
  auto discarded_values = singular_values_in_sector(discarded_factors.singular_values, 0);
  ASSERT_EQ(discarded_values.size(), 1);
  EXPECT_DOUBLE_EQ(discarded_values[0], 1.0);
  EXPECT_EQ(discarded.truncation().retained_rank, 1);
  EXPECT_NEAR(discarded.truncation().discarded_weight, 25.0 / 26.0, 1.0e-14);
}

TEST(BlockTensorSvd, ClusterCrossesChargesBeforeMaterialization)
{
  Symmetry const symmetry{"N:U(1)"};
  auto const q0 = QNum::identity(symmetry);
  auto const q1 = make_qnum(symmetry, {{"N", 1}});
  BlockSpace const space(symmetry, {{q0, 2}, {q1, 1}});
  using Matrix = BlockTensor<double, Codomain<BlockSpace>, Domain<BlockSpace>, PackedSparseBlockStorage<>>;
  using Key = Matrix::key_type;
  Matrix matrix(symmetry, Codomain{space}, Domain{space}, {Key{{0, 0}}, Key{{1, 1}}});
  matrix.block(Key{{0, 0}})[0, 0] = 5;
  matrix.block(Key{{0, 0}})[1, 1] = 2;
  matrix.block(Key{{1, 1}})[0, 0] = 2;
  auto const decomposition = block_svd(matrix);
  auto const keep = select_svd_states(decomposition.spectrum(), {.maximum_retained_extent = 2});
  EXPECT_EQ(keep.truncation().cluster_adjustment, 1);
  auto const factors = materialize_svd(decomposition, keep);
  EXPECT_EQ(factors.truncation.cluster_adjustment, 1);
  EXPECT_EQ(factors.truncation.retained_rank, 3u);
  EXPECT_EQ(factors.truncation.discarded_weight, 0);
  auto const drop = select_svd_states(decomposition.spectrum(),
                                      {.maximum_retained_extent = 2, .clusters = {.mode = linalg::ClusterMode::Drop}});
  EXPECT_EQ(drop.state_ids().size(), 1u);
  EXPECT_EQ(drop.truncation().cluster_adjustment, -1);
}

TEST(BlockTensorSvd, MaterializationRecomputesStatisticsForTheTargetDecomposition)
{
  Symmetry const symmetry{"N:U(1)"};
  auto const q0 = QNum::identity(symmetry);
  BlockSpace const space(symmetry, {{q0, 2}}, "space");
  using Matrix = BlockTensor<double, Codomain<BlockSpace>, Domain<BlockSpace>, PackedSparseBlockStorage<>>;
  using Key = Matrix::key_type;
  Key const key{{0, 0}};

  Matrix selection_source(symmetry, Codomain{space}, Domain{space}, {key});
  auto selection_source_block = selection_source.block(key);
  selection_source_block[0, 0] = 2.0;
  selection_source_block[0, 1] = 0.0;
  selection_source_block[1, 0] = 0.0;
  selection_source_block[1, 1] = 1.0;
  auto source_decomposition = block_svd(selection_source);
  auto selection = select_svd_states(source_decomposition.spectrum(),
                                     linalg::SvdTruncationPolicy<double>{.maximum_retained_extent = 1});

  Matrix target(symmetry, Codomain{space}, Domain{space}, {key});
  auto target_block = target.block(key);
  target_block[0, 0] = 4.0;
  target_block[0, 1] = 0.0;
  target_block[1, 0] = 0.0;
  target_block[1, 1] = 3.0;
  auto target_decomposition = block_svd(target);
  auto factors = materialize_svd(target_decomposition, selection);

  EXPECT_DOUBLE_EQ(selection.truncation().original_squared_norm, 5.0);
  EXPECT_DOUBLE_EQ(factors.truncation.original_squared_norm, 25.0);
  EXPECT_DOUBLE_EQ(factors.truncation.discarded_weight, 9.0 / 25.0);
  ASSERT_TRUE(factors.truncation.smallest_retained_singular_value.has_value());
  EXPECT_DOUBLE_EQ(*factors.truncation.smallest_retained_singular_value, 4.0);
  ASSERT_TRUE(factors.truncation.largest_discarded_singular_value.has_value());
  EXPECT_DOUBLE_EQ(*factors.truncation.largest_discarded_singular_value, 3.0);
}

TEST(BlockTensorSvd, FullSelectionReconstructsEveryChargeSector)
{
  Symmetry const symmetry{"N:U(1)"};
  auto const q0 = QNum::identity(symmetry);
  auto const q1 = make_qnum(symmetry, {{"N", 1}});
  BlockSpace const input(symmetry, {{q0, 2}, {q1, 1}}, "input");
  BlockSpace const output(symmetry, {{q0, 2}, {q1, 2}}, "output");

  using Matrix = BlockTensor<double, Codomain<BlockSpace>, Domain<BlockSpace>, PackedSparseBlockStorage<>>;
  using Key = Matrix::key_type;
  Matrix matrix(symmetry, Codomain{output}, Domain{input}, {Key{{0, 0}}, Key{{1, 1}}});
  zero_dense_blocks(matrix);
  matrix.block(Key{{0, 0}})[0, 0] = 4.0;
  matrix.block(Key{{0, 0}})[0, 1] = -2.0;
  matrix.block(Key{{0, 0}})[1, 0] = 1.0;
  matrix.block(Key{{0, 0}})[1, 1] = 3.0;
  matrix.block(Key{{1, 1}})[0, 0] = 2.0;
  matrix.block(Key{{1, 1}})[1, 0] = -1.0;

  auto decomposition = block_svd(matrix);
  auto selection = select_svd_states(decomposition.spectrum());
  auto factors = materialize_svd(decomposition, selection, {.bond_label = "exact"});

  for (std::size_t sector = 0; sector < input.size(); ++sector)
  {
    std::size_t const bond = sector_coordinate(singular_value_bond(factors.singular_values), input[sector].q);
    auto original = matrix.block(Key{{sector, sector}});
    using LeftKey = typename decltype(factors.left_singular_vectors)::key_type;
    using RightKey = typename decltype(factors.right_singular_vectors_adjoint)::key_type;
    auto left = factors.left_singular_vectors.block(LeftKey{{sector, bond}});
    auto right = factors.right_singular_vectors_adjoint.block(RightKey{{bond, sector}});
    auto values = singular_values_in_sector(factors.singular_values, bond);
    for (uni20::index_type column = 0; column < original.extent(1); ++column)
    {
      for (uni20::index_type row = 0; row < original.extent(0); ++row)
      {
        double reconstructed = 0.0;
        for (std::size_t state = 0; state < values.size(); ++state)
          reconstructed += left[row, static_cast<uni20::index_type>(state)] * values[state] *
                           right[static_cast<uni20::index_type>(state), column];
        EXPECT_NEAR(reconstructed, (original[row, column]), 1.0e-12);
      }
    }
  }
}

TEST(BlockTensorSvd, FixedChargeFactorsShiftSectorsWithoutAddingCoordinates)
{
  Symmetry const sym{"N:U(1)"};
  auto const q0 = QNum::identity(sym);
  auto const q1 = make_qnum(sym, {{"N", 1}});
  auto const q2 = make_qnum(sym, {{"N", 2}});
  QNumSpace const fixed(q2, "fixed");
  QNumSpace const bent(q1, "bent");
  BlockSpace const rows(sym, {{q0, 2}, {q1, 1}}, "rows");
  BlockSpace const columns(sym, {{q1, 2}, {q2, 1}}, "columns");
  using Tensor = BlockTensor<double, Codomain<BlockSpace>, Domain<QNumSpace, Dual<QNumSpace>, BlockSpace>,
                             PackedCompleteBlockStorage<>>;
  Tensor tensor(sym, Codomain{columns}, Domain{fixed, dual(bent), rows});
  static_assert(Tensor::order() == 4 && Tensor::key_coordinate_count() == 2 && Tensor::dense_block_order() == 2);
  ASSERT_EQ(tensor.stored_block_count(), 2);
  tensor.block(Tensor::key_type{{0, 0}})[0, 0] = 2.0;
  tensor.block(Tensor::key_type{{0, 0}})[1, 1] = 5.0;
  tensor.block(Tensor::key_type{{1, 1}})[0, 0] = 7.0;
  auto decomposition = block_svd(tensor);
  ASSERT_EQ(decomposition.sectors().size(), 2);
  EXPECT_EQ(decomposition.sectors()[0].charge, q1);
  EXPECT_EQ(decomposition.sectors()[1].charge, q2);
  ASSERT_EQ(decomposition.spectrum().size(), 3);
  EXPECT_DOUBLE_EQ(decomposition.spectrum()[0].singular_value, 7.0);
  EXPECT_DOUBLE_EQ(decomposition.spectrum()[1].singular_value, 5.0);
  EXPECT_DOUBLE_EQ(decomposition.spectrum()[2].singular_value, 2.0);
  auto factors = materialize_svd(decomposition, select_svd_states(decomposition.spectrum()));
  EXPECT_EQ(factors.right_singular_vectors_adjoint.domain(), tensor.domain());
  for (std::size_t sector = 0; sector < 2; ++sector)
  {
    auto const bond = sector_coordinate(singular_value_bond(factors.singular_values), columns[sector].q);
    auto original = tensor.block(Tensor::key_type{{sector, sector}});
    auto lhs = factors.left_singular_vectors.block(decltype(factors.left_singular_vectors)::key_type{{sector, bond}});
    auto rhs = factors.right_singular_vectors_adjoint.block(
        decltype(factors.right_singular_vectors_adjoint)::key_type{{bond, sector}});
    auto values = singular_values_in_sector(factors.singular_values, bond);
    for (index_type i = 0; i < original.extent(0); ++i)
      for (index_type j = 0; j < original.extent(1); ++j)
      {
        double reconstructed = 0.0;
        for (index_type k = 0; k < static_cast<index_type>(values.size()); ++k)
          reconstructed += lhs[i, k] * values[k] * rhs[k, j];
        EXPECT_NEAR(reconstructed, (original[i, j]), 1.0e-12);
      }
  }
}

TEST(BlockTensorSvd, AssemblesRepeatedBoundaryFragmentsAndImplicitZeros)
{
  Symmetry const symmetry{"N:U(1)"};
  auto const q0 = QNum::identity(symmetry);
  LocalSpace const local(symmetry, {q0, q0}, "local");
  BlockSpace const input_bond(symmetry, {{q0, 1}}, "input-bond");
  BlockSpace const output_bond(symmetry, {{q0, 1}}, "output-bond");

  using Tensor = BlockTensor<double, Codomain<BlockSpace>, Domain<LocalSpace, BlockSpace>, PackedSparseBlockStorage<>>;
  using Key = Tensor::key_type;
  Tensor tensor(symmetry, Codomain{output_bond}, Domain{local, input_bond}, {Key{{0, 0, 0}}});
  zero_dense_blocks(tensor);
  tensor.block(Key{{0, 0, 0}})[0, 0] = 5.0;

  auto decomposition = block_svd(tensor);
  ASSERT_EQ(decomposition.spectrum().size(), 1);
  EXPECT_DOUBLE_EQ(decomposition.spectrum()[0].singular_value, 5.0);
  ASSERT_EQ(decomposition.sectors().size(), 1);
  ASSERT_EQ(decomposition.sectors()[0].stored_source_keys.size(), 1);
  EXPECT_EQ(decomposition.sectors()[0].stored_source_keys[0], (Key{{0, 0, 0}}));
  auto factors = materialize_svd(decomposition, select_svd_states(decomposition.spectrum()));

  using RightKey = typename decltype(factors.right_singular_vectors_adjoint)::key_type;
  auto stored = factors.right_singular_vectors_adjoint.block(RightKey{{0, 0, 0}});
  auto implicit_zero = factors.right_singular_vectors_adjoint.block(RightKey{{0, 1, 0}});
  EXPECT_NEAR(std::abs(stored[0, 0]), 1.0, 1.0e-12);
  EXPECT_NEAR((implicit_zero[0, 0]), 0.0, 1.0e-12);
}

TEST(BlockTensorSvd, MaterializesKeptAndPairedNullPartitionsFromOneDecomposition)
{
  Symmetry const symmetry{"N:U(1)"};
  auto const q0 = QNum::identity(symmetry);
  BlockSpace const input(symmetry, {{q0, 2}}, "input");
  BlockSpace const output(symmetry, {{q0, 2}}, "output");

  using Matrix = BlockTensor<double, Codomain<BlockSpace>, Domain<BlockSpace>, PackedSparseBlockStorage<>>;
  using Key = Matrix::key_type;
  Matrix matrix(symmetry, Codomain{output}, Domain{input}, {Key{{0, 0}}});
  zero_dense_blocks(matrix);
  matrix.block(Key{{0, 0}})[0, 0] = 2.0;

  auto decomposition = block_svd(matrix);
  auto kept =
      select_svd_states(decomposition.spectrum(), linalg::SvdTruncationPolicy<double>{.singular_value_cutoff = 1.0});
  auto paired_null = complement_svd_selection(decomposition.spectrum(), kept);
  auto kept_factors = materialize_svd(decomposition, kept, {.bond_label = "kept"});
  auto null_factors = materialize_svd(decomposition, paired_null, {.bond_label = "paired-null"});

  EXPECT_EQ(singular_value_bond(kept_factors.singular_values).label(), "kept");
  EXPECT_EQ(singular_value_bond(null_factors.singular_values).label(), "paired-null");
  ASSERT_EQ(kept_factors.singular_values.stored_block_count(), 1);
  ASSERT_EQ(null_factors.singular_values.stored_block_count(), 1);
  EXPECT_DOUBLE_EQ(singular_values_in_sector(kept_factors.singular_values, 0)[0], 2.0);
  EXPECT_DOUBLE_EQ(singular_values_in_sector(null_factors.singular_values, 0)[0], 0.0);

  using LeftKey = typename decltype(null_factors.left_singular_vectors)::key_type;
  using RightKey = typename decltype(null_factors.right_singular_vectors_adjoint)::key_type;
  auto null_left = null_factors.left_singular_vectors.block(LeftKey{{0, 0}});
  auto null_right = null_factors.right_singular_vectors_adjoint.block(RightKey{{0, 0}});
  for (uni20::index_type row = 0; row < 2; ++row)
  {
    double image = 0.0;
    for (uni20::index_type column = 0; column < 2; ++column)
      image += matrix.block(Key{{0, 0}})[row, column] * null_right[0, column];
    EXPECT_NEAR(image, 0.0, 1.0e-12);
  }
  EXPECT_NEAR((null_left[0, 0] * null_left[0, 0] + null_left[1, 0] * null_left[1, 0]), 1.0, 1.0e-12);
}

TEST(BlockTensorSvd, ComplexFactorsReconstructTheOriginalBlock)
{
  Symmetry const symmetry{"N:U(1)"};
  auto const q0 = QNum::identity(symmetry);
  BlockSpace const input(symmetry, {{q0, 2}}, "input");
  BlockSpace const output(symmetry, {{q0, 2}}, "output");

  using Scalar = uni20::complex<double>;
  using Matrix = BlockTensor<Scalar, Codomain<BlockSpace>, Domain<BlockSpace>, PackedSparseBlockStorage<>>;
  using Key = Matrix::key_type;
  Matrix matrix(symmetry, Codomain{output}, Domain{input}, {Key{{0, 0}}});
  zero_dense_blocks(matrix);
  matrix.block(Key{{0, 0}})[0, 0] = Scalar{2.0, 1.0};
  matrix.block(Key{{0, 0}})[0, 1] = Scalar{-1.0, 0.5};
  matrix.block(Key{{0, 0}})[1, 0] = Scalar{0.25, -2.0};
  matrix.block(Key{{0, 0}})[1, 1] = Scalar{3.0, -0.75};

  auto decomposition = block_svd(matrix);
  auto factors = materialize_svd(decomposition, select_svd_states(decomposition.spectrum()));
  auto singular_times_right = contract(factors.singular_values, factors.right_singular_vectors_adjoint);
  auto reconstructed_tensor = contract(factors.left_singular_vectors, singular_times_right);
  auto reconstructed_block = reconstructed_tensor.block(Key{{0, 0}});
  using LeftKey = typename decltype(factors.left_singular_vectors)::key_type;
  using RightKey = typename decltype(factors.right_singular_vectors_adjoint)::key_type;
  auto left = factors.left_singular_vectors.block(LeftKey{{0, 0}});
  auto right = factors.right_singular_vectors_adjoint.block(RightKey{{0, 0}});
  auto values = singular_values_in_sector(factors.singular_values, 0);

  for (uni20::index_type column = 0; column < 2; ++column)
  {
    for (uni20::index_type row = 0; row < 2; ++row)
    {
      Scalar reconstructed{};
      for (std::size_t state = 0; state < values.size(); ++state)
        reconstructed += left[row, static_cast<uni20::index_type>(state)] * values[state] *
                         right[static_cast<uni20::index_type>(state), column];
      EXPECT_NEAR(std::abs(reconstructed - matrix.block(Key{{0, 0}})[row, column]), 0.0, 1.0e-12);
      EXPECT_NEAR(std::abs(reconstructed_block[row, column] - matrix.block(Key{{0, 0}})[row, column]), 0.0, 1.0e-12);
    }
  }
}

TEST(BlockTensorSvd, EmptySelectionMaterializesAnEmptyBond)
{
  Symmetry const symmetry{"N:U(1)"};
  auto const q0 = QNum::identity(symmetry);
  BlockSpace const input(symmetry, {{q0, 1}}, "input");
  BlockSpace const output(symmetry, {{q0, 1}}, "output");

  using Matrix = BlockTensor<double, Codomain<BlockSpace>, Domain<BlockSpace>, PackedSparseBlockStorage<>>;
  using Key = Matrix::key_type;
  Matrix matrix(symmetry, Codomain{output}, Domain{input}, {Key{{0, 0}}});
  zero_dense_blocks(matrix);
  matrix.block(Key{{0, 0}})[0, 0] = 2.0;

  auto decomposition = block_svd(matrix);
  auto selection =
      select_svd_states(decomposition.spectrum(), linalg::SvdTruncationPolicy<double>{.singular_value_cutoff = 3.0});
  auto factors = materialize_svd(decomposition, selection, {.bond_label = "empty"});

  EXPECT_EQ(selection.truncation().retained_rank, 0);
  EXPECT_EQ(singular_value_bond(factors.singular_values).label(), "empty");
  EXPECT_EQ(factors.singular_values.stored_block_count(), 0);
  EXPECT_EQ(factors.left_singular_vectors.stored_block_count(), 0);
  EXPECT_EQ(factors.right_singular_vectors_adjoint.stored_block_count(), 0);
}

TEST(BlockTensorSvd, MaterializesFullRightNullSpaceSeparately)
{
  Symmetry const symmetry{"N:U(1)"};
  auto const q0 = QNum::identity(symmetry);
  BlockSpace const input(symmetry, {{q0, 3}}, "input");
  BlockSpace const output(symmetry, {{q0, 2}}, "output");

  using Matrix = BlockTensor<double, Codomain<BlockSpace>, Domain<BlockSpace>, PackedSparseBlockStorage<>>;
  using Key = Matrix::key_type;
  Matrix matrix(symmetry, Codomain{output}, Domain{input}, {Key{{0, 0}}});
  zero_dense_blocks(matrix);
  matrix.block(Key{{0, 0}})[0, 0] = 1.0;
  matrix.block(Key{{0, 0}})[1, 1] = 2.0;

  auto decomposition = block_svd(matrix, linalg::SvdOptions{.right = linalg::SvdVectorExtent::Full});
  auto null_selection = decomposition.right_null_space();
  ASSERT_EQ(null_selection.state_ids().size(), 1);
  auto null_vectors =
      materialize_right_singular_vectors_adjoint(decomposition, null_selection, {.bond_label = "right-null"});

  using NullKey = typename decltype(null_vectors)::key_type;
  auto vector = null_vectors.block(NullKey{{0, 0}});
  ASSERT_EQ(vector.extent(1), 3);
  ASSERT_EQ(vector.extent(0), 1);
  for (uni20::index_type row = 0; row < 2; ++row)
  {
    double image = 0.0;
    for (uni20::index_type column = 0; column < 3; ++column)
      image += matrix.block(Key{{0, 0}})[row, column] * vector[0, column];
    EXPECT_NEAR(image, 0.0, 1.0e-12);
  }
  double squared_norm = 0.0;
  for (uni20::index_type column = 0; column < 3; ++column)
    squared_norm += vector[0, column] * vector[0, column];
  EXPECT_NEAR(squared_norm, 1.0, 1.0e-12);
}

TEST(BlockTensorSvd, FullRightNullSpaceRetainsUnmatchedDomainCharge)
{
  Symmetry const symmetry{"N:U(1)"};
  auto const q0 = QNum::identity(symmetry);
  auto const q1 = make_qnum(symmetry, {{"N", 1}});
  BlockSpace const input(symmetry, {{q0, 1}, {q1, 2}}, "input");
  BlockSpace const output(symmetry, {{q0, 1}}, "output");

  using Matrix = BlockTensor<double, Codomain<BlockSpace>, Domain<BlockSpace>, PackedSparseBlockStorage<>>;
  using Key = Matrix::key_type;
  Matrix matrix(symmetry, Codomain{output}, Domain{input}, {Key{{0, 0}}});
  zero_dense_blocks(matrix);
  matrix.block(Key{{0, 0}})[0, 0] = 2.0;

  auto decomposition = block_svd(matrix, linalg::SvdOptions{.right = linalg::SvdVectorExtent::Full});
  auto null_selection = decomposition.right_null_space();
  ASSERT_EQ(null_selection.state_ids().size(), 2);
  EXPECT_EQ(null_selection.state_ids()[0].sector, q1);
  EXPECT_EQ(null_selection.state_ids()[1].sector, q1);

  auto null_vectors = materialize_right_singular_vectors_adjoint(decomposition, null_selection);
  ASSERT_EQ(null_vectors.codomain().template space<0>().size(), 1);
  EXPECT_EQ(null_vectors.codomain().template space<0>()[0].q, q1);
  EXPECT_EQ(null_vectors.codomain().template space<0>()[0].dim, 2);
  using NullKey = typename decltype(null_vectors)::key_type;
  auto vectors = null_vectors.block(NullKey{{0, 1}});
  ASSERT_EQ(vectors.extent(0), 2);
  ASSERT_EQ(vectors.extent(1), 2);
  for (uni20::index_type row = 0; row < 2; ++row)
  {
    for (uni20::index_type column = 0; column < 2; ++column)
    {
      EXPECT_DOUBLE_EQ((vectors[row, column]), row == column ? 1.0 : 0.0);
    }
  }
}

TEST(BlockTensorSvd, FullLeftNullSpaceRetainsUnmatchedCodomainCharge)
{
  Symmetry const symmetry{"N:U(1)"};
  auto const q0 = QNum::identity(symmetry);
  auto const q1 = make_qnum(symmetry, {{"N", 1}});
  BlockSpace const input(symmetry, {{q0, 1}}, "input");
  BlockSpace const output(symmetry, {{q0, 1}, {q1, 2}}, "output");

  using Matrix = BlockTensor<double, Codomain<BlockSpace>, Domain<BlockSpace>, PackedSparseBlockStorage<>>;
  using Key = Matrix::key_type;
  Matrix matrix(symmetry, Codomain{output}, Domain{input}, {Key{{0, 0}}});
  zero_dense_blocks(matrix);
  matrix.block(Key{{0, 0}})[0, 0] = 2.0;

  auto decomposition = block_svd(matrix, linalg::SvdOptions{.left = linalg::SvdVectorExtent::Full});
  auto null_selection = decomposition.left_null_space();
  ASSERT_EQ(null_selection.state_ids().size(), 2);
  EXPECT_EQ(null_selection.state_ids()[0].sector, q1);
  EXPECT_EQ(null_selection.state_ids()[1].sector, q1);

  auto null_vectors = materialize_left_singular_vectors(decomposition, null_selection);
  ASSERT_EQ(null_vectors.domain().template space<0>().size(), 1);
  EXPECT_EQ(null_vectors.domain().template space<0>()[0].q, q1);
  EXPECT_EQ(null_vectors.domain().template space<0>()[0].dim, 2);
  using NullKey = typename decltype(null_vectors)::key_type;
  auto vectors = null_vectors.block(NullKey{{1, 0}});
  ASSERT_EQ(vectors.extent(0), 2);
  ASSERT_EQ(vectors.extent(1), 2);
  for (uni20::index_type row = 0; row < 2; ++row)
  {
    for (uni20::index_type column = 0; column < 2; ++column)
    {
      EXPECT_DOUBLE_EQ((vectors[row, column]), row == column ? 1.0 : 0.0);
    }
  }
}

} // namespace
