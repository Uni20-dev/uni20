#include "block_tensor_test_indices.hpp"
#include <gtest/gtest.h>
#include <uni20/linalg/dispatch_diagnostics.hpp>
#include <uni20/symmetry/block_tensor_adjoint.hpp>
#include <uni20/symmetry/block_tensor_eigh.hpp>
#include <uni20/symmetry/block_tensor_permute.hpp>
#include <uni20/symmetry/block_tensor_repartition.hpp>
#include <uni20/symmetry/block_tensor_transfer.hpp>
#include <uni20/symmetry/u1.hpp>
#include <uni20/symmetry/zn.hpp>

#include <algorithm>
#include <array>
#include <string>
#include <vector>

namespace
{
using namespace uni20;
using namespace uni20::symmetry;

template <class T, class Storage = PackedSparseBlockStorage<>>
using Matrix = BlockTensor<T, Codomain<BlockSpace>, Domain<BlockSpace>, Storage>;
template <class T, class Storage = PackedSparseBlockStorage<>>
using PairMap = BlockTensor<T, Codomain<BlockSpace, BlockSpace>, Domain<BlockSpace, BlockSpace>, Storage>;

template <class T> constexpr bool has_block_eigh = requires(T const& tensor) { block_eigh(tensor); };
static_assert(has_block_eigh<PairMap<cfloat, PackedSparseBlockStorage<CudaStorage>>>);
static_assert(has_block_eigh<PairMap<double, PackedCompleteBlockStorage<CudaStorage>>>);
static_assert(!has_block_eigh<Matrix<double, PackedDiagonalBlockStorage<CudaStorage>>>);
// Two strided axes on a boundary have no matrix view.
static_assert(!has_block_eigh<decltype(permute<1, 0, 3, 2>(
                  std::declval<PairMap<double, PackedSparseBlockStorage<CudaStorage>> const&>()))>);
static_assert(!has_block_eigh<BlockTensor<double, Codomain<BlockSpace>, Domain<BlockSpace, BlockSpace>,
                                          PackedSparseBlockStorage<CudaStorage>>>);

class CudaBlockEigh : public ::testing::Test {
  protected:
    void SetUp() override
    {
      int count = 0;
      if (cudaGetDeviceCount(&count) != cudaSuccess || !count) GTEST_SKIP() << "CUDA device unavailable";
    }
};

template <class Scalar> class CudaBlockEighScalars : public CudaBlockEigh {};
using Scalars = ::testing::Types<float, cfloat, double, cdouble>;
TYPED_TEST_SUITE(CudaBlockEighScalars, Scalars);

// Visit each stored entry with its row and column in the full matrix. The first leg of each boundary runs fastest.
template <class Map, class Function> void for_each_entry(Map&& map, Function function)
{
  auto flatten = [](auto const& boundary, auto const& key, auto const& index, std::size_t axis) {
    index_type result = 0, stride = 1;
    auto add = [&](BlockSpace const& space) {
      index_type offset = 0;
      for (std::size_t sector = 0; sector < key.coordinate(axis); ++sector)
        offset += static_cast<index_type>(space[sector].dim);
      result += stride * (offset + index[axis++]);
      stride *= static_cast<index_type>(space.total_dim());
    };
    std::apply([&](auto const&... space) { (add(space), ...); }, boundary.spaces());
    return result;
  };
  for (auto const& key : map.stored_keys())
  {
    auto block = map.block(key);
    test::for_each_block_index(block, [&](auto... i) {
      std::array const index{i...};
      function(block[i...], flatten(map.codomain(), key, index, 0),
               flatten(map.domain(), key, index, map.codomain().size()));
    });
  }
}

template <class Map> auto to_matrix(Map const& map, index_type rows, index_type columns)
{
  DenseMatrix<block_tensor_value_t<Map>> result(rows, columns);
  for_each_entry(map, [&](auto const& entry, index_type row, index_type column) { result[row, column] = entry; });
  return result;
}

// A self-adjoint map on two legs of dimensions 4 and 5. In charge 1 one of the four rectangles is missing.
// Charge 2 has no stored block. The fragments (0, 0) and (2, 1) meet only when 2 + 1 is 0.
template <class T> PairMap<T> sample_map(QNum const& q1)
{
  auto const sym = q1.symmetry();
  auto const q0 = QNum::identity(sym), q2 = q1 + q1;
  BlockSpace const x(sym, {{q0, 2}, {q1, 1}, {q2, 1}}, "x"), y(sym, {{q0, 3}, {q1, 2}}, "y");
  std::vector<BlockKey<4>> keys{BlockKey<4>{{0, 0, 0, 0}}, BlockKey<4>{{0, 1, 0, 1}}, BlockKey<4>{{0, 1, 1, 0}},
                                BlockKey<4>{{1, 0, 0, 1}}, BlockKey<4>{{2, 1, 2, 1}}};
  if (q2 + q1 == q0)
  {
    keys.push_back(BlockKey<4>{{0, 0, 2, 1}});
    keys.push_back(BlockKey<4>{{2, 1, 0, 0}});
  }
  PairMap<T> map(sym, Codomain{x, y}, Domain{x, y}, keys);
  for_each_entry(map, [](T& entry, index_type row, index_type column) {
    using R = make_real_t<T>;
    entry = row == column ? R(row % 3 ? 4 + row : -3 - row) : R(1 + (row * column) % 5) / R(4);
    if constexpr (Complex<T>) entry += T{R(0), R(row - column) / R(8)};
  });
  return map;
}

// The residual and the Gram matrix do not depend on the phases, nor on the basis of a degenerate eigenspace.
template <class T, class Factors, class R>
void check_eigenpairs(DenseMatrix<T> const& a, Factors const& factors, std::size_t rank, R residual_bound,
                      R orthogonality_bound)
{
  auto const n = a.extent(0), k = static_cast<index_type>(rank);
  auto const w = to_matrix(to_host(factors.eigenvectors), n, k);
  auto const lambda = to_matrix(factors.eigenvalues, k, k);
  for (index_type j = 0; j < k; ++j)
  {
    for (index_type i = 0; i < n; ++i)
    {
      T residual = -lambda[j, j] * w[i, j];
      for (index_type l = 0; l < n; ++l)
        residual += a[i, l] * w[l, j];
      EXPECT_LE(math::abs(residual), residual_bound) << "row " << i << ", state " << j;
    }
    for (index_type i = 0; i < k; ++i)
    {
      T inner = T(-R(i == j));
      for (index_type l = 0; l < n; ++l)
        inner += uni20::conj(w[l, i]) * w[l, j];
      EXPECT_LE(math::abs(inner), orthogonality_bound) << "states " << i << ", " << j;
    }
  }
}

template <class W> auto projector(W const& w, index_type n, std::size_t rank)
{
  auto const k = static_cast<index_type>(rank);
  auto const columns = to_matrix(w, n, k);
  DenseMatrix<block_tensor_value_t<W>> p(n, n);
  for (index_type i = 0; i < n; ++i)
    for (index_type j = 0; j < n; ++j)
      for (index_type l = 0; l < k; ++l)
        p[i, j] += columns[i, l] * uni20::conj(columns[j, l]);
  return p;
}

TYPED_TEST(CudaBlockEighScalars, MatchesTheHostWithSeveralLegsAndMissingBlocks)
{
  using T = TypeParam;
  using R = make_real_t<T>;
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}, .streams_per_device = 2});
  auto& resources = runtime.device_resources(0);
  constexpr index_type n = 20;
  // On a V100 the worst eigenvalue or residual error is 117 epsilon, for a map of norm 25. The worst error of W† W or
  // of a projector is 12 epsilon.
  R const value_bound = R(1024) * numeric_limits<R>::epsilon();
  R const vector_bound = R(128) * numeric_limits<R>::epsilon();
  for (auto const& charge :
       {make_qnum(Symmetry{"N:U(1)"}, {{"N", 1}}), make_qnum(Symmetry{"N:Z(3)"}, {{"N", Z(3)(1)}})})
    for (auto order : {BlockEighOrder::Algebraic, BlockEighOrder::Modulus})
    {
      SCOPED_TRACE(::testing::Message() << (charge.symmetry() == Symmetry{"N:U(1)"} ? "U(1)" : "Z(3)")
                                        << (order == BlockEighOrder::Algebraic ? ", algebraic" : ", modulus"));
      auto const host = sample_map<T>(charge);
      auto const device = to_device(host, resources);
      auto const a = to_matrix(host, n, n);
      auto const reference = block_eigh(host, {.order = order});
      auto const full = block_eigh(device, {.order = order});
      ASSERT_EQ(full.sectors().size(), reference.sectors().size());
      for (std::size_t i = 0; i < full.sectors().size(); ++i)
      {
        EXPECT_EQ(full.sectors()[i].charge, reference.sectors()[i].charge);
        EXPECT_EQ(full.sectors()[i].stored_source_keys, reference.sectors()[i].stored_source_keys);
      }
      ASSERT_EQ(full.spectrum().size(), 20u);
      for (std::size_t i = 0; i < 20; ++i)
      {
        EXPECT_EQ(full.spectrum()[i].id, reference.spectrum()[i].id) << i;
        EXPECT_LE(math::abs(full.spectrum()[i].eigenvalue - reference.spectrum()[i].eigenvalue), value_bound) << i;
      }
      auto const factors = materialize_eigh(full, select_eigh_states(full), {.bond_label = "k"});
      EXPECT_EQ(&factors.eigenvectors.allocation_context(), &resources);
      EXPECT_EQ(factors.eigenvectors.codomain(), host.codomain());
      EXPECT_EQ(factors.eigenvectors.domain(), factors.eigenvalues.domain());
      EXPECT_EQ(factors.eigenvectors.domain().template space<0>().label(), "k");
      check_eigenpairs(a, factors, 20, value_bound, vector_bound);

      // Each cut leaves a wide gap in every sector, so the kept subspace is well defined. The largest one takes the
      // whole zero eigenspace of charge 2 in algebraic order and none of it in modulus order.
      for (std::size_t count : {1, 4, order == BlockEighOrder::Algebraic ? 17 : 15})
      {
        SCOPED_TRACE("leading " + std::to_string(count));
        BlockEighOptions<R> const options{.order = order, .leading = count};
        auto const expected = block_eigh(host, options);
        auto const leading = block_eigh(device, options);
        auto const chosen = select_eigh_states(expected, count);
        auto const selection = select_eigh_states(leading, count);
        ASSERT_TRUE(std::ranges::equal(selection.state_ids(), chosen.state_ids()));
        auto const rank = selection.state_ids().size();
        auto const kept = materialize_eigh(leading, selection);
        check_eigenpairs(a, kept, rank, value_bound, vector_bound);
        auto const p = projector(to_host(kept.eigenvectors), n, rank);
        auto const q = projector(materialize_eigh(expected, chosen).eigenvectors, n, rank);
        for (index_type i = 0; i < n; ++i)
          for (index_type j = 0; j < n; ++j)
            EXPECT_LE(math::abs(p[i, j] - q[i, j]), vector_bound) << i << ", " << j;
      }
    }
}

TEST_F(CudaBlockEigh, LeadingFollowsAClusterThroughAnotherCharge)
{
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}, .streams_per_device = 2});
  Symmetry const sym{"N:U(1)"};
  BlockSpace const space(sym, {{QNum::identity(sym), 10}, {make_qnum(sym, {{"N", 1}}), 1}});
  BlockKey<2> const a{{0, 0}}, b{{1, 1}};
  Matrix<double> host(sym, Codomain{space}, Domain{space}, {a, b});
  // The cluster 8, 7.75, 7.5 (five times) crosses a cut after one state and holds states of both charges.
  host.block(a)[0, 0] = 8;
  for (int i = 1; i < 6; ++i)
    host.block(a)[i, i] = 7.5;
  host.block(b)[0, 0] = 7.75;
  auto const device = to_device(host, runtime.device_resources(0));
  BlockEighOptions<double> options{.leading = 1, .clusters = {.relative_tolerance = 0.07}};
  for (auto [mode, kept] : {std::pair{linalg::ClusterMode::Keep, 7u}, std::pair{linalg::ClusterMode::Drop, 0u},
                            std::pair{linalg::ClusterMode::Split, 1u}})
  {
    SCOPED_TRACE(kept);
    options.clusters.mode = mode;
    auto const expected = block_eigh(host, options);
    auto const actual = block_eigh(device, options);
    for (std::size_t i = 0; i < 2; ++i)
    {
      EXPECT_EQ(actual.sectors()[i].used_selected_range, expected.sectors()[i].used_selected_range);
      EXPECT_EQ(actual.sectors()[i].eigenvectors.extent(1), expected.sectors()[i].eigenvectors.extent(1));
      EXPECT_EQ(actual.sectors()[i].columns, expected.sectors()[i].columns);
    }
    auto const selection = select_eigh_states(actual, 1);
    ASSERT_EQ(selection.state_ids().size(), kept);
    auto const [values, vectors, info] =
        linalg::truncated_eigh(device, {.maximum_retained_extent = 1, .clusters = options.clusters});
    EXPECT_EQ(info.retained_rank, kept);
    EXPECT_EQ(info.available_rank, 11u);
    EXPECT_EQ(info.cluster_adjustment, static_cast<std::ptrdiff_t>(kept) - 1);
    double const trace = 8. + 7.75 + 5 * 7.5;
    EXPECT_NEAR(info.discarded_weight, kept == 0 ? 1. : kept == 1 ? (trace - 8.) / trace : 0., 1e-13);
    EXPECT_EQ(values.storage().buffer().size(), kept);
    EXPECT_EQ(vectors.domain(), values.domain());
    EXPECT_TRUE(std::ranges::equal(selection.state_ids(), select_eigh_states(expected, 1).state_ids()));
    check_eigenpairs(to_matrix(host, 11, 11), materialize_eigh(actual, selection), kept, 1e-13, 1e-13);
  }
}

// Ranks run against the ascending columns of cuSOLVER. The kept vectors still need one copy for each consecutive run.
TEST_F(CudaBlockEigh, CopiesEachRunOfColumnsOnce)
{
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}, .streams_per_device = 2});
  Symmetry const sym{"N:U(1)"};
  auto const q0 = QNum::identity(sym), q1 = make_qnum(sym, {{"N", 1}});
  BlockSpace const x(sym, {{q0, 2}, {q1, 3}}, "x"), y(sym, {{q0, 1}, {q1, 1}}, "y");
  // Charge 1 has the fragments (1, 0) and (0, 1). Its columns have the values -9, -7, -1, 2, 6.
  BlockKey<4> const a{{1, 0, 1, 0}}, b{{0, 1, 0, 1}};
  std::array const diagonal_a{6., -1., -7.};
  std::array const diagonal_b{2., -9.};
  PairMap<cdouble> host(sym, Codomain{x, y}, Domain{x, y}, {a, b});
  for (index_type i = 0; i < 3; ++i)
    host.block(a)[i, 0, i, 0] = diagonal_a[i];
  for (index_type i = 0; i < 2; ++i)
    host.block(b)[i, 0, i, 0] = diagonal_b[i];
  auto const device = to_device(host, runtime.device_resources(0));

  auto check = [&](BlockEighOrder order, std::vector<std::size_t> const& ranks, std::vector<double> const& values,
                   [[maybe_unused]] std::size_t runs) {
    SCOPED_TRACE(::testing::Message() << ranks.size() << " states in " << runs << " runs");
    auto const result = block_eigh(device, {.order = order});
    std::vector<BlockEighStateId> ids;
    for (auto rank : ranks)
      ids.push_back({q1, rank});
    auto const selection = make_eigh_selection(result.spectrum(), std::span<BlockEighStateId const>{ids});
#if UNI20_ENABLE_DISPATCH_DIAGNOSTICS
    std::size_t kernels = 0;
    linalg::dispatch_diagnostics::scoped_sink capture([&](auto const& event) { kernels += event.succeeded(); });
#endif
    auto const factors = materialize_eigh(result, selection);
#if UNI20_ENABLE_DISPATCH_DIAGNOSTICS
    EXPECT_EQ(kernels, 2 * runs);
#endif
    auto const kept = factors.eigenvalues.diagonal_values(BlockKey<2>{{0, 0}});
    ASSERT_EQ(kept.size(), values.size());
    auto const vectors = to_host(factors.eigenvectors);
    for (index_type k = 0; k < std::ssize(kept); ++k)
    {
      EXPECT_NEAR(kept[k], values[k], 1e-13);
      for (index_type i = 0; i < 3; ++i)
        EXPECT_NEAR((math::abs(vectors.block(BlockKey<3>{{1, 0, 0}})[i, 0, k])), diagonal_a[i] == values[k], 1e-13);
      for (index_type i = 0; i < 2; ++i)
        EXPECT_NEAR((math::abs(vectors.block(BlockKey<3>{{0, 1, 0}})[i, 0, k])), diagonal_b[i] == values[k], 1e-13);
    }
  };
  check(BlockEighOrder::Algebraic, {0, 1, 2}, {6, 2, -1}, 1);
  check(BlockEighOrder::Algebraic, {2, 3}, {-1, -7}, 1);
  check(BlockEighOrder::Algebraic, {3, 0, 1}, {6, 2, -7}, 2);
  check(BlockEighOrder::Modulus, {0, 1}, {-9, -7}, 1);
  check(BlockEighOrder::Modulus, {0, 1, 2, 3, 4}, {-9, -7, 6, 2, -1}, 2);
  check(BlockEighOrder::Modulus, {4}, {-1}, 1);
}

TEST_F(CudaBlockEigh, PartialTraceOnAnAdjoint)
{
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}, .streams_per_device = 2});
  Symmetry const sym{"N:U(1)"};
  BlockSpace const x(sym, {{QNum::identity(sym), 4}});
  BlockKey<2> const key{{0, 0}};
  Matrix<cdouble> host(sym, Codomain{x}, Domain{x}, {key});
  // The second trace exceeds the scalar range, although every eigenvalue fits.
  for (double unit : {1., 2e307})
  {
    for (index_type i = 0; i < 4; ++i)
      host.block(key)[i, i] = unit * (i + 1);
    auto const device = to_device(host, runtime.device_resources(0));
    auto const result = linalg::truncated_eigh(adjoint(device), {.maximum_retained_extent = 1});
    EXPECT_NEAR(result.truncation.discarded_weight, 0.6, 1e-13);
  }
}

TEST_F(CudaBlockEigh, KeepsTheHostContractForOptionsAndEmptySelections)
{
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}, .streams_per_device = 2});
  auto& resources = runtime.device_resources(0);
  Symmetry const sym{"N:U(1)"};
  BlockSpace const x(sym, {{QNum::identity(sym), 2}}, "x"), y(sym, {{QNum::identity(sym), 2}}, "y");
  BlockKey<2> const key{{0, 0}};
  Matrix<double> host(sym, Codomain{x}, Domain{x}, {key});
  // Only the lower triangle holds the coupling.
  host.block(key)[1, 0] = 2;
  auto const device = to_device(host, resources);
  EXPECT_THROW((void)block_eigh(device, {.driver = linalg::EighDriver::DivideAndConquer}), std::invalid_argument);
  EXPECT_THROW((void)block_eigh(device, {.leading = 1, .clusters = {.gap_window = 1}}), std::invalid_argument);
  EXPECT_THROW((void)block_eigh(to_device(Matrix<double>(sym, Codomain{x}, Domain{y}, {key}), resources)),
               std::invalid_argument);

  auto const lower = block_eigh(device, {.leading = 1, .triangle = linalg::MatrixTriangle::Lower});
  EXPECT_NEAR(lower.spectrum().front().eigenvalue, 2, 1e-14);
  EXPECT_EQ(block_eigh(device).spectrum().front().eigenvalue, 0);
  // The blocks of a transposed matrix are strided views, and its upper triangle holds the coupling.
  EXPECT_NEAR(block_eigh(transpose(device)).spectrum().front().eigenvalue, 2, 1e-14);

  auto const none = block_eigh(device, {.leading = 0});
  EXPECT_TRUE(none.spectrum().empty());
  auto const factors = materialize_eigh(none, select_eigh_states(none));
  EXPECT_EQ(factors.eigenvectors.stored_block_count(), 0u);
  EXPECT_EQ(&factors.eigenvectors.allocation_context(), &resources);
}
} // namespace
