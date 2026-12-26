#include "block_tensor_test_indices.hpp"
#include <gtest/gtest.h>
#include <uni20/symmetry/block_tensor_adjoint.hpp>
#include <uni20/symmetry/block_tensor_contract.hpp>
#include <uni20/symmetry/block_tensor_linear.hpp>
#include <uni20/symmetry/block_tensor_pairs.hpp>
#include <uni20/symmetry/block_tensor_svd.hpp>
#include <uni20/symmetry/block_tensor_transfer.hpp>
#include <uni20/symmetry/u1.hpp>

namespace
{
using namespace uni20;
using Key = BlockKey<4>;

template <typename T> auto sample_map()
{
  symmetry::Symmetry const sym{"N:U(1)"};
  auto zero = symmetry::QNum::identity(sym);
  auto one = symmetry::make_qnum(sym, {{"N", 1}});
  BlockSpace const x(sym, {{zero, 2}, {one, 1}}, "x");
  using Map =
      BlockTensor<T, Codomain<BlockSpace, BlockSpace>, Domain<BlockSpace, BlockSpace>, PackedCompleteBlockStorage<>>;
  Map a(sym, Codomain{x, x}, Domain{x, x});
  // The global top three contain one state of charge zero and two of charge one.
  auto const phase = [] {
    if constexpr (Complex<T>)
      return T{0.6, 0.8};
    else
      return T{-1};
  }();
  a.block(Key{{0, 0, 0, 0}})[1, 0, 0, 1] = 8.0 * phase;
  a.block(Key{{0, 1, 1, 0}})[0, 0, 0, 1] = 6.0 * phase;
  a.block(Key{{1, 0, 0, 1}})[0, 1, 0, 0] = 4.0 * phase;
  a.block(Key{{1, 1, 1, 1}})[0, 0, 0, 0] = 2.0 * phase;
  return a;
}

template <class A, class Reference> void check_factors(A const& a, Reference const& reference)
{
  auto verify = [&](auto const& u, auto const& s, auto const& vh, bool truncated) {
    static_assert(std::same_as<block_tensor_value_t<decltype(s)>, double>);
    EXPECT_EQ(u.codomain(), a.codomain());
    EXPECT_EQ(vh.domain(), a.domain());
    auto const& bond = u.domain().template space<0>();
    EXPECT_EQ(s.domain().template space<0>(), bond);
    EXPECT_EQ(s.codomain().template space<0>(), bond);
    EXPECT_EQ(vh.codomain().template space<0>(), bond);
    if (truncated)
    {
      ASSERT_EQ(bond.size(), 2u);
      EXPECT_EQ(bond[0].q, symmetry::QNum::identity(a.symmetry()));
      EXPECT_EQ(bond[0].dim, 1u);
      EXPECT_EQ(bond[1].q, symmetry::make_qnum(a.symmetry(), {{"N", 1}}));
      EXPECT_EQ(bond[1].dim, 2u);
    }
#if UNI20_BACKEND_CUSOLVER
    if constexpr (!ImmediateBlockTensorView<A>)
    {
      EXPECT_EQ(&u.allocation_context(), &a.allocation_context());
      EXPECT_EQ(&s.allocation_context(), &a.allocation_context());
      EXPECT_EQ(&vh.allocation_context(), &a.allocation_context());
    }
#endif
    static_assert(DiagonalBlockTensorView<decltype(s)>);
    EXPECT_EQ(s.storage().buffer().size(), truncated ? 3u : 9u);
    auto check = [&](auto&& reconstructed) {
      auto host = [&] {
#if UNI20_BACKEND_CUSOLVER
        if constexpr (!ImmediateBlockTensorView<A>)
          return to_host(reconstructed);
        else
#endif
          return std::move(reconstructed);
      }();
      for (auto key : reference.stored_keys())
      {
        if (truncated && (key == Key{{1, 1, 1, 1}}))
        {
          EXPECT_FALSE(host.find_block(key));
          continue;
        }
        auto actual = host.block(key);
        auto expected = reference.block(key);
        test::for_each_block_index(actual,
                                   [&](auto... i) { EXPECT_LT(math::abs(actual[i...] - expected[i...]), 1e-11); });
      }
    };
    check(contract(u, contract(s, vh)));
    check(contract(contract(u, s), vh));
    check(contract(u, contract(adjoint(s), vh)));
  };
  auto [u, s, vh] = linalg::svd(a);
  verify(u, s, vh, false);
  auto [left, values, right, info] = linalg::truncated_svd(a, {.maximum_retained_extent = 3});
  ASSERT_EQ(info.available_rank, 9u);
  EXPECT_EQ(info.retained_rank, 3u);
  EXPECT_NEAR(info.discarded_weight, 4. / 120., 1e-13);
  verify(left, values, right, true);
  auto const retained_norm = norm_host(values);
  EXPECT_NEAR(retained_norm, math::sqrt(116.), 1e-11);
  scale(values, 1. / retained_norm);
  EXPECT_NEAR(inner_product_host(values, values), 1., 1e-12);
  auto [empty_u, empty_s, empty_vh, empty_info] = linalg::truncated_svd(a, {.maximum_retained_extent = 0});
  EXPECT_EQ(empty_info.retained_rank, 0U);
  EXPECT_TRUE(empty_s.stored_keys().empty());
  EXPECT_EQ(empty_s.storage().buffer().size(), 0u);
  EXPECT_TRUE(contract(empty_u, contract(empty_s, empty_vh)).stored_keys().empty());
}

auto clustered_map()
{
  symmetry::Symmetry const sym{"N:U(1)"};
  auto zero = symmetry::QNum::identity(sym);
  auto one = symmetry::make_qnum(sym, {{"N", 1}});
  BlockSpace const y(sym, {{zero, 8}, {one, 8}}, "y");
  BlockSpace const x(sym, {{zero, 10}, {one, 8}}, "x");
  using Map = BlockTensor<cdouble, Codomain<BlockSpace>, Domain<BlockSpace>, PackedCompleteBlockStorage<>>;
  Map a(sym, Codomain{y}, Domain{x});
  // Alternating charges fill the range from 8 to 7.55. The probes of both sectors end inside it.
  std::array<double, 8> first{9, 8, 7.85, 7.70, 7.55, 3, 2, 1}, second{7.925, 7.775, 7.625, 3, 2, 1, .5, .25};
  for (index_type i = 0; i < 8; ++i)
  {
    a.block(BlockKey<2>{{0, 0}})[i, 9 - i] = cdouble{.6, .8} * first[i];
    a.block(BlockKey<2>{{1, 1}})[i, 7 - i] = cdouble{-.8, .6} * second[i];
  }
  return a;
}

template <class Factor> auto read_factor(Factor const& a)
{
#if UNI20_BACKEND_CUSOLVER
  if constexpr (!ImmediateBlockTensorView<Factor>)
    return to_host(a);
  else
#endif
    return a;
}

template <class Map> void check_selected(Map const& a, BlockSvdDriver driver)
{
  auto full = block_svd(clustered_map());
  for (auto mode : {linalg::ClusterMode::Keep, linalg::ClusterMode::Drop, linalg::ClusterMode::Split})
  {
    linalg::SvdTruncationPolicy<double> policy{.maximum_retained_extent = 2,
                                               .clusters = {.mode = mode, .relative_tolerance = .06}};
    BlockSvdReport report;
    auto [u, s, vh, info] = linalg::truncated_svd(a, policy, {}, &report);
    auto chosen = select_svd_states(full.spectrum(), policy);
    auto ref = materialize_svd(full, chosen);
    EXPECT_EQ(report.size(), mode == linalg::ClusterMode::Keep ? 4u : 2u);
    for (auto const& solve : report)
    {
      EXPECT_EQ(solve.driver, driver);
      EXPECT_LT(solve.computed_rank, solve.available_rank);
    }
    EXPECT_EQ(info.available_rank, 16u);
    EXPECT_EQ(info.retained_rank, ref.truncation.retained_rank);
    EXPECT_EQ(info.cluster_adjustment, ref.truncation.cluster_adjustment);
    EXPECT_NEAR(info.original_squared_norm, ref.truncation.original_squared_norm, 1e-10);
    EXPECT_NEAR(info.discarded_weight, ref.truncation.discarded_weight, 1e-12);
    ASSERT_EQ(s.domain(), ref.singular_values.domain());
    auto reference =
        contract(ref.left_singular_vectors, contract(ref.singular_values, ref.right_singular_vectors_adjoint));
    auto actual = read_factor(contract(u, contract(s, vh)));
    for (auto key : reference.stored_keys())
    {
      auto got = actual.block(key), expected = reference.block(key);
      test::for_each_block_index(got, [&](auto... i) { EXPECT_LT(math::abs(got[i...] - expected[i...]), 1e-11); });
    }
  }
  BlockSvdReport report;
  auto by_weight =
      linalg::truncated_svd(a, {.maximum_retained_extent = 2, .maximum_discarded_weight = .1}, {}, &report);
  ASSERT_EQ(report.size(), 2u);
  for (auto const& solve : report)
    EXPECT_EQ(solve.driver, BlockSvdDriver::Gesvd);
}

TEST(BlockSvdMaps, SelectedSectorsExtendAcrossCharges) { check_selected(clustered_map(), BlockSvdDriver::Gesvdx); }

TEST(BlockSvdMaps, GapWindowUsesTheCompleteSpectrum)
{
  auto const a = clustered_map();
  linalg::SvdTruncationPolicy<double> const policy{.maximum_retained_extent = 5, .clusters = {.gap_window = 1}};
  BlockSvdReport report;
  auto const result = linalg::truncated_svd(a, policy, {}, &report);
  ASSERT_EQ(report.size(), 2u);
  for (auto const& solve : report)
    EXPECT_EQ(solve.computed_rank, solve.available_rank);
  // The first cut from 5 on whose gap exceeds every later one is between 7.55 and 3.
  EXPECT_EQ(result.truncation.retained_rank, 8u);
  EXPECT_EQ(select_svd_states(block_svd(a).spectrum(), policy).truncation().retained_rank, 8u);
}

TEST(BlockSvdMaps, GesvdxWorkspaceDependsOnScalar)
{
  using linalg::lapack_detail::try_gesvdx_workspace;
  // Exercise the allocation plan without allocating a 12000 by 12000 matrix.
  auto const real = try_gesvdx_workspace<double>(12000, 12000);
  ASSERT_TRUE(real);
  EXPECT_EQ(real->integer_work, 144000u);
  EXPECT_EQ(real->real_work, 0u);
  auto const complex_work = try_gesvdx_workspace<cdouble>(12000, 12000);
  if constexpr (sizeof(blas_int) == 4)
  {
    EXPECT_FALSE(complex_work);
    // LP64 real GESVDX fits here. The complex RWORK bound instead
    // routes the request for two candidates to the full solver.
    EXPECT_EQ(uni20::detail::host_svd_candidate_count<double>(11239, 11239, 2), 2u);
    EXPECT_EQ(uni20::detail::host_svd_candidate_count<cdouble>(11239, 11239, 2), 11239u);
    EXPECT_FALSE(try_gesvdx_workspace<float>(33000, 33000));
  }
  else
  {
    ASSERT_TRUE(complex_work);
    EXPECT_EQ(complex_work->real_work, 2448480000u);
  }
  EXPECT_FALSE(try_gesvdx_workspace<double>(numeric_limits<blas_int>::max() / 12 + 1,
                                           numeric_limits<blas_int>::max() / 12 + 1));
}

TEST(BlockSvdMaps, OmittedTailCanExceedTheScalarRange)
{
  symmetry::Symmetry const sym{"N:U(1)"};
  BlockSpace const x(sym, {{symmetry::QNum::identity(sym), 4}}, "x");
  using Map = BlockTensor<double, Codomain<BlockSpace>, Domain<BlockSpace>, PackedCompleteBlockStorage<>>;
  Map a(sym, Codomain{x}, Domain{x});
  auto b = a.block(BlockKey<2>{{0, 0}});
  b[0, 0] = 1.7e308;
  b[1, 1] = 1.6e308;
  b[2, 2] = 1.5e308;
  b[3, 3] = 1.4e308;
  linalg::SvdTruncationPolicy<double> policy{.maximum_retained_extent = 1};
  BlockSvdReport report;
  auto cut = linalg::truncated_svd(a, policy, {}, &report);
  ASSERT_EQ(report.size(), 1u);
  EXPECT_EQ(report.front().driver, BlockSvdDriver::Gesvdx);
  auto full = block_svd(a);
  auto selection = select_svd_states(full.spectrum(), policy);
  EXPECT_EQ(selection.truncation().original_squared_norm, numeric_limits<double>::infinity());
  EXPECT_EQ(cut.truncation.original_squared_norm, selection.truncation().original_squared_norm);
  EXPECT_NEAR(selection.truncation().discarded_weight, 677. / 966., 1e-14);
  EXPECT_NEAR(cut.truncation.discarded_weight, selection.truncation().discarded_weight, 1e-14);
}

TEST(BlockSvdMaps, OmittedTailSurvivesCancellation)
{
  symmetry::Symmetry const sym{"N:U(1)"};
  BlockSpace const x(sym, {{symmetry::QNum::identity(sym), 5}}, "x");
  using Map = BlockTensor<double, Codomain<BlockSpace>, Domain<BlockSpace>, PackedCompleteBlockStorage<>>;
  Map a(sym, Codomain{x}, Domain{x});
  auto b = a.block(BlockKey<2>{{0, 0}});
  b[0, 0] = 1.;
  b[1, 1] = 1e-9;
  b[2, 2] = 8e-10;
  b[3, 3] = 6e-10;
  b[4, 4] = 1e-10;
  BlockSvdReport report;
  auto cut = linalg::truncated_svd(a, {.maximum_retained_extent = 1}, {}, &report);
  ASSERT_EQ(report.size(), 1u);
  EXPECT_EQ(report[0].driver, BlockSvdDriver::Gesvdx);
  EXPECT_NEAR(cut.truncation.discarded_weight, 2.01e-18, 1e-28);
}

template <class T> class DegenerateSectorSvd : public ::testing::Test {};
using DegenerateSectorScalars = ::testing::Types<float, double, cfloat, cdouble>;
TYPED_TEST_SUITE(DegenerateSectorSvd, DegenerateSectorScalars);

// A sector with exact zero singular values inside the requested range is one the
// selected host driver cannot serve. The call must give the full route's result.
template <class T, class Fill>
void expect_full_route(std::size_t rows, std::size_t columns, std::size_t retained, Fill&& fill)
{
  using R = make_real_t<T>;
  symmetry::Symmetry const sym{"N:U(1)"};
  auto const zero = symmetry::QNum::identity(sym);
  BlockSpace const y(sym, {{zero, rows}}, "y"), x(sym, {{zero, columns}}, "x");
  using Map = BlockTensor<T, Codomain<BlockSpace>, Domain<BlockSpace>, PackedCompleteBlockStorage<>>;
  Map a(sym, Codomain{y}, Domain{x});
  auto block = a.block(BlockKey<2>{{0, 0}});
  for (std::size_t i = 0; i < rows; ++i)
    for (std::size_t j = 0; j < columns; ++j)
      block[i, j] = fill(i, j);
  linalg::SvdTruncationPolicy<R> const policy{.maximum_retained_extent = retained};
  BlockSvdReport report;
  auto [u, s, vh, info] = linalg::truncated_svd(a, policy, {}, &report);
  ASSERT_FALSE(report.empty());
  EXPECT_EQ(report.back().driver, BlockSvdDriver::Gesvd);
  auto full = block_svd(a);
  auto ref = materialize_svd(full, select_svd_states(full.spectrum(), policy));
  R const tolerance = R{64} * numeric_limits<R>::epsilon();
  EXPECT_EQ(info.retained_rank, ref.truncation.retained_rank);
  EXPECT_EQ(info.cluster_adjustment, ref.truncation.cluster_adjustment);
  EXPECT_NEAR(info.original_squared_norm, ref.truncation.original_squared_norm,
              tolerance * (R{1} + ref.truncation.original_squared_norm));
  EXPECT_NEAR(info.discarded_weight, ref.truncation.discarded_weight, tolerance);
  ASSERT_EQ(s.domain(), ref.singular_values.domain());
  auto reference =
      contract(ref.left_singular_vectors, contract(ref.singular_values, ref.right_singular_vectors_adjoint));
  auto actual = contract(u, contract(s, vh));
  for (auto key : reference.stored_keys())
  {
    auto got = actual.block(key), expected = reference.block(key);
    test::for_each_block_index(got, [&](auto... i) { EXPECT_LT(math::abs(got[i...] - expected[i...]), tolerance); });
  }
}

TYPED_TEST(DegenerateSectorSvd, ZeroSector)
{
  for (std::size_t n : {1u, 4u, 9u})
    expect_full_route<TypeParam>(n, n, 1, [](std::size_t, std::size_t) { return TypeParam{}; });
  expect_full_route<TypeParam>(8, 4, 2, [](std::size_t, std::size_t) { return TypeParam{}; });
  expect_full_route<TypeParam>(4, 8, 2, [](std::size_t, std::size_t) { return TypeParam{}; });
}

TYPED_TEST(DegenerateSectorSvd, ZeroSingularValuesInsideTheRequestedRange)
{
  using R = make_real_t<TypeParam>;
  // diag(1, 1/2, 0, 0), with three values requested for two retained.
  expect_full_route<TypeParam>(
      4, 4, 2, [](std::size_t i, std::size_t j) { return i == j && i < 2 ? TypeParam(R{1} / R(i + 1)) : TypeParam{}; });
  // Dense in the upper half of the rows and zero below.
  for (std::size_t n : {4u, 8u})
    expect_full_route<TypeParam>(n, n, n / 2, [n](std::size_t i, std::size_t j) {
      return i < n / 2 ? TypeParam(R(1 + (3 * i + 5 * j) % 7) / R{8}) : TypeParam{};
    });
}

TYPED_TEST(DegenerateSectorSvd, RankOneSector)
{
  using R = make_real_t<TypeParam>;
  // Single-precision GESVDX reports an internal failure for some of these sizes.
  for (std::size_t n : {5u, 6u, 16u, 33u})
    expect_full_route<TypeParam>(n, n, 1, [](std::size_t i, std::size_t j) { return TypeParam(R(i + 1) * R(j + 1)); });
}

TEST(BlockSvdMaps, RealAndComplexReconstructAcrossBothBoundaries)
{
  auto a = sample_map<double>();
  auto b = sample_map<cdouble>();
  check_factors(a, a);
  check_factors(b, b);
  EXPECT_THROW((void)linalg::svd(a, {.left = linalg::SvdVectorExtent::Full}), std::invalid_argument);
  EXPECT_THROW((void)linalg::truncated_svd(b, {}, {.right = linalg::SvdVectorExtent::Full}), std::invalid_argument);
}

#if UNI20_BACKEND_CUSOLVER
TEST(BlockSvdMaps, CudaDiagonalSupportsTensorProductAndFullPairing)
{
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess || !count) GTEST_SKIP() << "CUDA device unavailable";
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}, .streams_per_device = 2});
  auto& resources = runtime.device_resources(0);
  symmetry::Symmetry sym{"N:U(1)"};
  BlockSpace x(sym, {{symmetry::QNum::identity(sym), 2}}, "x");
  using Map = BlockTensor<cdouble, Codomain<BlockSpace>, Domain<BlockSpace>, PackedCompleteBlockStorage<>>;
  Map input(sym, Codomain{x}, Domain{x});
  auto block = input.block(BlockKey<2>{});
  block[0, 0] = 3.;
  block[1, 1] = {0., 2.};
  auto [u, s, vh] = linalg::svd(to_device(input, resources));

  // Use the same singular vectors on both devices so their arbitrary phases agree.
  auto host_s = to_host(s);
  auto product = tensor_product(s, u);
  EXPECT_EQ(&product.allocation_context(), &resources);
  auto actual = to_host(product.block(Key{}));
  auto reference = tensor_product(host_s, to_host(u));
  auto expected = reference.block(Key{});
  ASSERT_EQ(actual.extents(), expected.extents());
  test::for_each_block_index(actual, [&](auto... i) { EXPECT_EQ((actual[i...]), (expected[i...])); });

  auto trace = contract_pairs<AxisPair{0, 1}, AxisPair{1, 0}>(s, s);
  EXPECT_EQ(&trace.allocation_context(), &resources);
  auto host_trace = contract_pairs<AxisPair{0, 1}, AxisPair{1, 0}>(host_s, host_s);
  auto value = to_host(trace.block(BlockKey<0>{}));
  EXPECT_EQ(value[], (host_trace.block(BlockKey<0>{})[]));
  EXPECT_NEAR(value[], 13., 1e-12);
}

TEST(BlockSvdMaps, CudaReconstructsOnTheSourceDevice)
{
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess || !count) GTEST_SKIP() << "CUDA device unavailable";
  int device = count - 1;
  auto runtime = uni20::cuda::initialize(
      {.device_ordinals = device == 0 ? std::vector{0} : std::vector{0, device}, .streams_per_device = 2});
  auto a = sample_map<double>();
  auto b = sample_map<cdouble>();
  check_factors(to_device(a, runtime.device_resources(device)), a);
  check_factors(to_device(b, runtime.device_resources(device)), b);
  auto map = clustered_map();
  check_selected(to_device(map, runtime.device_resources(device)), BlockSvdDriver::SelectedEigh);
}
#endif
} // namespace
