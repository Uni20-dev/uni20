#include "block_tensor_test_indices.hpp"
#include <gtest/gtest.h>
#include <uni20/symmetry/block_tensor_adjoint.hpp>
#include <uni20/symmetry/block_tensor_contract.hpp>
#include <uni20/symmetry/block_tensor_linear.hpp>
#include <uni20/symmetry/block_tensor_pairs.hpp>
#include <uni20/symmetry/block_tensor_svd.hpp>
#include <uni20/symmetry/block_tensor_transfer.hpp>
#include <uni20/symmetry/u1.hpp>

#include <bit>
#include <cmath>
#include <numbers>
#include <random>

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
    if constexpr (ImmediateBlockTensorView<Map>)
    {
      ASSERT_EQ(report.size(), 2u);
      EXPECT_EQ(report[0].computed_rank + report[1].computed_rank, info.retained_rank);
      EXPECT_EQ(report[0].computed_rank, mode == linalg::ClusterMode::Keep ? 5u : info.retained_rank);
      EXPECT_EQ(report[1].computed_rank, mode == linalg::ClusterMode::Keep ? 3u : 0u);
    }
    else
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
  if constexpr (ImmediateBlockTensorView<Map>)
    EXPECT_EQ(report[0].computed_rank + report[1].computed_rank, by_weight.truncation.retained_rank);
  else
    for (auto const& solve : report)
      EXPECT_EQ(solve.driver, BlockSvdDriver::Gesvd);
}

TEST(BlockSvdMaps, SelectedSectorsExtendAcrossCharges) { check_selected(clustered_map(), BlockSvdDriver::Bdsdc); }

TEST(BlockSvdMaps, GapWindowUsesTheCompleteSpectrum)
{
  auto const a = clustered_map();
  linalg::SvdTruncationPolicy<double> const policy{.maximum_retained_extent = 5, .clusters = {.gap_window = 1}};
  BlockSvdReport report;
  auto const result = linalg::truncated_svd(a, policy, {}, &report);
  ASSERT_EQ(report.size(), 2u);
  EXPECT_EQ(report[0].computed_rank + report[1].computed_rank, result.truncation.retained_rank);
  // The first cut from 5 on whose gap exceeds every later one is between 7.55 and 3.
  EXPECT_EQ(result.truncation.retained_rank, 8u);
  EXPECT_EQ(select_svd_states(block_svd(a).spectrum(), policy).truncation().retained_rank, 8u);
}

TEST(BlockSvdMaps, SplitKeepsOneTripletOfAScaledRotation)
{
  symmetry::Symmetry const sym{"N:U(1)"};
  BlockSpace const x(sym, {{symmetry::QNum::identity(sym), 2}});
  using Map = BlockTensor<double, Codomain<BlockSpace>, Domain<BlockSpace>, PackedCompleteBlockStorage<>>;
  Map input(sym, Codomain{x}, Domain{x});
  auto a = input.block(BlockKey<2>{});
  // Both singular values equal the scale. Vary the rounding of the pair
  // without assuming which direction the provider picks in the tied space.
  for (int i = 0; i < 1024; ++i)
  {
    SCOPED_TRACE(i);
    double const angle = 2 * std::numbers::pi * i / 1024;
    double const scale = 1 + i / 512.;
    a[0, 0] = a[1, 1] = scale * std::cos(angle);
    a[1, 0] = scale * std::sin(angle);
    a[0, 1] = -a[1, 0];
    auto const cut =
        linalg::truncated_svd(input, {.maximum_retained_extent = 1, .clusters = {.mode = linalg::ClusterMode::Split}});
    ASSERT_EQ(cut.truncation.retained_rank, 1u);
    EXPECT_NEAR(cut.singular_values.diagonal_values(BlockKey<2>{})[0], scale, 1e-14);
    EXPECT_NEAR(cut.truncation.discarded_weight, .5, 1e-14);
  }
}

TEST(BlockSvdMaps, BdsdcWorkspaceFitsLapackIntegers)
{
  using linalg::lapack_detail::try_leading_svd_plan;
  EXPECT_FALSE(try_leading_svd_plan(0, 3));
  EXPECT_FALSE(try_leading_svd_plan(3, 0));
  auto const work = try_leading_svd_plan(12000, 12000);
  ASSERT_TRUE(work);
  EXPECT_EQ(work->integer_work, 96000u);
  EXPECT_EQ(work->real_work, 432048000u);
  if constexpr (sizeof(blas_int) == 4)
  {
    // 26754 is the last rank for which 3r² + 4r fits an LP64 provider.
    EXPECT_TRUE(try_leading_svd_plan(26754, 26754));
    EXPECT_FALSE(try_leading_svd_plan(26755, 26755));
  }
  auto const oversized = numeric_limits<blas_int>::max() / 8 + 1;
  EXPECT_FALSE(try_leading_svd_plan(oversized, oversized));
}

TEST(BlockSvdMaps, LongSectorsKeepTheLongDimensionOutOfGebrd)
{
  using linalg::lapack_detail::try_leading_svd_plan;
  // A direct (m + n) * 32 workspace query overflows LP64 on these shapes.
  for (auto [m, n] : {std::pair{68000000u, 3u}, std::pair{3u, 68000000u}})
  {
    auto const plan = try_leading_svd_plan(m, n);
    ASSERT_TRUE(plan);
    EXPECT_EQ(plan->bidiagonal_rows, 3);
    EXPECT_EQ(plan->bidiagonal_columns, 3);
  }
  auto const direct = try_leading_svd_plan(89, 30);
  auto const reduced = try_leading_svd_plan(90, 30);
  ASSERT_TRUE(direct);
  ASSERT_TRUE(reduced);
  EXPECT_EQ(direct->bidiagonal_rows, 89);
  EXPECT_EQ(reduced->bidiagonal_rows, 30);
}

struct SectorSvdChecks
{
    linalg::ClusterMode clusters = linalg::ClusterMode::Keep;
    bool relative_spectrum = false;
};

template <class T, class Fill>
void check_sector_svd(std::size_t m, std::size_t n, std::size_t retained, Fill fill, SectorSvdChecks checks = {})
{
  using R = make_real_t<T>;
  SCOPED_TRACE(::testing::Message() << m << " x " << n << ", retained " << retained);
  symmetry::Symmetry const sym{"N:U(1)"};
  auto const zero = symmetry::QNum::identity(sym);
  BlockSpace const y(sym, {{zero, m}}, "y"), x(sym, {{zero, n}}, "x");
  using Map = BlockTensor<T, Codomain<BlockSpace>, Domain<BlockSpace>, PackedCompleteBlockStorage<>>;
  Map input(sym, Codomain{y}, Domain{x});
  BlockKey<2> const key{};
  auto a = input.block(key);
  for (std::size_t i = 0; i < m; ++i)
    for (std::size_t j = 0; j < n; ++j)
      a[i, j] = fill(i, j);

  linalg::SvdTruncationPolicy<R> const policy{.maximum_retained_extent = retained,
                                              .clusters = {.mode = checks.clusters}};
  BlockSvdReport report;
  auto const [left, values, right, info] = linalg::truncated_svd(input, policy, {}, &report);
  ASSERT_EQ(report.size(), 1u);
  auto const rank = std::min(m, n);
  EXPECT_EQ(report.front().driver, BlockSvdDriver::Bdsdc);
  EXPECT_EQ(report.front().available_rank, rank);
  EXPECT_EQ(report.front().computed_rank, retained);

  // The bases inside a null space are not unique. Compare the selected
  // values and weight to a full solve, and check the vectors directly.
  auto const full = block_svd(input);
  auto const reference = select_svd_states(full.spectrum(), policy).truncation();
  R const tolerance = R{8} * R(std::max(m, n)) * numeric_limits<R>::epsilon();
  ASSERT_EQ(info.retained_rank, retained);
  EXPECT_EQ(info.retained_rank, reference.retained_rank);
  EXPECT_EQ(info.cluster_adjustment, reference.cluster_adjustment);
  EXPECT_NEAR(info.original_squared_norm, reference.original_squared_norm, tolerance * reference.original_squared_norm);
  R const weight_scale = checks.relative_spectrum ? reference.discarded_weight : R{1};
  EXPECT_LE(math::abs(info.discarded_weight - reference.discarded_weight), tolerance * weight_scale);
  auto const u = left.block(key);
  auto const s = values.diagonal_values(key);
  auto const vh = right.block(key);
  R const scale = full.spectrum().front().singular_value;
  for (std::size_t j = 0; j < retained; ++j)
  {
    R const expected = full.spectrum()[j].singular_value;
    EXPECT_LE(math::abs(s[j] - expected), tolerance * (checks.relative_spectrum ? expected : scale));
    for (std::size_t k = 0; k <= j; ++k)
    {
      T uu{}, vv{};
      for (std::size_t i = 0; i < m; ++i)
        uu += uni20::conj(u[i, j]) * u[i, k];
      for (std::size_t i = 0; i < n; ++i)
        vv += vh[j, i] * uni20::conj(vh[k, i]);
      EXPECT_LE(math::abs(uu - T(j == k)), tolerance);
      EXPECT_LE(math::abs(vv - T(j == k)), tolerance);
    }
    for (std::size_t i = 0; i < m; ++i)
    {
      T av{};
      for (std::size_t l = 0; l < n; ++l)
        av += a[i, l] * uni20::conj(vh[j, l]);
      EXPECT_LE(math::abs(av - u[i, j] * s[j]), tolerance * scale);
    }
    for (std::size_t l = 0; l < n; ++l)
    {
      T uha{};
      for (std::size_t i = 0; i < m; ++i)
        uha += uni20::conj(u[i, j]) * a[i, l];
      EXPECT_LE(math::abs(uha - s[j] * vh[j, l]), tolerance * scale);
    }
  }
}

// Use GESVD as the reference. GESDD shares BDSDC's floor for small values
// once the bidiagonal problem is large enough to divide.
constexpr SectorSvdChecks small_values{.clusters = linalg::ClusterMode::Split, .relative_spectrum = true};

TEST(BlockSvdMaps, SmallDiagonalValueCanBeKeptOrDiscarded)
{
  auto const diagonal = [](std::size_t i, std::size_t j) {
    if (i != j || i > 1) return 0.;
    return i == 0 ? 1. : 1e-20;
  };
  // Keeping one state leaves weight 1e-40. Keeping both leaves exactly zero.
  for (std::size_t retained : {1u, 2u})
    check_sector_svd<double>(32, 32, retained, diagonal, small_values);
}

template <class R> void check_graded_rows()
{
  // Scale the mutually orthogonal rows of a Hadamard matrix. Place the
  // cut below epsilon in both precisions, with a representable tail weight.
  auto const entry = [](std::size_t i, std::size_t j) {
    R const sign = std::popcount(i & j) % 2 ? R{-1} : R{1};
    return sign * math::exp(R{-1.5} * R(i));
  };
  check_sector_svd<R>(32, 32, std::same_as<R, float> ? 16 : 27, entry, small_values);
}

TEST(BlockSvdMaps, SmallValuesOfGradedRowsFloat) { check_graded_rows<float>(); }

TEST(BlockSvdMaps, SmallValuesOfGradedRowsDouble) { check_graded_rows<double>(); }

TEST(BlockSvdMaps, GradedSectorsKeepBothBasesOrthogonal)
{
  // Inverse iteration can return all requested triplets with large overlaps
  // when the even and odd rows belong to two decoupled blocks (#533).
  for (double decay : {1., 1.5, 2.})
  {
    SCOPED_TRACE(decay);
    auto const retained = decay == 1. ? 24u : 16u;
    std::mt19937_64 generator(3);
    check_sector_svd<double>(32, 32, retained, [&](std::size_t i, std::size_t j) {
      return (i + j) % 2 ? 0. : (int(generator() % 201) - 100) * std::exp(-decay * i);
    });
    if (decay == 2.) continue;

    // A dense matrix with the same decay imposed on the singular values.
    auto basis = [](std::size_t i, std::size_t k) {
      return std::sqrt((k ? 2. : 1.) / 32.) * std::cos(std::numbers::pi * (i + .5) * k / 32.);
    };
    check_sector_svd<double>(32, 32, retained, [&](std::size_t i, std::size_t j) {
      double value{};
      for (std::size_t k = 0; k < 32; ++k)
        value += basis(i, k) * std::exp(-decay * k) * basis(31 - j, k);
      return value;
    });
  }
}

TEST(BlockSvdMaps, TallAndWideSectorsApplyBothFactors)
{
  std::mt19937_64 generator(17);
  auto sample = [&] { return int(generator() % 201) - 100; };
  for (auto [rows, columns] : {std::pair{28u, 40u}, std::pair{40u, 28u}, std::pair{28u, 280u}, std::pair{280u, 28u}})
  {
    check_sector_svd<float>(rows, columns, 7, [&](auto, auto) { return float(sample()); });
    check_sector_svd<double>(rows, columns, 7, [&](auto, auto) { return double(sample()); });
    check_sector_svd<cdouble>(rows, columns, 7,
                              [&](auto, auto) { return cdouble{double(sample()), double(sample())}; });
    check_sector_svd<cfloat>(rows, columns, 7, [&](auto, auto) { return cfloat{float(sample()), float(sample())}; });
  }
}

TEST(BlockSvdMaps, LongSectorsScaleBeforeQrOrLq)
{
  symmetry::Symmetry const sym{"N:U(1)"};
  auto const zero = symmetry::QNum::identity(sym);
  using Map = BlockTensor<double, Codomain<BlockSpace>, Domain<BlockSpace>, PackedCompleteBlockStorage<>>;
  for (auto [m, n] : {std::pair{9u, 3u}, std::pair{3u, 9u}})
  {
    BlockSpace const y(sym, {{zero, m}}, "y"), x(sym, {{zero, n}}, "x");
    Map a(sym, Codomain{y}, Domain{x});
    auto b = a.block(BlockKey<2>{});
    // The first Householder step would form (1 + sqrt(2)) * 1e308 without scaling.
    b[0, 0] = 1e308;
    b[m > n ? m - 1 : 0, m > n ? 0 : n - 1] = 1e308;
    b[1, 1] = b[2, 2] = 5e307;
    auto const cut = linalg::truncated_svd(a, {.maximum_retained_extent = 1});
    auto const values = cut.singular_values.diagonal_values(BlockKey<2>{});
    EXPECT_NEAR(values[0] / 1e308, math::sqrt(2.), 1e-14);
    EXPECT_NEAR(cut.truncation.discarded_weight, .2, 1e-14);
  }
}

TEST(BlockSvdMaps, ScaledTailAndEmptySelectionCountOnlyRetainedTriplets)
{
  symmetry::Symmetry const sym{"N:U(1)"};
  BlockSpace const x(sym, {{symmetry::QNum::identity(sym), 3}});
  using Map = BlockTensor<cdouble, Codomain<BlockSpace>, Domain<BlockSpace>, PackedCompleteBlockStorage<>>;
  for (auto scale : {1e-240, 1., 1e240})
  {
    Map input(sym, Codomain{x}, Domain{x});
    auto a = input.block(BlockKey<2>{});
    a[0, 0] = cdouble{0, scale};
    a[1, 1] = 1e-9 * scale;
    a[2, 2] = 1e-12 * scale;
    BlockSvdReport report;
    auto result = linalg::truncated_svd(input, {.maximum_retained_extent = 1}, {}, &report);
    ASSERT_EQ(report.size(), 1u);
    EXPECT_EQ(report[0].computed_rank, 1u);
    EXPECT_NEAR(result.truncation.discarded_weight / (1e-18 + 1e-24), 1., 2e-14);
    auto by_weight = linalg::truncated_svd(input, {.maximum_discarded_weight = 1e-20}, {}, &report);
    ASSERT_EQ(report.size(), 1u);
    EXPECT_EQ(report[0].computed_rank, 2u);
    EXPECT_EQ(by_weight.truncation.retained_rank, 2u);
    EXPECT_NEAR(by_weight.truncation.discarded_weight / 1e-24, 1., 2e-14);
    auto empty = linalg::truncated_svd(input, {.maximum_retained_extent = 0}, {}, &report);
    ASSERT_EQ(report.size(), 1u);
    EXPECT_EQ(report[0].computed_rank, 0u);
    EXPECT_EQ(empty.truncation.available_rank, 3u);
    EXPECT_EQ(empty.truncation.discarded_weight, 1.);
    EXPECT_TRUE(empty.left_singular_vectors.stored_keys().empty());
  }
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
  EXPECT_EQ(report.front().driver, BlockSvdDriver::Bdsdc);
  auto full = block_svd(a);
  auto selection = select_svd_states(full.spectrum(), policy);
  EXPECT_EQ(selection.truncation().original_squared_norm, numeric_limits<double>::infinity());
  EXPECT_EQ(cut.truncation.original_squared_norm, selection.truncation().original_squared_norm);
  EXPECT_NEAR(selection.truncation().discarded_weight, 677. / 966., 1e-14);
  EXPECT_NEAR(cut.truncation.discarded_weight, selection.truncation().discarded_weight, 1e-14);
}

TEST(BlockSvdMaps, SubnormalSectorRetainsItsScaleAndDiscardedWeight)
{
  symmetry::Symmetry const sym{"N:U(1)"};
  BlockSpace const x(sym, {{symmetry::QNum::identity(sym), 4}}, "x");
  using Map = BlockTensor<double, Codomain<BlockSpace>, Domain<BlockSpace>, PackedCompleteBlockStorage<>>;
  Map a(sym, Codomain{x}, Domain{x});
  auto b = a.block(BlockKey<2>{});
  // Orthogonal columns of lengths 10, 5, 2 and 1 in subnormal units.
  double const unit = 0x1p-1060;
  b[0, 0] = 6 * unit;
  b[1, 0] = 8 * unit;
  b[0, 1] = -4 * unit;
  b[1, 1] = 3 * unit;
  b[2, 2] = 2 * unit;
  b[3, 3] = unit;
  BlockSvdReport report;
  auto const cut = linalg::truncated_svd(a, {.maximum_retained_extent = 1}, {}, &report);
  ASSERT_EQ(report.size(), 1u);
  EXPECT_EQ(report.front().driver, BlockSvdDriver::Bdsdc);
  EXPECT_EQ(cut.singular_values.diagonal_values(BlockKey<2>{})[0], 10 * unit);
  EXPECT_NEAR(cut.truncation.discarded_weight, 30. / 130., 1e-14);
}

TEST(BlockSvdMaps, OmittedTailSurvivesCancellation)
{
  symmetry::Symmetry const sym{"N:U(1)"};
  auto const zero = symmetry::QNum::identity(sym);
  BlockSpace const y(sym, {{zero, 6}}, "y"), x(sym, {{zero, 5}}, "x");
  using Map = BlockTensor<double, Codomain<BlockSpace>, Domain<BlockSpace>, PackedCompleteBlockStorage<>>;
  Map a(sym, Codomain{y}, Domain{x});
  auto b = a.block(BlockKey<2>{{0, 0}});
  // The leading column has norm sqrt(2). Reconstructing and subtracting
  // it leaves enough rounding error to perturb the tiny discarded weight.
  b[0, 0] = 1.;
  b[1, 0] = 1.;
  b[2, 1] = 1e-13;
  b[3, 2] = 8e-14;
  b[4, 3] = 6e-14;
  b[5, 4] = 1e-14;
  BlockSvdReport report;
  auto cut = linalg::truncated_svd(a, {.maximum_retained_extent = 1}, {}, &report);
  ASSERT_EQ(report.size(), 1u);
  EXPECT_EQ(report[0].driver, BlockSvdDriver::Bdsdc);
  EXPECT_NEAR(cut.truncation.discarded_weight, 2.01e-26 / 2., 1e-40);
}

template <class T> class DegenerateSectorSvd : public ::testing::Test {};
using DegenerateSectorScalars = ::testing::Types<float, double, cfloat, cdouble>;
TYPED_TEST_SUITE(DegenerateSectorSvd, DegenerateSectorScalars);

TYPED_TEST(DegenerateSectorSvd, ZeroSector)
{
  for (std::size_t n : {1u, 4u, 9u})
    check_sector_svd<TypeParam>(n, n, 1, [](std::size_t, std::size_t) { return TypeParam{}; });
  check_sector_svd<TypeParam>(8, 4, 2, [](std::size_t, std::size_t) { return TypeParam{}; });
  check_sector_svd<TypeParam>(4, 8, 2, [](std::size_t, std::size_t) { return TypeParam{}; });
}

TYPED_TEST(DegenerateSectorSvd, ZeroSingularValuesInsideTheRequestedRange)
{
  using R = make_real_t<TypeParam>;
  // diag(1, 1/2, 0, 0), with three values requested for two retained.
  check_sector_svd<TypeParam>(
      4, 4, 2, [](std::size_t i, std::size_t j) { return i == j && i < 2 ? TypeParam(R{1} / R(i + 1)) : TypeParam{}; });
  // Dense in the upper half of the rows and zero below.
  for (std::size_t n : {4u, 8u})
    check_sector_svd<TypeParam>(n, n, n / 2, [n](std::size_t i, std::size_t j) {
      return i < n / 2 ? TypeParam(R(1 + (3 * i + 5 * j) % 7) / R{8}) : TypeParam{};
    });
}

TYPED_TEST(DegenerateSectorSvd, RankOneSector)
{
  using R = make_real_t<TypeParam>;
  auto const entry = [](std::size_t i, std::size_t j) { return TypeParam(R(i + 1) * R(j + 1)); };
  for (std::size_t n : {5u, 6u, 16u, 33u})
    check_sector_svd<TypeParam>(n, n, n / 2, entry);
  check_sector_svd<TypeParam>(192, 32, 8, entry);
  check_sector_svd<TypeParam>(32, 192, 8, entry);
}

void expect_nonfinite_sector_error(double value)
{
  symmetry::Symmetry const sym{"N:U(1)"};
  BlockSpace const x(sym, {{symmetry::QNum::identity(sym), 40}}, "x");
  using Map = BlockTensor<double, Codomain<BlockSpace>, Domain<BlockSpace>, PackedCompleteBlockStorage<>>;
  Map input(sym, Codomain{x}, Domain{x});
  input.block(BlockKey<2>{})[20, 13] = value;
  EXPECT_DEATH((void)linalg::truncated_svd(input, {.maximum_retained_extent = 10}),
               "Partial SVD requires a finite sector norm");
}

TEST(BlockSvdMapsDeathTest, RejectsNaN) { expect_nonfinite_sector_error(numeric_limits<double>::quiet_NaN()); }

TEST(BlockSvdMapsDeathTest, RejectsInfinity) { expect_nonfinite_sector_error(numeric_limits<double>::infinity()); }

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
