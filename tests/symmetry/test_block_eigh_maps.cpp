#include "../numerics/scalar_precision_context.hpp"
#include "block_tensor_test_indices.hpp"
#include <array>
#include <gtest/gtest.h>
#include <uni20/symmetry/block_tensor_adjoint.hpp>
#include <uni20/symmetry/block_tensor_contract.hpp>
#include <uni20/symmetry/block_tensor_eigh.hpp>
#include <uni20/symmetry/block_tensor_transfer.hpp>
#include <uni20/symmetry/u1.hpp>

namespace
{
using namespace uni20;
using namespace uni20::symmetry;

auto example_map(BlockEighOrder order)
{
  Symmetry const sym{"N:U(1)"};
  auto const q0 = QNum::identity(sym);
  auto const q1 = make_qnum(sym, {{"N", 1}});
  BlockSpace const x(sym, {{q0, 3}, {q1, 1}}, "x"), y(sym, {{q0, 2}}, "y");
  using Map = BlockTensor<cdouble, Codomain<BlockSpace, BlockSpace>, Domain<BlockSpace, BlockSpace>,
                          PackedCompleteBlockStorage<>>;
  Map input(sym, Codomain{x, y}, Domain{x, y});
  auto a = input.block(BlockKey<4>{{0, 0, 0, 0}});
  auto b = input.block(BlockKey<4>{{1, 0, 1, 0}});
  // The first two basis states mix. The leading eigenvalues are 9, 7, 5 or 9, -8, 7.
  bool const positive = order == BlockEighOrder::Algebraic;
  a[0, 0, 0, 0] = a[1, 0, 1, 0] = positive ? 7. : 3.;
  a[0, 0, 1, 0] = cdouble{0., positive ? 2. : 6.};
  a[1, 0, 0, 0] = uni20::conj(a[0, 0, 1, 0]);
  a[2, 0, 2, 0] = positive ? 4. : -8.;
  a[0, 1, 0, 1] = positive ? 3. : 5.;
  a[1, 1, 1, 1] = positive ? 2. : -4.;
  a[2, 1, 2, 1] = 1.;
  b[0, 0, 0, 0] = 7.;
  b[0, 1, 0, 1] = positive ? 2. : -2.;
  return input;
}

template <class Map> decltype(auto) observe(Map const& a)
{
#if UNI20_BACKEND_CUSOLVER
  if constexpr (!ImmediateBlockTensorView<Map>)
    return to_host(a);
  else
#endif
    return (a);
}

template <class Map, class Expected> void expect_same(Map const& result, Expected const& expected)
{
  auto const& actual = observe(result);
  ASSERT_EQ(actual.codomain(), expected.codomain());
  ASSERT_EQ(actual.domain(), expected.domain());
  ASSERT_TRUE(std::ranges::equal(actual.stored_keys(), expected.stored_keys()));
  for (auto const& key : expected.stored_keys())
  {
    auto const a = actual.block(key);
    auto const b = expected.block(key);
    test::for_each_block_index(a, [&](auto... index) { EXPECT_LT(math::abs(a[index...] - b[index...]), 1e-12); });
  }
}

template <class Map, class Host> void check_maps(Map const& input, Host const& host, BlockEighOrder order)
{
  auto const full = block_eigh(host, {.order = order});
  auto const selected = block_eigh(input, {.order = order, .leading = 3});
  EXPECT_EQ(selected.sectors().front().used_selected_range, order == BlockEighOrder::Algebraic);
  auto const states = select_eigh_states(selected, 3);
  ASSERT_TRUE(std::ranges::equal(states.state_ids(), select_eigh_states(full, 3).state_ids()));

  auto check = [&](auto const& values, auto const& w, std::size_t rank) {
    static_assert(DiagonalBlockTensorView<decltype(values)>);
    static_assert(std::same_as<block_tensor_value_t<decltype(values)>, double>);
    EXPECT_EQ(values.storage().buffer().size(), rank);
    EXPECT_EQ(values.domain(), w.domain());
    EXPECT_EQ(values.codomain().spaces(), w.domain().spaces());
    auto const reference = materialize_eigh(full, select_eigh_states(full, rank));
    auto const& v = reference.eigenvectors;
    auto const& d = reference.eigenvalues;
    auto const projector = contract(w, adjoint(w));
    auto const reconstructed = contract(w, contract(values, adjoint(w)));
#if UNI20_BACKEND_CUSOLVER
    if constexpr (!ImmediateBlockTensorView<Map>)
    {
      EXPECT_EQ(&values.allocation_context(), &input.allocation_context());
      EXPECT_EQ(&w.allocation_context(), &input.allocation_context());
      EXPECT_EQ(&projector.allocation_context(), &input.allocation_context());
      EXPECT_EQ(&reconstructed.allocation_context(), &input.allocation_context());
    }
#endif
    expect_same(values, d);
    expect_same(projector, contract(v, adjoint(v)));
    if (rank == 8)
      expect_same(reconstructed, host);
    else
      expect_same(reconstructed, contract(v, contract(d, adjoint(v))));
  };
  auto const [lambda, w] = linalg::eigh(input, {.order = order});
  check(lambda, w, 8);
  auto const [values, vectors, info] = linalg::truncated_eigh(input, {.maximum_retained_extent = 3}, {.order = order});
  check(values, vectors, 3);
  EXPECT_EQ(info.available_rank, 8u);
  EXPECT_EQ(info.retained_rank, 3u);
  EXPECT_EQ(info.cluster_adjustment, 0);
  double total = 0, discarded = 0;
  for (std::size_t i = 0; i < full.spectrum().size(); ++i)
  {
    auto const x = full.spectrum()[i].eigenvalue;
    auto const contribution = order == BlockEighOrder::Modulus ? x * x : x;
    total += contribution;
    if (i >= 3) discarded += contribution;
  }
  EXPECT_NEAR(info.discarded_weight, discarded / total, 1e-13);

  auto const [empty, none, dropped] = linalg::truncated_eigh(input, {.maximum_retained_extent = 0}, {.order = order});
  EXPECT_TRUE(empty.stored_keys().empty());
  EXPECT_TRUE(none.stored_keys().empty());
  EXPECT_EQ(dropped.available_rank, 8u);
  EXPECT_EQ(dropped.retained_rank, 0u);
  EXPECT_EQ(dropped.discarded_weight, 1.);
}

template <class R>
using Matrix = BlockTensor<R, Codomain<BlockSpace>, Domain<BlockSpace>, PackedCompleteBlockStorage<>>;

void check_algebraic_weights(auto place)
{
  Symmetry const sym{"N:U(1)"};
  auto const q0 = QNum::identity(sym);
  BlockSpace const x(sym, {{q0, 4}, {make_qnum(sym, {{"N", 1}}), 3}});
  BlockKey<2> const a{{0, 0}}, b{{1, 1}};
  Matrix<double> host(sym, Codomain{x}, Domain{x});
  for (index_type i = 0; i < 4; ++i)
    host.block(a)[i, i] = std::array{5., 3., -1., -6.}[i];
  for (index_type i = 0; i < 3; ++i)
    host.block(b)[i, i] = std::array{4., 1., -2.}[i];

  auto const& input = place(host);
  for (std::size_t rank : {2, 6})
  {
    auto const [values, vectors, info] = linalg::truncated_eigh(input, {.maximum_retained_extent = rank});
    EXPECT_TRUE(math::isnan(info.discarded_weight));
    EXPECT_EQ(info.available_rank, 7u);
    EXPECT_EQ(info.retained_rank, rank);
    EXPECT_EQ(info.cluster_adjustment, 0);
    auto const& diagonal = observe(values);
    EXPECT_NEAR(diagonal.diagonal_values(a)[0], 5., 1e-13);
    EXPECT_NEAR(diagonal.diagonal_values(b)[0], 4., 1e-13);
    EXPECT_EQ(vectors.domain(), values.domain());
  }
  EXPECT_EQ(linalg::truncated_eigh(input).truncation.discarded_weight, 0.);
  auto const modulus =
      linalg::truncated_eigh(input, {.maximum_retained_extent = 2}, {.order = BlockEighOrder::Modulus});
  auto const& diagonal = observe(modulus.eigenvalues);
  auto const kept = diagonal.diagonal_values(a);
  ASSERT_EQ(kept.size(), 2u);
  EXPECT_NEAR(kept[0], -6., 1e-13);
  EXPECT_NEAR(kept[1], 5., 1e-13);
  EXPECT_NEAR(modulus.truncation.discarded_weight, 31. / 92., 1e-13);

  // Cancellation can leave a whole charge sector at the rounding scale of another.
  // CUDA Split sees the negative eigenvalue only in the remaining trace.
  BlockSpace const z(sym, {{q0, 1}, {make_qnum(sym, {{"N", 1}}), 2}});
  Matrix<double> noisy(sym, Codomain{z}, Domain{z});
  noisy.block(a)[0, 0] = 1.;
  noisy.block(b)[0, 1] = noisy.block(b)[1, 0] = 1e-17;
  auto const& rounded = place(noisy);
  for (auto mode : {linalg::ClusterMode::Keep, linalg::ClusterMode::Split})
  {
    auto const cut = linalg::truncated_eigh(rounded, {.maximum_retained_extent = 1, .clusters = {.mode = mode}});
    EXPECT_EQ(cut.truncation.retained_rank, 1u);
    EXPECT_TRUE(uni20::isfinite(cut.truncation.discarded_weight));
    EXPECT_GE(cut.truncation.discarded_weight, 0.);
    EXPECT_LE(cut.truncation.discarded_weight, 4e-17);
  }

  BlockSpace const y(sym, {{q0, 3}});
  Matrix<double> single(sym, Codomain{y}, Domain{y});
  single.block(a)[0, 0] = 5.;
  single.block(a)[1, 1] = 4.;
  single.block(a)[2, 2] = -1.;
  // With CUDA lookahead the negative value is visible in the remaining trace.
  for (double window : {0., 1.})
  {
    auto const cut =
        linalg::truncated_eigh(place(single), {.maximum_retained_extent = 1,
                                               .clusters = {.mode = linalg::ClusterMode::Drop, .gap_window = window}});
    EXPECT_EQ(cut.truncation.retained_rank, 1u);
    EXPECT_TRUE(math::isnan(cut.truncation.discarded_weight));
  }

  // The zero map and a nonzero traceless map both have trace zero.
  Matrix<double> traceless(sym, Codomain{y}, Domain{y});
  auto drop_all = [&] {
    return linalg::truncated_eigh(place(traceless), {.maximum_retained_extent = 0}).truncation.discarded_weight;
  };
  EXPECT_EQ(drop_all(), 0.);
  traceless.block(a)[0, 1] = traceless.block(a)[1, 0] = 1.;
  EXPECT_EQ(drop_all(), 1.);
  EXPECT_TRUE(math::isnan(
      linalg::truncated_eigh(place(traceless), {.maximum_retained_extent = 1}).truncation.discarded_weight));
}

template <class R> void check_rounded_gram(auto place)
{
  Symmetry const sym{"N:U(1)"};
  BlockSpace const x(sym, {{QNum::identity(sym), 4}});
  Matrix<R> gram(sym, Codomain{x}, Domain{x});
  auto block = gram.block(BlockKey<2>{{0, 0}});
  // Two identical rows of a Gram matrix, with a few ulps of roundoff in the inner product.
  block[0, 0] = block[1, 1] = R{1};
  block[0, 1] = block[1, 0] = R{1} + 4 * numeric_limits<R>::epsilon();
  auto const& input = place(gram);
  for (std::size_t rank : {1, 3})
  {
    auto const cut = linalg::truncated_eigh(input, {.maximum_retained_extent = rank});
    EXPECT_TRUE(uni20::isfinite(cut.truncation.discarded_weight));
    EXPECT_GE(cut.truncation.discarded_weight, R{0});
    EXPECT_LE(cut.truncation.discarded_weight, 32 * numeric_limits<R>::epsilon());
  }
}

TEST(BlockEighMaps, DiscardedWeightUsesTheSmallEigenvaluesAtEveryScale)
{
  Symmetry const sym{"N:U(1)"};
  BlockSpace const x(sym, {{QNum::identity(sym), 4}});
  for (auto scale : {1e-240, 1., 1e240})
  {
    Matrix<cdouble> input(sym, Codomain{x}, Domain{x});
    auto a = input.block(BlockKey<2>{});
    // The leading two eigenvalues sum to 2 * scale. Subtracting their
    // computed sum from the trace perturbs the relative accuracy of the tail.
    a[0, 0] = .9 * scale;
    a[1, 1] = 1.1 * scale;
    a[1, 0] = cdouble{0, .2 * scale};
    a[0, 1] = numeric_limits<double>::quiet_NaN(); // ignored upper triangle
    a[2, 2] = 1e-9 * scale;
    a[3, 3] = 1e-12 * scale;
    auto const result =
        linalg::truncated_eigh(input, {.maximum_retained_extent = 2, .clusters = {.mode = linalg::ClusterMode::Split}},
                               {.triangle = linalg::MatrixTriangle::Lower});
    double const tail = 1e-9 + 1e-12;
    EXPECT_EQ(result.truncation.retained_rank, 2u);
    EXPECT_NEAR(result.truncation.discarded_weight / (tail / (2 + tail)), 1., 2e-14);
  }
}

#if UNI20_HAS_MPLAPACK_FLOAT128
template <bool ComplexCase> void check_binary128_cut()
{
  using C = test::ScalarPrecisionContext<float128, ComplexCase>;
  Symmetry const sym{"N:U(1)"};
  BlockSpace const x(sym, {{QNum::identity(sym), 3}});
  Matrix<typename C::scalar_type> input(sym, Codomain{x}, Domain{x});
  auto const key = BlockKey<2>{};
  auto a = input.block(key);
  // The leading pair has eigenvalues 3 and 1. The third eigenvalue
  // disappears in the trace, and its low bits distinguish binary128.
  auto const tail = C::power_of_two(-120) * (C::real(1) + C::power_of_two(-80));
  a[0, 0] = a[1, 1] = C::scalar(2);
  a[0, 1] = ComplexCase ? C::scalar(0, 1) : C::scalar(1);
  a[1, 0] = uni20::conj(a[0, 1]);
  a[2, 2] = tail;
  auto const [values, vectors, info] = linalg::truncated_eigh(input, {.maximum_retained_extent = 2});
  ASSERT_EQ(info.retained_rank, 2u);
  auto const tolerance = 32 * C::epsilon();
  EXPECT_LE(math::abs(info.discarded_weight / (tail / (C::real(4) + tail)) - C::real(1)), tolerance);
  auto const d = values.diagonal_values(key);
  auto const w = vectors.block(key);
  for (int j = 0; j < 2; ++j)
  {
    EXPECT_LE(math::abs(d[j] - C::real(3 - 2 * j)), tolerance);
    EXPECT_LE(math::abs(math::abs(w[0, j]) - math::sqrt(C::real(1) / C::real(2))), tolerance);
    EXPECT_LE(math::abs(w[2, j]), tolerance);
    EXPECT_LE(math::abs(a[0, 1] * w[1, j] - (d[j] - C::real(2)) * w[0, j]), tolerance);
  }
}

TEST(BlockEighMaps, Binary128Cut) { check_binary128_cut<false>(); }
TEST(BlockEighMaps, ComplexBinary128Cut) { check_binary128_cut<true>(); }
#endif

TEST(BlockEighMaps, PositiveTailCannotMaskANegativeEigenvalue)
{
  Symmetry const sym{"N:U(1)"};
  BlockSpace const x(sym, {{QNum::identity(sym), 4}});
  Matrix<double> input(sym, Codomain{x}, Domain{x});
  auto a = input.block(BlockKey<2>{});
  for (int i = 0; i < 4; ++i)
    a[i, i] = std::array{8., 5., 2., -1.}[i];
  // Even with one extra probe the remaining trace is positive.
  auto result = linalg::truncated_eigh(input, {.maximum_retained_extent = 1});
  EXPECT_EQ(result.truncation.retained_rank, 1u);
  EXPECT_TRUE(math::isnan(result.truncation.discarded_weight));
}

TEST(BlockEighMaps, GlobalClusterExpandsOrDropsAcrossCharges)
{
  Symmetry const sym{"N:U(1)"};
  BlockSpace const x(sym, {{QNum::identity(sym), 5}, {make_qnum(sym, {{"N", 1}}), 5}});
  Matrix<double> input(sym, Codomain{x}, Domain{x});
  for (int i = 0; i < 5; ++i)
  {
    input.block_by_ordinal(0)[i, i] = std::array{9., 7., 7., 7., 1.}[i];
    input.block_by_ordinal(1)[i, i] = std::array{7., 7., 7., 7., 2.}[i];
  }
  for (auto mode : {linalg::ClusterMode::Keep, linalg::ClusterMode::Drop, linalg::ClusterMode::Split})
  {
    auto result = linalg::truncated_eigh(input, {.maximum_retained_extent = 2, .clusters = {.mode = mode}});
    auto const count = mode == linalg::ClusterMode::Keep ? 8u : mode == linalg::ClusterMode::Drop ? 1u : 2u;
    EXPECT_EQ(result.truncation.retained_rank, count);
    EXPECT_EQ(result.truncation.cluster_adjustment, static_cast<std::ptrdiff_t>(count) - 2);
    EXPECT_NEAR(result.truncation.discarded_weight, (3. + 7. * (8 - count)) / 61., 1e-14);
    auto full = block_eigh(input, {.clusters = {.mode = mode}});
    auto ref = materialize_eigh(full, select_eigh_states(full, 2));
    expect_same(result.eigenvalues, ref.eigenvalues);
    EXPECT_EQ(result.eigenvectors.domain(), ref.eigenvectors.domain());
  }
}

// The staged solver checks the active triangle before reducing it. A full
// solve can give the same finite eigenpairs but lacks this diagnostic.
template <class S> void check_nonfinite_selected_triangle()
{
  using R = make_real_t<S>;
  Symmetry const sym{"N:U(1)"};
  BlockSpace const x(sym, {{QNum::identity(sym), 4}});
  Matrix<S> input(sym, Codomain{x}, Domain{x});
  for (auto value : {numeric_limits<R>::infinity(), numeric_limits<R>::quiet_NaN()})
  {
    input.block(BlockKey<2>{})[1, 2] = value;
    EXPECT_DEATH((void)linalg::truncated_eigh(input, {.maximum_retained_extent = 1}),
                 "Partial eigensolver requires a finite triangle norm");
  }
}

TEST(BlockEighMapsDeathTest, RejectsNonfiniteSelectedTriangle) { check_nonfinite_selected_triangle<double>(); }
#if UNI20_HAS_MPLAPACK_FLOAT128
TEST(BlockEighMapsDeathTest, Binary128UsesStagedSolver) { check_nonfinite_selected_triangle<float128>(); }
TEST(BlockEighMapsDeathTest, ComplexBinary128UsesStagedSolver)
{
  check_nonfinite_selected_triangle<complex<float128>>();
}
#endif

TEST(BlockEighMaps, AlgebraicWeightsDistinguishNegativeSpectraFromRoundoff)
{
  auto host = [](auto const& map) -> auto const& { return map; };
  check_algebraic_weights(host);
  check_rounded_gram<float>(host);
  check_rounded_gram<double>(host);
}

TEST(BlockEighMaps, MatchesStagedCutsAndReconstructs)
{
  for (auto order : {BlockEighOrder::Algebraic, BlockEighOrder::Modulus})
  {
    auto const host = example_map(order);
    check_maps(host, host, order);
  }
}

#if UNI20_BACKEND_CUSOLVER
TEST(BlockEighMaps, CudaAlgebraicWeightsDistinguishNegativeSpectraFromRoundoff)
{
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess || !count) GTEST_SKIP() << "CUDA device unavailable";
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}, .streams_per_device = 2});
  auto device = [&](auto const& map) { return to_device(map, runtime.device_resources(0)); };
  check_algebraic_weights(device);
  check_rounded_gram<float>(device);
  check_rounded_gram<double>(device);
}

TEST(BlockEighMaps, CudaMatchesStagedCutsAndReconstructsOnSourceDevice)
{
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess || !count) GTEST_SKIP() << "CUDA device unavailable";
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}, .streams_per_device = 2});
  for (auto order : {BlockEighOrder::Algebraic, BlockEighOrder::Modulus})
  {
    auto const host = example_map(order);
    check_maps(to_device(host, runtime.device_resources(0)), host, order);
  }
}
#endif
} // namespace
