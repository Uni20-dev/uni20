#include "../../examples/models/clock_model.hpp"
#include "../../examples/models/dense_trg.hpp"
#include "../../examples/models/dense_trg_reference.hpp"
#include "../../examples/models/ising_strip_reference.hpp"
#include "../../examples/models/potts_model.hpp"
#include "../numerics/precision_cases.hpp"
#include <cstdint>
#include <format>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <uni20/linalg/dispatch_diagnostics.hpp>
#include <utility>
#include <vector>

namespace
{
namespace clock_model = uni20::examples::clock_model;
namespace potts_model = uni20::examples::potts_model;
namespace trg = uni20::examples::dense_trg;
namespace reference = uni20::examples::dense_trg::reference;
namespace strips = uni20::examples::dense_hotrg::reference;
using namespace uni20;
using namespace uni20::test;
using trg::diagonal;
using trg::idx;

using Cases = testing::Types<PrecisionCase<PrecisionKind::float32, false>, PrecisionCase<PrecisionKind::float64, false>
#if UNI20_HAS_MPLAPACK_FLOAT80
                             ,
                             PrecisionCase<PrecisionKind::float80, false>
#endif
#if UNI20_HAS_MPLAPACK_FLOAT128
                             ,
                             PrecisionCase<PrecisionKind::float128, false>
#endif
#if UNI20_HAS_MPLAPACK_MPREAL
                             ,
                             PrecisionCase<PrecisionKind::mp128, false>, PrecisionCase<PrecisionKind::mp256, false>
#endif
                             >;
template <class C> class DenseTrg : public PrecisionTest<C> {};
TYPED_TEST_SUITE(DenseTrg, Cases);

// |actual - expected| <= allowed * unit.  The error in units of `unit` goes into the test report
// under `key`, so the margin of every bound below can be read off any run.  Each `allowed` is a
// power of two at least eight times the largest error measured over the six scalar cases with
// g++ 13 (OpenBLAS, MPLAPACK) on x86-64 and over fp32 and fp64 with clang 20 (OpenBLAS) on arm64.
template <class R>
void expect_within(std::string const& key, R const& actual, R const& expected, int allowed, R const& unit)
{
  using math::abs;
  testing::Test::RecordProperty(key, std::format("{:.3g}", static_cast<double>(R(abs(actual - expected) / unit))));
  expect_error_at_most(actual, expected, R(allowed * unit));
}

// `call` must throw std::invalid_argument with `fragment` in its message: the type alone does not say
// which check refused the input.
template <class F> void expect_rejected(F&& call, std::string_view fragment)
{
  try
  {
    std::forward<F>(call)();
    ADD_FAILURE() << "accepted; expected a rejection with \"" << fragment << '"';
  }
  catch (std::invalid_argument const& e)
  {
    EXPECT_NE(std::string_view(e.what()).find(fragment), std::string_view::npos)
        << "expected \"" << fragment << "\" in \"" << e.what() << '"';
  }
  catch (...)
  {
    ADD_FAILURE() << "another exception type; expected std::invalid_argument with \"" << fragment << '"';
  }
}

// A tensor with unequal leg dimensions and no symmetry: what tells the bonds of a plaquette apart.
template <class C> auto generic_tensor(std::uint64_t seed = 20240917)
{
  return reference::generic_tensor<typename C::real_type>(2, 3, 3, 2, seed, C::precision());
}

// Two tensors that fit as the A and B sites of a chessboard, the four bonds of four dimensions:
// A.r - B.l has 4 states, A.d - B.u has 5, B.d - A.u has 2, B.r - A.l has 3.
template <class C> auto chessboard_pair()
{
  using R = typename C::real_type;
  return std::pair{reference::generic_tensor<R>(2, 3, 4, 5, 20240917, C::precision()),
                   reference::generic_tensor<R>(5, 4, 3, 2, 20240918, C::precision())};
}

char const* name_of(diagonal along) { return along == diagonal::main ? "main" : "anti"; }

TYPED_TEST(DenseTrg, UntruncatedCutsMultiplyBack)
{
  using C = TypeParam;
  auto const t = generic_tensor<C>();
  for (diagonal along : {diagonal::main, diagonal::anti})
  {
    SCOPED_TRACE(name_of(along));
    auto const cut = trg::split(t, along, trg::no_truncation);
    ASSERT_EQ(cut.S.size(), 6u);
    auto const error = reference::cut_against_the_tensor(t, cut.upper, cut.lower, along);
    // The entries are below 1 in modulus, so this is the error of a 6 x 6 SVD multiplied back.
    expect_within(std::string("multiplied_back_") + name_of(along), error.largest, C::real(0), 128, C::epsilon());
    expect_equal(cut.discarded, C::real(0));
    expect_equal(cut.gap, C::real(1));
    EXPECT_EQ(precision_of(cut.upper), C::precision());
    EXPECT_EQ(precision_of(cut.lower), C::precision());
    C::expect_precision(cut.S.front());
    C::expect_precision(cut.discarded);
    C::expect_precision(cut.gap);
  }
}

TYPED_TEST(DenseTrg, TruncatedCutKeepsTheLeadingValues)
{
  using C = TypeParam;
  using R = typename C::real_type;
  auto const t = generic_tensor<C>();
  for (diagonal along : {diagonal::main, diagonal::anti})
  {
    SCOPED_TRACE(name_of(along));
    std::string const tag = name_of(along);
    auto const whole = trg::split(t, along, trg::no_truncation);
    auto const cut = trg::split(t, along, 3);
    ASSERT_EQ(whole.S.size(), 6u);
    ASSERT_EQ(cut.S.size(), 3u);
    R kept = C::real(0), all = C::real(0);
    for (std::size_t i = 0; i < whole.S.size(); ++i)
    {
      all += whole.S[i] * whole.S[i];
      if (i >= cut.S.size()) continue;
      kept += whole.S[i] * whole.S[i];
      expect_equal(cut.S[i], whole.S[i]); // the same decomposition, cut shorter
    }
    // The discarded weight three ways: as reported, from the singular values, and, because the
    // kept triplets are the leading ones, as the squared error of the pieces multiplied back.
    auto const error = reference::cut_against_the_tensor(t, cut.upper, cut.lower, along);
    expect_within("discarded_from_values_" + tag, cut.discarded, R(1 - kept / all), 16, C::epsilon());
    expect_within("discarded_from_pieces_" + tag, R(error.squared / error.total), cut.discarded, 16, C::epsilon());
    expect_within("gap_" + tag, cut.gap, R((whole.S[2] - whole.S[3]) / whole.S[2]), 16, C::epsilon());
    EXPECT_TRUE(cut.discarded > 0 && cut.discarded < 1) << format_scalar(cut.discarded);
    C::expect_precision(cut.discarded);
    C::expect_precision(cut.gap);
  }
}

TYPED_TEST(DenseTrg, RandomizedCutMeasuresErrorAgainstTheWholeTensor)
{
  using C = TypeParam;
  using R = typename C::real_type;
  auto const [a, b] = chessboard_pair<C>();
  trg::cut_options const options{
      .method = trg::split_method::rsvd, .seed = 17, .oversampling = 1, .power_iterations = 1};
  // A and B have different rectangular cuts. Both sketches leave a tail outside the projected spectrum.
  auto check = [&](auto const& t, diagonal along) {
    SCOPED_TRACE(name_of(along));
    auto const cut = trg::split(t, along, 2, options);
    ASSERT_EQ(cut.S.size(), 2u);
    auto const error = reference::cut_against_the_tensor(t, cut.upper, cut.lower, along);
    expect_within(std::string("sketch_error_") + name_of(along), cut.discarded, R(error.squared / error.total), 128,
                  C::epsilon());
    EXPECT_EQ(precision_of(cut.upper), C::precision());
    EXPECT_EQ(precision_of(cut.lower), C::precision());
    C::expect_precision(cut.S.front());
    C::expect_precision(cut.discarded);
    C::expect_precision(cut.gap);
  };
  check(a, diagonal::main);
  check(b, diagonal::anti);
}

TYPED_TEST(DenseTrg, RandomizedCutNeedsTheEndOfTheCluster)
{
  using C = TypeParam;
  using R = typename C::real_type;
  trg::tensor4<R> t(3, 3, 3, 3, C::precision());
  auto matrix = reshape_view(t, 9, 9);
  matrix[0, 0] = C::real(5);
  matrix[1, 1] = matrix[2, 2] = C::real(3);
  trg::cut_options options{.method = trg::split_method::rsvd, .oversampling = 1, .power_iterations = 1};
  auto const cluster = trg::split(t, diagonal::main, 2, options);
  ASSERT_EQ(cluster.S.size(), 3u);
  expect_within("cluster_gap", cluster.gap, C::real(1), 128, C::epsilon());
  expect_within("cluster_tail", cluster.discarded, C::real(0), 128, C::epsilon());
  options.oversampling = 0;
  expect_rejected([&] { (void)trg::split(t, diagonal::main, 2, options); }, "end of the sketch");

  // At full width a cluster may legitimately run to the last value.
  for (idx i = 0; i < 9; ++i)
    matrix[i, i] = C::real(1);
  options.oversampling = 6;
  auto const full = trg::split(t, diagonal::main, 2, options);
  ASSERT_EQ(full.S.size(), 9u);
  expect_equal(full.discarded, C::real(0));
  expect_equal(full.gap, C::real(1));

  // 0.35 times the input norm sqrt(12) exceeds 1. Using the projected
  // norm (at most sqrt(7)) would instead cut inside the repeated ones.
  matrix[0, 0] = C::real(2);
  options.relative_cutoff = 0.35;
  options.oversampling = 1;
  auto const threshold = trg::split(t, diagonal::main, 2, options);
  EXPECT_EQ(threshold.S.size(), 1u);
}

TYPED_TEST(DenseTrg, GlueIsThePlaquetteTermByTerm)
{
  using C = TypeParam;
  using R = typename C::real_type;
  using math::abs;
  auto const t = generic_tensor<C>();
  auto const main = trg::split(t, diagonal::main, trg::no_truncation);
  auto const anti = trg::split(t, diagonal::anti, trg::no_truncation);

  int contractions = 0;
  auto const coarse = [&] {
    linalg::dispatch_diagnostics::scoped_sink const watch([&](auto const& event) {
      EXPECT_TRUE(event.succeeded());
      auto const selected = event.selected_backend();
      if (!selected) return;
      testing::Test::RecordProperty(event.operation, std::string(*selected));
      if (event.operation == "gemm")
      {
        EXPECT_EQ(*selected, has_runtime_precision_v<R> ? "cpu_tiling" : "blas");
      }
      if (event.operation == "contract")
      {
        ++contractions;
        EXPECT_NE(selected->find("gemm"), std::string_view::npos);
      }
    });
    return trg::glue(main.upper, main.lower, anti.upper, anti.lower);
  }();
  // (S2 S4), (S3 S1), and the two joined.  A build without dispatch diagnostics reports no event.
  EXPECT_EQ(contractions, UNI20_ENABLE_DISPATCH_DIAGNOSTICS ? 3 : 0);

  // The new legs are the four SVD bonds, six states each.
  for (std::size_t axis = 0; axis < 4; ++axis)
    ASSERT_EQ(coarse.extent(axis), 6);
  EXPECT_EQ(precision_of(coarse), C::precision());
  R worst = C::real(0), largest = C::real(0);
  for (idx up = 0; up < 6; ++up)
    for (idx left = 0; left < 6; ++left)
      for (idx right = 0; right < 6; ++right)
        for (idx down = 0; down < 6; ++down)
        {
          R const direct =
              reference::plaquette_entry(main.upper, main.lower, anti.upper, anti.lower, up, left, right, down);
          worst = std::max(worst, R(abs(R(coarse[up, left, right, down]) - direct)));
          largest = std::max(largest, R(abs(direct)));
        }
  expect_within("plaquette", worst, C::real(0), 16, R(C::epsilon() * largest));
}

TYPED_TEST(DenseTrg, GlueJoinsThePiecesOfTwoTensors)
{
  using C = TypeParam;
  using R = typename C::real_type;
  using math::abs;
  auto const [a, b] = chessboard_pair<C>();
  auto const main = trg::split(a, diagonal::main, trg::no_truncation);
  auto const anti = trg::split(b, diagonal::anti, trg::no_truncation);
  ASSERT_EQ(main.S.size(), 6u); // (2 * 3) x (4 * 5)
  ASSERT_EQ(anti.S.size(), 8u); // (5 * 3) x (4 * 2)

  auto const coarse = trg::glue(main.upper, main.lower, anti.upper, anti.lower);
  // u' and d' are the bonds of the anti cut, l' and r' those of the main cut.
  ASSERT_EQ(coarse.extent(0), 8);
  ASSERT_EQ(coarse.extent(1), 6);
  ASSERT_EQ(coarse.extent(2), 6);
  ASSERT_EQ(coarse.extent(3), 8);
  EXPECT_EQ(precision_of(coarse), C::precision());
  R worst = C::real(0), largest = C::real(0);
  for (idx up = 0; up < 8; ++up)
    for (idx left = 0; left < 6; ++left)
      for (idx right = 0; right < 6; ++right)
        for (idx down = 0; down < 8; ++down)
        {
          R const direct =
              reference::plaquette_entry(main.upper, main.lower, anti.upper, anti.lower, up, left, right, down);
          worst = std::max(worst, R(abs(R(coarse[up, left, right, down]) - direct)));
          largest = std::max(largest, R(abs(direct)));
        }
  expect_within("plaquette_of_two", worst, C::real(0), 16, R(C::epsilon() * largest));
}

TYPED_TEST(DenseTrg, GlueRejectsPiecesThatDoNotMeet)
{
  using C = TypeParam;
  using R = typename C::real_type;
  auto const ones = [](idx e0, idx e1, idx e2) {
    trg::tensor3<R> t(e0, e1, e2, C::precision());
    for (auto& value : t.storage())
      value = C::real(1);
    return t;
  };
  // S1[u, l, m] and S2[m, r, d] of a (2, 3, 4, 5) tensor at rank 6; S3[u, r, m] and S4[m, l, d] of a
  // (5, 4, 3, 2) one at rank 8.
  auto const s1 = ones(2, 3, 6), s2 = ones(6, 4, 5), s3 = ones(5, 3, 8), s4 = ones(8, 4, 2);
  EXPECT_NO_THROW((void)trg::glue(s1, s2, s3, s4));
  expect_rejected([&] { (void)trg::glue(s1, s2, s3, ones(8, 5, 2)); }, "glue: S2.r and S4.l differ in dimension");
  expect_rejected([&] { (void)trg::glue(s1, s2, ones(4, 3, 8), s4); }, "glue: S2.d and S3.u differ in dimension");
  expect_rejected([&] { (void)trg::glue(s1, s2, s3, ones(8, 4, 3)); }, "glue: S4.d and S1.u differ in dimension");
  expect_rejected([&] { (void)trg::glue(s1, s2, ones(5, 2, 8), s4); }, "glue: S3.r and S1.l differ in dimension");
  expect_rejected([&] { (void)trg::glue(s1, ones(7, 4, 5), s3, s4); },
                  "glue: the two pieces of the main cut differ in rank");
  expect_rejected([&] { (void)trg::glue(s1, s2, s3, ones(7, 4, 2)); },
                  "glue: the two pieces of the anti cut differ in rank");
}

TYPED_TEST(DenseTrg, UntruncatedStepKeepsTheTwoByTwoTorus)
{
  using C = TypeParam;
  using R = typename C::real_type;
  using math::abs;
  auto const t = generic_tensor<C>();
  auto const whole = trg::step(t, trg::no_truncation);
  EXPECT_EQ(whole.main.S.size(), 6u);
  EXPECT_EQ(whole.anti.S.size(), 6u);
  expect_equal(whole.discarded, C::real(0));
  expect_equal(whole.gap, C::real(1));

  // An untruncated step only regroups the network: four site tensors on the 2 x 2 torus and the
  // two coarse tensors that replace them close into the same number.
  R const before = reference::torus_2x2(t);
  R const after = reference::torus_of_two(whole.T) * whole.norm * whole.norm;
  expect_within("torus", after, before, 512, R(C::epsilon() * abs(before)));

  // The coarse tensor is divided by its largest modulus, which `norm` keeps.
  expect_within("largest_modulus", trg::largest_modulus(whole.T), C::real(1), 4, C::epsilon());
  EXPECT_TRUE(whole.norm > 0);
  C::expect_precision(whole.norm);
  EXPECT_EQ(precision_of(whole.T), C::precision());
}

TYPED_TEST(DenseTrg, StepOfTwoTensorsKeepsTheChessboardTorus)
{
  using C = TypeParam;
  using R = typename C::real_type;
  using math::abs;
  auto const [a, b] = chessboard_pair<C>();
  auto const whole = trg::step(a, b, trg::no_truncation);
  EXPECT_EQ(whole.main.S.size(), 6u);
  EXPECT_EQ(whole.anti.S.size(), 8u);
  ASSERT_EQ(whole.T.extent(0), 8);
  ASSERT_EQ(whole.T.extent(1), 6);
  ASSERT_EQ(whole.T.extent(2), 6);
  ASSERT_EQ(whole.T.extent(3), 8);
  expect_equal(whole.discarded, C::real(0));
  expect_equal(whole.gap, C::real(1));
  EXPECT_EQ(precision_of(whole.T), C::precision());

  R const before = reference::torus_2x2(a, b);
  R const after = reference::torus_of_two(whole.T) * whole.norm * whole.norm;
  expect_within("chessboard_torus", after, before, 512, R(C::epsilon() * abs(before)));

  // The cuts are those of the two tensors.
  auto const main_error = reference::cut_against_the_tensor(a, whole.main.upper, whole.main.lower, diagonal::main);
  auto const anti_error = reference::cut_against_the_tensor(b, whole.anti.upper, whole.anti.lower, diagonal::anti);
  expect_within("multiplied_back_main", main_error.largest, C::real(0), 128, C::epsilon());
  expect_within("multiplied_back_anti", anti_error.largest, C::real(0), 128, C::epsilon());

  // The coarse tensor is the plaquette of the pieces the step returns, over `norm`.
  auto const coarse = trg::glue(whole.main.upper, whole.main.lower, whole.anti.upper, whole.anti.lower);
  R worst = C::real(0);
  for (idx up = 0; up < 8; ++up)
    for (idx left = 0; left < 6; ++left)
      for (idx right = 0; right < 6; ++right)
        for (idx down = 0; down < 8; ++down)
          worst = std::max(worst,
                           R(abs(R(whole.T[up, left, right, down]) * whole.norm - R(coarse[up, left, right, down]))));
  expect_within("plaquette_over_norm", worst, C::real(0), 2, R(C::epsilon() * whole.norm));
  // The coarse tensor is divided by its largest modulus, which `norm` keeps.
  expect_within("largest_modulus_of_two", trg::largest_modulus(whole.T), C::real(1), 4, C::epsilon());

  // The same lattice read from the other sublattice.
  auto const swapped = trg::step(b, a, trg::no_truncation);
  EXPECT_EQ(swapped.main.S.size(), 6u); // (5 * 4) x (3 * 2)
  EXPECT_EQ(swapped.anti.S.size(), 8u); // (2 * 4) x (3 * 5)
  expect_within("chessboard_torus_swapped", R(reference::torus_of_two(swapped.T) * swapped.norm * swapped.norm),
                reference::torus_2x2(b, a), 512, R(C::epsilon() * abs(before)));
}

TYPED_TEST(DenseTrg, StepOfOneTensorIsTheStepOfTwoCopies)
{
  using C = TypeParam;
  using R = typename C::real_type;
  auto const t = generic_tensor<C>();
  auto const one = trg::step(t, 4), two = trg::step(t, t, 4);
  expect_equal(one.norm, two.norm);
  expect_equal(one.discarded, two.discarded);
  expect_equal(one.gap, two.gap);
  ASSERT_EQ(one.main.S.size(), two.main.S.size());
  for (std::size_t i = 0; i < one.main.S.size(); ++i)
    expect_equal(one.main.S[i], two.main.S[i]);
  ASSERT_EQ(one.anti.S.size(), two.anti.S.size());
  for (std::size_t i = 0; i < one.anti.S.size(); ++i)
    expect_equal(one.anti.S[i], two.anti.S[i]);
  for (std::size_t axis = 0; axis < 4; ++axis)
    ASSERT_EQ(one.T.extent(axis), two.T.extent(axis));
  for (idx up = 0; up < one.T.extent(0); ++up)
    for (idx left = 0; left < one.T.extent(1); ++left)
      for (idx right = 0; right < one.T.extent(2); ++right)
        for (idx down = 0; down < one.T.extent(3); ++down)
          expect_equal(R(one.T[up, left, right, down]), R(two.T[up, left, right, down]));
}

TYPED_TEST(DenseTrg, TruncatedStepOfTwoTensorsReportsItsCuts)
{
  using C = TypeParam;
  auto const [a, b] = chessboard_pair<C>();
  auto const cut = trg::step(a, b, 3);
  auto const main = trg::split(a, diagonal::main, 3), anti = trg::split(b, diagonal::anti, 3);
  EXPECT_EQ(cut.main.S.size(), 3u);
  EXPECT_EQ(cut.anti.S.size(), 3u);
  auto const extents = [](auto const& t, std::vector<idx> const& expected) {
    ASSERT_EQ(t.rank(), expected.size());
    for (std::size_t axis = 0; axis < expected.size(); ++axis)
      EXPECT_EQ(t.extent(axis), expected[axis]) << "axis " << axis;
  };
  extents(cut.T, {3, 3, 3, 3});
  extents(cut.main.upper, {2, 3, 3});
  extents(cut.main.lower, {3, 4, 5});
  extents(cut.anti.upper, {5, 3, 3});
  extents(cut.anti.lower, {3, 4, 2});
  expect_equal(cut.main.discarded, main.discarded);
  expect_equal(cut.anti.discarded, anti.discarded);
  expect_equal(cut.discarded, std::max(main.discarded, anti.discarded));
  expect_equal(cut.gap, std::min(main.gap, anti.gap));
  EXPECT_TRUE(cut.main.discarded != cut.anti.discarded); // two tensors, two cuts

  // Ranks 6 and 7: a coarse tensor with unequal faces, which the next step takes.
  auto const uneven = trg::step(a, b, 7);
  extents(uneven.T, {7, 6, 6, 7});
  extents(trg::rotate_back(uneven.T), {6, 7, 7, 6});
  EXPECT_NO_THROW((void)trg::step(uneven.T, 4));
}

TYPED_TEST(DenseTrg, RotateBackRelabelsTheLegs)
{
  using C = TypeParam;
  using R = typename C::real_type;
  auto const t = reference::generic_tensor<R>(2, 3, 4, 5, 20240917, C::precision());
  auto const upright = trg::rotate_back(t);
  ASSERT_EQ(upright.extent(0), 3);
  ASSERT_EQ(upright.extent(1), 5);
  ASSERT_EQ(upright.extent(2), 2);
  ASSERT_EQ(upright.extent(3), 4);
  EXPECT_EQ(precision_of(upright), C::precision());
  for (idx u = 0; u < 3; ++u)
    for (idx l = 0; l < 5; ++l)
      for (idx r = 0; r < 2; ++r)
        for (idx d = 0; d < 4; ++d)
          expect_equal(R(upright[u, l, r, d]), R(t[r, u, d, l]));
}

TYPED_TEST(DenseTrg, ReferenceToriAgree)
{
  using C = TypeParam;
  using R = typename C::real_type;
  using math::abs;
  auto const t = generic_tensor<C>();
  expect_within("torus_2x2", reference::torus(t, 2, 2), reference::torus_2x2(t), 128,
                R(C::epsilon() * abs(reference::torus_2x2(t))));
  // A torus of one site is the trace over both pairs of legs.
  expect_within("torus_1x1", reference::torus(t, 1, 1), trg::torus_trace(t), 4,
                R(C::epsilon() * abs(trg::torus_trace(t))));
}

TYPED_TEST(DenseTrg, ARoundRotatedBackIsUpright)
{
  using C = TypeParam;
  using R = typename C::real_type;
  using math::abs;
  auto const t = reference::generic_tensor<R>(2, 2, 2, 2, 20240917, C::precision());
  auto const first = trg::step(t, trg::no_truncation);
  auto const second = trg::step(first.T, trg::no_truncation);
  ASSERT_EQ(second.main.S.size(), 16u);
  ASSERT_EQ(second.anti.S.size(), 16u);
  auto const upright = trg::rotate_back(second.T);
  // One upright tensor stands for 2 x 2 sites. Each step halves the number of tensors, so one tensor
  // carries first.norm^2 * second.norm, and a torus of two of them that factor squared.
  R const pair = first.norm * first.norm * second.norm;
  R const scale = pair * pair;
  R const tall = reference::torus(t, 2, 4), wide = reference::torus(t, 4, 2);
  // The two tori differ by half their size for this tensor, so a missing rotation fails both lines below.
  EXPECT_TRUE(abs(R(tall - wide)) > abs(wide) / 10);
  expect_within("stacked", R(reference::torus(upright, 1, 2) * scale), tall, 256, R(C::epsilon() * abs(tall)));
  expect_within("beside", R(reference::torus(upright, 2, 1) * scale), wide, 256, R(C::epsilon() * abs(wide)));
}

TYPED_TEST(DenseTrg, UntruncatedFlowMatchesEnumeratedTori)
{
  using C = TypeParam;
  using R = typename C::real_type;
  auto const p = C::precision();
  struct row
  {
      char const* name;
      trg::scaled_tensor<R> vertex;
      std::vector<R> weight;
      R K;
      int steps;
  };
  auto const clock = [](char const* name, int q, R const& K, int steps) {
    return row{name, clock_model::charge_vertex(q, K), reference::clock_boltzmann_weights(q, K), K, steps};
  };
  auto const potts = [](char const* name, int q, R const& K, int steps) {
    return row{name, potts_model::charge_vertex(q, K), reference::potts_boltzmann_weights(q, K), K, steps};
  };
  for (row const& r : {clock("ising", 2, C::real(3) / 10, 4), clock("clock3", 3, C::real(11) / 20, 2),
                       potts("potts3", 3, C::real(9) / 10, 2), clock("clock4", 4, C::real(7) / 10, 2)})
  {
    SCOPED_TRACE(r.name);
    std::string const tag = r.name;
    // With no bond limit only the relative cutoff decides what a cut keeps.  The bond is not
    // asserted: where the cutoff falls among the small singular values depends on the precision.
    auto const record =
        trg::flow(r.vertex, trg::no_truncation, r.steps, nullptr, {.relative_cutoff = trg::null_space_cutoff<R>(p)});
    ASSERT_EQ(record.lnz.size(), static_cast<std::size_t>(r.steps));
    for (int k = 1; k <= r.steps; ++k)
      EXPECT_EQ(record.log2_sites[static_cast<std::size_t>(k - 1)], k);

    // One site, the two sites of the turned torus after one step, then L x L after 2 log2(L) steps.
    R const one_site = reference::enumerated_lnz_per_site(r.weight, r.K, 1);
    expect_within("one_site_" + tag, record.unit_lnz, one_site, 16, C::epsilon());
    R const two_sites = reference::enumerated_lnz_per_site_of_two(r.weight, r.K);
    expect_within("two_sites_" + tag, record.lnz[0], two_sites, 16, C::epsilon());
    for (int k = 2; k <= r.steps; k += 2)
    {
      R const exact = reference::enumerated_lnz_per_site(r.weight, r.K, 1 << (k / 2));
      expect_within(std::format("sites_{}_{}", 1 << k, tag), record.lnz[static_cast<std::size_t>(k - 1)], exact, 64,
                    C::epsilon());
    }
    C::expect_precision(record.lnz.back());
    C::expect_precision(record.discarded.back());
    C::expect_precision(record.gap.back());
    EXPECT_EQ(precision_of(record.T0), p);
    for (auto const& value : record.T0.storage())
      C::expect_precision(value);
  }
}

TYPED_TEST(DenseTrg, ExactStripUsesAllAvailableDigits)
{
  using C = TypeParam;
  using R = typename C::real_type;
  auto const p = C::precision();
  R const Kc = clock_model::critical_coupling<R>(2, p);
  R const pi = trg::tensors::detail::pi_value<R>(p);
  for (int numerator : {5, 6})
  {
    R const ratio = C::real(numerator) / 5;
    int upright = 0;
    auto const record = trg::flow(
        clock_model::charge_vertex(2, R(Kc / ratio)), trg::no_truncation, 4,
        [&](auto const& r, auto const& t) {
          // Only an upright block closes into a periodic strip: 2^(k/2) sites at an even step k.
          int const k = r.log2_sites.back();
          if (k % 2 != 0) return;
          ++upright;
          auto const spectrum = trg::ring_levels(t);
          auto const X = trg::scaling_dimensions(spectrum.eigenvalues);
          auto const* expected = strips::find(k / 2, ratio);
          ASSERT_NE(expected, nullptr);
          ASSERT_GE(X.size(), 3u);
          ASSERT_LE(X.size(), expected->scaling_dimensions.size());
          R worst = C::real(0);
          for (std::size_t i = 0; i < X.size(); ++i)
          {
            R const exact = strips::value<R>(expected->scaling_dimensions[i], p);
            R const unit = C::epsilon() * math::exp(2 * pi * exact);
            worst = std::max(worst, R(math::abs(X[i] - exact) / unit));
            expect_error_at_most(X[i], exact, R(128 * unit));
            C::expect_precision(X[i]);
          }
          testing::Test::RecordProperty(std::format("levels_{}_sites_{}_fifths", 1 << (k / 2), numerator),
                                        std::format("{:.3g} of {}", static_cast<double>(worst), X.size()));
          expect_within(std::format("imaginary_{}_sites_{}_fifths", 1 << (k / 2), numerator), spectrum.imaginary,
                        C::real(0), 16, C::epsilon());
        },
        {.relative_cutoff = trg::null_space_cutoff<R>(p)});
    EXPECT_EQ(upright, 2);
    EXPECT_EQ(record.log2_sites.back(), 4);
  }
}

TYPED_TEST(DenseTrg, DivideAndConquerCutKeepsTheSvdCut)
{
  using C = TypeParam;
  using R = typename C::real_type;
  R const Kc = clock_model::critical_coupling<R>(2, C::precision());
  if constexpr (!trg::tensors::divide_and_conquer_supported<R>)
  {
    // binary80 and MPFR have only the default driver.
    EXPECT_THROW(
        (void)trg::flow(clock_model::charge_vertex(2, Kc), 8, 1, nullptr, {.method = trg::split_method::dc_svd}),
        std::invalid_argument);
  }
  else
  {
    auto const svd = trg::flow(clock_model::charge_vertex(2, Kc), 8, 8, nullptr, {.method = trg::split_method::svd});
    auto const dc = trg::flow(clock_model::charge_vertex(2, Kc), 8, 8);
    ASSERT_EQ(dc.lnz.size(), svd.lnz.size());
    EXPECT_EQ(dc.bond_y, svd.bond_y);
    EXPECT_EQ(dc.bond_x, svd.bond_x);
    int genuine = 0;
    for (std::size_t i = 0; i < svd.lnz.size(); ++i)
    {
      std::string const step = std::to_string(i + 1);
      expect_within("lnz_step_" + step, dc.lnz[i], svd.lnz[i], 64, C::epsilon());
      expect_within("discarded_step_" + step, dc.discarded[i], svd.discarded[i], 64, C::epsilon());
      C::expect_precision(dc.lnz[i]);
      // Up to step 3 a bond of 8 holds the whole network: the cut falls inside the null space,
      // where the gap is a ratio of two rounding errors and belongs to the solver.  From step 4
      // on the cut discards weight, the gap at it is 0.17 or wider, and both drivers must agree.
      if (!(svd.discarded[i] > C::epsilon())) continue;
      ++genuine;
      expect_within("gap_step_" + step, dc.gap[i], svd.gap[i], 1024, C::epsilon());
    }
    EXPECT_EQ(genuine, 5);
  }
}

TYPED_TEST(DenseTrg, LongFlowRetainsTinyLogScale)
{
  using C = TypeParam;
  using R = typename C::real_type;
  R const gap = C::gap();
  trg::tensor4<R> tensor(1, 1, 1, 1, C::precision());
  tensor[0, 0, 0, 0] = C::real(1) + gap;
  auto const record = trg::flow(trg::scaled_tensor<R>{std::move(tensor), C::real(0)}, 1, 128);
  // One site per tensor doubles 128 times; only the exponent is kept.
  EXPECT_EQ(record.log2_sites.front(), 1);
  EXPECT_EQ(record.log2_sites.back(), 128);
  expect_within("lnz", record.lnz.back(), R(math::log1p(gap)), 8, R(C::epsilon() * gap));
  C::expect_precision(record.initial_log_scale);
  C::expect_precision(record.log_norm.back());
}

TYPED_TEST(DenseTrg, InitialTensorIsNormalizedBeforeTheFirstCut)
{
  using C = TypeParam;
  using R = typename C::real_type;
  trg::tensor4<R> tensor(1, 1, 1, 1, C::precision());
  // The plaquette is quadratic in the site tensor: this finite input would overflow it in every fixed type.
  int const exponent = std::same_as<R, float> ? 100 : std::same_as<R, double> ? 1000 : 10000;
  tensor[0, 0, 0, 0] = math::scalbn(C::real(1), exponent);
  auto const record = trg::flow(trg::scaled_tensor<R>{std::move(tensor), C::real(0)}, 1, 2);
  R const expected = exponent * math::log(C::real(2));
  expect_within("lnz", record.lnz.back(), expected, 16, R(C::epsilon() * expected));
}

TYPED_TEST(DenseTrg, BondOneKeepsTheColdIsingDoublet)
{
  using C = TypeParam;
  auto const record = trg::flow(clock_model::charge_vertex(2, C::real(1000)), 1, 2);
  EXPECT_EQ(record.bond_y.front(), 2);
  EXPECT_EQ(record.bond_x.front(), 2);
  expect_within("lnz", record.lnz.back(), C::real(2000) + math::log(C::real(2)) / 4, 16, C::epsilon() * 2000);
}

TYPED_TEST(DenseTrg, LowTemperatureUsesBoundedWeights)
{
  using C = TypeParam;
  using R = typename C::real_type;
  R const K = C::real(1000);
  auto const record = trg::flow(clock_model::charge_vertex(2, K), 4, 4);
  // At this temperature all non-ground configurations of the 4 x 4 torus are below the tested precision.
  R const expected = 2 * K + math::log(C::real(2)) / 16;
  expect_within("lnz", record.lnz.back(), expected, 16, R(C::epsilon() * expected));
  for (std::size_t i = 0; i < record.lnz.size(); ++i)
  {
    // The two parity sectors are degenerate and the rest of the cut is null space.
    EXPECT_TRUE(isfinite(record.discarded[i]));
    EXPECT_TRUE(isfinite(record.gap[i]) && record.gap[i] >= 0 && record.gap[i] <= 1) << format_scalar(record.gap[i]);
  }
  C::expect_precision(record.discarded.front());
}

TYPED_TEST(DenseTrg, CutInsideTheNullSpaceReportsAFiniteGap)
{
  using C = TypeParam;
  using R = typename C::real_type;
  // Zero unless both horizontal legs are in their first state: between its two pairs the tensor
  // has rank two at most, so a cut that keeps four values falls inside its null space.
  auto const filled = generic_tensor<C>(2468);
  trg::tensor4<R> t(2, 3, 3, 2, C::precision());
  for (idx up = 0; up < 2; ++up)
    for (idx down = 0; down < 2; ++down)
      t[up, 0, 0, down] = math::abs(R(filled[up, 0, 0, down])) + C::real(1) / 10;
  for (diagonal along : {diagonal::main, diagonal::anti})
  {
    SCOPED_TRACE(name_of(along));
    auto const cut = trg::split(t, along, 4);
    ASSERT_EQ(cut.S.size(), 4u);
    EXPECT_TRUE(isfinite(cut.gap) && cut.gap >= 0 && cut.gap <= 1) << format_scalar(cut.gap);
    EXPECT_TRUE(isfinite(cut.discarded) && cut.discarded >= 0 && cut.discarded < 1) << format_scalar(cut.discarded);
    auto const error = reference::cut_against_the_tensor(t, cut.upper, cut.lower, along);
    expect_within(std::string("multiplied_back_") + name_of(along), error.largest, C::real(0), 64, C::epsilon());
  }
}

TYPED_TEST(DenseTrg, InvalidInputIsRejected)
{
  using C = TypeParam;
  using R = typename C::real_type;
  auto const p = C::precision();
  R const K = C::real(2) / 5;
  auto const t = generic_tensor<C>();
  auto ising = [&] { return clock_model::charge_vertex(2, K); };

  // The bond dimension, the cutoff and the number of steps.
  EXPECT_THROW((void)trg::split(t, diagonal::main, 0), std::invalid_argument);
  EXPECT_THROW((void)trg::split(t, diagonal::main, 3, {.relative_cutoff = -0.5}), std::invalid_argument);
  EXPECT_THROW((void)trg::split(t, diagonal::main, 3, {.relative_cutoff = 1.0}), std::invalid_argument);
  EXPECT_THROW((void)trg::flow(ising(), 0, 1), std::invalid_argument);
  EXPECT_THROW((void)trg::flow(ising(), 4, -1), std::invalid_argument);

  // A step needs equal opposite faces; a cut by itself does not.
  trg::tensor4<R> uneven(2, 3, 3, 3, p);
  for (auto& value : uneven.storage())
    value = C::real(1);
  expect_rejected([&] { (void)trg::step(uneven, 4); }, "step: opposite faces differ in dimension");

  // Two tensors: a misfit on any of the four bonds is found before any cut, and the message names the legs.
  auto const ones4 = [&](idx e0, idx e1, idx e2, idx e3) {
    trg::tensor4<R> ones(e0, e1, e2, e3, p);
    for (auto& value : ones.storage())
      value = C::real(1);
    return ones;
  };
  auto const a1 = ones4(2, 3, 4, 5);
  expect_rejected([&] { (void)trg::step(a1, ones4(5, 5, 3, 2), 4); }, "step: A.r and B.l differ in dimension");
  expect_rejected([&] { (void)trg::step(a1, ones4(4, 4, 3, 2), 4); }, "step: A.d and B.u differ in dimension");
  expect_rejected([&] { (void)trg::step(a1, ones4(5, 4, 3, 3), 4); }, "step: B.d and A.u differ in dimension");
  expect_rejected([&] { (void)trg::step(a1, ones4(5, 4, 2, 2), 4); }, "step: B.r and A.l differ in dimension");
  // A pair that fits, with no bond dimension and with a zero tensor.
  auto const [fits_a, fits_b] = chessboard_pair<C>();
  EXPECT_THROW((void)trg::step(fits_a, fits_b, 0), std::invalid_argument);
  trg::tensor4<R> const no_b(5, 4, 3, 2, p);
  EXPECT_THROW((void)trg::step(fits_a, no_b, 4), std::invalid_argument);

  // A tensor with an entry that is not finite, and a tensor of zeros.
  auto infinite = ising();
  infinite.tensor[0, 0, 0, 0] = uni20::numeric_limits<R>::infinity(p);
  EXPECT_THROW((void)trg::flow(std::move(infinite), 4, 1), std::invalid_argument);
  trg::tensor4<R> const zero(2, 2, 2, 2, p);
  EXPECT_THROW((void)trg::split(zero, diagonal::main, 4), std::invalid_argument);
  EXPECT_THROW((void)trg::flow(trg::scaled_tensor<R>{zero, C::real(0)}, 4, 1), std::invalid_argument);

  // No step at all is a valid flow: it reports the one-site torus and nothing else.
  auto const none = trg::flow(ising(), 4, 0);
  EXPECT_TRUE(none.lnz.empty());
  expect_within("one_site", none.unit_lnz,
                reference::enumerated_lnz_per_site(reference::clock_boltzmann_weights(2, K), K, 1), 16, C::epsilon());
}

#if UNI20_HAS_MPLAPACK_MPREAL
TEST(DenseTrgPrecision, StepRejectsTensorsOfTwoPrecisions)
{
  using Low = PrecisionCase<PrecisionKind::mp128, false>;
  using High = PrecisionCase<PrecisionKind::mp256, false>;
  auto const a = reference::generic_tensor<Low::real_type>(2, 3, 4, 5, 20240917, Low::precision());
  auto const b = reference::generic_tensor<High::real_type>(5, 4, 3, 2, 20240918, High::precision());
  expect_rejected([&] { (void)trg::step(a, b, 4); }, "step: the two tensors differ in precision");
}
#endif

TEST(DenseTrgCoverage, ConfiguredScalars)
{
  testing::Test::RecordProperty("fp32", "supported: native LAPACK");
  testing::Test::RecordProperty("fp64", "supported: native LAPACK");
  testing::Test::RecordProperty("fp80", UNI20_HAS_MPLAPACK_FLOAT80 ? "supported: MPLAPACK"
                                                                   : "unavailable: MPLAPACK binary80 disabled");
  testing::Test::RecordProperty("fp128", UNI20_HAS_MPLAPACK_FLOAT128 ? "supported: MPLAPACK"
                                                                     : "unavailable: MPLAPACK binary128 disabled");
  testing::Test::RecordProperty("mpreal_128_256", UNI20_HAS_MPLAPACK_MPREAL
                                                      ? "supported: tiled CPU GEMM and MPLAPACK decompositions"
                                                      : "unavailable: MPLAPACK MPFR disabled");
  testing::Test::RecordProperty("dc_svd", "fp32, fp64 and fp128 only: binary80 and MPFR have the default driver");
  testing::Test::RecordProperty("complex", "inapplicable: real TRG example");
  testing::Test::RecordProperty("cuda", "not in this suite: ising_trg_example --execution=cuda --check");
}
} // namespace
