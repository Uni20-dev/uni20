#include "known_matrices.hpp"
#include "krylov_precision.hpp"

#include <uni20/krylov/dense_host_vector.hpp>
#include <uni20/krylov/nonsymmetric_arnoldi.hpp>
#include <uni20/krylov/symmetric_lanczos.hpp>

#include <gtest/gtest.h>

#include <numeric>
#include <sstream>

namespace
{
using namespace uni20::krylov;

// Two steps give [[2,1],[1,2]], with both residuals 1/(4 sqrt(2)).
// At relative tolerance 1/8 only the value 3 passes. Reverse the
// selection order to distinguish per-value flags from a prefix count.
template <class C, class Params, class Solve> void check_ritz_flags(Params params, Solve solve)
{
  using S = typename C::scalar_type;
  S const zero = C::scalar(0), one = C::scalar(1), two = C::scalar(2), quarter = one / C::real(4);
  DenseHostVectorOps<S> ops(3, {two, one, zero, one, two, quarter, zero, quarter, two});
  DenseHostVector<S> start{{one, zero, zero}};
  params.eigenvalue_count = 2;
  params.krylov_dimension = 2;
  params.tolerance = C::real(1) / C::real(8);
  params.compute_eigenvectors = false;
  for (auto spectrum : {SpectrumPart::LargestMagnitude, SpectrumPart::SmallestMagnitude})
  {
    params.spectrum = spectrum;
    auto const result = solve(ops, start, params);
    ASSERT_EQ(result.eigenvalues.size(), 2u);
    ASSERT_EQ(result.residual_bounds.size(), 2u);
    ASSERT_EQ(result.converged.size(), 2u);
    EXPECT_EQ(result.converged_count, 1);
    for (std::size_t i = 0; i < 2; ++i)
    {
      EXPECT_EQ(result.converged[i], uni20::math::abs(result.eigenvalues[i]) > C::real(2));
      expect_error_at_most(result.residual_bounds[i], C::real(1) / uni20::math::sqrt(C::real(32)),
                           C::real(32) * C::epsilon());
    }
  }
}

UNI20_PRECISION_TEST_FOR(EarlyRitz, LanczosFlagsFollowSelectedValues, KrylovCases::Lanczos)
{
  using C = TypeParam;
  check_ritz_flags<C>(SymmetricEigenParams<typename C::real_type>{}, [](auto& ops, auto const& start, auto params) {
    return symmetric_lanczos_standard<typename C::scalar_type>(ops, start, params, C::precision());
  });
}

UNI20_PRECISION_TEST_FOR(EarlyRitz, ArnoldiFlagsFollowSelectedValues, KrylovCases::Projected)
{
  using C = TypeParam;
  using R = typename C::real_type;
  check_ritz_flags<C>(NonsymmetricEigenParams<R>{}, [](auto& ops, auto const& start, auto params) {
    if constexpr (C::is_complex)
      return complex_nonsymmetric_arnoldi_standard<R>(ops, start, params);
    else
      return real_nonsymmetric_arnoldi_standard<R>(ops, start, params);
  });
}

// Same eight-level diagonal spectrum as the restarted Lanczos fixture.
template <class S, class Params, class Solve> void check_early_convergence(Params params, Solve solve)
{
  using R = uni20::make_real_t<S>;
  std::vector<S> diagonal(64);
  for (int i = 0; i < 8; ++i)
    diagonal[i * 8 + i] = S(i + 1);
  DenseHostVector<S> start{std::vector<S>(8, S{1})};
  params.eigenvalue_count = 2;
  params.krylov_dimension = 7;
  params.diagnostics = KrylovDiagnosticsLevel::Summary;
  params.tolerance = R{1}; // Accept at the first eligible check, including below the guard if it is missing.
  auto run = [&] {
    DenseHostVectorOps<S> ops(8, diagonal);
    auto result = solve(ops, start, params);
    EXPECT_EQ(result.matvec_count, ops.matvec_count());
    return result;
  };
  auto full = run();
  params.early_convergence_check = false;
  auto off = run();
  EXPECT_TRUE(off.eigenvalues == full.eigenvalues);
  EXPECT_EQ(off.residual_bounds, full.residual_bounds);
  EXPECT_EQ(off.matvec_count, 7);
  params.early_convergence_check = true;
  auto early = run();
  EXPECT_EQ(early.converged_count, 2);
  EXPECT_EQ(early.matvec_count, 5);
  ASSERT_TRUE(early.diagnostics);
  EXPECT_EQ(early.diagnostics->final_projected_dimension, 5);

  params.krylov_dimension = 6;
  params.retained_ritz_count = 2;
  params.tolerance = R{64} * uni20::numeric_limits<R>::epsilon();
  params.early_convergence_check = false;
  full = run();
  params.early_convergence_check = true;
  early = run();
  ASSERT_TRUE(early.diagnostics);
  EXPECT_GT(early.diagnostics->restart_count, 0);
  ASSERT_EQ(early.converged_count, 2);
  EXPECT_EQ(early.converged, (std::vector<bool>{true, true}));
  for (int i = 0; i < 2; ++i)
  {
    EXPECT_LT(uni20::math::abs(early.eigenvalues[i] - static_cast<R>(8 - i)),
              R{512} * uni20::numeric_limits<R>::epsilon());
    EXPECT_LE(early.residual_bounds[i], params.tolerance * uni20::math::abs(early.eigenvalues[i]));
  }
  EXPECT_LE(early.matvec_count, full.matvec_count);
  ::testing::Test::RecordProperty("full_matvecs", full.matvec_count);
  ::testing::Test::RecordProperty("early_matvecs", early.matvec_count);
  ::testing::Test::RecordProperty("stopping_dimension", early.diagnostics->final_projected_dimension);
}

// Measure one default-size cycle. The clustered control must exhaust the same budget.
template <class C, class Params, class Solve> void measure_default_cycle(Params params, Solve solve, int cycle_budget)
{
  using R = typename C::real_type;
  std::vector<R> levels(64);
  std::iota(levels.begin(), levels.end(), R{1});
  // Isolate the top level enough to converge before the cycle limit even at 113 bits.
  levels.back() = C::digits() > 53 ? R{16384} : R{512};
  for (auto const& fixture :
       {test_matrices::prescribed_diagonal_spectrum(levels), test_matrices::path_laplacian<R>(64),
        test_matrices::diagonal_clustered_wanted_end<R>(128, 8, C::power_of_two(3 - 2 * C::digits() / 3))})
  {
    bool const separated = fixture.metadata.id == "prescribed_diagonal_spectrum";
    params.eigenvalue_count = separated ? 1 : 2;
    params.tolerance = R{64} * C::epsilon();
    params.max_iterations = cycle_budget;
    params.diagnostics = KrylovDiagnosticsLevel::Summary;
    DenseHostVector<R> start{std::vector<R>(fixture.dimension)};
    for (std::size_t i = 0; i < fixture.dimension; ++i)
      start.values[i] = static_cast<R>((i * i + 3 * i + 5) % 17 + 1);
    for (bool early : {false, true})
    {
      DenseHostVectorOps<R> ops(fixture.dimension, fixture.row_major_values);
      params.early_convergence_check = early;
      auto result = solve(ops, start, params);
      ASSERT_TRUE(result.diagnostics);
      EXPECT_EQ(result.matvec_count, ops.matvec_count());
      EXPECT_EQ(result.matvec_count, result.diagnostics->final_projected_dimension);
      if (separated)
      {
        EXPECT_EQ(result.converged_count, 1);
        expect_error_at_most(uni20::real(result.eigenvalues.front()), levels.back(),
                             levels.back() * R{128} * C::epsilon());
      }
      if (early && separated)
        EXPECT_LT(result.matvec_count, 15);
      else
        EXPECT_EQ(result.matvec_count, 20);
      ::testing::Test::RecordProperty(std::string(fixture.metadata.id) + (early ? "_early" : "_full"),
                                      result.matvec_count);
      // The extended run only records reference matvec counts and values.
      // Keep that measurement at its original precision. The cycle budget
      // and numerical checks above run in every projected real type.
      if (!separated && std::same_as<R, double>)
      {
        auto complete_params = params;
        complete_params.max_iterations = 1200;
        DenseHostVectorOps<R> complete_ops(fixture.dimension, fixture.row_major_values);
        auto complete = solve(complete_ops, start, complete_params);
        ASSERT_TRUE(complete.diagnostics);
        EXPECT_EQ(complete.matvec_count, complete_ops.matvec_count());
        auto const prefix = std::string(fixture.metadata.id) + (early ? "_early" : "_full");
        std::ostringstream eigenvalues;
        for (auto value : complete.eigenvalues)
          eigenvalues << uni20::format_scalar(uni20::real(value)) << ' ';
        ::testing::Test::RecordProperty(prefix + "_values", eigenvalues.str());
        ::testing::Test::RecordProperty(prefix + "_total", complete.matvec_count);
        ::testing::Test::RecordProperty(prefix + "_final", complete.diagnostics->final_projected_dimension);
        ::testing::Test::RecordProperty(prefix + "_converged", complete.converged_count);
      }
    }
  }
}

UNI20_PRECISION_TEST_FOR(EarlyRitz, DefaultArnoldiCycle, KrylovCases::ProjectedReal)
{
  using C = TypeParam;
  using R = typename C::real_type;
  measure_default_cycle<C>(
      NonsymmetricEigenParams<R>{.spectrum = SpectrumPart::LargestReal},
      [](auto& ops, auto const& start, auto const& params) {
        return real_nonsymmetric_arnoldi_restarted_standard(ops, start, params);
      },
      20);
}

UNI20_PRECISION_TEST_FOR(EarlyRitz, DefaultLanczosCycle, KrylovCases::FixedLanczosReal)
{
  using C = TypeParam;
  using R = typename C::real_type;
  measure_default_cycle<C>(
      SymmetricEigenParams<R>{},
      [](auto& ops, auto const& start, auto const& params) {
        return symmetric_lanczos_restarted_standard<R>(ops, start, params);
      },
      1);
}

UNI20_PRECISION_TEST_FOR(EarlyRitz, RestartedRealArnoldi, KrylovCases::ProjectedReal)
{
  using C = TypeParam;
  using R = typename C::real_type;
  check_early_convergence<R>(NonsymmetricEigenParams<R>{}, [](auto& ops, auto const& start, auto const& params) {
    return real_nonsymmetric_arnoldi_restarted_standard(ops, start, params);
  });
}
UNI20_PRECISION_TEST_FOR(EarlyRitz, RestartedComplexArnoldi, KrylovCases::ProjectedComplex)
{
  using C = TypeParam;
  using R = typename C::real_type;
  check_early_convergence<uni20::complex<R>>(NonsymmetricEigenParams<R>{},
                                             [](auto& ops, auto const& start, auto const& params) {
                                               return complex_nonsymmetric_arnoldi_standard(ops, start, params);
                                             });
}
UNI20_PRECISION_TEST_FOR(EarlyRitz, RestartedLanczos, KrylovCases::FixedLanczosReal)
{
  using C = TypeParam;
  using R = typename C::real_type;
  check_early_convergence<R>(SymmetricEigenParams<R>{}, [](auto& ops, auto const& start, auto const& params) {
    return symmetric_lanczos_restarted_standard<R>(ops, start, params);
  });
}
} // namespace
