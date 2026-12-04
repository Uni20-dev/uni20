#include "known_matrices.hpp"

#include <uni20/krylov/dense_host_vector.hpp>
#include <uni20/krylov/nonsymmetric_arnoldi.hpp>
#include <uni20/krylov/symmetric_lanczos.hpp>

#include <gtest/gtest.h>

#include <iomanip>
#include <sstream>

namespace
{
using namespace uni20::krylov;

// Same eight-level diagonal spectrum as the restarted Lanczos fixture.
template <class S, class Params, class Solve> void check_early_convergence(Params params, Solve solve)
{
  std::vector<S> diagonal(64);
  for (int i = 0; i < 8; ++i)
    diagonal[i * 8 + i] = S(i + 1);
  DenseHostVector<S> start{std::vector<S>(8, S{1})};
  params.eigenvalue_count = 2;
  params.krylov_dimension = 7;
  params.diagnostics = KrylovDiagnosticsLevel::Summary;
  params.tolerance = 1.; // Accept at the first eligible check, including below the guard if it is missing.
  auto run = [&] {
    DenseHostVectorOps<S> ops(8, diagonal);
    auto result = solve(ops, start, params);
    EXPECT_EQ(result.matvec_count, ops.matvec_count());
    return result;
  };
  auto full = run();
  params.early_convergence_check = false;
  auto off = run();
  EXPECT_EQ(off.eigenvalues, full.eigenvalues);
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
  params.tolerance = 1e-8;
  params.early_convergence_check = false;
  full = run();
  params.early_convergence_check = true;
  early = run();
  ASSERT_TRUE(early.diagnostics);
  EXPECT_GT(early.diagnostics->restart_count, 0);
  ASSERT_EQ(early.converged_count, 2);
  for (int i = 0; i < 2; ++i)
  {
    EXPECT_LT(std::abs(early.eigenvalues[i] - (8. - i)), 1e-7);
    EXPECT_LE(early.residual_bounds[i], params.tolerance * std::abs(early.eigenvalues[i]));
  }
  EXPECT_LE(early.matvec_count, full.matvec_count);
  ::testing::Test::RecordProperty("full_matvecs", full.matvec_count);
  ::testing::Test::RecordProperty("early_matvecs", early.matvec_count);
  ::testing::Test::RecordProperty("stopping_dimension", early.diagnostics->final_projected_dimension);
}

// Measure one default-size cycle. The clustered control must exhaust the same budget.
template <class Params, class Solve> void measure_default_cycle(Params params, Solve solve, int cycle_budget)
{
  std::vector<double> levels(64);
  std::iota(levels.begin(), levels.end(), 1.);
  levels.back() = 512.;
  for (auto const& fixture :
       {test_matrices::prescribed_diagonal_spectrum(levels), test_matrices::path_laplacian<double>(64),
        test_matrices::diagonal_clustered_wanted_end<double>(128, 8, 1e-10)})
  {
    bool const separated = fixture.metadata.id == "prescribed_diagonal_spectrum";
    params.eigenvalue_count = separated ? 1 : 2;
    params.tolerance = 1e-10;
    params.max_iterations = cycle_budget;
    params.diagnostics = KrylovDiagnosticsLevel::Summary;
    DenseHostVector<double> start{std::vector<double>(fixture.dimension)};
    for (std::size_t i = 0; i < fixture.dimension; ++i)
      start.values[i] = static_cast<double>((i * i + 3 * i + 5) % 17 + 1);
    for (bool early : {false, true})
    {
      DenseHostVectorOps<double> ops(fixture.dimension, fixture.row_major_values);
      params.early_convergence_check = early;
      auto result = solve(ops, start, params);
      ASSERT_TRUE(result.diagnostics);
      EXPECT_EQ(result.matvec_count, ops.matvec_count());
      EXPECT_EQ(result.matvec_count, result.diagnostics->final_projected_dimension);
      if (separated)
      {
        EXPECT_EQ(result.converged_count, 1);
        EXPECT_NEAR(std::real(result.eigenvalues.front()), 512., 1e-7);
      }
      if (early && separated)
        EXPECT_LT(result.matvec_count, 15);
      else
        EXPECT_EQ(result.matvec_count, 20);
      ::testing::Test::RecordProperty(std::string(fixture.metadata.id) + (early ? "_early" : "_full"),
                                      result.matvec_count);
      if (!separated)
      {
        auto complete_params = params;
        complete_params.max_iterations = 1200;
        DenseHostVectorOps<double> complete_ops(fixture.dimension, fixture.row_major_values);
        auto complete = solve(complete_ops, start, complete_params);
        ASSERT_TRUE(complete.diagnostics);
        EXPECT_EQ(complete.matvec_count, complete_ops.matvec_count());
        auto const prefix = std::string(fixture.metadata.id) + (early ? "_early" : "_full");
        std::ostringstream eigenvalues;
        eigenvalues << std::setprecision(16);
        for (auto value : complete.eigenvalues) eigenvalues << std::real(value) << ' ';
        ::testing::Test::RecordProperty(prefix + "_values", eigenvalues.str());
        ::testing::Test::RecordProperty(prefix + "_total", complete.matvec_count);
        ::testing::Test::RecordProperty(prefix + "_final", complete.diagnostics->final_projected_dimension);
        ::testing::Test::RecordProperty(prefix + "_converged", complete.converged_count);
      }
    }
  }
}

TEST(EarlyRitz, DefaultArnoldiCycle)
{
  measure_default_cycle(
      NonsymmetricEigenParams<double>{.spectrum = SpectrumPart::LargestReal},
      [](auto& ops, auto const& start, auto const& params) {
        return real_nonsymmetric_arnoldi_restarted_standard(ops, start, params);
      },
      20);
}

TEST(EarlyRitz, DefaultLanczosCycle)
{
  measure_default_cycle(
      SymmetricEigenParams<double>{},
      [](auto& ops, auto const& start, auto const& params) {
        return symmetric_lanczos_restarted_standard<double>(ops, start, params);
      },
      1);
}

TEST(EarlyRitz, RestartedRealArnoldi)
{
  check_early_convergence<double>(NonsymmetricEigenParams<double>{},
                                  [](auto& ops, auto const& start, auto const& params) {
                                    return real_nonsymmetric_arnoldi_restarted_standard(ops, start, params);
                                  });
}
TEST(EarlyRitz, RestartedComplexArnoldi)
{
  check_early_convergence<uni20::cdouble>(NonsymmetricEigenParams<double>{},
                                          [](auto& ops, auto const& start, auto const& params) {
                                            return complex_nonsymmetric_arnoldi_standard(ops, start, params);
                                          });
}
TEST(EarlyRitz, RestartedLanczos)
{
  check_early_convergence<double>(SymmetricEigenParams<double>{}, [](auto& ops, auto const& start, auto const& params) {
    return symmetric_lanczos_restarted_standard<double>(ops, start, params);
  });
}
} // namespace
