#include <uni20/krylov/dense_host_vector.hpp>
#include <uni20/krylov/nonsymmetric_arnoldi.hpp>
#include <uni20/krylov/symmetric_lanczos.hpp>

#include <gtest/gtest.h>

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
