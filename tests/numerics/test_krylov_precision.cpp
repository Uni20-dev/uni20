#include "precision_registry.hpp"
#include <uni20/krylov/dense_host_vector.hpp>
#include <uni20/krylov/dense_subspace.hpp>
#include <uni20/krylov/krylov_exponential.hpp>
#include <uni20/krylov/nonsymmetric_arnoldi.hpp>
#include <uni20/krylov/symmetric_lanczos.hpp>

namespace uni20::test
{
UNI20_PRECISION_TEST(NumericalKrylov, ProjectedTridiagonalResolvesGap)
{
  using C = TypeParam;
  this->RecordProperty("backend", "projected_lapack");
  using R = typename C::real_type;
  auto d = C::gap();
  std::vector<R> diagonal{C::real(1), C::real(1) + d, C::real(2)};
  std::vector<R> offdiagonal{d / C::real(4), C::real(0)};
  auto result = krylov::symmetric_tridiagonal_eigensystem(diagonal, offdiagonal, false, C::precision());
  using std::sqrt;
  auto center = C::real(1) + d / C::real(2);
  auto radius = d * sqrt(C::real(5)) / C::real(4);
  ASSERT_EQ(result.eigenvalues.size(), 3);
  EXPECT_LT(result.eigenvalues[0], result.eigenvalues[1]);
  expect_error_at_most(result.eigenvalues[0], center - radius, C::real(16) * C::epsilon());
  expect_error_at_most(result.eigenvalues[1], center + radius, C::real(16) * C::epsilon());
}

UNI20_PRECISION_TEST(NumericalKrylov, ScaledEigenpairs)
{
  using C = TypeParam;
  using R = typename C::real_type;
  using S = typename C::scalar_type;
  using Vector = krylov::DenseHostVector<S>;
  this->RecordProperty("backend", "native_krylov_projected_lapack");
  auto const eps = C::epsilon();
  auto const one = C::real(1);

  for (R scale : {eps * eps, one, one / eps})
  {
    SCOPED_TRACE(scale == one ? "unit" : scale < one ? "small" : "large");
    for (int n : {2, 16})
    {
      SCOPED_TRACE(n);
      // The 16-dimensional problem forces at least one restart.
      int const m = n == 2 ? 2 : 10;
      std::vector<S> matrix(n * n, C::scalar(0));
      for (int i = 0; i < n; ++i)
        matrix[i * n + i] = C::scalar(scale * C::real(i + 1), C::real(0));
      krylov::DenseHostVectorOps<S> ops(n, matrix);
      Vector start{std::vector<S>(n, C::scalar(1))};
      auto check = [&](R value, R bound, Vector const& vector, int matvecs) {
        EXPECT_GE(matvecs, n > m ? m + 1 : n);
        R const target = C::real(n);
        auto const tol = C::real(256) * eps * target;
        expect_error_at_most(value / scale, target, tol);
        R squared{}, norm{};
        for (int i = 0; i < n; ++i)
        {
          R const weight = math::abs_squared(vector.values[i]);
          R const error = C::real(i + 1) - value / scale;
          squared += error * error * weight;
          norm += weight;
        }
        expect_error_at_most(norm, one, C::real(256) * eps);
        R const residual = math::sqrt(squared);
        EXPECT_TRUE(residual <= tol);
        EXPECT_TRUE(bound >= 0 && bound / scale <= tol);
        expect_error_at_most(residual, bound / scale, tol);
      };
      krylov::SymmetricEigenParams<R> sp;
      sp.krylov_dimension = m;
      auto sym = n == 2 ? krylov::symmetric_lanczos_standard<S>(ops, start, sp)
                        : krylov::symmetric_lanczos_restarted_standard<S>(ops, start, sp);
      ASSERT_EQ(sym.status, 0);
      ASSERT_EQ(sym.converged_count, 1);
      check(sym.eigenvalues.at(0), sym.residual_bounds.at(0), sym.eigenvectors.at(0), sym.matvec_count);
      krylov::NonsymmetricEigenParams<R> np;
      np.krylov_dimension = m;
      auto nonsym = [&] {
        if constexpr (C::is_complex)
          return krylov::complex_nonsymmetric_arnoldi_standard<R>(ops, start, np);
        else
          return n == 2 ? krylov::real_nonsymmetric_arnoldi_standard<R>(ops, start, np)
                        : krylov::real_nonsymmetric_arnoldi_restarted_standard<R>(ops, start, np);
      }();
      ASSERT_EQ(nonsym.status, krylov::NonsymmetricStatus::Converged);
      ASSERT_EQ(nonsym.converged_count, 1);
      expect_error_at_most(nonsym.eigenvalues.at(0).imag() / scale, C::real(0), C::real(256) * eps);
      check(nonsym.eigenvalues.at(0).real(), nonsym.residual_bounds.at(0), nonsym.right_eigenvectors.at(0),
            nonsym.matvec_count);
    }
  }
}

UNI20_PRECISION_TEST(NumericalKrylov, ProjectedScaleAtBreakdown)
{
  using C = TypeParam;
  using R = typename C::real_type;
  using S = typename C::scalar_type;
  this->RecordProperty("backend", "native_krylov_projected_lapack");
  auto const eps = C::epsilon();
  S const zero = C::scalar(0), one = C::scalar(1);
  krylov::DenseHostVector<S> start{{one, zero, zero}};
  krylov::SymmetricEigenParams<R> sp;
  sp.spectrum = krylov::SpectrumPart::SmallestMagnitude;
  krylov::NonsymmetricEigenParams<R> np;
  np.spectrum = krylov::SpectrumPart::SmallestMagnitude;

  // Two nearby targets around zero in an operator of norm about 2.
  // After two steps the zero Ritz value has a true residual delta / sqrt(2).
  for (R delta : {eps, eps * eps})
  {
    S const d = C::scalar(delta, C::real(0));
    krylov::DenseHostVectorOps<S> ops(3, {one, one, zero, one, one, d, zero, d, zero});
    bool const accepted = delta < eps;
    auto check = [&](R value, R bound, auto const& vector) {
      auto const& v = vector.values;
      auto const residual = math::abs(d * v[1] - value * v[2]);
      R const expected = C::real(1) / math::sqrt(C::real(2));
      expect_error_at_most(value, C::real(0), C::real(8) * eps);
      expect_error_at_most(residual / delta, expected, C::real(8) * eps);
      expect_error_at_most(bound / delta, expected, C::real(8) * eps);
    };
    auto sym = krylov::symmetric_lanczos_standard<S>(ops, start, sp);
    EXPECT_EQ(sym.status == 0, accepted);
    EXPECT_EQ(sym.matvec_count, 2);
    check(sym.eigenvalues.at(0), sym.residual_bounds.at(0), sym.eigenvectors.at(0));
    auto nonsym = [&] {
      if constexpr (C::is_complex)
        return krylov::complex_nonsymmetric_arnoldi_standard<R>(ops, start, np);
      else
        return krylov::real_nonsymmetric_arnoldi_standard<R>(ops, start, np);
    }();
    EXPECT_EQ(nonsym.status == krylov::NonsymmetricStatus::Converged, accepted);
    EXPECT_EQ(nonsym.matvec_count, 2);
    check(nonsym.eigenvalues.at(0).real(), nonsym.residual_bounds.at(0), nonsym.right_eigenvectors.at(0));
  }

  krylov::DenseHostVectorOps<S> null_op(3, std::vector<S>(9, zero));
  auto eigen = krylov::symmetric_lanczos_restarted_standard<S>(null_op, start, sp);
  EXPECT_EQ(eigen.status, 0);
  EXPECT_EQ(eigen.eigenvalues.at(0), C::real(0));
  EXPECT_EQ(eigen.residual_bounds.at(0), C::real(0));
  auto f = krylov::arnoldi_factorize<S>(null_op, start, 3);
  EXPECT_TRUE(f.happy_breakdown);
  EXPECT_EQ(f.step_count, 1);
  EXPECT_EQ(f.residual_norm, C::real(0));

  if constexpr (!C::is_complex)
  {
    // Both columns are needed, and there is no real eigenvector at any scale.
    for (R scale : {math::sqrt(eps) / C::real(4), C::real(1), C::real(1) / eps})
    {
      krylov::DenseHostVectorOps<R> rotation(2, {zero, -scale, scale, zero});
      krylov::DenseHostVector<R> v{{one, zero}};
      auto r = krylov::real_nonsymmetric_arnoldi_standard<R>(rotation, v, np);
      EXPECT_EQ(r.status, krylov::NonsymmetricStatus::ComplexPairEncountered);
      EXPECT_EQ(r.reality.at(0), krylov::RitzReality::Complex);
      EXPECT_TRUE(r.right_eigenvectors.empty());
      expect_error_at_most(math::abs(r.eigenvalues.at(0).imag()) / scale, C::real(1), C::real(8) * eps);
    }
  }
}

UNI20_PRECISION_TEST(NumericalKrylov, LanczosResolvesGapAndResidual)
{
  using C = TypeParam;
  this->RecordProperty("backend", "native_krylov_projected_lapack");
  using S = typename C::scalar_type;
  using R = typename C::real_type;
  std::vector<S> matrix(16, C::scalar(0));
  std::vector<R> diagonal{C::real(1), C::real(1) + C::gap(), C::real(2), C::real(3)};
  for (std::size_t i = 0; i < 4; ++i)
    matrix[i * 4 + i] = C::scalar(diagonal[i], C::real(0));
  krylov::DenseHostVectorOps<S> ops(4, matrix);
  krylov::DenseHostVector<S> initial{{C::scalar(1, 1), C::scalar(1, -1), C::scalar(1), C::scalar(-1, 1)}};
  krylov::SymmetricEigenParams<R> params;
  params.eigenvalue_count = 2;
  params.krylov_dimension = 4;
  params.tolerance = C::real(64) * C::epsilon();
  params.spectrum = krylov::SpectrumPart::SmallestAlgebraic;
  params.compute_eigenvectors = true;
  auto result = krylov::symmetric_lanczos_standard<S>(ops, initial, params, C::precision());
  ASSERT_EQ(result.status, 0);
  ASSERT_EQ(result.converged_count, 2);
  ASSERT_EQ(result.eigenvectors.size(), 2);
  ASSERT_EQ(result.eigenvalues.size(), 2);
  auto sorted = result.eigenvalues;
  std::ranges::sort(sorted);
  EXPECT_LT(sorted[0], sorted[1]);
  expect_error_at_most(sorted[0], diagonal[0], params.tolerance);
  expect_error_at_most(sorted[1], diagonal[1], params.tolerance);
  // Analytic componentwise residual: no tested matvec/reduction as oracle.
  for (std::size_t j = 0; j < 2; ++j)
  {
    R squared_norm = C::real(0);
    for (std::size_t i = 0; i < 4; ++i)
    {
      expect_error_at_most((diagonal[i] - result.eigenvalues[j]) * result.eigenvectors[j].values[i], C::scalar(0),
                           params.tolerance);
      auto const& value = result.eigenvectors[j].values[i];
      if constexpr (C::is_complex)
        squared_norm += value.real() * value.real() + value.imag() * value.imag();
      else
        squared_norm += value * value;
    }
    expect_error_at_most(squared_norm, C::real(1), params.tolerance);
  }
}

UNI20_PRECISION_TEST(NumericalKrylov, ArnoldiResolvesGap)
{
  using C = TypeParam;
  this->RecordProperty("backend", "native_krylov_projected_lapack");
  using S = typename C::scalar_type;
  using R = typename C::real_type;
  auto d = C::gap();
  krylov::DenseHostVectorOps<S> ops(
      2, {C::scalar(C::real(1), d), C::scalar(0), C::scalar(0), C::scalar(C::real(1) + d, C::real(2) * d)});
  krylov::DenseHostVector<S> initial{{C::scalar(1), C::scalar(1)}};
  krylov::NonsymmetricEigenParams<R> params;
  params.eigenvalue_count = 2;
  params.krylov_dimension = 2;
  params.tolerance = C::real(32) * C::epsilon();
  params.complex_pair_tolerance = params.tolerance;
  params.spectrum = krylov::SpectrumPart::SmallestReal;
  params.compute_eigenvectors = false;
  auto result = [&] {
    if constexpr (C::is_complex)
      return krylov::complex_nonsymmetric_arnoldi_standard<R>(ops, initial, params);
    else
      return krylov::real_nonsymmetric_arnoldi_standard<R>(ops, initial, params);
  }();
  ASSERT_EQ(result.status, krylov::NonsymmetricStatus::Converged);
  ASSERT_EQ(result.eigenvalues.size(), 2);
  std::ranges::sort(result.eigenvalues, {}, [](auto z) { return z.real(); });
  EXPECT_LT(result.eigenvalues[0].real(), result.eigenvalues[1].real());
  expect_error_at_most(result.eigenvalues[0].real(), C::real(1), params.tolerance);
  expect_error_at_most(result.eigenvalues[1].real(), C::real(1) + d, params.tolerance);
  expect_error_at_most(result.eigenvalues[0].imag(), C::is_complex ? d : C::real(0), params.tolerance);
  expect_error_at_most(result.eigenvalues[1].imag(), C::is_complex ? C::real(2) * d : C::real(0), params.tolerance);
}

UNI20_PRECISION_TEST(NumericalKrylov, ExponentialActionRetainsIncrement)
{
  using C = TypeParam;
  this->RecordProperty("backend", "native_krylov_projected_lapack");
  using S = typename C::scalar_type;
  auto d = C::gap();
  krylov::DenseHostVectorOps<S> ops(
      2, {C::scalar(d, C::real(0)), C::scalar(0), C::scalar(0), C::scalar(C::real(2) * d, C::real(0))});
  krylov::DenseHostVector<S> initial{{C::scalar(1, 1), C::scalar(-1, 1)}};
  krylov::KrylovExponentialParams<typename C::real_type> params;
  params.krylov_dimension = 2;
  auto result = krylov::hermitian_krylov_exponential_action<S>(ops, initial, C::scalar(1), params);
  ASSERT_EQ(result.projected_dimension, 2);
  using std::exp;
  expect_error_at_most(result.action.values[0], initial.values[0] * exp(d), C::real(32) * C::epsilon());
  expect_error_at_most(result.action.values[1], initial.values[1] * exp(C::real(2) * d), C::real(32) * C::epsilon());
}
} // namespace uni20::test
