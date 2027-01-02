#include "krylov_precision.hpp"
#include <uni20/krylov/dense_host_vector.hpp>
#include <uni20/krylov/symmetric_lanczos.hpp>
#include <uni20/linalg/ops/self_adjoint_eigh.hpp>
#include <uni20/tensor_network/dmrg_lanczos.hpp>

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <complex>
#include <stdexcept>
#include <utility>
#include <vector>

namespace
{

#if UNI20_HAS_MPLAPACK_MPREAL
// Accumulate products of the stored vector entries at twice the solver precision.
class WideReductionOps : public uni20::krylov::DenseHostVectorOps<uni20::mpreal> {
    using R = uni20::mpreal;
    using Vector = uni20::krylov::DenseHostVector<R>;

  public:
    using DenseHostVectorOps::DenseHostVectorOps;

    R inner_product(Vector const& x, Vector const& y)
    {
      auto const high = uni20::Precision::bits(256);
      R sum(0, high);
      for (std::size_t i = 0; i < x.values.size(); ++i)
        sum += uni20::assume_exact(x.values[i]).at(high) * uni20::assume_exact(y.values[i]).at(high);
      return sum;
    }

    R norm(Vector const& x) { return uni20::math::sqrt(this->inner_product(x, x)); }
};

TEST(LanczosPrecision, RoundsWiderReductionsAcrossRestarts)
{
  using namespace uni20::krylov;
  using R = uni20::mpreal;
  auto const p = uni20::Precision::bits(128);
  auto const epsilon = uni20::numeric_limits<R>::epsilon(p);
  std::vector<R> diagonal(16);
  std::vector<R> identity(16);
  for (int i = 0; i < 4; ++i)
  {
    diagonal[5 * i] = R{i + 1};
    identity[5 * i] = R{1};
  }
  WideReductionOps ops(4, std::move(diagonal));
  WideReductionOps metric(4, std::move(identity));
  DenseHostVector<R> const start{{R{1}, R{1}, R{1}, R{1}}};
  SymmetricEigenParams<R> params;
  params.krylov_dimension = 4;
  params.tolerance = R{64} * epsilon;
  params.diagnostics = KrylovDiagnosticsLevel::Summary;
  auto check = [&](auto const& result, bool restarted) {
    ASSERT_EQ(result.status, 0);
    ASSERT_EQ(result.eigenvalues.size(), 1u);
    EXPECT_EQ(result.eigenvalues.front().precision(), p);
    EXPECT_LE(uni20::math::abs(result.eigenvalues.front() - R{4}), R{128} * epsilon);
    if (restarted)
    {
      ASSERT_TRUE(result.diagnostics.has_value());
      EXPECT_GT(result.diagnostics->restart_count, 0);
    }
  };
  check(symmetric_lanczos_standard<R>(ops, start, params, p), false);
  auto const local = uni20::tensor_network::dmrg_lanczos_ground_state<R>(ops, start, {}, p);
  EXPECT_EQ(local.energy.precision(), p);
  EXPECT_LE(uni20::math::abs(local.energy - R{1}), R{128} * epsilon);

  params.krylov_dimension = 3;
  check(symmetric_lanczos_restarted_standard<R>(ops, start, params, p), true);
  check(symmetric_lanczos_restarted_generalized_transformed<R>(ops, metric, start, params, {}, p), true);
}
#endif

TEST(DmrgCoverage, RegisteredProbesMatchDeclaredMatrix)
{
  uni20::test::record_krylov_matrix();
}

UNI20_PRECISION_TEST_FOR(DmrgLanczosTest, PerformsExactlyFourMatvecsWithoutFullReorthogonalization,
                         KrylovCases::LanczosReal)
{
  using C = TypeParam;
  using R = typename C::real_type;
  using Vector = uni20::krylov::DenseHostVector<R>;
  std::vector<R> matrix(36);
  for (std::size_t index = 0; index < 6; ++index)
    matrix[index * 6 + index] = static_cast<R>(index + 1);
  uni20::krylov::DenseHostVectorOps<R> ops(6, std::move(matrix));
  Vector const initial{{R{1}, R{1}, R{1}, R{1}, R{1}, R{1}}};

  auto const result = uni20::tensor_network::dmrg_lanczos_ground_state<R>(ops, initial, {}, C::precision());

  EXPECT_EQ(result.iteration_count, 4);
  EXPECT_EQ(result.matvec_count, 4);
  EXPECT_EQ(ops.matvec_count(), 4);
  EXPECT_EQ(ops.inner_product_count(), 4);
  EXPECT_EQ(ops.norm_count(), 5);
  EXPECT_EQ(ops.set_zero_count(), 0);
  EXPECT_GT(result.energy, R{1});
  EXPECT_LT(result.energy, R{11} / R{10});
  EXPECT_GT(result.residual_bound, R{0});
  R norm_squared = R{0};
  for (R const& value : result.vector.values)
    norm_squared += value * value;
  expect_error_at_most(norm_squared, R{1}, R{64} * C::epsilon());
}

UNI20_PRECISION_TEST_FOR(DmrgLanczosTest, StopsAtExactInvariantSubspaceBreakdown, KrylovCases::LanczosReal)
{
  using C = TypeParam;
  using R = typename C::real_type;
  using Vector = uni20::krylov::DenseHostVector<R>;
  uni20::krylov::DenseHostVectorOps<R> ops(3, {R{2}, R{0}, R{0}, R{0}, R{3}, R{0}, R{0}, R{0}, R{4}});
  Vector const initial{{R{1}, R{0}, R{0}}};

  auto const result =
      uni20::tensor_network::dmrg_lanczos_ground_state<R>(ops, initial, {.matvec_iterations = 4}, C::precision());

  EXPECT_EQ(result.iteration_count, 1);
  EXPECT_EQ(result.matvec_count, 1);
  expect_equal(result.energy, R{2});
  expect_equal(result.residual_bound, R{0});
  expect_equal(result.initial_span_distance_bound, R{0});
  ASSERT_EQ(result.vector.values.size(), 3U);
  expect_error_at_most(uni20::math::abs(result.vector.values[0]), R{1}, R{8} * C::epsilon());
}

UNI20_PRECISION_TEST_FOR(DmrgLanczosTest, BoundsRotationFromInitialVectorWithoutExtraReductions,
                         KrylovCases::LanczosReal)
{
  using C = TypeParam;
  using R = typename C::real_type;
  using Vector = uni20::krylov::DenseHostVector<R>;
  // A diagonal two-dimensional problem rotates the initial vector to e0.
  uni20::krylov::DenseHostVectorOps<R> ops(2, {R{1}, R{0}, R{0}, R{2}});
  Vector const initial{{R{4}, R{1}}};
  auto const result = uni20::tensor_network::dmrg_lanczos_ground_state<R>(ops, initial, {}, C::precision());
  EXPECT_EQ(ops.norm_count(), 3);
  EXPECT_EQ(ops.inner_product_count(), 2);
  EXPECT_EQ(result.matvec_count, 2);
  C::expect_precision(result.initial_span_distance_bound);
  expect_error_at_most(result.initial_span_distance_bound, C::real(1) / C::real(3), R{64} * C::epsilon());
}

UNI20_PRECISION_TEST_FOR(DmrgLanczosTest, KeepsTheFixedBudgetForAUniformlySmallHamiltonian, KrylovCases::LanczosReal)
{
  using C = TypeParam;
  using R = typename C::real_type;
  using Vector = uni20::krylov::DenseHostVector<R>;
  std::vector<R> matrix(36);
  for (std::size_t index = 0; index < 6; ++index)
    matrix[index * 6 + index] = C::epsilon() * C::epsilon() * static_cast<R>(index + 1);
  uni20::krylov::DenseHostVectorOps<R> ops(6, std::move(matrix));
  Vector const initial{{R{1}, R{1}, R{1}, R{1}, R{1}, R{1}}};

  auto const result = uni20::tensor_network::dmrg_lanczos_ground_state<R>(ops, initial, {}, C::precision());

  EXPECT_EQ(result.matvec_count, 4);
  EXPECT_GT(result.energy, C::epsilon() * C::epsilon());
  EXPECT_LT(result.energy, R{11} / R{10} * C::epsilon() * C::epsilon());
}

UNI20_PRECISION_TEST_FOR(DmrgLanczosTest, NormalizesUniformlyTinyInitialAndResidualVectors,
                         KrylovCases::FixedLanczosReal)
{
  using C = TypeParam;
  using R = typename C::real_type;
  R const tiny = uni20::numeric_limits<R>::min() / R{16};
  using Vector = uni20::krylov::DenseHostVector<R>;
  uni20::krylov::DenseHostVectorOps<R> ops(2, {R{0}, tiny, tiny, R{0}});
  Vector const initial{{tiny, R{0}}};

  auto const result =
      uni20::tensor_network::dmrg_lanczos_ground_state<R>(ops, initial, {.matvec_iterations = 2}, C::precision());

  EXPECT_EQ(result.matvec_count, 2);
  EXPECT_TRUE(uni20::isfinite(result.energy));
  ASSERT_EQ(result.vector.values.size(), 2U);
  EXPECT_TRUE(uni20::isfinite(result.vector.values[0]));
  EXPECT_TRUE(uni20::isfinite(result.vector.values[1]));
  expect_error_at_most(uni20::math::hypot(result.vector.values[0], result.vector.values[1]), R{1}, R{8} * C::epsilon());
}

UNI20_PRECISION_TEST_FOR(DmrgLanczosTest, NormalizesAtTheReciprocalOverflowBoundary, KrylovCases::FixedLanczosReal)
{
  using C = TypeParam;
  using R = typename C::real_type;
  using Vector = uni20::krylov::DenseHostVector<R>;
  uni20::krylov::DenseHostVectorOps<R> ops(1, {R{1}});
  R const boundary = R{1} / uni20::numeric_limits<R>::max();
  ASSERT_TRUE(uni20::math::isinf(R{1} / boundary));
  Vector const initial{{boundary}};

  auto const result = uni20::tensor_network::dmrg_lanczos_ground_state<R>(ops, initial, {}, C::precision());

  ASSERT_EQ(result.vector.values.size(), 1U);
  EXPECT_TRUE(uni20::isfinite(result.vector.values[0]));
  expect_error_at_most(uni20::math::abs(result.vector.values[0]), R{1}, R{8} * C::epsilon());
}

UNI20_PRECISION_TEST_FOR(DmrgLanczosTest, ComplexZeroMode, KrylovCases::LanczosComplex)
{
  using C = TypeParam;
  using R = typename C::real_type;
  using S = typename C::scalar_type;
  using namespace uni20::krylov;
  using uni20::tensor_network::dmrg_lanczos_ground_state;
  // (u,1) is the zero mode of the projector onto (u,-1).
  R const angle = C::real(11) / C::real(10);
  S const u = C::scalar(uni20::math::cos(angle), uni20::math::sin(angle));
  DenseHostVector<S> const start{{u, C::scalar(1)}};
  for (R scale : {C::real(1), C::real(1000)})
  {
    R const half = scale / C::real(2);
    S const a = C::scalar(half, C::real(0));
    DenseHostVectorOps<S> op(2, {a, -u * half, -uni20::math::conj(u) * half, a});
    auto const result = dmrg_lanczos_ground_state<S>(op, start, {}, C::precision());
    expect_error_at_most(result.energy, C::real(0), C::real(16) * C::epsilon() * scale);
    if (scale == C::real(1))
    {
      auto const one = dmrg_lanczos_ground_state<S>(op, start, {.matvec_iterations = 1}, C::precision());
      EXPECT_EQ(one.matvec_count, 1);
      expect_error_at_most(one.energy, C::real(0), C::real(16) * C::epsilon());
    }
  }
}

UNI20_PRECISION_TEST_FOR(DmrgLanczosTest, ComplexCancellationAtTheFirstStep, KrylovCases::LanczosComplex)
{
  using C = TypeParam;
  using R = typename C::real_type;
  using S = typename C::scalar_type;
  using namespace uni20::krylov;
  using uni20::tensor_network::dmrg_lanczos_ground_state;
  // The imaginary terms cancel exactly before rounding. No later
  // direction supplies a scale on a one-dimensional block.
  auto cancellation = [](R scale) {
    R const tiny = scale * C::epsilon() / C::real(4);
    return C::scalar(C::real(0), ((scale + tiny) - scale) - tiny);
  };
  S const noise = cancellation(C::real(1));
  S const zero = C::scalar(0);
  DenseHostVectorOps<S> scalar(1, {noise});
  DenseHostVector<S> const unit{{C::scalar(1)}};
  auto const single = dmrg_lanczos_ground_state<S>(scalar, unit, {}, C::precision());
  expect_equal(single.energy, C::real(0));

  DenseHostVector<S> const start{{C::scalar(1), zero}};
  DenseHostVectorOps<S> small(2, {noise, zero, zero, -noise});
  auto const pair = dmrg_lanczos_ground_state<S>(small, start, {.matvec_iterations = 1}, C::precision());
  EXPECT_EQ(pair.matvec_count, 1);
  expect_equal(pair.energy, C::real(0));

  // Only the second product reveals the scale of the cancelled terms.
  S const coupling = C::scalar(C::real(1000) * C::epsilon(), C::real(0));
  DenseHostVectorOps<S> large(2, {cancellation(C::real(1000)), coupling, coupling, C::scalar(1000)});
  auto const result = dmrg_lanczos_ground_state<S>(large, start, {}, C::precision());
  EXPECT_EQ(result.matvec_count, 2);
  expect_error_at_most(result.energy, C::real(0), C::real(1000) * C::epsilon());
}

UNI20_PRECISION_TEST_FOR(DmrgLanczosTest, ProjectionImaginaryToleranceUsesTheLocalActionScale,
                         KrylovCases::LanczosComplex)
{
  using C = TypeParam;
  using S = typename C::scalar_type;
  using namespace uni20::krylov;
  using uni20::tensor_network::dmrg_lanczos_ground_state;
  S const projected = C::scalar(C::real(-1), C::real(256) * C::epsilon());
  DenseHostVector<S> const initial{{C::scalar(1), C::scalar(0)}};
  DenseHostVectorOps<S> small(2, {projected, C::scalar(0), C::scalar(0), C::scalar(1)});
  DenseHostVectorOps<S> large(2, {projected, C::scalar(8), C::scalar(8), C::scalar(1)});
  EXPECT_THROW((void)dmrg_lanczos_ground_state<S>(small, initial, {.matvec_iterations = 1}, C::precision()),
               std::runtime_error);
  auto const result = dmrg_lanczos_ground_state<S>(large, initial, {.matvec_iterations = 1}, C::precision());
  expect_equal(result.energy, C::real(-1));
}

UNI20_PRECISION_TEST_FOR(DmrgLanczosTest, GradedHermitianProjection, KrylovCases::LanczosComplex)
{
  using C = TypeParam;
  using R = typename C::real_type;
  using S = typename C::scalar_type;
  using namespace uni20::krylov;
  using uni20::tensor_network::dmrg_lanczos_ground_state;
  constexpr int n = 12;
  for (R scale : {C::real(1) / C::real(1000000), C::real(1), C::real(1000000)})
  {
    // D H D with D_ii = 2^-i. Later projections can be much smaller
    // than the entries that contributed to their rounding errors.
    std::vector<S> matrix(n * n);
    DenseHostVector<S> start;
    for (int i = 0; i < n; ++i)
    {
      start.values.push_back(C::scalar(i + 1, 2 - i));
      for (int j = 0; j <= i; ++j)
      {
        S const entry = C::scalar((7 * i + 5 * j) % 13 - 6, i == j ? 0 : (i + 3 * j) % 7 - 3);
        matrix[i * n + j] = entry * (scale * C::power_of_two(-i - j));
        matrix[j * n + i] = uni20::math::conj(matrix[i * n + j]);
      }
    }
    DenseHostVectorOps<S> op(n, std::move(matrix));
    auto const result = dmrg_lanczos_ground_state<S>(op, start, {.matvec_iterations = 8}, C::precision());
    EXPECT_EQ(result.matvec_count, 8);
    EXPECT_LT(result.energy, -C::real(5) * scale);
    EXPECT_GT(result.energy, -C::real(10) * scale);

    // A diagonal imaginary part well above roundoff remains an error
    // even when the whole operator is small.
    S const invalid = C::scalar(scale, C::real(1024) * C::epsilon() * std::max(C::real(1), scale));
    DenseHostVectorOps<S> nonhermitian(1, {invalid});
    DenseHostVector<S> unit{{C::scalar(1)}};
    EXPECT_THROW((void)dmrg_lanczos_ground_state<S>(nonhermitian, unit, {}, C::precision()), std::runtime_error);
  }
}

UNI20_PRECISION_TEST_FOR(DmrgLanczosTest, BreakdownUsesEarlierDiagonal, KrylovCases::Lanczos)
{
  using C = TypeParam;
  using R = typename C::real_type;
  using S = typename C::scalar_type;
  using namespace uni20::krylov;
  S const zero = C::scalar(0);
  DenseHostVector<S> start{{C::scalar(1), zero, zero}};
  for (R scale : {C::real(1) / C::real(1000000), C::real(1), C::real(1000000)})
  {
    S const a = C::scalar(scale, C::real(0));
    S const b = a / C::real(32);
    S const c = a * C::epsilon();
    DenseHostVectorOps<S> op(3, {a, b, zero, b, zero, c, zero, c, zero});
    auto result = uni20::tensor_network::dmrg_lanczos_ground_state<S>(op, start, {}, C::precision());
    EXPECT_EQ(result.matvec_count, 2);
  }
}

UNI20_PRECISION_TEST_FOR(DmrgLanczosTest, SupportsComplexHermitianLocalWavefunctions, KrylovCases::LanczosComplex)
{
  using C = TypeParam;
  using R = typename C::real_type;
  using Scalar = uni20::complex<R>;
  using Vector = uni20::krylov::DenseHostVector<Scalar>;
  uni20::krylov::DenseHostVectorOps<Scalar> ops(
      2, {Scalar{R{2}, R{0}}, Scalar{R{0}, R{1}}, Scalar{R{0}, -R{1}}, Scalar{R{3}, R{0}}});
  Vector const initial{{Scalar{R{1}, R{0}}, Scalar{R{0}, R{0}}}};

  auto const result =
      uni20::tensor_network::dmrg_lanczos_ground_state<Scalar>(ops, initial, {.matvec_iterations = 4}, C::precision());

  EXPECT_EQ(result.matvec_count, 2);
  expect_error_at_most(result.energy, (R{5} - uni20::math::sqrt(C::real(5))) / R{2}, R{64} * C::epsilon());
  EXPECT_LT(result.residual_bound, R{64} * C::epsilon());
}

UNI20_PRECISION_TEST_FOR(DmrgLanczosTest, HeisenbergChainMatchesExactDiagonalization, KrylovCases::Lanczos)
{
  using C = TypeParam;
  using R = typename C::real_type;
  using S = typename C::scalar_type;
  // Open spin-1/2 chain, sum of S_i dot S_{i+1}. Basis state i has
  // one down spin at i. Each adjacent exchange moves it by one site.
  constexpr int n = 4;
  uni20::DenseMatrix<R> h(n, n, C::precision());
  std::vector<S> matrix(n * n, C::scalar(0));
  for (int i = 0; i < n; ++i)
  {
    h[i, i] = C::real(i == 0 || i == n - 1 ? 1 : -1) / C::real(4);
    if (i > 0) h[i - 1, i] = h[i, i - 1] = C::real(1) / C::real(2);
  }
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j)
      matrix[i * n + j] = C::scalar(h[i, j], C::real(0));

  // The end site is cyclic for this irreducible tridiagonal Hamiltonian.
  uni20::krylov::DenseHostVectorOps<S> ops(n, std::move(matrix));
  uni20::krylov::DenseHostVector<S> start{{C::scalar(1, 1), C::scalar(0), C::scalar(0), C::scalar(0)}};
  auto const result = uni20::tensor_network::dmrg_lanczos_ground_state<S>(ops, start, {}, C::precision());
  ASSERT_EQ(result.matvec_count, n);
  C::expect_precision(result.energy);
  C::expect_precision(result.initial_span_distance_bound);
  auto const [eigenvalues, eigenvectors] = uni20::linalg::eigh(uni20::linalg::LapackBackend{}, h, C::precision());
  R const tol = C::real(64) * C::epsilon();
  expect_error_at_most(result.energy, eigenvalues[0], tol);
  expect_error_at_most(result.energy, -C::real(1) / C::real(4) - uni20::math::sqrt(C::real(2)) / C::real(2), tol);

  auto residual = ops.allocate_like(start);
  ops.matvec(residual, result.vector);
  ops.axpy(residual, C::scalar(-result.energy, C::real(0)), result.vector);
  EXPECT_LE(ops.norm(residual), tol);
  expect_error_at_most(ops.norm(result.vector), C::real(1), tol);
  for (auto const& v : result.vector.values)
    C::expect_precision(v);
}

TEST(DmrgLanczosTest, RejectsAZeroIterationBudget)
{
  using Vector = uni20::krylov::DenseHostVector<double>;
  uni20::krylov::DenseHostVectorOps<double> ops(1, {1.0});
  Vector const initial{{1.0}};

  EXPECT_THROW(static_cast<void>(
                   uni20::tensor_network::dmrg_lanczos_ground_state<double>(ops, initial, {.matvec_iterations = 0})),
               std::invalid_argument);
  EXPECT_EQ(ops.matvec_count(), 0);
}

} // namespace
