#include <uni20/krylov/dense_host_vector.hpp>
#include <uni20/krylov/krylov_exponential.hpp>
#include <uni20/krylov/taylor_exponential.hpp>

#include "krylov_precision.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <complex>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace
{

using uni20::krylov::DenseHostVector;
using uni20::krylov::DenseHostVectorOps;
using uni20::krylov::KrylovDiagnosticsLevel;
using uni20::krylov::KrylovExponentialParams;
using uni20::krylov::TaylorExponentialParams;

template <class S>
void expect_vector_near(DenseHostVector<S> const& actual, std::vector<S> const& expected,
                        uni20::make_real_t<S> tolerance)
{
  using R = uni20::make_real_t<S>;
  ASSERT_EQ(actual.values.size(), expected.size());
  for (std::size_t i = 0; i < expected.size(); ++i)
    expect_error_at_most(actual.values[i], expected[i], tolerance * std::max(R{1}, uni20::math::abs(expected[i])));
}

UNI20_PRECISION_TEST_FOR(KrylovExponential, HermitianFullSubspaceMatchesDiagonalExponential, KrylovCases::ProjectedReal)
{
  using C = TypeParam;
  using R = typename C::real_type;
  using Scalar = typename C::scalar_type;

  std::vector<Scalar> matrix{Scalar{1}, Scalar{0}, Scalar{0}, Scalar{0}, Scalar{2},
                             Scalar{0}, Scalar{0}, Scalar{0}, Scalar{3}};
  DenseHostVectorOps<Scalar> ops(3, matrix);
  DenseHostVector<Scalar> initial{{Scalar{1}, Scalar{-2}, Scalar{1} / Scalar{2}}};

  KrylovExponentialParams<Scalar> params;
  params.krylov_dimension = 3;
  params.diagnostics = KrylovDiagnosticsLevel::Summary;
  Scalar const time = Scalar{1} / Scalar{4};

  auto result = uni20::krylov::hermitian_krylov_exponential_action<Scalar>(ops, initial, time, params);

  std::vector<Scalar> expected{uni20::math::exp(time * Scalar{1}) * initial.values[0],
                               uni20::math::exp(time * Scalar{2}) * initial.values[1],
                               uni20::math::exp(time * Scalar{3}) * initial.values[2]};
  expect_vector_near(result.action, expected, R{64} * C::epsilon());
  EXPECT_EQ(result.projected_dimension, 3);
  EXPECT_EQ(result.matvec_count, 3);
  ASSERT_TRUE(result.diagnostics.has_value());
  EXPECT_EQ(result.diagnostics->projected_dimension, 3);
  EXPECT_LE(result.diagnostics->basis_max_diag_error, R{128} * C::epsilon());
  EXPECT_LE(result.diagnostics->basis_max_offdiag, R{128} * C::epsilon());
  EXPECT_LE(result.diagnostics->basis_frobenius_error, R{3} * R{128} * C::epsilon());
  EXPECT_GE(result.diagnostics->max_reorthogonalization_passes, 1);
}

UNI20_PRECISION_TEST_FOR(KrylovExponential, HermitianActionPreservesTinyNonzeroInputScale, KrylovCases::ProjectedReal)
{
  using C = TypeParam;
  using R = typename C::real_type;
  using Scalar = typename C::scalar_type;

  std::vector<Scalar> matrix{Scalar{1}, Scalar{0}, Scalar{0}, Scalar{1}};
  DenseHostVectorOps<Scalar> ops(2, matrix);
  DenseHostVector<Scalar> initial{{R{1} / R{1000}, R{-1} / R{500}}};

  KrylovExponentialParams<Scalar> params;
  params.krylov_dimension = 1;
  params.breakdown_tolerance = R{1} / R{100};
  Scalar const time = Scalar{1} / Scalar{4};

  auto result = uni20::krylov::hermitian_krylov_exponential_action<Scalar>(ops, initial, time, params);

  Scalar const factor = uni20::math::exp(time);
  std::vector<Scalar> expected{factor * initial.values[0], factor * initial.values[1]};
  expect_vector_near(result.action, expected, R{64} * C::epsilon());
  EXPECT_EQ(result.projected_dimension, 1);
  EXPECT_EQ(result.matvec_count, 1);
}

UNI20_PRECISION_TEST_FOR(KrylovExponential, HermitianDiagnosticsReportEndpointAndIntegralDefects,
                         KrylovCases::ProjectedReal)
{
  using C = TypeParam;
  using R = typename C::real_type;
  using Scalar = typename C::scalar_type;

  std::vector<Scalar> matrix{Scalar{0}, Scalar{1}, Scalar{0}, Scalar{1}, Scalar{0},
                             Scalar{1}, Scalar{0}, Scalar{1}, Scalar{0}};
  DenseHostVectorOps<Scalar> ops(3, matrix);
  DenseHostVector<Scalar> initial{{Scalar{1}, Scalar{0}, Scalar{0}}};

  KrylovExponentialParams<Scalar> params;
  params.krylov_dimension = 2;
  params.diagnostics = KrylovDiagnosticsLevel::Summary;
  Scalar const time = Scalar{7} / Scalar{10};

  auto result = uni20::krylov::hermitian_krylov_exponential_action<Scalar>(ops, initial, time, params);

  R const endpoint_defect = uni20::math::sinh(time);
  R const defect_integral = uni20::math::cosh(time) - R{1};
  R const tolerance = R{64} * C::epsilon();

  EXPECT_EQ(result.projected_dimension, 2);
  EXPECT_EQ(result.matvec_count, 2);
  expect_error_at_most(result.final_residual_norm, R{1}, tolerance);
  expect_error_at_most(result.endpoint_defect_estimate, endpoint_defect, tolerance);
  expect_error_at_most(result.defect_integral_estimate, defect_integral, tolerance);
  expect_error_at_most(result.error_estimate, defect_integral, tolerance);
  EXPECT_GT(result.endpoint_defect_estimate, result.defect_integral_estimate);

  ASSERT_TRUE(result.diagnostics.has_value());
  expect_error_at_most(result.diagnostics->endpoint_defect_estimate, endpoint_defect, tolerance);
  expect_error_at_most(result.diagnostics->defect_integral_estimate, defect_integral, tolerance);
  expect_error_at_most(result.diagnostics->error_estimate, defect_integral, tolerance);
}

UNI20_PRECISION_TEST_FOR(KrylovExponential, NonsymmetricFullSubspaceMatchesJordanExponential,
                         KrylovCases::ProjectedReal)
{
  using C = TypeParam;
  using R = typename C::real_type;
  using Scalar = typename C::scalar_type;

  Scalar const diagonal = Scalar{3} / Scalar{10};
  Scalar const off_diagonal = Scalar{2};
  std::vector<Scalar> matrix{diagonal, off_diagonal, Scalar{0}, diagonal};
  DenseHostVectorOps<Scalar> ops(2, matrix);
  DenseHostVector<Scalar> initial{{Scalar{2}, Scalar{-1}}};

  KrylovExponentialParams<Scalar> params;
  params.krylov_dimension = 2;
  Scalar const time = Scalar{2} / Scalar{5};

  auto result = uni20::krylov::nonsymmetric_krylov_exponential_action<Scalar>(ops, initial, time, params);

  Scalar const factor = uni20::math::exp(diagonal * time);
  std::vector<Scalar> expected{factor * (initial.values[0] + off_diagonal * time * initial.values[1]),
                               factor * initial.values[1]};
  expect_vector_near(result.action, expected, R{64} * C::epsilon());
  EXPECT_EQ(result.projected_dimension, 2);
  EXPECT_EQ(result.matvec_count, 2);
}

UNI20_PRECISION_TEST_FOR(KrylovExponential, NonsymmetricActionPreservesTinyNonzeroInputScale,
                         KrylovCases::ProjectedReal)
{
  using C = TypeParam;
  using R = typename C::real_type;
  using Scalar = typename C::scalar_type;

  std::vector<Scalar> matrix{Scalar{1}, Scalar{0}, Scalar{0}, Scalar{1}};
  DenseHostVectorOps<Scalar> ops(2, matrix);
  DenseHostVector<Scalar> initial{{R{1} / R{1000}, R{-1} / R{500}}};

  KrylovExponentialParams<Scalar> params;
  params.krylov_dimension = 1;
  params.breakdown_tolerance = R{1} / R{100};
  Scalar const time = Scalar{-1} / Scalar{2};

  auto result = uni20::krylov::nonsymmetric_krylov_exponential_action<Scalar>(ops, initial, time, params);

  Scalar const factor = uni20::math::exp(time);
  std::vector<Scalar> expected{factor * initial.values[0], factor * initial.values[1]};
  expect_vector_near(result.action, expected, R{64} * C::epsilon());
  EXPECT_EQ(result.projected_dimension, 1);
  EXPECT_EQ(result.matvec_count, 1);
}

UNI20_PRECISION_TEST_FOR(KrylovExponential, NonsymmetricFullSubspaceMatchesComplexDiagonalExponential,
                         KrylovCases::ProjectedComplex)
{
  using C = TypeParam;
  using R = typename C::real_type;
  using Scalar = typename C::scalar_type;

  std::vector<Scalar> matrix{Scalar{R{1} / R{10}, R{3} / R{10}}, Scalar{}, Scalar{}, Scalar{},
                             Scalar{R{-1} / R{5}, R{1} / R{2}},  Scalar{}, Scalar{}, Scalar{},
                             Scalar{R{2} / R{5}, R{-1} / R{10}}};
  DenseHostVectorOps<Scalar> ops(3, matrix);
  DenseHostVector<Scalar> initial{{Scalar{R{1}, R{-1} / R{2}}, Scalar{R{-2}, R{1}}, Scalar{R{1} / R{4}, R{3} / R{4}}}};

  KrylovExponentialParams<R> params;
  params.krylov_dimension = 3;
  R const time = R{7} / R{20};

  auto result = uni20::krylov::nonsymmetric_krylov_exponential_action<Scalar>(ops, initial, time, params);

  std::vector<Scalar> expected{uni20::math::exp(time * matrix[0]) * initial.values[0],
                               uni20::math::exp(time * matrix[4]) * initial.values[1],
                               uni20::math::exp(time * matrix[8]) * initial.values[2]};
  expect_vector_near(result.action, expected, R{64} * C::epsilon());
  EXPECT_EQ(result.projected_dimension, 3);
  EXPECT_EQ(result.matvec_count, 3);
}

UNI20_PRECISION_TEST_FOR(KrylovExponential, HermitianActionAcceptsComplexTime, KrylovCases::ProjectedComplex)
{
  using C = TypeParam;
  using R = typename C::real_type;
  using Scalar = typename C::scalar_type;

  std::vector<Scalar> matrix{Scalar{R{1}}, Scalar{}, Scalar{}, Scalar{R{3}}};
  DenseHostVectorOps<Scalar> ops(2, matrix);
  DenseHostVector<Scalar> initial{{Scalar{R{1}, R{1} / R{4}}, Scalar{R{-1} / R{2}, R{3} / R{4}}}};

  KrylovExponentialParams<R> params;
  params.krylov_dimension = 2;
  params.diagnostics = KrylovDiagnosticsLevel::Summary;
  R const time = R{2} / R{5};
  Scalar const imaginary_time{R{}, -time};

  auto result = uni20::krylov::hermitian_krylov_exponential_action<Scalar>(ops, initial, imaginary_time, params);

  std::vector<Scalar> expected{uni20::math::exp(imaginary_time * Scalar{R{1}}) * initial.values[0],
                               uni20::math::exp(imaginary_time * Scalar{R{3}}) * initial.values[1]};
  expect_vector_near(result.action, expected, R{64} * C::epsilon());
  EXPECT_EQ(result.projected_dimension, 2);
  EXPECT_EQ(result.matvec_count, 2);
  ASSERT_TRUE(result.diagnostics.has_value());
  EXPECT_LE(result.diagnostics->basis_max_diag_error, R{128} * C::epsilon());
  EXPECT_LE(result.diagnostics->basis_max_offdiag, R{128} * C::epsilon());
  EXPECT_LE(result.diagnostics->basis_frobenius_error, R{2} * R{128} * C::epsilon());
  EXPECT_GE(result.diagnostics->max_reorthogonalization_passes, 1);
}

UNI20_PRECISION_TEST_FOR(KrylovExponential, HermitianAdaptiveToleranceUsesUnitaryDefectIntegral,
                         KrylovCases::ProjectedComplex)
{
  using C = TypeParam;
  using R = typename C::real_type;
  using Scalar = typename C::scalar_type;

  std::vector<Scalar> matrix{Scalar{},     Scalar{R{1}}, Scalar{},     Scalar{R{1}}, Scalar{},
                             Scalar{R{1}}, Scalar{},     Scalar{R{1}}, Scalar{}};
  DenseHostVectorOps<Scalar> ops(3, matrix);
  DenseHostVector<Scalar> initial{{Scalar{R{1}}, Scalar{}, Scalar{}}};

  KrylovExponentialParams<R> params;
  params.krylov_dimension = 3;
  params.relative_tolerance = R{3} / R{10};
  params.diagnostics = KrylovDiagnosticsLevel::Summary;
  R const time = R{7} / R{10};
  Scalar const imaginary_time{R{}, -time};

  auto result = uni20::krylov::hermitian_krylov_exponential_action<Scalar>(ops, initial, imaginary_time, params);

  R const defect_integral = R{1} - uni20::math::cos(time);
  R const tolerance = R{64} * C::epsilon();
  // The fourth derivative of sin is bounded by one on [0, 0.7].
  R const h = time / R{1024};
  R const integral_tolerance = tolerance + time * h * h * h * h / R{180};

  EXPECT_TRUE(result.converged);
  EXPECT_EQ(result.projected_dimension, 2);
  EXPECT_EQ(result.matvec_count, 2);
  expect_error_at_most(result.target_error, R{3} / R{10}, tolerance);
  expect_error_at_most(result.defect_integral_estimate, defect_integral, integral_tolerance);
  expect_error_at_most(result.error_estimate, defect_integral, integral_tolerance);
  EXPECT_LE(result.error_estimate, result.target_error);

  ASSERT_TRUE(result.diagnostics.has_value());
  EXPECT_TRUE(result.diagnostics->converged);
  expect_error_at_most(result.diagnostics->target_error, R{3} / R{10}, tolerance);
  expect_error_at_most(result.diagnostics->defect_integral_estimate, defect_integral, integral_tolerance);
}

UNI20_PRECISION_TEST_FOR(KrylovExponential, HermitianAdaptiveToleranceCanReportNonconvergence,
                         KrylovCases::ProjectedComplex)
{
  using C = TypeParam;
  using Scalar = typename C::scalar_type;
  using Real = uni20::make_real_t<Scalar>;

  std::vector<Scalar> matrix{Scalar{},        Scalar{Real{1}}, Scalar{},        Scalar{Real{1}}, Scalar{},
                             Scalar{Real{1}}, Scalar{},        Scalar{Real{1}}, Scalar{}};
  DenseHostVectorOps<Scalar> ops(3, matrix);
  DenseHostVector<Scalar> initial{{Scalar{Real{1}}, Scalar{}, Scalar{}}};

  KrylovExponentialParams<Real> params;
  params.krylov_dimension = 2;
  params.relative_tolerance = Real{1} / Real{10};
  params.throw_on_nonconvergence = false;
  params.diagnostics = KrylovDiagnosticsLevel::Summary;
  Real const time = Real{7} / Real{10};
  Scalar const imaginary_time{Real{}, -time};

  auto result = uni20::krylov::hermitian_krylov_exponential_action<Scalar>(ops, initial, imaginary_time, params);

  EXPECT_FALSE(result.converged);
  EXPECT_EQ(result.projected_dimension, 2);
  EXPECT_EQ(result.matvec_count, 2);
  EXPECT_GT(result.error_estimate, result.target_error);

  ASSERT_TRUE(result.diagnostics.has_value());
  EXPECT_FALSE(result.diagnostics->converged);
  EXPECT_GT(result.diagnostics->error_estimate, result.diagnostics->target_error);
}

UNI20_PRECISION_TEST_FOR(KrylovExponential, HermitianAdaptiveToleranceRequiresNonexpansiveModel,
                         KrylovCases::ProjectedReal)
{
  using C = TypeParam;
  using R = typename C::real_type;
  using Scalar = typename C::scalar_type;

  std::vector<Scalar> matrix{Scalar{1}, Scalar{0}, Scalar{0}, Scalar{2}};
  DenseHostVectorOps<Scalar> ops(2, matrix);
  DenseHostVector<Scalar> initial{{Scalar{1}, Scalar{1}}};

  KrylovExponentialParams<Scalar> params;
  params.krylov_dimension = 2;
  params.relative_tolerance = R{256} * C::epsilon();

  EXPECT_THROW(
      (uni20::krylov::hermitian_krylov_exponential_action<Scalar>(ops, initial, Scalar{1} / Scalar{5}, params)),
      std::invalid_argument);
}

UNI20_PRECISION_TEST_FOR(KrylovExponential, NonsymmetricActionAcceptsComplexTime, KrylovCases::ProjectedComplex)
{
  using C = TypeParam;
  using R = typename C::real_type;
  using Scalar = typename C::scalar_type;

  std::vector<Scalar> matrix{Scalar{R{1} / R{10}, R{3} / R{10}}, Scalar{}, Scalar{}, Scalar{R{-1} / R{5}, R{1} / R{2}}};
  DenseHostVectorOps<Scalar> ops(2, matrix);
  DenseHostVector<Scalar> initial{{Scalar{R{1}, R{-1} / R{2}}, Scalar{R{-2}, R{1}}}};

  KrylovExponentialParams<R> params;
  params.krylov_dimension = 2;
  Scalar const time{R{1} / R{5}, R{-7} / R{20}};

  auto result = uni20::krylov::nonsymmetric_krylov_exponential_action<Scalar>(ops, initial, time, params);

  std::vector<Scalar> expected{uni20::math::exp(time * matrix[0]) * initial.values[0],
                               uni20::math::exp(time * matrix[3]) * initial.values[1]};
  expect_vector_near(result.action, expected, R{64} * C::epsilon());
  EXPECT_EQ(result.projected_dimension, 2);
  EXPECT_EQ(result.matvec_count, 2);
}

UNI20_PRECISION_TEST_FOR(KrylovExponential, HermitianZeroVectorReturnsZeroWithoutMatvec, KrylovCases::ProjectedComplex)
{
  using C = TypeParam;
  using R = typename C::real_type;
  using Scalar = typename C::scalar_type;

  std::vector<Scalar> matrix{Scalar{R{1}}, Scalar{}, Scalar{}, Scalar{R{2}}};
  DenseHostVectorOps<Scalar> ops(2, matrix);
  DenseHostVector<Scalar> initial{{Scalar{}, Scalar{}}};

  KrylovExponentialParams<R> params;
  params.krylov_dimension = 2;

  auto result = uni20::krylov::hermitian_krylov_exponential_action<Scalar>(ops, initial, R{1}, params);

  expect_vector_near(result.action, std::vector<Scalar>{Scalar{}, Scalar{}}, R{64} * C::epsilon());
  EXPECT_EQ(result.projected_dimension, 0);
  EXPECT_EQ(result.matvec_count, 0);
  EXPECT_TRUE(result.happy_breakdown);
}

UNI20_PRECISION_TEST_FOR(KrylovExponential, TaylorUsesWorkingPrecisionWithDefaultOptions, KrylovCases::All)
{
  using C = TypeParam;
  using S = typename C::scalar_type;
  auto const one = C::real(1);
  auto const delta = C::gap();
  auto const time = one + delta;
  DenseHostVectorOps<S> ops(1, {C::scalar(1)});
  DenseHostVector<S> initial{{C::scalar(1)}};
  auto result = uni20::krylov::taylor_exponential_action<S>(
      ops, initial, time, one, {.diagnostics = KrylovDiagnosticsLevel::Summary}, C::precision());
  ASSERT_TRUE(result.converged);
  ASSERT_TRUE(result.diagnostics);
  EXPECT_EQ(result.scaling_steps, 3);
  C::expect_precision(result.action.values[0]);
  C::expect_precision(result.estimated_error);
  C::expect_precision(result.diagnostics->tolerance);
  C::expect_precision(result.diagnostics->final_tail_bound);
  expect_error_at_most(result.action.values[0], C::scalar(uni20::math::exp(time), C::real(0)),
                       C::real(128) * C::epsilon());
  EXPECT_THROW(
      (uni20::krylov::taylor_exponential_action<S>(ops, initial, time, one, {.max_scaling_steps = 2}, C::precision())),
      std::runtime_error);
  if constexpr (C::runtime)
  {
    EXPECT_THROW((uni20::krylov::taylor_exponential_action<S>(ops, initial, time, one, {}, uni20::Precision::exact())),
                 std::logic_error);
  }
  else
  {
    auto native = uni20::krylov::taylor_exponential_action<S>(ops, initial, time, one);
    expect_equal(native.action.values[0], result.action.values[0]);
    EXPECT_THROW((uni20::krylov::taylor_exponential_action<S>(ops, initial, time, one, {}, uni20::Precision::bits(17))),
                 std::invalid_argument);
  }
}

#if UNI20_HAS_MPREAL
TEST(KrylovExponential, TaylorAcceptsLowerPrecisionLimits)
{
  using uni20::mpreal;
  auto const work = uni20::Precision::bits(256);
  auto const limits = uni20::Precision::bits(53);
  mpreal const one(1, work);
  DenseHostVectorOps<mpreal> ops(1, {one});
  DenseHostVector<mpreal> initial{{one}};
  TaylorExponentialParams<mpreal> params{.tolerance = mpreal("1e-60", limits),
                                         .step_norm_limit = mpreal("0.4", limits),
                                         .diagnostics = KrylovDiagnosticsLevel::Summary};

  auto result = uni20::krylov::taylor_exponential_action<mpreal>(ops, initial, one, one, params, work);
  ASSERT_TRUE(result.converged);
  ASSERT_TRUE(result.diagnostics);
  EXPECT_EQ(result.scaling_steps, 3);
  EXPECT_EQ(result.diagnostics->tolerance.precision(), work);
  EXPECT_EQ(result.diagnostics->tolerance, params.tolerance);
  EXPECT_EQ(result.action.values[0].precision(), work);
  expect_error_at_most(result.action.values[0], uni20::math::exp(one), result.diagnostics->tolerance);
}
#endif

UNI20_PRECISION_TEST_FOR(KrylovExponential, TaylorChecksScalingLimitAsAnInteger, KrylovCases::Real)
{
  using C = TypeParam;
  using R = typename C::real_type;
  DenseHostVectorOps<R> ops(1, {C::real(1)});
  DenseHostVector<R> zero{{C::real(0)}};
  // A zero vector stops after step selection even if the limit check fails.
  TaylorExponentialParams<R> params{.step_norm_limit = C::real(1)};
  auto run = [&](R const& time) {
    return uni20::krylov::taylor_exponential_action<R>(ops, zero, time, C::real(1), params, C::precision());
  };
  // This limit rounds up to the requested count in binary32.
  params.max_scaling_steps = (1 << uni20::numeric_limits<float>::digits()) + 3;
  EXPECT_THROW(run(C::real(params.max_scaling_steps + 1)), std::runtime_error);
  params.max_scaling_steps = uni20::numeric_limits<int>::max();
  EXPECT_THROW(run(C::power_of_two(uni20::numeric_limits<int>::digits())), std::overflow_error);
}

UNI20_PRECISION_TEST_FOR(KrylovExponential, TaylorActionMatchesDiagonalExponential, KrylovCases::Real)
{
  using C = TypeParam;
  using Scalar = typename C::scalar_type;

  std::vector<Scalar> matrix{C::scalar(1), C::scalar(0), C::scalar(0), C::scalar(0), C::scalar(2),
                             C::scalar(0), C::scalar(0), C::scalar(0), C::scalar(3)};
  DenseHostVectorOps<Scalar> ops(3, matrix);
  DenseHostVector<Scalar> initial{{C::scalar(1), C::scalar(-2), C::scalar(1) / C::scalar(2)}};

  TaylorExponentialParams<Scalar> params;
  params.tolerance = C::real(64) * C::epsilon();
  params.step_norm_limit = C::scalar(1) / C::scalar(4);
  params.diagnostics = KrylovDiagnosticsLevel::Summary;
  Scalar const time = C::scalar(1) / C::scalar(4);

  auto result =
      uni20::krylov::taylor_exponential_action<Scalar>(ops, initial, time, C::scalar(3), params, C::precision());

  std::vector<Scalar> expected{uni20::math::exp(time * C::scalar(1)) * initial.values[0],
                               uni20::math::exp(time * C::scalar(2)) * initial.values[1],
                               uni20::math::exp(time * C::scalar(3)) * initial.values[2]};
  expect_vector_near(result.action, expected, C::real(5) * params.tolerance);
  EXPECT_TRUE(result.converged);
  EXPECT_GT(result.scaling_steps, 1);
  EXPECT_GT(result.matvec_count, 0);
  ASSERT_TRUE(result.diagnostics.has_value());
  EXPECT_EQ(result.diagnostics->scaling_steps, result.scaling_steps);
  EXPECT_EQ(result.diagnostics->matvec_count, result.matvec_count);
}

UNI20_PRECISION_TEST_FOR(KrylovExponential, TaylorActionMatchesJordanExponential, KrylovCases::Real)
{
  using C = TypeParam;
  using Scalar = typename C::scalar_type;

  Scalar const diagonal = C::scalar(3) / C::scalar(10);
  Scalar const off_diagonal = C::scalar(2);
  std::vector<Scalar> matrix{diagonal, off_diagonal, C::scalar(0), diagonal};
  DenseHostVectorOps<Scalar> ops(2, matrix);
  DenseHostVector<Scalar> initial{{C::scalar(2), C::scalar(-1)}};

  TaylorExponentialParams<Scalar> params;
  params.tolerance = C::real(64) * C::epsilon();
  Scalar const time = C::scalar(2) / C::scalar(5);

  auto result =
      uni20::krylov::taylor_exponential_action<Scalar>(ops, initial, time, C::scalar(3), params, C::precision());

  Scalar const factor = uni20::math::exp(diagonal * time);
  std::vector<Scalar> expected{factor * (initial.values[0] + off_diagonal * time * initial.values[1]),
                               factor * initial.values[1]};
  expect_vector_near(result.action, expected, C::real(5) * params.tolerance);
  EXPECT_TRUE(result.converged);
}

UNI20_PRECISION_TEST_FOR(KrylovExponential, TaylorActionAcceptsComplexTime, KrylovCases::Complex)
{
  using C = TypeParam;
  using R = typename C::real_type;
  using Scalar = typename C::scalar_type;

  std::vector<Scalar> matrix{C::scalar(1), C::scalar(0), C::scalar(0), C::scalar(3)};
  DenseHostVectorOps<Scalar> ops(2, matrix);
  DenseHostVector<Scalar> initial{
      {C::scalar(C::real(1), C::real(1) / C::real(4)), C::scalar(C::real(-1) / C::real(2), C::real(3) / C::real(4))}};

  TaylorExponentialParams<R> params;
  params.tolerance = C::real(64) * C::epsilon();
  R const time = C::real(2) / C::real(5);
  Scalar const imaginary_time{C::real(0), -time};

  auto result = uni20::krylov::taylor_exponential_action<Scalar>(ops, initial, imaginary_time, C::real(3), params,
                                                                 C::precision());

  std::vector<Scalar> expected{uni20::math::exp(imaginary_time * C::scalar(1)) * initial.values[0],
                               uni20::math::exp(imaginary_time * C::scalar(3)) * initial.values[1]};
  expect_vector_near(result.action, expected, C::real(5) * params.tolerance);
  EXPECT_TRUE(result.converged);
}

UNI20_PRECISION_TEST_FOR(KrylovExponential, TaylorZeroVectorReturnsZeroWithoutMatvec, KrylovCases::Complex)
{
  using C = TypeParam;
  using R = typename C::real_type;
  using Scalar = typename C::scalar_type;

  std::vector<Scalar> matrix{C::scalar(1), C::scalar(0), C::scalar(0), C::scalar(2)};
  DenseHostVectorOps<Scalar> ops(2, matrix);
  DenseHostVector<Scalar> initial{{C::scalar(0), C::scalar(0)}};

  TaylorExponentialParams<R> params;
  params.diagnostics = KrylovDiagnosticsLevel::Summary;

  auto result =
      uni20::krylov::taylor_exponential_action<Scalar>(ops, initial, C::real(1), C::real(2), params, C::precision());

  expect_vector_near(result.action, std::vector<Scalar>{C::scalar(0), C::scalar(0)}, C::real(64) * C::epsilon());
  EXPECT_TRUE(result.converged);
  EXPECT_EQ(result.matvec_count, 0);
  ASSERT_TRUE(result.diagnostics.has_value());
  EXPECT_EQ(result.diagnostics->matvec_count, 0);
  C::expect_precision(result.estimated_error);
  C::expect_precision(result.diagnostics->final_tail_bound);
  C::expect_precision(result.diagnostics->final_term_norm);
}

UNI20_PRECISION_TEST_FOR(KrylovExponentialTaylorAction, ThrowsWhenTaylorDegreeCannotMeetTolerance, KrylovCases::Real)
{
  using C = TypeParam;
  using Scalar = typename C::scalar_type;

  std::vector<Scalar> matrix{C::scalar(2)};
  DenseHostVectorOps<Scalar> ops(1, matrix);
  DenseHostVector<Scalar> initial{{C::scalar(1)}};

  TaylorExponentialParams<Scalar> params;
  params.tolerance = C::real(32) * C::epsilon();
  params.step_norm_limit = C::scalar(10);
  params.max_taylor_degree = 1;

  EXPECT_THROW((uni20::krylov::taylor_exponential_action<Scalar>(ops, initial, C::scalar(1), C::scalar(2), params,
                                                                 C::precision())),
               std::runtime_error);
}

UNI20_PRECISION_TEST_FOR(KrylovExponentialTaylorAction, NonThrowingNonconvergenceReportsInfiniteError,
                         KrylovCases::Real)
{
  using C = TypeParam;
  using Scalar = typename C::scalar_type;

  std::vector<Scalar> matrix{C::scalar(2)};
  DenseHostVectorOps<Scalar> ops(1, matrix);
  DenseHostVector<Scalar> initial{{C::scalar(1)}};

  TaylorExponentialParams<Scalar> params;
  params.tolerance = C::real(32) * C::epsilon();
  params.step_norm_limit = C::scalar(10);
  params.max_taylor_degree = 1;
  params.throw_on_nonconvergence = false;
  params.diagnostics = KrylovDiagnosticsLevel::Summary;

  auto result = uni20::krylov::taylor_exponential_action<Scalar>(ops, initial, C::scalar(1), C::scalar(2), params,
                                                                 C::precision());

  EXPECT_FALSE(result.converged);
  EXPECT_TRUE(uni20::math::isinf(result.estimated_error));
  ASSERT_TRUE(result.diagnostics.has_value());
  EXPECT_FALSE(result.diagnostics->converged);
  EXPECT_TRUE(uni20::math::isinf(result.diagnostics->estimated_error));
  C::expect_precision(result.estimated_error);
  C::expect_precision(result.diagnostics->estimated_error);
}

UNI20_PRECISION_TEST_FOR(KrylovExponential, AdaptiveBreakdownStillChecksTheTarget, KrylovCases::ProjectedComplex)
{
  using C = TypeParam;
  using S = typename C::scalar_type;
  using R = typename C::real_type;
  R const h = C::epsilon() / R{10};
  S const time{R{}, R{1} / h};
  DenseHostVectorOps<S> ops(2, {S{}, S{h}, S{h}, S{}});
  DenseHostVector<S> start{{S{1}, S{0}}};
  KrylovExponentialParams<R> params{.krylov_dimension = 1,
                                    .relative_tolerance = R{100} * C::epsilon(),
                                    .throw_on_nonconvergence = false,
                                    .diagnostics = KrylovDiagnosticsLevel::Summary};
  auto run = [&] { return uni20::krylov::hermitian_krylov_exponential_action<S>(ops, start, time, params); };
  auto stopped = run();
  EXPECT_TRUE(stopped.happy_breakdown);
  EXPECT_FALSE(stopped.converged);
  EXPECT_GT(stopped.error_estimate, stopped.target_error);
  ASSERT_TRUE(stopped.diagnostics);
  EXPECT_FALSE(stopped.diagnostics->converged);
  params.throw_on_nonconvergence = true;
  EXPECT_THROW(run(), std::runtime_error);

  params.krylov_dimension = 2;
  auto result = run();
  ASSERT_TRUE(result.converged);
  EXPECT_EQ(result.matvec_count, 2);
  EXPECT_LE(result.error_estimate, result.target_error);
  expect_error_at_most(result.action.values[1], S{R{}, uni20::math::sin(R{1})}, result.target_error);
}

UNI20_PRECISION_TEST_FOR(KrylovExponential, RejectsAliasedDefectSamples, KrylovCases::ProjectedComplex)
{
  using C = TypeParam;
  using S = typename C::scalar_type;
  using R = typename C::real_type;
  // At dimension two the defect contains |sin(1024 pi theta)|, zero at every panel endpoint.
  R const w = R{1024} * uni20::pi<R>;
  DenseHostVectorOps<S> ops(3, {S{}, S{w}, S{}, S{w}, S{}, S{1}, S{}, S{1}, S{}});
  DenseHostVector<S> start{{S{1}, S{}, S{}}};
  KrylovExponentialParams<R> params{
      .krylov_dimension = 2, .relative_tolerance = R{32} * C::epsilon(), .throw_on_nonconvergence = false};
  auto run = [&] { return uni20::krylov::hermitian_krylov_exponential_action<S>(ops, start, S{0, 1}, params); };
  auto capped = run();
  EXPECT_FALSE(capped.converged);
  // Eight panels per half-wave resolve the aliases. The integral is
  // 2/pi and Simpson's error on each normalized half-wave is at most (pi/8)^4 / 180.
  R const h = uni20::pi<R> / R{8};
  expect_error_at_most(capped.defect_integral_estimate, R{2} / uni20::pi<R>,
                       h * h * h * h / R{180} + R{1024} * C::epsilon());
  // The coarse samples easily pass 3/8. The resolved integral lies
  // between 3/8 and 3/4, so confirmation must also use the safety factor.
  params.krylov_dimension = 3;
  params.relative_tolerance = R{3} / R{4};
  params.estimate_safety_factor = R{2};
  auto full = run();
  ASSERT_EQ(full.matvec_count, 3);
  ASSERT_TRUE(full.converged);
  EXPECT_EQ(full.error_estimate, R{});
  R const z = uni20::math::sqrt(w * w + R{1});
  // The dense exponential and the analytic phase both see errors of order w * epsilon.
  expect_error_at_most(full.action.values[1], S{R{}, w / z * uni20::math::sin(z)}, R{16} * w * C::epsilon());
}

UNI20_PRECISION_TEST_FOR(KrylovExponential, RealAndComplexTimeBeyondGridResolution, KrylovCases::ProjectedReal)
{
  using C = TypeParam;
  using R = typename C::real_type;
  // In fixed-dimension mode the projected exponential may grow. For
  // either sign of time the scaled projection has eigenvalues -2049 and 1.
  for (R const sign : {R{1}, R{-1}})
  {
    R const a = -sign * R{1024};
    DenseHostVectorOps<R> ops(3, {a, R{1025}, R{}, R{1025}, a, R{1}, R{}, R{1}, R{}});
    DenseHostVector<R> start{{R{2}, R{}, R{}}};
    KrylovExponentialParams<R> params{.krylov_dimension = 2};
    auto result = uni20::krylov::hermitian_krylov_exponential_action<R>(ops, start, sign, params);
    R const expected = uni20::math::expm1(R{1}) + uni20::math::expm1(-R{2049}) / R{2049};
    expect_error_at_most(result.defect_integral_estimate, expected, R{8192} * C::epsilon());

    // The phase span exceeds even the maximum refined grid.
    uni20::DenseMatrix<R> projected(2, 2);
    projected[0, 0] = projected[1, 1] = a;
    projected[0, 1] = projected[1, 0] = R{1025};
    uni20::complex<R> const time{sign, R{64}};
    R const estimate = uni20::krylov::detail::hermitian_projected_defect_integral_estimate(projected, R{2}, R{1}, time);
    expect_error_at_most(estimate, R{2} * uni20::math::abs(time) * uni20::math::exp(R{1}),
                         R{8192} * uni20::math::abs(time) * C::epsilon());
  }
}

UNI20_PRECISION_TEST_FOR(KrylovExponential, RealDefectIntegralMatchesFineGrid, KrylovCases::ProjectedReal)
{
  using C = TypeParam;
  using R = typename C::real_type;
  using uni20::krylov::detail::hermitian_projected_defect_integral_estimate;
  uni20::DenseMatrix<R> zero(1, 1);
  // phi_1(0) = 1. Both endpoint components contribute to the rounding allowance.
  expect_equal(hermitian_projected_defect_integral_estimate(zero, R{1}, R{1}, R{1}), R{1} + R{2} * C::epsilon());

  uni20::DenseMatrix<R> pair(2, 2);
  pair[0, 0] = pair[0, 1] = pair[1, 0] = pair[1, 1] = R{1};
  uni20::DenseMatrix<R> triple(3, 3);
  triple[0, 1] = triple[1, 0] = R{3};
  triple[1, 2] = triple[2, 1] = -R{4};
  for (R const sign : {R{-1}, R{1}})
  {
    // Integrate the analytic corner entries independently of the projected eigensolver.
    auto check = [&](auto const& projected, auto corner, R fourth_derivative_bound) {
      constexpr int panels = 4096;
      R const h = R{1} / R{panels};
      R sum = uni20::math::abs(corner(sign));
      for (int i = 1; i < panels; ++i)
        sum += (i % 2 ? R{4} : R{2}) * uni20::math::abs(corner(sign * static_cast<R>(i) * h));
      R const reference = h * sum / R{3};
      R const quadrature_error = h * h * h * h * fourth_derivative_bound / R{180};
      R const estimate = hermitian_projected_defect_integral_estimate(projected, R{1}, R{1}, uni20::complex<R>{sign});
      expect_error_at_most(estimate, reference, quadrature_error + R{64} * C::epsilon() * reference);
    };
    check(pair, [](R s) { return uni20::math::expm1(R{2} * s) / R{2}; }, R{8} * uni20::math::exp(R{2}));
    check(
        triple, [](R s) { return -R{12} / R{25} * (uni20::math::cosh(R{5} * s) - R{1}); },
        R{300} * uni20::math::cosh(R{5}));
  }
}

template <class C> void check_heat_flow(typename C::scalar_type time)
{
  using S = typename C::scalar_type;
  using R = typename C::real_type;
  // A pulse at the first site of the open chain generates the coordinate
  // basis. Even the smallest projection here has 260 * lambda_max > 1024.
  constexpr int n = 80;
  std::vector<S> matrix(n * n);
  for (int i = 0; i < n; ++i)
  {
    matrix[i * n + i] = R{2};
    if (i > 0) matrix[i * n + i - 1] = matrix[(i - 1) * n + i] = -R{1};
  }
  DenseHostVectorOps<S> ops(n, std::move(matrix));
  DenseHostVector<S> start{std::vector<S>(n)};
  start.values[0] = R{1};
  KrylovExponentialParams<R> params{.krylov_dimension = 72,
                                    .minimum_krylov_dimension = 64,
                                    .relative_tolerance = R{1} / R{1000},
                                    .assume_nonexpansive = true,
                                    .throw_on_nonconvergence = false};
  auto result = uni20::krylov::hermitian_krylov_exponential_action<S>(ops, start, time, params);
  ASSERT_TRUE(result.converged);
  EXPECT_LT(result.matvec_count, params.krylov_dimension);
  EXPECT_GT(result.initial_norm * result.final_residual_norm * uni20::math::abs(time), result.target_error);
  EXPECT_GT(result.error_estimate, R{});
  EXPECT_LE(result.error_estimate, result.target_error);

  // Independent discrete sine expansion of exp(time * L) e_1.
  auto error = result.action;
  for (int k = 1; k <= n; ++k)
  {
    R const angle = uni20::pi<R> * static_cast<R>(k) / R{n + 1};
    R const lambda = R{2} * (R{1} - uni20::math::cos(angle));
    S const weight = R{2} / R{n + 1} * uni20::math::sin(angle) * uni20::math::exp(time * lambda);
    for (int i = 1; i <= n; ++i)
      error.values[i - 1] -= weight * uni20::math::sin(static_cast<R>(i) * angle);
  }
  expect_error_at_most(ops.norm(error), R{}, result.target_error);
}

UNI20_PRECISION_TEST_FOR(KrylovExponential, LongHeatFlowConvergesBeforeFullDimension, KrylovCases::ProjectedReal)
{
  using R = typename TypeParam::real_type;
  check_heat_flow<TypeParam>(-R{260});
}

UNI20_PRECISION_TEST_FOR(KrylovExponential, MixedDecayConvergesBeyondCoarseGrid, KrylovCases::ProjectedComplex)
{
  check_heat_flow<TypeParam>({-260, -1});
}

UNI20_PRECISION_TEST_FOR(KrylovExponential, UnitaryActionConvergesBeyondCoarseGrid, KrylovCases::ProjectedComplex)
{
  using C = TypeParam;
  using S = typename C::scalar_type;
  using R = typename C::real_type;
  // The two dominant modes span 1040 radians. Small interior modes leave
  // a remainder whose norm bound alone exceeds the target at dimension two.
  constexpr int n = 65;
  S const time{0, -260};
  std::vector<S> matrix(n * n);
  DenseHostVector<S> start{std::vector<S>(n, S{C::power_of_two(-20)})};
  start.values.front() = start.values.back() = S{1};
  auto exact = start;
  for (int i = 0; i < n; ++i)
  {
    R const lambda = static_cast<R>(i - 32) / R{16};
    matrix[i * n + i] = S{lambda};
    exact.values[i] *= uni20::math::exp(time * lambda);
  }
  DenseHostVectorOps<S> ops(n, std::move(matrix));
  KrylovExponentialParams<R> params{
      .krylov_dimension = 4, .relative_tolerance = R{1} / R{600}, .throw_on_nonconvergence = false};
  auto result = uni20::krylov::hermitian_krylov_exponential_action<S>(ops, start, time, params);
  ASSERT_TRUE(result.converged);
  EXPECT_EQ(result.matvec_count, 2);
  params.krylov_dimension = 2;
  params.relative_tolerance = R{};
  auto fixed = uni20::krylov::hermitian_krylov_exponential_action<S>(ops, start, time, params);
  expect_error_at_most(result.error_estimate, fixed.error_estimate, R{32} * C::epsilon() * result.target_error);
  EXPECT_GT(result.initial_norm * result.final_residual_norm * uni20::math::abs(time), result.target_error);
  EXPECT_LE(result.error_estimate, result.target_error);
  ops.axpy(result.action, S{-1}, exact);
  expect_error_at_most(ops.norm(result.action), R{}, result.target_error);
}

template <class C> void check_long_time_action(typename C::scalar_type time, typename C::real_type shift)
{
  using S = typename C::scalar_type;
  using R = typename C::real_type;
  // Three dominant eigenvectors and a fourth at roundoff leave a small,
  // reproducible nonzero remainder even after reorthogonalization.
  std::vector<R> const eigenvalues{shift - R{1}, shift, shift + R{1}, shift + R{1} / R{2}};
  std::vector<S> matrix(16);
  for (std::size_t i = 0; i < 4; ++i)
    matrix[5 * i] = S{eigenvalues[i]};
  DenseHostVectorOps<S> ops(4, std::move(matrix));
  DenseHostVector<S> start{{S{1}, S{2}, S{1}, S{C::epsilon()}}};
  R const duration = uni20::math::abs(time);
  KrylovExponentialParams<R> params{.krylov_dimension = 4,
                                    .relative_tolerance = R{16} * duration * C::epsilon(),
                                    .assume_nonexpansive = !C::is_complex};
  auto result = uni20::krylov::hermitian_krylov_exponential_action<S>(ops, start, time, params);
  ASSERT_TRUE(result.converged);
  ASSERT_EQ(result.matvec_count, 3);
  EXPECT_GT(result.final_residual_norm, R{});
  R const bound = result.initial_norm * result.final_residual_norm * duration;
  // The first three components give spectral weights 1/6, 4/6, 1/6.
  R expected{};
  R tolerance = params.relative_tolerance * bound;
  if constexpr (C::is_complex)
  {
    // The corner has modulus sqrt(2)/3 times (1 - cos(s)).
    R const h = duration / R{4096};
    expected = bound * uni20::math::sqrt(R{2}) / R{3} * (R{1} - uni20::math::sin(duration) / duration);
    tolerance += bound * h * h * h * h / R{180};
  }
  else
  {
    // The projected corner is sqrt(2)/6 times (1 - exp(-s))^2.
    R const integral = duration + R{2} * uni20::math::expm1(-duration) - uni20::math::expm1(-R{2} * duration) / R{2};
    expected = result.initial_norm * result.final_residual_norm * uni20::math::sqrt(R{2}) / R{6} * integral;
  }
  expect_error_at_most(result.error_estimate, expected, tolerance);
  EXPECT_LE(result.error_estimate, result.target_error);

  auto error = result.action;
  for (std::size_t i = 0; i < 4; ++i)
    error.values[i] -= start.values[i] * uni20::math::exp(time * eigenvalues[i]);
  expect_error_at_most(ops.norm(error), R{}, result.target_error);
}

UNI20_PRECISION_TEST_FOR(KrylovExponential, LongUnitaryTimeStopsAfterThreeDirections, KrylovCases::ProjectedComplex)
{
  using R = typename TypeParam::real_type;
  check_long_time_action<TypeParam>({R{}, -R{2000}}, R{});
}

UNI20_PRECISION_TEST_FOR(KrylovExponential, LongDecayStopsAfterThreeDirections, KrylovCases::ProjectedReal)
{
  using R = typename TypeParam::real_type;
  check_long_time_action<TypeParam>(-R{520}, R{1});
}

UNI20_PRECISION_TEST_FOR(KrylovExponential, SmallRealTimeRequiresExplicitNonexpansiveness, KrylovCases::ProjectedReal)
{
  using C = TypeParam;
  using R = typename C::real_type;
  R const t = C::epsilon() / R{2};
  R const a = R{1} / t;
  DenseHostVectorOps<R> ops(1, {a});
  DenseHostVector<R> start{{R{1}}};
  KrylovExponentialParams<R> params{.relative_tolerance = R{64} * C::epsilon()};
  auto run = [&](R time) { return uni20::krylov::hermitian_krylov_exponential_action<R>(ops, start, time, params); };
  EXPECT_THROW(run(t), std::invalid_argument);
  EXPECT_THROW(run(-t), std::invalid_argument);
  EXPECT_TRUE(run(R{}).converged);
  params.assume_nonexpansive = true;
  auto result = run(-t);
  ASSERT_TRUE(result.converged);
  expect_error_at_most(result.action.values[0], uni20::math::exp(R{-1}), params.relative_tolerance);
}

UNI20_PRECISION_TEST_FOR(KrylovExponential, TaylorAccountsForRoundoffOnGrowingActions, KrylovCases::All)
{
  using C = TypeParam;
  using S = typename C::scalar_type;
  using R = typename C::real_type;
  DenseHostVectorOps<S> ops(1, {C::scalar(1)});
  DenseHostVector<S> start{{C::scalar(1)}};
  TaylorExponentialParams<R> params{.tolerance = C::real(100) * C::epsilon(),
                                    .throw_on_nonconvergence = false,
                                    .diagnostics = KrylovDiagnosticsLevel::Summary};
  auto run = [&] {
    return uni20::krylov::taylor_exponential_action<S>(ops, start, C::real(10), C::real(1), params, C::precision());
  };
  auto limited = run();
  ASSERT_TRUE(limited.diagnostics);
  EXPECT_FALSE(limited.converged);
  EXPECT_FALSE(limited.diagnostics->converged);
  EXPECT_GT(limited.estimated_error, params.tolerance);
  EXPECT_EQ(limited.diagnostics->tolerance, params.tolerance);
  params.throw_on_nonconvergence = true;
  EXPECT_THROW(run(), std::runtime_error);

  params.tolerance = C::real(0);
  auto result = run();
  ASSERT_TRUE(result.converged);
  ASSERT_TRUE(result.diagnostics);
  R const roundoff = C::epsilon() * static_cast<R>(result.scaling_steps) * uni20::math::abs(result.action.values[0]);
  EXPECT_EQ(result.diagnostics->tolerance, C::real(100) * C::epsilon() + roundoff);
  EXPECT_GE(result.estimated_error, roundoff);
  EXPECT_LE(result.estimated_error, result.diagnostics->tolerance);
  expect_error_at_most(result.action.values[0], C::scalar(uni20::math::exp(C::real(10)), C::real(0)),
                       C::real(4) * roundoff);
}

UNI20_PRECISION_TEST_FOR(KrylovExponential, TaylorBudgetsAmplifiedTails, KrylovCases::All)
{
  using C = TypeParam;
  using S = typename C::scalar_type;
  using R = typename C::real_type;
  DenseHostVectorOps<S> ops(1, {C::scalar(20)});
  R const tiny = C::power_of_two(-33);
  DenseHostVector<S> start{{C::scalar(tiny, C::real(0))}};
  TaylorExponentialParams<R> params{.tolerance = C::real(256) * C::epsilon(),
                                    .diagnostics = KrylovDiagnosticsLevel::Summary};
  auto run = [&] {
    return uni20::krylov::taylor_exponential_action<S>(ops, start, C::real(1), C::real(20), params, C::precision());
  };
  auto result = run();
  ASSERT_TRUE(result.converged);
  ASSERT_TRUE(result.diagnostics);
  EXPECT_GT(result.scaling_steps, 1);
  EXPECT_LE(result.estimated_error, params.tolerance);
  EXPECT_LE(result.diagnostics->estimated_error, params.tolerance);
  expect_error_at_most(result.action.values[0], C::scalar(tiny * uni20::math::exp(C::real(20)), C::real(0)),
                       params.tolerance);

  params.max_taylor_degree = result.max_degree_used - 1;
  params.throw_on_nonconvergence = false;
  auto limited = run();
  ASSERT_TRUE(limited.diagnostics);
  EXPECT_FALSE(limited.converged);
  EXPECT_FALSE(limited.diagnostics->converged);
  EXPECT_GT(limited.estimated_error, params.tolerance);
  params.throw_on_nonconvergence = true;
  EXPECT_THROW(run(), std::runtime_error);
}

} // namespace
