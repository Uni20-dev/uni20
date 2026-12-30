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

UNI20_PRECISION_TEST_FOR(KrylovExponential, HermitianFullSubspaceMatchesDiagonalExponential,
                         KrylovCases::ExponentialReal)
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

UNI20_PRECISION_TEST_FOR(KrylovExponential, HermitianActionPreservesTinyNonzeroInputScale, KrylovCases::ExponentialReal)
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
                         KrylovCases::ExponentialReal)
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
  // Composite Simpson on [0, 0.7]. Both fourth derivatives are bounded by one.
  R const h = time / R{1024};
  R const integral_tolerance = tolerance + time * h * h * h * h / R{180};

  EXPECT_EQ(result.projected_dimension, 2);
  EXPECT_EQ(result.matvec_count, 2);
  expect_error_at_most(result.final_residual_norm, R{1}, tolerance);
  expect_error_at_most(result.endpoint_defect_estimate, endpoint_defect, tolerance);
  expect_error_at_most(result.defect_integral_estimate, defect_integral, integral_tolerance);
  expect_error_at_most(result.error_estimate, defect_integral, integral_tolerance);
  EXPECT_GT(result.endpoint_defect_estimate, result.defect_integral_estimate);

  ASSERT_TRUE(result.diagnostics.has_value());
  expect_error_at_most(result.diagnostics->endpoint_defect_estimate, endpoint_defect, tolerance);
  expect_error_at_most(result.diagnostics->defect_integral_estimate, defect_integral, integral_tolerance);
  expect_error_at_most(result.diagnostics->error_estimate, defect_integral, integral_tolerance);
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
                         KrylovCases::ExponentialReal)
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
                         KrylovCases::ExponentialComplex)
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

UNI20_PRECISION_TEST_FOR(KrylovExponential, HermitianActionAcceptsComplexTime, KrylovCases::ExponentialComplex)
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
  // Composite Simpson on [0, 0.7]. Both fourth derivatives are bounded by one.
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

UNI20_PRECISION_TEST_FOR(KrylovExponential, NonsymmetricActionAcceptsComplexTime, KrylovCases::ExponentialComplex)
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

UNI20_PRECISION_TEST_FOR(KrylovExponential, TaylorActionMatchesDiagonalExponential, KrylovCases::FixedReal)
{
  using C = TypeParam;
  using R = typename C::real_type;
  using Scalar = typename C::scalar_type;

  std::vector<Scalar> matrix{Scalar{1}, Scalar{0}, Scalar{0}, Scalar{0}, Scalar{2},
                             Scalar{0}, Scalar{0}, Scalar{0}, Scalar{3}};
  DenseHostVectorOps<Scalar> ops(3, matrix);
  DenseHostVector<Scalar> initial{{Scalar{1}, Scalar{-2}, Scalar{1} / Scalar{2}}};

  TaylorExponentialParams<Scalar> params;
  params.tolerance = static_cast<Scalar>(R{64} * C::epsilon());
  params.step_norm_limit = Scalar{1} / Scalar{4};
  params.diagnostics = KrylovDiagnosticsLevel::Summary;
  Scalar const time = Scalar{1} / Scalar{4};

  auto result = uni20::krylov::taylor_exponential_action<Scalar>(ops, initial, time, Scalar{3}, params);

  std::vector<Scalar> expected{uni20::math::exp(time * Scalar{1}) * initial.values[0],
                               uni20::math::exp(time * Scalar{2}) * initial.values[1],
                               uni20::math::exp(time * Scalar{3}) * initial.values[2]};
  expect_vector_near(result.action, expected, R{5} * R{64} * C::epsilon());
  EXPECT_TRUE(result.converged);
  EXPECT_GT(result.scaling_steps, 1);
  EXPECT_GT(result.matvec_count, 0);
  ASSERT_TRUE(result.diagnostics.has_value());
  EXPECT_EQ(result.diagnostics->scaling_steps, result.scaling_steps);
  EXPECT_EQ(result.diagnostics->matvec_count, result.matvec_count);
}

UNI20_PRECISION_TEST_FOR(KrylovExponential, TaylorActionMatchesJordanExponential, KrylovCases::FixedReal)
{
  using C = TypeParam;
  using R = typename C::real_type;
  using Scalar = typename C::scalar_type;

  Scalar const diagonal = Scalar{3} / Scalar{10};
  Scalar const off_diagonal = Scalar{2};
  std::vector<Scalar> matrix{diagonal, off_diagonal, Scalar{0}, diagonal};
  DenseHostVectorOps<Scalar> ops(2, matrix);
  DenseHostVector<Scalar> initial{{Scalar{2}, Scalar{-1}}};

  TaylorExponentialParams<Scalar> params;
  params.tolerance = static_cast<Scalar>(R{64} * C::epsilon());
  Scalar const time = Scalar{2} / Scalar{5};

  auto result = uni20::krylov::taylor_exponential_action<Scalar>(ops, initial, time, Scalar{3}, params);

  Scalar const factor = uni20::math::exp(diagonal * time);
  std::vector<Scalar> expected{factor * (initial.values[0] + off_diagonal * time * initial.values[1]),
                               factor * initial.values[1]};
  expect_vector_near(result.action, expected, R{5} * R{64} * C::epsilon());
  EXPECT_TRUE(result.converged);
}

UNI20_PRECISION_TEST_FOR(KrylovExponential, TaylorActionAcceptsComplexTime, KrylovCases::FixedComplex)
{
  using C = TypeParam;
  using R = typename C::real_type;
  using Scalar = typename C::scalar_type;

  std::vector<Scalar> matrix{Scalar{R{1}}, Scalar{}, Scalar{}, Scalar{R{3}}};
  DenseHostVectorOps<Scalar> ops(2, matrix);
  DenseHostVector<Scalar> initial{{Scalar{R{1}, R{1} / R{4}}, Scalar{R{-1} / R{2}, R{3} / R{4}}}};

  TaylorExponentialParams<R> params;
  params.tolerance = static_cast<R>(R{64} * C::epsilon());
  R const time = R{2} / R{5};
  Scalar const imaginary_time{R{}, -time};

  auto result = uni20::krylov::taylor_exponential_action<Scalar>(ops, initial, imaginary_time, R{3}, params);

  std::vector<Scalar> expected{uni20::math::exp(imaginary_time * Scalar{R{1}}) * initial.values[0],
                               uni20::math::exp(imaginary_time * Scalar{R{3}}) * initial.values[1]};
  expect_vector_near(result.action, expected, R{5} * R{64} * C::epsilon());
  EXPECT_TRUE(result.converged);
}

UNI20_PRECISION_TEST_FOR(KrylovExponential, TaylorZeroVectorReturnsZeroWithoutMatvec, KrylovCases::FixedComplex)
{
  using C = TypeParam;
  using R = typename C::real_type;
  using Scalar = typename C::scalar_type;

  std::vector<Scalar> matrix{Scalar{R{1}}, Scalar{}, Scalar{}, Scalar{R{2}}};
  DenseHostVectorOps<Scalar> ops(2, matrix);
  DenseHostVector<Scalar> initial{{Scalar{}, Scalar{}}};

  TaylorExponentialParams<R> params;
  params.diagnostics = KrylovDiagnosticsLevel::Summary;

  auto result = uni20::krylov::taylor_exponential_action<Scalar>(ops, initial, R{1}, R{2}, params);

  expect_vector_near(result.action, std::vector<Scalar>{Scalar{}, Scalar{}}, R{64} * C::epsilon());
  EXPECT_TRUE(result.converged);
  EXPECT_EQ(result.matvec_count, 0);
  ASSERT_TRUE(result.diagnostics.has_value());
  EXPECT_EQ(result.diagnostics->matvec_count, 0);
}

UNI20_PRECISION_TEST_FOR(KrylovExponentialTaylorAction, ThrowsWhenTaylorDegreeCannotMeetTolerance,
                         KrylovCases::FixedReal)
{
  using C = TypeParam;
  using R = typename C::real_type;
  using Scalar = typename C::scalar_type;

  std::vector<Scalar> matrix{Scalar{2}};
  DenseHostVectorOps<Scalar> ops(1, matrix);
  DenseHostVector<Scalar> initial{{Scalar{1}}};

  TaylorExponentialParams<Scalar> params;
  params.tolerance = R{32} * C::epsilon();
  params.step_norm_limit = Scalar{10};
  params.max_taylor_degree = 1;

  EXPECT_THROW((uni20::krylov::taylor_exponential_action<Scalar>(ops, initial, Scalar{1}, Scalar{2}, params)),
               std::runtime_error);
}

UNI20_PRECISION_TEST_FOR(KrylovExponentialTaylorAction, NonThrowingNonconvergenceReportsInfiniteError,
                         KrylovCases::ProjectedReal)
{
  using C = TypeParam;
  using R = typename C::real_type;
  using Scalar = typename C::scalar_type;

  std::vector<Scalar> matrix{Scalar{2}};
  DenseHostVectorOps<Scalar> ops(1, matrix);
  DenseHostVector<Scalar> initial{{Scalar{1}}};

  TaylorExponentialParams<Scalar> params;
  params.tolerance = R{32} * C::epsilon();
  params.step_norm_limit = Scalar{10};
  params.max_taylor_degree = 1;
  params.throw_on_nonconvergence = false;
  params.diagnostics = KrylovDiagnosticsLevel::Summary;

  auto result = uni20::krylov::taylor_exponential_action<Scalar>(ops, initial, Scalar{1}, Scalar{2}, params);

  EXPECT_FALSE(result.converged);
  EXPECT_TRUE(uni20::math::isinf(result.estimated_error));
  ASSERT_TRUE(result.diagnostics.has_value());
  EXPECT_FALSE(result.diagnostics->converged);
  EXPECT_TRUE(uni20::math::isinf(result.diagnostics->estimated_error));
}

} // namespace
