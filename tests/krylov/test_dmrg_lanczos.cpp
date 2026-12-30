#include "krylov_precision.hpp"
#include <uni20/krylov/dense_host_vector.hpp>
#include <uni20/tensor_network/dmrg_lanczos.hpp>

#include <gtest/gtest.h>

#include <cmath>
#include <complex>
#include <stdexcept>
#include <vector>

namespace
{

TEST(DmrgCoverage, RegisteredProbesMatchDeclaredMatrix)
{
  uni20::test::record_krylov_matrix();
}

UNI20_PRECISION_TEST_FOR(DmrgLanczosTest, PerformsExactlyFourMatvecsWithoutFullReorthogonalization,
                         KrylovCases::ProjectedReal)
{
  using C = TypeParam;
  using R = typename C::real_type;
  using Vector = uni20::krylov::DenseHostVector<R>;
  std::vector<R> matrix(36);
  for (std::size_t index = 0; index < 6; ++index)
    matrix[index * 6 + index] = static_cast<R>(index + 1);
  uni20::krylov::DenseHostVectorOps<R> ops(6, std::move(matrix));
  Vector const initial{{R{1}, R{1}, R{1}, R{1}, R{1}, R{1}}};

  auto const result = uni20::tensor_network::dmrg_lanczos_ground_state<R>(ops, initial);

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
  for (R const value : result.vector.values)
    norm_squared += value * value;
  expect_error_at_most(norm_squared, R{1}, R{64} * C::epsilon());
}

UNI20_PRECISION_TEST_FOR(DmrgLanczosTest, StopsAtExactInvariantSubspaceBreakdown, KrylovCases::ProjectedReal)
{
  using C = TypeParam;
  using R = typename C::real_type;
  using Vector = uni20::krylov::DenseHostVector<R>;
  uni20::krylov::DenseHostVectorOps<R> ops(3, {R{2}, R{0}, R{0}, R{0}, R{3}, R{0}, R{0}, R{0}, R{4}});
  Vector const initial{{R{1}, R{0}, R{0}}};

  auto const result = uni20::tensor_network::dmrg_lanczos_ground_state<R>(ops, initial, {.matvec_iterations = 4});

  EXPECT_EQ(result.iteration_count, 1);
  EXPECT_EQ(result.matvec_count, 1);
  expect_equal(result.energy, R{2});
  expect_equal(result.residual_bound, R{0});
  ASSERT_EQ(result.vector.values.size(), 3U);
  expect_error_at_most(uni20::math::abs(result.vector.values[0]), R{1}, R{8} * C::epsilon());
}

UNI20_PRECISION_TEST_FOR(DmrgLanczosTest, KeepsTheFixedBudgetForAUniformlySmallHamiltonian, KrylovCases::ProjectedReal)
{
  using C = TypeParam;
  using R = typename C::real_type;
  using Vector = uni20::krylov::DenseHostVector<R>;
  std::vector<R> matrix(36);
  for (std::size_t index = 0; index < 6; ++index)
    matrix[index * 6 + index] = C::epsilon() * C::epsilon() * static_cast<R>(index + 1);
  uni20::krylov::DenseHostVectorOps<R> ops(6, std::move(matrix));
  Vector const initial{{R{1}, R{1}, R{1}, R{1}, R{1}, R{1}}};

  auto const result = uni20::tensor_network::dmrg_lanczos_ground_state<R>(ops, initial);

  EXPECT_EQ(result.matvec_count, 4);
  EXPECT_GT(result.energy, C::epsilon() * C::epsilon());
  EXPECT_LT(result.energy, R{11} / R{10} * C::epsilon() * C::epsilon());
}

UNI20_PRECISION_TEST_FOR(DmrgLanczosTest, NormalizesUniformlyTinyInitialAndResidualVectors, KrylovCases::ProjectedReal)
{
  using C = TypeParam;
  using R = typename C::real_type;
  R const tiny = uni20::numeric_limits<R>::min() / R{16};
  using Vector = uni20::krylov::DenseHostVector<R>;
  uni20::krylov::DenseHostVectorOps<R> ops(2, {R{0}, tiny, tiny, R{0}});
  Vector const initial{{tiny, R{0}}};

  auto const result = uni20::tensor_network::dmrg_lanczos_ground_state<R>(ops, initial, {.matvec_iterations = 2});

  EXPECT_EQ(result.matvec_count, 2);
  EXPECT_TRUE(uni20::isfinite(result.energy));
  ASSERT_EQ(result.vector.values.size(), 2U);
  EXPECT_TRUE(uni20::isfinite(result.vector.values[0]));
  EXPECT_TRUE(uni20::isfinite(result.vector.values[1]));
  expect_error_at_most(uni20::math::hypot(result.vector.values[0], result.vector.values[1]), R{1}, R{8} * C::epsilon());
}

UNI20_PRECISION_TEST_FOR(DmrgLanczosTest, NormalizesAtTheReciprocalOverflowBoundary, KrylovCases::ProjectedReal)
{
  using C = TypeParam;
  using R = typename C::real_type;
  using Vector = uni20::krylov::DenseHostVector<R>;
  uni20::krylov::DenseHostVectorOps<R> ops(1, {R{1}});
  R const boundary = R{1} / uni20::numeric_limits<R>::max();
  ASSERT_TRUE(uni20::math::isinf(R{1} / boundary));
  Vector const initial{{boundary}};

  auto const result = uni20::tensor_network::dmrg_lanczos_ground_state<R>(ops, initial);

  ASSERT_EQ(result.vector.values.size(), 1U);
  EXPECT_TRUE(uni20::isfinite(result.vector.values[0]));
  expect_error_at_most(uni20::math::abs(result.vector.values[0]), R{1}, R{8} * C::epsilon());
}

UNI20_PRECISION_TEST_FOR(DmrgLanczosTest, ProjectionImaginaryToleranceUsesTheLocalActionScale,
                         KrylovCases::ProjectedComplex)
{
  using C = TypeParam;
  using R = typename C::real_type;
  using Scalar = uni20::complex<R>;
  Scalar const projected{-R{1}, R{256} * C::epsilon()};

  EXPECT_THROW((void)uni20::tensor_network::detail::dmrg_lanczos_projection_scalar(projected), std::runtime_error);
  EXPECT_NO_THROW({
    R const real_part = uni20::tensor_network::detail::dmrg_lanczos_projection_scalar(projected, R{8});
    expect_equal(real_part, projected.real());
  });
}

UNI20_PRECISION_TEST_FOR(DmrgLanczosTest, SupportsComplexHermitianLocalWavefunctions, KrylovCases::ProjectedComplex)
{
  using C = TypeParam;
  using R = typename C::real_type;
  using Scalar = uni20::complex<R>;
  using Vector = uni20::krylov::DenseHostVector<Scalar>;
  uni20::krylov::DenseHostVectorOps<Scalar> ops(
      2, {Scalar{R{2}, R{0}}, Scalar{R{0}, R{1}}, Scalar{R{0}, -R{1}}, Scalar{R{3}, R{0}}});
  Vector const initial{{Scalar{R{1}, R{0}}, Scalar{R{0}, R{0}}}};

  auto const result = uni20::tensor_network::dmrg_lanczos_ground_state<Scalar>(ops, initial, {.matvec_iterations = 4});

  EXPECT_EQ(result.matvec_count, 2);
  expect_error_at_most(result.energy, (R{5} - uni20::math::sqrt(R{5})) / R{2}, R{64} * C::epsilon());
  EXPECT_LT(result.residual_bound, R{64} * C::epsilon());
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
