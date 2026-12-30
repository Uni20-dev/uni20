#include "krylov_precision.hpp"
#include <uni20/krylov/dense_host_vector.hpp>
#include <uni20/krylov/dense_subspace.hpp>
#include <uni20/krylov/nonsymmetric_arnoldi.hpp>
#include <uni20/linalg/ops/matrix_set.hpp>

#include <gtest/gtest.h>

#include <cmath>
#include <complex>
#include <vector>

namespace
{

UNI20_PRECISION_TEST_FOR(KrylovDenseSubspace, SolvesSymmetricTridiagonalProjection, KrylovCases::ProjectedReal)
{
  using C = TypeParam;
  using R = typename C::real_type;
  auto result =
      uni20::krylov::symmetric_tridiagonal_eigensystem(std::vector<R>{R{2}, R{2}}, std::vector<R>{R{1}}, true);

  ASSERT_EQ(result.eigenvalues.size(), 2);
  ASSERT_EQ(result.eigenvectors.rows(), 2);
  ASSERT_EQ(result.eigenvectors.cols(), 2);
  expect_error_at_most(result.eigenvalues[0], R{1}, R{8} * C::epsilon());
  expect_error_at_most(result.eigenvalues[1], R{3}, R{8} * C::epsilon());
}

UNI20_PRECISION_TEST_FOR(KrylovDenseSubspace, ReordersRealSchurBlocks, KrylovCases::ProjectedReal)
{
  using C = TypeParam;
  using R = typename C::real_type;
  uni20::DenseMatrix<R> matrix(2, 2);
  uni20::krylov::laset(matrix, R{0}, R{0}, uni20::krylov::MatrixFill::All);
  matrix[0, 0] = R{1};
  matrix[1, 1] = R{3};

  auto schur = uni20::krylov::real_schur(std::move(matrix), true);
  auto reordered = uni20::krylov::reorder_real_schur(std::move(schur), std::vector<std::size_t>{1});

  ASSERT_EQ(reordered.eigenvalues.size(), 2);
  expect_error_at_most(reordered.eigenvalues[0].real(), R{3}, R{8} * C::epsilon());
  expect_error_at_most(reordered.eigenvalues[1].real(), R{1}, R{8} * C::epsilon());
}

UNI20_PRECISION_TEST_FOR(KrylovDenseSubspace, SolvesRealNonsymmetricProjection, KrylovCases::ProjectedReal)
{
  using C = TypeParam;
  using R = typename C::real_type;
  uni20::DenseMatrix<R> matrix(2, 2);
  matrix[0, 0] = R{1};
  matrix[0, 1] = -R{2};
  matrix[1, 0] = R{2};
  matrix[1, 1] = R{1};

  auto result = uni20::krylov::real_nonsymmetric_eigensystem(std::move(matrix), true);

  ASSERT_EQ(result.eigenvalues.size(), 2);
  expect_error_at_most(result.eigenvalues[0].real(), R{1}, R{8} * C::epsilon());
  expect_error_at_most(uni20::math::abs(result.eigenvalues[0].imag()), R{2}, R{8} * C::epsilon());
  expect_error_at_most(result.eigenvalues[1].real(), R{1}, R{8} * C::epsilon());
  expect_error_at_most(uni20::math::abs(result.eigenvalues[1].imag()), R{2}, R{8} * C::epsilon());
  EXPECT_EQ(result.right_eigenvectors.rows(), 2);
  EXPECT_EQ(result.right_eigenvectors.cols(), 2);
}

UNI20_PRECISION_TEST_FOR(KrylovDenseSubspace, SolvesComplexNonsymmetricProjection, KrylovCases::ProjectedComplex)
{
  using C = TypeParam;
  using R = typename C::real_type;
  using Complex = uni20::complex<R>;

  uni20::DenseMatrix<Complex> matrix(2, 2);
  uni20::krylov::laset(matrix, Complex{}, Complex{}, uni20::krylov::MatrixFill::All);
  matrix[0, 0] = Complex{R{1}, R{0}};
  matrix[1, 1] = Complex{R{3}, R{0}};

  auto result = uni20::krylov::complex_nonsymmetric_eigensystem<R>(std::move(matrix), true);

  ASSERT_EQ(result.eigenvalues.size(), 2);
  expect_error_at_most(result.eigenvalues[0].real(), R{1}, R{8} * C::epsilon());
  expect_error_at_most(result.eigenvalues[1].real(), R{3}, R{8} * C::epsilon());
  EXPECT_EQ(result.right_eigenvectors.rows(), 2);
  EXPECT_EQ(result.right_eigenvectors.cols(), 2);
}

UNI20_PRECISION_TEST_FOR(KrylovDenseSubspace, RealSchurAndReorderResolveSmallGap, KrylovCases::ProjectedReal)
{
  using C = TypeParam;
  using R = typename C::real_type;
  R const delta = C::gap();

  uni20::DenseMatrix<R> matrix(3, 3);
  uni20::linalg::set_matrix(matrix, R{}, R{});
  matrix[0, 0] = R{1};
  matrix[1, 1] = R{1} + delta;
  matrix[2, 2] = R{3};
  matrix[0, 2] = R{1} / R{8};
  matrix[1, 2] = R{1} / R{4};

  auto schur = uni20::krylov::real_schur(matrix, true);
  ASSERT_EQ(schur.eigenvalues.size(), 3);
  auto reordered = uni20::krylov::reorder_real_schur(std::move(schur), std::vector<std::size_t>{2});

  ASSERT_EQ(reordered.eigenvalues.size(), 3);
  expect_error_at_most(reordered.eigenvalues[0].real(), R{3}, R{32} * C::epsilon());
  expect_error_at_most(reordered.eigenvalues[0].imag(), R{}, R{32} * C::epsilon());
}

UNI20_PRECISION_TEST_FOR(KrylovDenseSubspace, RealHessenbergSchurResolvesSmallGap, KrylovCases::ProjectedReal)
{
  using C = TypeParam;
  using R = typename C::real_type;
  R const delta = C::gap();

  uni20::DenseMatrix<R> hessenberg(3, 3);
  uni20::linalg::set_matrix(hessenberg, R{}, R{});
  hessenberg[0, 0] = R{1};
  hessenberg[1, 1] = R{1} + delta;
  hessenberg[2, 2] = R{2};
  hessenberg[0, 2] = R{1} / R{8};
  hessenberg[1, 2] = R{1} / R{4};

  auto schur = uni20::krylov::real_hessenberg_schur(hessenberg, true);
  ASSERT_EQ(schur.eigenvalues.size(), 3);
  std::ranges::sort(schur.eigenvalues, [](auto const& lhs, auto const& rhs) { return lhs.real() < rhs.real(); });
  expect_error_at_most(schur.eigenvalues[0].real(), R{1}, R{32} * C::epsilon());
  expect_error_at_most(schur.eigenvalues[1].real(), R{1} + delta, R{32} * C::epsilon());
}

UNI20_PRECISION_TEST_FOR(KrylovDenseSubspace, RealArnoldiResolvesTriangularGap, KrylovCases::ProjectedReal)
{
  using C = TypeParam;
  using R = typename C::real_type;
  R const delta = C::gap();

  std::vector<R> matrix{
      R{1}, R{0},         R{1} / R{8}, R{0},        //
      R{0}, R{1} + delta, R{0},        R{0},        //
      R{0}, R{0},         R{2},        R{1} / R{4}, //
      R{0}, R{0},         R{0},        R{3},
  };
  uni20::krylov::DenseHostVectorOps<R> ops(4, matrix);
  uni20::krylov::DenseHostVector<R> initial{{R{1}, R{1}, R{1}, R{1}}};

  uni20::krylov::NonsymmetricEigenParams<R> params;
  params.eigenvalue_count = 2;
  params.krylov_dimension = 4;
  params.tolerance = R{32} * C::epsilon();
  params.complex_pair_tolerance = R{32} * C::epsilon();
  params.spectrum = uni20::krylov::SpectrumPart::SmallestReal;
  params.compute_eigenvectors = true;

  auto result = uni20::krylov::real_nonsymmetric_arnoldi_standard(ops, initial, params);

  ASSERT_EQ(result.status, uni20::krylov::NonsymmetricStatus::Converged);
  ASSERT_EQ(result.converged_count, 2);
  ASSERT_EQ(result.eigenvalues.size(), 2);
  ASSERT_EQ(result.right_eigenvectors.size(), 2);

  auto eigenvalues = result.eigenvalues;
  std::ranges::sort(eigenvalues, [](auto const& lhs, auto const& rhs) { return lhs.real() < rhs.real(); });
  EXPECT_TRUE(eigenvalues[1].real() > eigenvalues[0].real());
  expect_error_at_most(eigenvalues[0].real(), R{1}, R{32} * C::epsilon());
  expect_error_at_most(eigenvalues[1].real(), R{1} + delta, R{32} * C::epsilon());
}

UNI20_PRECISION_TEST_FOR(KrylovDenseSubspace, ComplexSchurAndReorderResolveSmallGap, KrylovCases::ProjectedComplex)
{
  using C = TypeParam;
  using R = typename C::real_type;
  R const delta = C::gap();

  uni20::DenseMatrix<uni20::complex<R>> matrix(3, 3);
  uni20::linalg::set_matrix(matrix, uni20::complex<R>{}, uni20::complex<R>{});
  matrix[0, 0] = uni20::complex<R>{R{1}, delta};
  matrix[1, 1] = uni20::complex<R>{R{1} + delta, R{2} * delta};
  matrix[2, 2] = uni20::complex<R>{R{3}, R{}};
  matrix[0, 2] = uni20::complex<R>{R{1} / R{8}, R{}};
  matrix[1, 2] = uni20::complex<R>{R{1} / R{4}, R{}};

  auto schur = uni20::krylov::complex_schur<R>(matrix, true);
  ASSERT_EQ(schur.eigenvalues.size(), 3);
  auto reordered = uni20::krylov::reorder_complex_schur(std::move(schur), std::vector<std::size_t>{2});

  ASSERT_EQ(reordered.eigenvalues.size(), 3);
  expect_error_at_most(reordered.eigenvalues[0].real(), R{3}, R{32} * C::epsilon());
  expect_error_at_most(reordered.eigenvalues[0].imag(), R{}, R{32} * C::epsilon());
}
} // namespace
