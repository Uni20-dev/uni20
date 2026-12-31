#include <uni20/krylov/dense_host_vector.hpp>
#include <uni20/krylov/symmetric_lanczos.hpp>

#include "krylov_precision.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <complex>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace
{

template <class R> std::vector<R> two_dimensional_laplacian(std::size_t nx)
{
  std::size_t const n = nx * nx;
  std::vector<R> matrix(n * n, R{0});

  auto index = [nx](std::size_t row, std::size_t col) { return row * nx + col; };
  for (std::size_t row = 0; row < nx; ++row)
  {
    for (std::size_t col = 0; col < nx; ++col)
    {
      auto const center = index(row, col);
      matrix[center * n + center] = R{4};
      if (row > 0)
      {
        matrix[center * n + index(row - 1, col)] = -R{1};
      }
      if (row + 1 < nx)
      {
        matrix[center * n + index(row + 1, col)] = -R{1};
      }
      if (col > 0)
      {
        matrix[center * n + index(row, col - 1)] = -R{1};
      }
      if (col + 1 < nx)
      {
        matrix[center * n + index(row, col + 1)] = -R{1};
      }
    }
  }

  return matrix;
}

template <class C, class R = typename C::real_type>
std::vector<R> exact_two_dimensional_laplacian_eigenvalues(std::size_t nx)
{
  R const pi = uni20::pi<R> * C::real(1);
  std::vector<R> eigenvalues;
  eigenvalues.reserve(nx * nx);
  for (std::size_t row = 1; row <= nx; ++row)
  {
    for (std::size_t col = 1; col <= nx; ++col)
    {
      R const theta_row = static_cast<R>(row) * pi / static_cast<R>(nx + 1);
      R const theta_col = static_cast<R>(col) * pi / static_cast<R>(nx + 1);
      eigenvalues.push_back(R{4} - R{2} * uni20::math::cos(theta_row) - R{2} * uni20::math::cos(theta_col));
    }
  }
  std::sort(eigenvalues.begin(), eigenvalues.end());
  return eigenvalues;
}

template <class R>
uni20::DenseMatrix<R> tridiagonal_matrix(std::vector<R> const& diagonal, std::vector<R> const& subdiagonal,
                                         uni20::Precision p)
{
  uni20::DenseMatrix<R> matrix(diagonal.size(), diagonal.size(), p);
  uni20::krylov::laset(matrix, R{0}, R{0}, uni20::krylov::MatrixFill::All);
  for (std::size_t i = 0; i < diagonal.size(); ++i)
  {
    matrix[i, i] = diagonal[i];
    if (i + 1 < diagonal.size())
    {
      matrix[i, i + 1] = subdiagonal[i];
      matrix[i + 1, i] = subdiagonal[i];
    }
  }
  return matrix;
}

template <class R> uni20::DenseMatrix<R> multiply(uni20::DenseMatrix<R> const& lhs, uni20::DenseMatrix<R> const& rhs)
{
  if (lhs.cols() != rhs.rows())
  {
    throw std::invalid_argument("test matrix multiplication size mismatch");
  }
  uni20::DenseMatrix<R> result(lhs.rows(), rhs.cols(), uni20::precision_of(lhs));
  uni20::krylov::laset(result, R{0}, R{0}, uni20::krylov::MatrixFill::All);
  for (uni20::index_type col = 0; col < rhs.cols(); ++col)
  {
    for (uni20::index_type k = 0; k < lhs.cols(); ++k)
    {
      for (uni20::index_type row = 0; row < lhs.rows(); ++row)
      {
        result[row, col] += lhs[row, k] * rhs[k, col];
      }
    }
  }
  return result;
}

template <class R> uni20::DenseMatrix<R> transpose(uni20::DenseMatrix<R> const& matrix)
{
  uni20::DenseMatrix<R> result(matrix.cols(), matrix.rows(), uni20::precision_of(matrix));
  for (uni20::index_type col = 0; col < matrix.cols(); ++col)
  {
    for (uni20::index_type row = 0; row < matrix.rows(); ++row)
    {
      result[col, row] = matrix[row, col];
    }
  }
  return result;
}

template <class R>
void expect_matrix_near(uni20::DenseMatrix<R> const& actual, uni20::DenseMatrix<R> const& expected, R tolerance)
{
  ASSERT_EQ(actual.rows(), expected.rows());
  ASSERT_EQ(actual.cols(), expected.cols());
  for (uni20::index_type col = 0; col < actual.cols(); ++col)
  {
    for (uni20::index_type row = 0; row < actual.rows(); ++row)
    {
      expect_error_at_most((actual[row, col]), (expected[row, col]), tolerance);
    }
  }
}

template <class R>
void expect_vector_near(uni20::krylov::DenseHostVector<R> const& actual, std::vector<R> const& expected, R tolerance)
{
  ASSERT_EQ(actual.values.size(), expected.size());
  for (std::size_t i = 0; i < actual.values.size(); ++i)
  {
    expect_error_at_most(actual.values[i], expected[i], tolerance);
  }
}

template <typename Scalar> std::vector<Scalar> diagonal_dense_matrix(std::vector<Scalar> const& diagonal)
{
  std::size_t const dimension = diagonal.size();
  std::vector<Scalar> matrix(dimension * dimension, Scalar{});
  for (std::size_t i = 0; i < dimension; ++i)
  {
    matrix[i * dimension + i] = diagonal[i];
  }
  return matrix;
}

template <class C, class Complex = typename C::scalar_type>
std::vector<Complex> phase_laplacian_dense_matrix(std::size_t dimension)
{
  using Real = typename Complex::value_type;

  std::vector<Complex> matrix(dimension * dimension, Complex{});
  for (std::size_t i = 0; i < dimension; ++i)
  {
    matrix[i * dimension + i] = Complex{Real{2}};
    if (i + 1 < dimension)
    {
      Real const theta = C::real(1) / Real{5} + Real{1} / Real{20} * static_cast<Real>(i);
      Complex const upper = -Complex{uni20::math::cos(theta), uni20::math::sin(theta)};
      matrix[i * dimension + i + 1] = upper;
      matrix[(i + 1) * dimension + i] = uni20::conj(upper);
    }
  }
  return matrix;
}

template <class C, class R = typename C::real_type>
std::vector<R> exact_path_laplacian_eigenvalues(std::size_t dimension)
{
  R const pi = uni20::pi<R> * C::real(1);
  std::vector<R> eigenvalues;
  eigenvalues.reserve(dimension);
  for (std::size_t k = 1; k <= dimension; ++k)
  {
    R const theta = static_cast<R>(k) * pi / static_cast<R>(dimension + 1);
    eigenvalues.push_back(R{2} - R{2} * uni20::math::cos(theta));
  }
  return eigenvalues;
}

UNI20_PRECISION_TEST_FOR(KrylovSymmetricLanczos, SolvesDiagonalLargestAlgebraicProblem, KrylovCases::LanczosReal)
{
  using C = TypeParam;
  using R = typename C::real_type;
  using uni20::krylov::DenseHostVector;
  using uni20::krylov::DenseHostVectorOps;
  using uni20::krylov::SpectrumPart;
  using uni20::krylov::SymmetricEigenParams;

  DenseHostVectorOps<R> ops(3, {
                                   R{2},
                                   R{0},
                                   R{0},
                                   R{0},
                                   R{3},
                                   R{0},
                                   R{0},
                                   R{0},
                                   R{5},
                               });
  DenseHostVector<R> initial{{R{1}, R{1}, R{1}}};

  SymmetricEigenParams<R> params;
  params.eigenvalue_count = 2;
  params.krylov_dimension = 3;
  params.spectrum = SpectrumPart::LargestAlgebraic;
  params.compute_eigenvectors = false;

  auto result = uni20::krylov::symmetric_lanczos_standard<R>(ops, initial, params, C::precision());

  ASSERT_EQ(result.eigenvalues.size(), 2);
  ASSERT_EQ(result.residual_bounds.size(), 2);
  expect_error_at_most(result.eigenvalues[0], R{5}, R{64} * C::epsilon());
  expect_error_at_most(result.eigenvalues[1], R{3}, R{64} * C::epsilon());
  EXPECT_LT(result.residual_bounds[0], R{64} * C::epsilon());
  EXPECT_LT(result.residual_bounds[1], R{64} * C::epsilon());
  EXPECT_TRUE(result.eigenvectors.empty());
  EXPECT_EQ(result.converged_count, 2);
  EXPECT_EQ(result.iteration_count, 3);
  EXPECT_EQ(result.matvec_count, 3);
  EXPECT_EQ(result.status, 0);
  EXPECT_EQ(ops.matvec_count(), 3);
}

UNI20_PRECISION_TEST_FOR(KrylovHermitianLanczos, SolvesImaginaryOffDiagonalHermitianProblem,
                         KrylovCases::LanczosComplex)
{
  using C = TypeParam;
  using R = typename C::real_type;
  using Complex = typename C::scalar_type;
  using uni20::krylov::DenseHostVector;
  using uni20::krylov::DenseHostVectorOps;
  using uni20::krylov::SpectrumPart;
  using uni20::krylov::SymmetricEigenParams;

  Complex const i{R{}, R{1}};
  DenseHostVectorOps<Complex> ops(2, {
                                         Complex{R{2}},
                                         i,
                                         -i,
                                         Complex{R{2}},
                                     });
  DenseHostVector<Complex> initial{{Complex{R{1}}, Complex{R{1}, R{1} / R{4}}}};

  SymmetricEigenParams<R> params;
  params.eigenvalue_count = 2;
  params.krylov_dimension = 2;
  params.spectrum = SpectrumPart::LargestAlgebraic;
  params.compute_eigenvectors = false;

  auto result = uni20::krylov::symmetric_lanczos_standard<Complex>(ops, initial, params, C::precision());

  R const tolerance = R{256} * C::epsilon();
  ASSERT_EQ(result.status, 0);
  ASSERT_EQ(result.eigenvalues.size(), 2);
  expect_error_at_most(result.eigenvalues[0], R{3}, tolerance);
  expect_error_at_most(result.eigenvalues[1], R{1}, tolerance);
  EXPECT_LT(result.residual_bounds[0], tolerance);
  EXPECT_LT(result.residual_bounds[1], tolerance);
}

UNI20_PRECISION_TEST_FOR(KrylovHermitianLanczos, RestartedSolveConvergesOnPhaseTwistedLaplacian,
                         KrylovCases::LanczosComplex)
{
  using C = TypeParam;
  using R = typename C::real_type;
  using Complex = typename C::scalar_type;
  using uni20::krylov::DenseHostVector;
  using uni20::krylov::DenseHostVectorOps;
  using uni20::krylov::SpectrumPart;
  using uni20::krylov::SymmetricEigenParams;

  constexpr std::size_t dimension = 8;
  DenseHostVectorOps<Complex> ops(dimension, phase_laplacian_dense_matrix<C>(dimension));
  DenseHostVector<Complex> initial{{Complex{R{1}, R{1} / R{10}}, Complex{R{11} / R{10}, R{-1} / R{5}},
                                    Complex{R{9} / R{10}, R{3} / R{10}}, Complex{R{6} / R{5}, R{-2} / R{5}},
                                    Complex{R{4} / R{5}, R{1} / R{2}}, Complex{R{13} / R{10}, R{-3} / R{5}},
                                    Complex{R{7} / R{10}, R{7} / R{10}}, Complex{R{7} / R{5}, R{-4} / R{5}}}};

  SymmetricEigenParams<R> params;
  params.eigenvalue_count = 2;
  params.krylov_dimension = 5;
  params.max_iterations = std::max(80, C::digits());
  params.tolerance = R{32} * C::epsilon();
  params.spectrum = SpectrumPart::SmallestAlgebraic;
  params.compute_eigenvectors = false;

  auto result = uni20::krylov::symmetric_lanczos_restarted_standard<Complex>(ops, initial, params, C::precision());
  std::vector<R> exact = exact_path_laplacian_eigenvalues<C>(dimension);

  R const tolerance = R{256} * C::epsilon();
  ASSERT_EQ(result.status, 0);
  ASSERT_EQ(result.eigenvalues.size(), 2);
  expect_error_at_most(result.eigenvalues[0], exact[0], tolerance);
  expect_error_at_most(result.eigenvalues[1], exact[1], tolerance);
  EXPECT_EQ(result.converged_count, 2);
  EXPECT_EQ(ops.matvec_count(), result.matvec_count);
}

UNI20_PRECISION_TEST_FOR(KrylovHermitianLanczos, ShiftInvertSelectorMapsComplexHermitianVectorPath,
                         KrylovCases::LanczosComplex)
{
  using C = TypeParam;
  using R = typename C::real_type;
  using Complex = typename C::scalar_type;
  using uni20::krylov::DenseHostVector;
  using uni20::krylov::DenseHostVectorOps;
  using uni20::krylov::SpectrumPart;
  using uni20::krylov::SymmetricEigenParams;
  using uni20::krylov::SymmetricSpectralTransform;
  using uni20::krylov::SymmetricSpectralTransformOptions;

  DenseHostVectorOps<Complex> ops(4, diagonal_dense_matrix<Complex>({Complex{R{1} / R{8}}, Complex{R{1} / R{4}},
                                                                     Complex{R{1} / R{2}}, Complex{R{1}}}));
  DenseHostVector<Complex> initial{{Complex{R{1}, R{1} / R{5}}, Complex{R{1}, R{-3} / R{10}},
                                    Complex{R{1}, R{2} / R{5}}, Complex{R{1}, R{-1} / R{2}}}};

  SymmetricEigenParams<R> params;
  params.eigenvalue_count = 2;
  params.krylov_dimension = 4;
  params.spectrum = SpectrumPart::LargestMagnitude;
  params.compute_eigenvectors = false;

  SymmetricSpectralTransformOptions<R> options;
  options.transform = SymmetricSpectralTransform::ShiftInvert;
  auto result =
      uni20::krylov::symmetric_lanczos_restarted_transformed<Complex>(ops, initial, params, options, C::precision());

  R const tolerance = R{256} * C::epsilon();
  ASSERT_EQ(result.status, 0);
  ASSERT_EQ(result.eigenvalues.size(), 2);
  expect_error_at_most(result.eigenvalues[0], R{1}, tolerance);
  expect_error_at_most(result.eigenvalues[1], R{2}, tolerance);
}

UNI20_PRECISION_TEST_FOR(KrylovHermitianLanczos, GeneralizedRegularModeUsesComplexBMetricPath,
                         KrylovCases::LanczosComplex)
{
  using C = TypeParam;
  using R = typename C::real_type;
  using Complex = typename C::scalar_type;
  using uni20::krylov::DenseHostVector;
  using uni20::krylov::DenseHostVectorOps;
  using uni20::krylov::SpectrumPart;
  using uni20::krylov::SymmetricEigenParams;
  using uni20::krylov::SymmetricSpectralTransform;
  using uni20::krylov::SymmetricSpectralTransformOptions;

  DenseHostVectorOps<Complex> op_ops(
      4, diagonal_dense_matrix<Complex>({Complex{R{1}}, Complex{R{3}}, Complex{R{5}}, Complex{R{7}}}));
  DenseHostVectorOps<Complex> b_ops(
      4, diagonal_dense_matrix<Complex>({Complex{R{2}}, Complex{R{3}}, Complex{R{5}}, Complex{R{11}}}));
  DenseHostVector<Complex> initial{{Complex{R{1}, R{1} / R{10}}, Complex{R{1}, R{-1} / R{5}},
                                    Complex{R{1}, R{3} / R{10}}, Complex{R{1}, R{-2} / R{5}}}};

  SymmetricEigenParams<R> params;
  params.eigenvalue_count = 2;
  params.krylov_dimension = 4;
  params.spectrum = SpectrumPart::LargestAlgebraic;
  params.compute_eigenvectors = false;

  SymmetricSpectralTransformOptions<R> options;
  options.transform = SymmetricSpectralTransform::Regular;
  auto result = uni20::krylov::symmetric_lanczos_restarted_generalized_transformed<Complex>(
      op_ops, b_ops, initial, params, options, C::precision());

  R const tolerance = R{256} * C::epsilon();
  ASSERT_EQ(result.status, 0);
  ASSERT_EQ(result.eigenvalues.size(), 2);
  expect_error_at_most(result.eigenvalues[0], R{7}, tolerance);
  expect_error_at_most(result.eigenvalues[1], R{5}, tolerance);
}

UNI20_PRECISION_TEST_FOR(KrylovSymmetricLanczos, BuildsRitzVectorThroughMatrixFreeOps, KrylovCases::LanczosReal)
{
  using C = TypeParam;
  using R = typename C::real_type;
  using uni20::krylov::DenseHostVector;
  using uni20::krylov::DenseHostVectorOps;
  using uni20::krylov::SpectrumPart;
  using uni20::krylov::SymmetricEigenParams;

  DenseHostVectorOps<R> ops(3, {
                                   R{2},
                                   R{0},
                                   R{0},
                                   R{0},
                                   R{3},
                                   R{0},
                                   R{0},
                                   R{0},
                                   R{5},
                               });
  DenseHostVector<R> initial{{R{1}, R{1}, R{1}}};

  SymmetricEigenParams<R> params;
  params.eigenvalue_count = 1;
  params.krylov_dimension = 3;
  params.spectrum = SpectrumPart::LargestAlgebraic;
  params.compute_eigenvectors = true;

  auto result = uni20::krylov::symmetric_lanczos_standard<R>(ops, initial, params, C::precision());

  ASSERT_EQ(result.eigenvalues.size(), 1);
  ASSERT_EQ(result.residual_bounds.size(), 1);
  ASSERT_EQ(result.eigenvectors.size(), 1);
  expect_error_at_most(result.eigenvalues[0], R{5}, R{64} * C::epsilon());
  EXPECT_LT(result.residual_bounds[0], R{64} * C::epsilon());

  DenseHostVector<R> applied{{R{0}, R{0}, R{0}}};
  ops.matvec(applied, result.eigenvectors[0]);
  R residual_norm = R{0};
  R vector_norm = R{0};
  for (std::size_t i = 0; i < applied.values.size(); ++i)
  {
    R const residual = applied.values[i] - result.eigenvalues[0] * result.eigenvectors[0].values[i];
    residual_norm += residual * residual;
    vector_norm += result.eigenvectors[0].values[i] * result.eigenvectors[0].values[i];
  }

  EXPECT_LT(uni20::math::sqrt(residual_norm), R{64} * C::epsilon());
  expect_error_at_most(uni20::math::sqrt(vector_norm), R{1}, R{64} * C::epsilon());
}

UNI20_PRECISION_TEST_FOR(KrylovSymmetricLanczos, ReportsUnconvergedTruncatedProjection, KrylovCases::LanczosReal)
{
  using C = TypeParam;
  using R = typename C::real_type;
  using uni20::krylov::DenseHostVector;
  using uni20::krylov::DenseHostVectorOps;
  using uni20::krylov::SpectrumPart;
  using uni20::krylov::SymmetricEigenParams;

  DenseHostVectorOps<R> ops(4, {
                                   R{1},
                                   R{0},
                                   R{0},
                                   R{0},
                                   R{0},
                                   R{2},
                                   R{0},
                                   R{0},
                                   R{0},
                                   R{0},
                                   R{4},
                                   R{0},
                                   R{0},
                                   R{0},
                                   R{0},
                                   R{8},
                               });
  DenseHostVector<R> initial{{R{1}, R{1}, R{1}, R{1}}};

  SymmetricEigenParams<R> params;
  params.eigenvalue_count = 1;
  params.krylov_dimension = 2;
  params.tolerance = R{32} * C::epsilon();
  params.spectrum = SpectrumPart::LargestAlgebraic;
  params.compute_eigenvectors = false;

  auto result = uni20::krylov::symmetric_lanczos_standard<R>(ops, initial, params, C::precision());

  ASSERT_EQ(result.eigenvalues.size(), 1);
  ASSERT_EQ(result.residual_bounds.size(), 1);
  EXPECT_GT(result.residual_bounds[0], R{256} * C::epsilon());
  EXPECT_EQ(result.converged_count, 0);
  EXPECT_EQ(result.status, 1);
  EXPECT_EQ(result.iteration_count, 2);
  EXPECT_EQ(result.matvec_count, 2);
}

UNI20_PRECISION_TEST_FOR(KrylovSymmetricLanczos, ReportsHappyBreakdownBeforeRequestedEigenvalueCount,
                         KrylovCases::LanczosReal)
{
  using C = TypeParam;
  using R = typename C::real_type;
  using uni20::krylov::DenseHostVector;
  using uni20::krylov::DenseHostVectorOps;
  using uni20::krylov::SpectrumPart;
  using uni20::krylov::SymmetricEigenParams;

  DenseHostVectorOps<R> ops(4, {
                                   R{1},
                                   R{0},
                                   R{0},
                                   R{0},
                                   R{0},
                                   R{2},
                                   R{0},
                                   R{0},
                                   R{0},
                                   R{0},
                                   R{4},
                                   R{0},
                                   R{0},
                                   R{0},
                                   R{0},
                                   R{8},
                               });
  DenseHostVector<R> initial{{R{0}, R{0}, R{0}, R{1}}};

  SymmetricEigenParams<R> params;
  params.eigenvalue_count = 2;
  params.krylov_dimension = 4;
  params.tolerance = R{32} * C::epsilon();
  params.spectrum = SpectrumPart::LargestAlgebraic;
  params.compute_eigenvectors = false;

  auto result = uni20::krylov::symmetric_lanczos_standard<R>(ops, initial, params, C::precision());

  ASSERT_EQ(result.eigenvalues.size(), 1);
  ASSERT_EQ(result.residual_bounds.size(), 1);
  expect_error_at_most(result.eigenvalues[0], R{8}, R{64} * C::epsilon());
  EXPECT_EQ(result.converged_count, 1);
  EXPECT_EQ(result.status, 1);
}

UNI20_PRECISION_TEST_FOR(KrylovSymmetricLanczos, RestartsUntilZeroEigenvalueConverges, KrylovCases::Lanczos)
{
  using C = TypeParam;
  using R = typename C::real_type;
  using S = typename C::scalar_type;
  constexpr std::size_t n = 12;
  std::vector<S> matrix(n * n);
  for (std::size_t i = 0; i < n; ++i)
    matrix[i * n + i] = S{static_cast<R>(i)};
  uni20::krylov::DenseHostVectorOps<S> ops(n, std::move(matrix));
  uni20::krylov::DenseHostVector<S> start{std::vector<S>(n, S{1})};
  uni20::krylov::SymmetricEigenParams<R> params;
  params.spectrum = uni20::krylov::SpectrumPart::SmallestAlgebraic;
  params.krylov_dimension = 5;
  params.max_iterations = 500;
  auto result = uni20::krylov::symmetric_lanczos_restarted_standard<S>(ops, start, params, C::precision());
  ASSERT_EQ(result.status, 0);
  ASSERT_EQ(result.converged_count, 1);
  EXPECT_GT(result.matvec_count, params.krylov_dimension);
  R const tolerance = R{128} * R{11} * C::epsilon();
  expect_error_at_most(uni20::math::abs(result.eigenvalues.at(0)), R{}, tolerance);
  EXPECT_LE(result.residual_bounds.at(0), tolerance);
  auto const& vector = result.eigenvectors.at(0).values;
  expect_error_at_most(uni20::math::abs(vector.at(0)), R{1}, tolerance);
  R squared{};
  for (std::size_t i = 0; i < n; ++i)
    squared += uni20::math::abs_squared((static_cast<R>(i) - result.eigenvalues.at(0)) * vector.at(i));
  expect_error_at_most(uni20::math::sqrt(squared), R{}, tolerance);
}

UNI20_PRECISION_TEST_FOR(KrylovSymmetricLanczos, RestartedSolveConvergesOnDiagonalLargestAlgebraicProblem,
                         KrylovCases::LanczosReal)
{
  using C = TypeParam;
  using R = typename C::real_type;
  using uni20::krylov::DenseHostVector;
  using uni20::krylov::DenseHostVectorOps;
  using uni20::krylov::SpectrumPart;
  using uni20::krylov::SymmetricEigenParams;

  DenseHostVectorOps<R> ops(8, {
                                   R{1}, R{0}, R{0}, R{0}, R{0}, R{0}, R{0}, R{0}, R{0}, R{2}, R{0}, R{0}, R{0},
                                   R{0}, R{0}, R{0}, R{0}, R{0}, R{3}, R{0}, R{0}, R{0}, R{0}, R{0}, R{0}, R{0},
                                   R{0}, R{4}, R{0}, R{0}, R{0}, R{0}, R{0}, R{0}, R{0}, R{0}, R{5}, R{0}, R{0},
                                   R{0}, R{0}, R{0}, R{0}, R{0}, R{0}, R{6}, R{0}, R{0}, R{0}, R{0}, R{0}, R{0},
                                   R{0}, R{0}, R{7}, R{0}, R{0}, R{0}, R{0}, R{0}, R{0}, R{0}, R{0}, R{8},
                               });
  DenseHostVector<R> initial{{R{1}, R{1}, R{1}, R{1}, R{1}, R{1}, R{1}, R{1}}};

  SymmetricEigenParams<R> params;
  params.eigenvalue_count = 2;
  params.krylov_dimension = 5;
  params.max_iterations = std::max(60, C::digits());
  params.tolerance = R{32} * C::epsilon();
  params.spectrum = SpectrumPart::LargestAlgebraic;
  params.compute_eigenvectors = false;

  auto result = uni20::krylov::symmetric_lanczos_restarted_standard<R>(ops, initial, params, C::precision());

  ASSERT_EQ(result.eigenvalues.size(), 2);
  EXPECT_EQ(result.status, 0);
  EXPECT_EQ(result.converged_count, 2);
  expect_error_at_most(result.eigenvalues[0], R{8}, R{256} * C::epsilon());
  expect_error_at_most(result.eigenvalues[1], R{7}, R{256} * C::epsilon());
  EXPECT_LT(result.residual_bounds[0], R{256} * C::epsilon());
  EXPECT_LT(result.residual_bounds[1], R{256} * C::epsilon());
  EXPECT_GT(result.matvec_count, params.krylov_dimension);
  EXPECT_EQ(ops.matvec_count(), result.matvec_count);
  EXPECT_FALSE(result.diagnostics.has_value());
}

UNI20_PRECISION_TEST_FOR(KrylovSymmetricLanczos, RestartedSolveReportsFullDiagnosticsWhenRequested,
                         KrylovCases::LanczosReal)
{
  using C = TypeParam;
  using R = typename C::real_type;
  using uni20::krylov::DenseHostVector;
  using uni20::krylov::DenseHostVectorOps;
  using uni20::krylov::KrylovDiagnosticsLevel;
  using uni20::krylov::SpectrumPart;
  using uni20::krylov::SymmetricEigenParams;

  DenseHostVectorOps<R> ops(8, {
                                   R{1}, R{0}, R{0}, R{0}, R{0}, R{0}, R{0}, R{0}, R{0}, R{2}, R{0}, R{0}, R{0},
                                   R{0}, R{0}, R{0}, R{0}, R{0}, R{3}, R{0}, R{0}, R{0}, R{0}, R{0}, R{0}, R{0},
                                   R{0}, R{4}, R{0}, R{0}, R{0}, R{0}, R{0}, R{0}, R{0}, R{0}, R{5}, R{0}, R{0},
                                   R{0}, R{0}, R{0}, R{0}, R{0}, R{0}, R{6}, R{0}, R{0}, R{0}, R{0}, R{0}, R{0},
                                   R{0}, R{0}, R{7}, R{0}, R{0}, R{0}, R{0}, R{0}, R{0}, R{0}, R{0}, R{8},
                               });
  DenseHostVector<R> initial{{R{1}, R{1}, R{1}, R{1}, R{1}, R{1}, R{1}, R{1}}};

  SymmetricEigenParams<R> params;
  params.eigenvalue_count = 2;
  params.krylov_dimension = 5;
  params.max_iterations = std::max(60, C::digits());
  params.tolerance = R{32} * C::epsilon();
  params.spectrum = SpectrumPart::LargestAlgebraic;
  params.compute_eigenvectors = false;
  params.diagnostics = KrylovDiagnosticsLevel::Full;

  auto result = uni20::krylov::symmetric_lanczos_restarted_standard<R>(ops, initial, params, C::precision());

  ASSERT_EQ(result.status, 0);
  ASSERT_TRUE(result.diagnostics.has_value());
  auto const& diagnostics = *result.diagnostics;
  EXPECT_EQ(diagnostics.op_count, result.matvec_count);
  EXPECT_EQ(diagnostics.final_projected_dimension, params.krylov_dimension);
  EXPECT_EQ(diagnostics.final_ritz_values.size(), static_cast<std::size_t>(params.krylov_dimension));
  EXPECT_EQ(diagnostics.final_ritz_bounds.size(), diagnostics.final_ritz_values.size());
  EXPECT_EQ(diagnostics.final_selected_indices.size(), static_cast<std::size_t>(params.eigenvalue_count));
  ASSERT_FALSE(diagnostics.restart_cycles.empty());
  EXPECT_EQ(diagnostics.restart_count, static_cast<int>(diagnostics.restart_cycles.size()));

  auto const& first_cycle = diagnostics.restart_cycles.front();
  EXPECT_EQ(first_cycle.cycle, 0);
  EXPECT_EQ(first_cycle.projected_dimension, static_cast<std::size_t>(params.krylov_dimension));
  EXPECT_EQ(first_cycle.retained_count, static_cast<std::size_t>(params.eigenvalue_count));
  EXPECT_EQ(first_cycle.shift_count, static_cast<std::size_t>(params.krylov_dimension - params.eigenvalue_count));
  EXPECT_EQ(first_cycle.shifts.size(), first_cycle.shift_count);
  EXPECT_EQ(first_cycle.wanted_indices.size(), static_cast<std::size_t>(params.eigenvalue_count));
  EXPECT_EQ(first_cycle.shift_indices.size(), first_cycle.shift_count);
  EXPECT_EQ(first_cycle.ritz_values.size(), static_cast<std::size_t>(params.krylov_dimension));
  EXPECT_EQ(first_cycle.ritz_bounds.size(), first_cycle.ritz_values.size());
}

UNI20_PRECISION_TEST_FOR(KrylovSymmetricLanczos, RestartedSolveReportsSummaryRestartCount, KrylovCases::LanczosReal)
{
  using C = TypeParam;
  using R = typename C::real_type;
  using uni20::krylov::DenseHostVector;
  using uni20::krylov::DenseHostVectorOps;
  using uni20::krylov::KrylovDiagnosticsLevel;
  using uni20::krylov::SpectrumPart;
  using uni20::krylov::SymmetricEigenParams;

  DenseHostVectorOps<R> ops(8, {
                                   R{1}, R{0}, R{0}, R{0}, R{0}, R{0}, R{0}, R{0}, R{0}, R{2}, R{0}, R{0}, R{0},
                                   R{0}, R{0}, R{0}, R{0}, R{0}, R{3}, R{0}, R{0}, R{0}, R{0}, R{0}, R{0}, R{0},
                                   R{0}, R{4}, R{0}, R{0}, R{0}, R{0}, R{0}, R{0}, R{0}, R{0}, R{5}, R{0}, R{0},
                                   R{0}, R{0}, R{0}, R{0}, R{0}, R{0}, R{6}, R{0}, R{0}, R{0}, R{0}, R{0}, R{0},
                                   R{0}, R{0}, R{7}, R{0}, R{0}, R{0}, R{0}, R{0}, R{0}, R{0}, R{0}, R{8},
                               });
  DenseHostVector<R> initial{{R{1}, R{1}, R{1}, R{1}, R{1}, R{1}, R{1}, R{1}}};

  SymmetricEigenParams<R> params;
  params.eigenvalue_count = 2;
  params.krylov_dimension = 5;
  params.max_iterations = std::max(60, C::digits());
  params.tolerance = R{32} * C::epsilon();
  params.spectrum = SpectrumPart::LargestAlgebraic;
  params.compute_eigenvectors = false;
  params.diagnostics = KrylovDiagnosticsLevel::Summary;

  auto result = uni20::krylov::symmetric_lanczos_restarted_standard<R>(ops, initial, params, C::precision());

  ASSERT_EQ(result.status, 0);
  ASSERT_TRUE(result.diagnostics.has_value());
  EXPECT_EQ(result.diagnostics->op_count, result.matvec_count);
  EXPECT_GT(result.diagnostics->restart_count, 0);
  EXPECT_TRUE(result.diagnostics->restart_cycles.empty());
}

UNI20_PRECISION_TEST_FOR(KrylovSymmetricLanczos, SolvesDiagonalBothEndsProblem, KrylovCases::LanczosReal)
{
  using C = TypeParam;
  using R = typename C::real_type;
  using uni20::krylov::DenseHostVector;
  using uni20::krylov::DenseHostVectorOps;
  using uni20::krylov::SpectrumPart;
  using uni20::krylov::SymmetricEigenParams;

  DenseHostVectorOps<R> ops(6, {
                                   -R{10}, R{0}, R{0},  R{0}, R{0}, R{0}, R{0}, -R{3}, R{0}, R{0}, R{0}, R{0},
                                   R{0},   R{0}, -R{1}, R{0}, R{0}, R{0}, R{0}, R{0},  R{0}, R{2}, R{0}, R{0},
                                   R{0},   R{0}, R{0},  R{0}, R{4}, R{0}, R{0}, R{0},  R{0}, R{0}, R{0}, R{9},
                               });
  DenseHostVector<R> initial{{R{1}, R{3} / R{2}, R{2}, R{5} / R{2}, R{3}, R{7} / R{2}}};

  SymmetricEigenParams<R> params;
  params.eigenvalue_count = 3;
  params.krylov_dimension = 6;
  params.spectrum = SpectrumPart::BothEnds;
  params.compute_eigenvectors = false;

  auto result = uni20::krylov::symmetric_lanczos_standard<R>(ops, initial, params, C::precision());

  std::sort(result.eigenvalues.begin(), result.eigenvalues.end());
  ASSERT_EQ(result.eigenvalues.size(), 3);
  EXPECT_EQ(result.status, 0);
  expect_error_at_most(result.eigenvalues[0], -R{10}, R{64} * C::epsilon());
  expect_error_at_most(result.eigenvalues[1], R{4}, R{64} * C::epsilon());
  expect_error_at_most(result.eigenvalues[2], R{9}, R{64} * C::epsilon());
}

UNI20_PRECISION_TEST_FOR(KrylovSymmetricLanczos, RestartedSolveHandlesExactBreakdown, KrylovCases::LanczosReal)
{
  using C = TypeParam;
  using R = typename C::real_type;
  using uni20::krylov::DenseHostVector;
  using uni20::krylov::DenseHostVectorOps;
  using uni20::krylov::SpectrumPart;
  using uni20::krylov::SymmetricEigenParams;

  DenseHostVectorOps<R> ops(4, {
                                   R{3},
                                   R{0},
                                   R{0},
                                   R{0},
                                   R{0},
                                   R{3},
                                   R{0},
                                   R{0},
                                   R{0},
                                   R{0},
                                   R{3},
                                   R{0},
                                   R{0},
                                   R{0},
                                   R{0},
                                   R{3},
                               });
  DenseHostVector<R> initial{{R{1}, R{2}, R{3}, R{4}}};

  SymmetricEigenParams<R> params;
  params.eigenvalue_count = 1;
  params.krylov_dimension = 3;
  params.max_iterations = 10;
  params.tolerance = R{32} * C::epsilon();
  params.spectrum = SpectrumPart::LargestAlgebraic;
  params.compute_eigenvectors = false;

  auto result = uni20::krylov::symmetric_lanczos_restarted_standard<R>(ops, initial, params, C::precision());

  ASSERT_EQ(result.eigenvalues.size(), 1);
  ASSERT_EQ(result.residual_bounds.size(), 1);
  EXPECT_EQ(result.status, 0);
  EXPECT_EQ(result.converged_count, 1);
  EXPECT_EQ(result.matvec_count, 1);
  expect_error_at_most(result.eigenvalues[0], R{3}, R{64} * C::epsilon());
  EXPECT_LT(result.residual_bounds[0], R{64} * C::epsilon());
}

UNI20_PRECISION_TEST_FOR(KrylovSymmetricLanczos, RestartedSolveUsesBreakdownToleranceForTinyResidual,
                         KrylovCases::LanczosReal)
{
  using C = TypeParam;
  using R = typename C::real_type;
  using uni20::krylov::DenseHostVector;
  using uni20::krylov::DenseHostVectorOps;
  using uni20::krylov::SpectrumPart;
  using uni20::krylov::SymmetricEigenParams;

  // Above the default threshold but below the supplied threshold.
  R const coupling = R{16} * C::epsilon();
  DenseHostVectorOps<R> ops(2, {
                                   R{1},
                                   coupling,
                                   coupling,
                                   R{2},
                               });
  DenseHostVector<R> initial{{R{1}, R{0}}};

  SymmetricEigenParams<R> params;
  params.eigenvalue_count = 1;
  params.krylov_dimension = 2;
  params.max_iterations = 10;
  params.tolerance = R{32} * C::epsilon();
  params.breakdown_tolerance = R{64} * C::epsilon();
  params.spectrum = SpectrumPart::SmallestAlgebraic;
  params.compute_eigenvectors = false;

  auto result = uni20::krylov::symmetric_lanczos_restarted_standard<R>(ops, initial, params, C::precision());

  ASSERT_EQ(result.eigenvalues.size(), 1);
  EXPECT_EQ(result.status, 0);
  EXPECT_EQ(result.converged_count, 1);
  EXPECT_EQ(result.iteration_count, 1);
  EXPECT_EQ(result.matvec_count, 1);
  expect_error_at_most(result.eigenvalues[0], R{1}, R{64} * C::epsilon());
  EXPECT_LE(result.residual_bounds[0], coupling);
}

UNI20_PRECISION_TEST_FOR(KrylovSymmetricLanczos, RestartedSolveReportsUnconvergedWhenIterationLimitIsReached,
                         KrylovCases::LanczosReal)
{
  using C = TypeParam;
  using R = typename C::real_type;
  using uni20::krylov::DenseHostVector;
  using uni20::krylov::DenseHostVectorOps;
  using uni20::krylov::SpectrumPart;
  using uni20::krylov::SymmetricEigenParams;

  DenseHostVectorOps<R> ops(8, {
                                   R{1}, R{0}, R{0}, R{0}, R{0}, R{0}, R{0}, R{0}, R{0}, R{2}, R{0}, R{0}, R{0},
                                   R{0}, R{0}, R{0}, R{0}, R{0}, R{3}, R{0}, R{0}, R{0}, R{0}, R{0}, R{0}, R{0},
                                   R{0}, R{4}, R{0}, R{0}, R{0}, R{0}, R{0}, R{0}, R{0}, R{0}, R{5}, R{0}, R{0},
                                   R{0}, R{0}, R{0}, R{0}, R{0}, R{0}, R{6}, R{0}, R{0}, R{0}, R{0}, R{0}, R{0},
                                   R{0}, R{0}, R{7}, R{0}, R{0}, R{0}, R{0}, R{0}, R{0}, R{0}, R{0}, R{8},
                               });
  DenseHostVector<R> initial{{R{1}, R{1}, R{1}, R{1}, R{1}, R{1}, R{1}, R{1}}};

  SymmetricEigenParams<R> params;
  params.eigenvalue_count = 2;
  params.krylov_dimension = 5;
  params.max_iterations = 1;
  params.tolerance = R{32} * C::epsilon();
  params.spectrum = SpectrumPart::LargestAlgebraic;
  params.compute_eigenvectors = false;

  auto result = uni20::krylov::symmetric_lanczos_restarted_standard<R>(ops, initial, params, C::precision());

  EXPECT_EQ(result.status, 1);
  EXPECT_EQ(result.eigenvalues.size(), static_cast<std::size_t>(result.converged_count));
  EXPECT_LT(result.converged_count, 2);
  EXPECT_EQ(result.matvec_count, 5);
}

TEST(KrylovSymmetricLanczos, RestartedSolveRejectsInvalidRestartDimensions)
{
  using uni20::krylov::DenseHostVector;
  using uni20::krylov::DenseHostVectorOps;
  using uni20::krylov::SymmetricEigenParams;

  DenseHostVectorOps<double> ops(3, {
                                        1.0,
                                        0.0,
                                        0.0,
                                        0.0,
                                        2.0,
                                        0.0,
                                        0.0,
                                        0.0,
                                        3.0,
                                    });
  DenseHostVector<double> initial{{1.0, 1.0, 1.0}};

  SymmetricEigenParams<double> params;
  params.eigenvalue_count = 2;
  params.krylov_dimension = 2;
  EXPECT_THROW((void)uni20::krylov::symmetric_lanczos_restarted_standard<double>(ops, initial, params),
               std::invalid_argument);

  params.krylov_dimension = 3;
  params.retained_ritz_count = 3;
  EXPECT_THROW((void)uni20::krylov::symmetric_lanczos_restarted_standard<double>(ops, initial, params),
               std::invalid_argument);

  params.retained_ritz_count = 0;
  params.max_iterations = 0;
  EXPECT_THROW((void)uni20::krylov::symmetric_lanczos_restarted_standard<double>(ops, initial, params),
               std::invalid_argument);
}

UNI20_PRECISION_TEST_FOR(KrylovSymmetricLanczos, RitzConvergenceUsesMachinePrecisionFloor, KrylovCases::LanczosReal)
{
  using C = TypeParam;
  using R = typename C::real_type;
  R const tolerance = uni20::math::sqrt(C::epsilon());
  for (R scale : {C::epsilon(), R{1}, R{1} / C::epsilon()})
  {
    R const floor = uni20::math::pow(C::epsilon(), R{2} / R{3}) * scale;
    R const tiny_ritz_value = floor / R{8};

    EXPECT_FALSE(uni20::krylov::detail::ritz_converged(tiny_ritz_value, R{2} * tolerance * floor, tolerance, scale));
    EXPECT_TRUE(uni20::krylov::detail::ritz_converged(tiny_ritz_value, tolerance * floor / R{2}, tolerance, scale));
  }
}

UNI20_PRECISION_TEST_FOR(KrylovSymmetricLanczos, HermitianProjectionImaginaryToleranceUsesLocalActionScale,
                         KrylovCases::LanczosComplex)
{
  using C = TypeParam;
  using R = typename C::real_type;
  using Complex = uni20::complex<R>;

  Complex const projected_diagonal{C::real(0), R{1000} * C::epsilon()};

  EXPECT_THROW((void)uni20::krylov::detail::hermitian_projection_scalar(projected_diagonal), std::runtime_error);
  EXPECT_NO_THROW({
    R const real_part = uni20::krylov::detail::hermitian_projection_scalar(projected_diagonal, R{1000});
    EXPECT_EQ(real_part, R{0});
  });
}

UNI20_PRECISION_TEST_FOR(KrylovSymmetricLanczos, HermitianProjectionScaleUsesRealActionNorm, KrylovCases::LanczosReal)
{
  using C = TypeParam;
  using R = typename C::real_type;
  std::vector<R> const matrix{
      R{1},
      R{0}, //
      R{0},
      R{1},
  };
  uni20::krylov::DenseHostVectorOps<R> ops(2, matrix);
  uni20::krylov::DenseHostVector<R> action{{R{3}, R{4}}};

  EXPECT_EQ((uni20::krylov::detail::hermitian_projection_scale<R>(ops, action)), R{5});
}

UNI20_PRECISION_TEST_FOR(KrylovSymmetricLanczos, SelectsLargestAlgebraicRestartShiftsByResidualBound,
                         KrylovCases::LanczosReal)
{
  using C = TypeParam;
  using R = typename C::real_type;
  using uni20::krylov::SpectrumPart;
  using uni20::krylov::SymmetricEigenParams;

  std::vector<R> values{C::real(-10), C::real(-3), C::real(-1), C::real(2), C::real(4), C::real(9)};
  std::vector<R> bounds{C::real(1), C::real(10), C::real(2), C::real(4), C::real(3), C::real(5)};

  SymmetricEigenParams<R> params;
  params.eigenvalue_count = 2;
  params.tolerance = C::real(1) / R{2};
  params.spectrum = SpectrumPart::LargestAlgebraic;

  auto selection = uni20::krylov::select_symmetric_restart(values, bounds, params, 4);

  EXPECT_EQ(selection.wanted_indices, (std::vector<std::size_t>{4, 5}));
  EXPECT_EQ(selection.shift_indices, (std::vector<std::size_t>{1, 3, 2, 0}));
  EXPECT_EQ(selection.shifts, (std::vector<R>{-R{3}, R{2}, -R{1}, -R{10}}));
  EXPECT_EQ(selection.wanted_converged, (std::vector<bool>{false, false}));
  EXPECT_EQ(selection.converged_count, 0);
}

UNI20_PRECISION_TEST_FOR(KrylovSymmetricLanczos, SelectsLargestMagnitudeRestartShiftsByResidualBound,
                         KrylovCases::LanczosReal)
{
  using C = TypeParam;
  using R = typename C::real_type;
  using uni20::krylov::SpectrumPart;
  using uni20::krylov::SymmetricEigenParams;

  std::vector<R> values{C::real(-10), C::real(-3), C::real(-1), C::real(2), C::real(4), C::real(9)};
  std::vector<R> bounds{C::real(1), C::real(10), C::real(2), C::real(4), C::real(3), C::real(5)};

  SymmetricEigenParams<R> params;
  params.eigenvalue_count = 2;
  params.tolerance = R{1};
  params.spectrum = SpectrumPart::LargestMagnitude;

  auto selection = uni20::krylov::select_symmetric_restart(values, bounds, params, 4);

  EXPECT_EQ(selection.wanted_indices, (std::vector<std::size_t>{5, 0}));
  EXPECT_EQ(selection.shift_indices, (std::vector<std::size_t>{1, 3, 4, 2}));
  EXPECT_EQ(selection.shifts, (std::vector<R>{-R{3}, R{2}, R{4}, -R{1}}));
  EXPECT_EQ(selection.wanted_converged, (std::vector<bool>{true, true}));
  EXPECT_EQ(selection.converged_count, 2);
}

UNI20_PRECISION_TEST_FOR(KrylovSymmetricLanczos, SelectsThickRestartRetainedRitzValues, KrylovCases::LanczosReal)
{
  using C = TypeParam;
  using R = typename C::real_type;
  using uni20::krylov::SpectrumPart;
  using uni20::krylov::SymmetricEigenParams;

  std::vector<R> values{C::real(-10), C::real(-3), C::real(-1), C::real(2), C::real(4), C::real(9)};
  std::vector<R> bounds{C::real(1), C::real(10), C::real(2), C::real(4), C::real(3), C::real(5)};

  SymmetricEigenParams<R> params;
  params.eigenvalue_count = 2;
  params.retained_ritz_count = 4;
  params.tolerance = C::real(1) / R{2};
  params.spectrum = SpectrumPart::LargestAlgebraic;

  auto selection = uni20::krylov::select_symmetric_restart(values, bounds, params, 4);

  EXPECT_EQ(selection.wanted_indices, (std::vector<std::size_t>{2, 3, 4, 5}));
  EXPECT_EQ(selection.shift_indices, (std::vector<std::size_t>{1, 0}));
  EXPECT_EQ(selection.shifts, (std::vector<R>{-R{3}, -R{10}}));
  EXPECT_EQ(selection.wanted_converged, (std::vector<bool>{false, false, false, false}));
  EXPECT_EQ(selection.converged_count, 0);
}

UNI20_PRECISION_TEST_FOR(KrylovSymmetricLanczos, SelectsBothEndsRestartShiftsFromMiddleByResidualBound,
                         KrylovCases::LanczosReal)
{
  using C = TypeParam;
  using R = typename C::real_type;
  using uni20::krylov::SpectrumPart;
  using uni20::krylov::SymmetricEigenParams;

  std::vector<R> values{C::real(-10), C::real(-3), C::real(-1), C::real(2), C::real(4), C::real(9)};
  std::vector<R> bounds{C::real(1), C::real(10), C::real(2), C::real(4), C::real(3), C::real(5)};

  SymmetricEigenParams<R> params;
  params.eigenvalue_count = 3;
  params.tolerance = R{1};
  params.spectrum = SpectrumPart::BothEnds;

  auto selection = uni20::krylov::select_symmetric_restart(values, bounds, params, 3);

  EXPECT_EQ(selection.wanted_indices, (std::vector<std::size_t>{0, 4, 5}));
  EXPECT_EQ(selection.shift_indices, (std::vector<std::size_t>{1, 3, 2}));
  EXPECT_EQ(selection.shifts, (std::vector<R>{-R{3}, R{2}, -R{1}}));
  EXPECT_EQ(selection.wanted_converged, (std::vector<bool>{true, true, true}));
  EXPECT_EQ(selection.converged_count, 3);
}

TEST(KrylovSymmetricLanczos, RejectsBothEndsSingleRequestedEigenvalue)
{
  using uni20::krylov::SpectrumPart;
  using uni20::krylov::SymmetricEigenParams;

  std::vector<double> values{1.0, 2.0, 3.0};
  std::vector<double> bounds{0.1, 0.1, 0.1};

  SymmetricEigenParams<double> params;
  params.eigenvalue_count = 1;
  params.spectrum = SpectrumPart::BothEnds;

  EXPECT_THROW((void)uni20::krylov::select_symmetric_restart(values, bounds, params, 1), std::invalid_argument);
}

UNI20_PRECISION_TEST_FOR(KrylovSymmetricLanczos, RestartPlanProtectsZeroBoundUnwantedRitzValues,
                         KrylovCases::LanczosReal)
{
  using C = TypeParam;
  using R = typename C::real_type;
  using uni20::krylov::SpectrumPart;
  using uni20::krylov::SymmetricEigenParams;

  std::vector<R> values{C::real(-10), C::real(-3), C::real(-1), C::real(2), C::real(4), C::real(9)};
  std::vector<R> bounds{C::real(1), C::real(0), C::real(2), C::real(0), C::real(3), C::real(5)};

  SymmetricEigenParams<R> params;
  params.eigenvalue_count = 2;
  params.spectrum = SpectrumPart::LargestAlgebraic;

  auto plan = uni20::krylov::plan_symmetric_restart(params, values, bounds, 0);

  EXPECT_EQ(plan.protected_zero_bound_count, 2);
  EXPECT_EQ(plan.protected_zero_bound_indices, (std::vector<std::size_t>{1, 3}));
  EXPECT_EQ(plan.retained_count, 4);
  EXPECT_EQ(plan.shift_count, 2);
  EXPECT_FALSE(plan.enlarged_for_partial_convergence);

  SymmetricEigenParams<R> restart_params = params;
  restart_params.retained_ritz_count = static_cast<int>(plan.retained_count);
  auto selection = uni20::krylov::select_symmetric_restart(values, bounds, restart_params, plan.shift_count,
                                                           plan.protected_zero_bound_indices);
  EXPECT_EQ(selection.shift_indices, (std::vector<std::size_t>{0}));
  EXPECT_EQ(selection.shifts, (std::vector<R>{-R{10}}));
}

UNI20_PRECISION_TEST_FOR(KrylovSymmetricLanczos, RestartPlanIncreasesRetainedBlockAfterPartialConvergence,
                         KrylovCases::LanczosReal)
{
  using C = TypeParam;
  using R = typename C::real_type;
  using uni20::krylov::SpectrumPart;
  using uni20::krylov::SymmetricEigenParams;

  std::vector<R> values{C::real(1), C::real(2), C::real(3), C::real(4), C::real(5),
                        C::real(6), C::real(7), C::real(8), C::real(9), C::real(10)};
  std::vector<R> bounds(values.size(), C::real(1));

  SymmetricEigenParams<R> params;
  params.eigenvalue_count = 4;
  params.spectrum = SpectrumPart::LargestAlgebraic;

  auto plan = uni20::krylov::plan_symmetric_restart(params, values, bounds, 2);

  EXPECT_EQ(plan.protected_zero_bound_count, 0);
  EXPECT_EQ(plan.retained_count, 6);
  EXPECT_EQ(plan.shift_count, 4);
  EXPECT_TRUE(plan.enlarged_for_partial_convergence);
}

UNI20_PRECISION_TEST_FOR(KrylovSymmetricLanczos, RestartPlanUsesSingleVectorAntiStagnationBump,
                         KrylovCases::LanczosReal)
{
  using C = TypeParam;
  using R = typename C::real_type;
  using uni20::krylov::SpectrumPart;
  using uni20::krylov::SymmetricEigenParams;

  std::vector<R> values{C::real(1), C::real(2), C::real(3), C::real(4), C::real(5), C::real(6)};
  std::vector<R> bounds(values.size(), C::real(1));

  SymmetricEigenParams<R> params;
  params.eigenvalue_count = 1;
  params.spectrum = SpectrumPart::LargestAlgebraic;

  auto plan = uni20::krylov::plan_symmetric_restart(params, values, bounds, 0);

  EXPECT_EQ(plan.retained_count, 3);
  EXPECT_EQ(plan.shift_count, 3);
  EXPECT_TRUE(plan.enlarged_for_partial_convergence);
}

TEST(KrylovSymmetricLanczos, RejectsRetainedRitzCountBelowRequestedCount)
{
  using uni20::krylov::SpectrumPart;
  using uni20::krylov::SymmetricEigenParams;

  std::vector<double> values{1.0, 2.0, 3.0};
  std::vector<double> bounds{0.1, 0.1, 0.1};

  SymmetricEigenParams<double> params;
  params.eigenvalue_count = 2;
  params.retained_ritz_count = 1;
  params.spectrum = SpectrumPart::LargestAlgebraic;

  EXPECT_THROW((void)uni20::krylov::select_symmetric_restart(values, bounds, params, 1), std::invalid_argument);
}

TEST(KrylovSymmetricLanczos, RejectsRetainedRitzCountAboveProjectedSize)
{
  using uni20::krylov::SpectrumPart;
  using uni20::krylov::SymmetricEigenParams;

  std::vector<double> values{1.0, 2.0, 3.0};
  std::vector<double> bounds{0.1, 0.1, 0.1};

  SymmetricEigenParams<double> params;
  params.eigenvalue_count = 2;
  params.retained_ritz_count = 4;
  params.spectrum = SpectrumPart::LargestAlgebraic;

  EXPECT_THROW((void)uni20::krylov::select_symmetric_restart(values, bounds, params, 1), std::invalid_argument);
}

UNI20_PRECISION_TEST_FOR(KrylovSymmetricLanczos, AppliesSymmetricQrShiftsAsOrthogonalSimilarity,
                         KrylovCases::LanczosReal)
{
  using C = TypeParam;
  using R = typename C::real_type;
  std::vector<R> diagonal{R{1}, R{2}, R{4}, R{8}};
  std::vector<R> subdiagonal{R{2} / R{5}, R{3} / R{10}, R{1} / R{5}};
  std::vector<R> shifts{R{3} / R{2}, R{7}};

  auto result = uni20::krylov::apply_symmetric_qr_shifts(diagonal, subdiagonal, shifts, C::precision());

  auto original = tridiagonal_matrix(diagonal, subdiagonal, C::precision());
  auto transformed = tridiagonal_matrix(result.diagonal, result.subdiagonal, C::precision());
  auto q_t_a_q = multiply(transpose(result.transform), multiply(original, result.transform));
  expect_matrix_near(transformed, q_t_a_q, R{256} * C::epsilon());

  auto identity = multiply(transpose(result.transform), result.transform);
  uni20::DenseMatrix<R> expected_identity(identity.rows(), identity.cols(), C::precision());
  uni20::krylov::laset(expected_identity, R{1}, R{0}, uni20::krylov::MatrixFill::All);
  expect_matrix_near(identity, expected_identity, R{64} * C::epsilon());
}

UNI20_PRECISION_TEST_FOR(KrylovSymmetricLanczos, SymmetricQrShiftsPreserveTridiagonalEigenvalues,
                         KrylovCases::LanczosReal)
{
  using C = TypeParam;
  using R = typename C::real_type;
  std::vector<R> diagonal{R{1}, R{2}, R{4}, R{8}};
  std::vector<R> subdiagonal{R{2} / R{5}, R{3} / R{10}, R{1} / R{5}};
  std::vector<R> shifts{R{3} / R{2}, R{7}};

  auto before = uni20::krylov::symmetric_tridiagonal_eigensystem(diagonal, subdiagonal, false, C::precision());
  auto shifted =
      uni20::krylov::apply_symmetric_qr_shifts(std::move(diagonal), std::move(subdiagonal), shifts, C::precision());
  auto after = uni20::krylov::symmetric_tridiagonal_eigensystem(std::move(shifted.diagonal),
                                                                std::move(shifted.subdiagonal), false, C::precision());

  ASSERT_EQ(before.eigenvalues.size(), after.eigenvalues.size());
  for (std::size_t i = 0; i < before.eigenvalues.size(); ++i)
  {
    expect_error_at_most(before.eigenvalues[i], after.eigenvalues[i], R{256} * C::epsilon());
  }
}

UNI20_PRECISION_TEST_FOR(KrylovSymmetricLanczos, CompressesRestartedBasisAndResidualThroughMatrixFreeOps,
                         KrylovCases::LanczosReal)
{
  using C = TypeParam;
  using R = typename C::real_type;
  using uni20::krylov::DenseHostVector;
  using uni20::krylov::DenseHostVectorOps;

  DenseHostVectorOps<R> ops(4, {
                                   R{1},
                                   R{0},
                                   R{0},
                                   R{0},
                                   R{0},
                                   R{1},
                                   R{0},
                                   R{0},
                                   R{0},
                                   R{0},
                                   R{1},
                                   R{0},
                                   R{0},
                                   R{0},
                                   R{0},
                                   R{1},
                               });
  std::vector<DenseHostVector<R>> basis{
      DenseHostVector<R>{{R{1}, R{0}, R{0}, R{0}}},
      DenseHostVector<R>{{R{0}, R{1}, R{0}, R{0}}},
      DenseHostVector<R>{{R{0}, R{0}, R{1}, R{0}}},
      DenseHostVector<R>{{R{0}, R{0}, R{0}, R{1}}},
  };
  DenseHostVector<R> residual{{R{10}, R{20}, R{30}, R{40}}};

  std::vector<R> diagonal{R{1}, R{2}, R{4}, R{8}};
  std::vector<R> subdiagonal{R{2} / R{5}, R{3} / R{10}, R{1} / R{5}};
  auto shifted = uni20::krylov::apply_symmetric_qr_shifts(diagonal, subdiagonal, std::vector<R>{R{3} / R{2}, R{7}},
                                                          C::precision());

  auto compressed = uni20::krylov::compress_symmetric_lanczos_restart<R>(ops, basis, residual, shifted, 2);

  ASSERT_EQ(compressed.basis.size(), 2);
  for (std::size_t column = 0; column < compressed.basis.size(); ++column)
  {
    std::vector<R> expected_column;
    expected_column.reserve(basis.size());
    for (std::size_t row = 0; row < basis.size(); ++row)
    {
      expected_column.push_back(shifted.transform[row, column]);
    }
    expect_vector_near(compressed.basis[column], expected_column, R{64} * C::epsilon());
  }

  R const sigma = shifted.transform[shifted.transform.rows() - 1, 1];
  R const beta = shifted.subdiagonal[1];
  std::vector<R> expected_residual;
  expected_residual.reserve(residual.values.size());
  for (std::size_t row = 0; row < residual.values.size(); ++row)
  {
    expected_residual.push_back(sigma * residual.values[row] + beta * shifted.transform[row, 2]);
  }
  expect_vector_near(compressed.residual, expected_residual, R{64} * C::epsilon());

  R expected_residual_norm = R{0};
  for (R value : expected_residual)
  {
    expected_residual_norm += value * value;
  }
  expected_residual_norm = uni20::math::sqrt(expected_residual_norm);

  EXPECT_EQ(compressed.diagonal, (std::vector<R>{shifted.diagonal[0], shifted.diagonal[1]}));
  EXPECT_EQ(compressed.subdiagonal, (std::vector<R>{shifted.subdiagonal[0]}));
  expect_error_at_most(compressed.residual_scale, sigma, R{8} * C::epsilon());
  expect_error_at_most(compressed.trailing_coupling, beta, R{8} * C::epsilon());
  expect_error_at_most(compressed.residual_norm, expected_residual_norm, R{64} * C::epsilon());
  EXPECT_EQ(ops.matvec_count(), 0);
}

UNI20_PRECISION_TEST_FOR(KrylovSymmetricLanczos, SolvesFullSubspaceTwoDimensionalLaplacian, KrylovCases::LanczosReal)
{
  using C = TypeParam;
  using R = typename C::real_type;
  using uni20::krylov::DenseHostVector;
  using uni20::krylov::DenseHostVectorOps;
  using uni20::krylov::SpectrumPart;
  using uni20::krylov::SymmetricEigenParams;

  std::size_t constexpr nx = 3;
  std::size_t constexpr n = nx * nx;
  DenseHostVectorOps<R> ops(n, two_dimensional_laplacian<R>(nx));
  DenseHostVector<R> initial{{R{1}, R{2}, R{3}, R{5}, R{7}, R{11}, R{13}, R{17}, R{19}}};

  SymmetricEigenParams<R> params;
  params.eigenvalue_count = 2;
  params.krylov_dimension = static_cast<int>(n);
  params.spectrum = SpectrumPart::SmallestAlgebraic;
  params.compute_eigenvectors = false;

  auto result = uni20::krylov::symmetric_lanczos_standard<R>(ops, initial, params, C::precision());
  auto exact = exact_two_dimensional_laplacian_eigenvalues<C>(nx);

  ASSERT_EQ(result.eigenvalues.size(), 2);
  ASSERT_EQ(result.residual_bounds.size(), 2);
  for (std::size_t i = 0; i < result.eigenvalues.size(); ++i)
  {
    expect_error_at_most(result.eigenvalues[i], exact[i], R{256} * C::epsilon());
    EXPECT_LT(result.residual_bounds[i], R{256} * C::epsilon());
  }
  EXPECT_EQ(result.converged_count, 2);
  EXPECT_EQ(result.status, 0);
}

UNI20_PRECISION_TEST_FOR(KrylovSymmetricLanczos, ShiftInvertSmallestAlgebraicSelectorActsInTransformedSpace,
                         KrylovCases::LanczosReal)
{
  using C = TypeParam;
  using R = typename C::real_type;
  using Scalar = typename C::scalar_type;
  using uni20::krylov::DenseHostVector;
  using uni20::krylov::DenseHostVectorOps;
  using uni20::krylov::SpectrumPart;
  using uni20::krylov::SymmetricEigenParams;
  using uni20::krylov::SymmetricSpectralTransform;
  using uni20::krylov::SymmetricSpectralTransformOptions;

  DenseHostVectorOps<Scalar> op_ops(4, {
                                           Scalar{1},
                                           Scalar{0},
                                           Scalar{0},
                                           Scalar{0},
                                           Scalar{0},
                                           Scalar{1} / Scalar{2},
                                           Scalar{0},
                                           Scalar{0},
                                           Scalar{0},
                                           Scalar{0},
                                           Scalar{1} / Scalar{4},
                                           Scalar{0},
                                           Scalar{0},
                                           Scalar{0},
                                           Scalar{0},
                                           Scalar{1} / Scalar{8},
                                       });
  DenseHostVector<Scalar> initial{{Scalar{1}, Scalar{1}, Scalar{1}, Scalar{1}}};

  SymmetricEigenParams<Scalar> params;
  params.eigenvalue_count = 2;
  params.krylov_dimension = 4;
  params.spectrum = SpectrumPart::SmallestAlgebraic;
  params.compute_eigenvectors = false;

  SymmetricSpectralTransformOptions<Scalar> options;
  options.transform = SymmetricSpectralTransform::ShiftInvert;
  options.sigma = Scalar{0};
  auto result =
      uni20::krylov::symmetric_lanczos_restarted_transformed<Scalar>(op_ops, initial, params, options, C::precision());

  ASSERT_EQ(result.status, 0);
  ASSERT_EQ(result.eigenvalues.size(), 2);
  expect_error_at_most(result.eigenvalues[0], R{8}, R{64} * C::epsilon());
  expect_error_at_most(result.eigenvalues[1], R{4}, R{64} * C::epsilon());
}

UNI20_PRECISION_TEST_FOR(KrylovSymmetricLanczos, GeneralizedRegularModeUsesBMetric, KrylovCases::LanczosReal)
{
  using C = TypeParam;
  using R = typename C::real_type;
  using Scalar = typename C::scalar_type;
  using uni20::krylov::DenseHostVector;
  using uni20::krylov::DenseHostVectorOps;
  using uni20::krylov::SpectrumPart;
  using uni20::krylov::SymmetricEigenParams;
  using uni20::krylov::SymmetricSpectralTransform;
  using uni20::krylov::SymmetricSpectralTransformOptions;

  DenseHostVectorOps<Scalar> op_ops(4, {
                                           Scalar{1},
                                           Scalar{0},
                                           Scalar{0},
                                           Scalar{0},
                                           Scalar{0},
                                           Scalar{3},
                                           Scalar{0},
                                           Scalar{0},
                                           Scalar{0},
                                           Scalar{0},
                                           Scalar{5},
                                           Scalar{0},
                                           Scalar{0},
                                           Scalar{0},
                                           Scalar{0},
                                           Scalar{7},
                                       });
  DenseHostVectorOps<Scalar> b_ops(4, {
                                          Scalar{2},
                                          Scalar{0},
                                          Scalar{0},
                                          Scalar{0},
                                          Scalar{0},
                                          Scalar{3},
                                          Scalar{0},
                                          Scalar{0},
                                          Scalar{0},
                                          Scalar{0},
                                          Scalar{5},
                                          Scalar{0},
                                          Scalar{0},
                                          Scalar{0},
                                          Scalar{0},
                                          Scalar{11},
                                      });
  DenseHostVector<Scalar> initial{{Scalar{1}, Scalar{1}, Scalar{1}, Scalar{1}}};

  SymmetricEigenParams<Scalar> params;
  params.eigenvalue_count = 2;
  params.krylov_dimension = 4;
  params.spectrum = SpectrumPart::LargestAlgebraic;
  params.compute_eigenvectors = false;

  SymmetricSpectralTransformOptions<Scalar> options;
  options.transform = SymmetricSpectralTransform::Regular;
  auto result = uni20::krylov::symmetric_lanczos_restarted_generalized_transformed<Scalar>(
      op_ops, b_ops, initial, params, options, C::precision());

  ASSERT_EQ(result.status, 0);
  ASSERT_EQ(result.eigenvalues.size(), 2);
  expect_error_at_most(result.eigenvalues[0], R{7}, R{64} * C::epsilon());
  expect_error_at_most(result.eigenvalues[1], R{5}, R{64} * C::epsilon());
}

#if UNI20_HAS_MPLAPACK_MPREAL
TEST(KrylovSymmetricLanczos, RoundsInputsAndUsesStoredToleranceAtWorkingPrecision)
{
  using R = uni20::mpreal;
  auto const low = uni20::Precision::bits(64);
  auto const p = uni20::Precision::bits(160);
  auto const high = uni20::Precision::bits(200);
  uni20::krylov::DenseHostVector<R> initial{{R(1, high), R(2, high)}};
  uni20::krylov::DenseHostVectorOps<R> ops(2, {R(1, p), R(0, p), R(0, p), R(2, p)});
  uni20::krylov::SymmetricEigenParams<R> params;
  params.tolerance = R("1e-40", low);
  params.breakdown_tolerance = R("1e-43", low);
  params.compute_eigenvectors = true;
  uni20::krylov::SymmetricSpectralTransformOptions<R> transform;
  transform.transform = uni20::krylov::SymmetricSpectralTransform::ShiftInvert;
  transform.sigma = R(1, low);
  auto solve = [&] {
    return uni20::krylov::symmetric_lanczos_restarted_transformed<R>(ops, initial, params, transform, p);
  };
  EXPECT_THROW(solve(), std::invalid_argument);
  R(1, high).swap(transform.sigma);
  R(2, low).swap(initial.values[1]);
  EXPECT_THROW(solve(), std::invalid_argument);
  EXPECT_EQ(ops.matvec_count(), 0);
  R(2, high).swap(initial.values[1]);
  auto result = solve();
  ASSERT_EQ(result.status, 0);
  EXPECT_EQ(result.eigenvalues.at(0).precision(), p);
  EXPECT_EQ(result.eigenvectors.at(0).values.at(0).precision(), p);
  expect_error_at_most(result.eigenvalues.at(0), R(3, p) / 2, R(32, p) * uni20::numeric_limits<R>::epsilon(p));
}
#endif

TEST(KrylovSymmetricLanczos, RejectsZeroInitialVector)
{
  using uni20::krylov::DenseHostVector;
  using uni20::krylov::DenseHostVectorOps;
  using uni20::krylov::SymmetricEigenParams;

  DenseHostVectorOps<double> ops(2, {
                                        1.0,
                                        0.0,
                                        0.0,
                                        2.0,
                                    });
  DenseHostVector<double> initial{{0.0, 0.0}};

  SymmetricEigenParams<double> params;
  params.eigenvalue_count = 1;
  params.krylov_dimension = 2;

  EXPECT_THROW(uni20::krylov::symmetric_lanczos_standard<double>(ops, initial, params), std::invalid_argument);
}

TEST(KrylovSymmetricLanczos, RejectsInitialVectorWithWrongDimensionBeforeMatvec)
{
  using uni20::krylov::DenseHostVector;
  using uni20::krylov::DenseHostVectorOps;
  using uni20::krylov::SymmetricEigenParams;

  DenseHostVectorOps<double> ops(3, {
                                        1.0,
                                        0.0,
                                        0.0,
                                        0.0,
                                        2.0,
                                        0.0,
                                        0.0,
                                        0.0,
                                        3.0,
                                    });
  DenseHostVector<double> initial{{1.0, 1.0}};

  SymmetricEigenParams<double> params;
  params.eigenvalue_count = 1;
  params.krylov_dimension = 2;

  EXPECT_THROW(uni20::krylov::symmetric_lanczos_standard<double>(ops, initial, params), std::invalid_argument);
  EXPECT_THROW((void)uni20::krylov::symmetric_lanczos_restarted_standard<double>(ops, initial, params),
               std::invalid_argument);
  EXPECT_EQ(ops.matvec_count(), 0);
}

} // namespace
