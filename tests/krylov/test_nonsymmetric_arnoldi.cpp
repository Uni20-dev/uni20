#include <uni20/krylov/dense_host_vector.hpp>
#include <uni20/krylov/nonsymmetric_arnoldi.hpp>

#include "krylov_precision.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace
{

#ifndef UNI20_KRYLOV_MATRIX_MARKET_DIR
#define UNI20_KRYLOV_MATRIX_MARKET_DIR "."
#endif

using uni20::krylov::DenseHostVector;
using uni20::krylov::DenseHostVectorOps;
using uni20::krylov::KrylovDiagnosticsLevel;
using uni20::krylov::NonsymmetricEigenParams;
using uni20::krylov::NonsymmetricStatus;
using uni20::krylov::RitzReality;
using uni20::krylov::SpectrumPart;

template <class R> uni20::complex<R> polar_value(R radius, R angle)
{
  return {radius * uni20::math::cos(angle), radius * uni20::math::sin(angle)};
}

template <typename Complex> std::vector<Complex> transfer_like_clustered_spectrum(std::size_t dimension)
{
  using Real = typename Complex::value_type;
  if (dimension < 8)
  {
    throw std::invalid_argument("transfer-like stress matrix requires dimension at least 8");
  }

  std::vector<Complex> spectrum;
  spectrum.reserve(dimension);
  spectrum.push_back(Complex{Real{1}, Real{}});
  spectrum.push_back(polar_value(Real{249} / Real{250}, Real{19} / Real{100}));
  spectrum.push_back(polar_value(Real{993} / Real{1000}, Real{-23} / Real{100}));
  spectrum.push_back(polar_value(Real{197} / Real{200}, Real{41} / Real{100}));
  spectrum.push_back(polar_value(Real{243} / Real{250}, Real{-37} / Real{100}));
  for (std::size_t i = spectrum.size(); i < dimension; ++i)
  {
    Real const radius = Real{9} / Real{10} - Real{1} / Real{250} * static_cast<Real>(i - 5);
    Real const angle = Real{11} / Real{100} * static_cast<Real>(i + 1);
    spectrum.push_back(polar_value(std::max(radius, Real{9} / Real{20}), angle));
  }
  return spectrum;
}

template <typename Complex> std::vector<Complex> transfer_like_nonnormal_matrix(std::size_t dimension)
{
  using Real = typename Complex::value_type;

  std::vector<Complex> const spectrum = transfer_like_clustered_spectrum<Complex>(dimension);
  std::vector<Complex> matrix(dimension * dimension, Complex{});
  for (std::size_t row = 0; row < dimension; ++row)
  {
    matrix[row * dimension + row] = spectrum[row];
    for (std::size_t distance = 1; distance <= 5 && distance <= row; ++distance)
    {
      std::size_t const col = row - distance;
      Real const phase = Real{17} / Real{100} * static_cast<Real>((row + 1) * (distance + 2));
      Real const scale = Real{9} / Real{500} / static_cast<Real>(distance);
      matrix[row * dimension + col] = polar_value(scale, phase);
    }
  }
  return matrix;
}

template <class S> struct SparseMatrixMarketMatrix
{
    struct Entry
    {
        std::size_t row;
        std::size_t col;
        S value;
    };
    std::size_t rows;
    std::size_t cols;
    std::vector<Entry> entries;
};

template <class S> class SparseHostVectorOps : public uni20::krylov::DenseHostVectorAlgebra<S> {
  public:
    explicit SparseHostVectorOps(SparseMatrixMarketMatrix<S> matrix)
        : uni20::krylov::DenseHostVectorAlgebra<S>(matrix.rows), matrix_(std::move(matrix))
    {
      if (matrix_.rows != matrix_.cols) throw std::invalid_argument("expected square Matrix Market fixture");
    }

    [[nodiscard]] int matvec_count() const noexcept { return matvec_count_; }

    void matvec(DenseHostVector<S>& y, DenseHostVector<S> const& x)
    {
      if (x.values.size() != matrix_.cols || y.values.size() != matrix_.rows)
        throw std::invalid_argument("nonsymmetric Matrix Market test vector has the wrong size");
      ++matvec_count_;
      this->set_zero(y);
      for (auto const& entry : matrix_.entries)
        y.values[entry.row] += entry.value * x.values[entry.col];
    }

  private:
    SparseMatrixMarketMatrix<S> matrix_;
    int matvec_count_ = 0;
};

template <class S> SparseMatrixMarketMatrix<S> read_general_matrix_market(std::string const& path)
{
  using R = uni20::make_real_t<S>;
  std::ifstream input(path);
  if (!input)
  {
    throw std::invalid_argument("could not open Matrix Market fixture: " + path);
  }

  std::string header;
  std::getline(input, header);
  std::istringstream header_stream(header);
  std::string banner;
  std::string object;
  std::string format;
  std::string field;
  std::string symmetry;
  header_stream >> banner >> object >> format >> field >> symmetry;
  if (banner != "%%MatrixMarket" || object != "matrix" || format != "coordinate" ||
      field != (uni20::Complex<S> ? "complex" : "real") || symmetry != "general")
  {
    throw std::invalid_argument("unexpected Matrix Market fixture format");
  }

  std::string line;
  do
  {
    if (!std::getline(input, line))
    {
      throw std::invalid_argument("Matrix Market fixture is missing its size line");
    }
  }
  while (line.empty() || line[0] == '%');

  std::istringstream size_stream(line);
  std::size_t rows = 0;
  std::size_t cols = 0;
  std::size_t stored_entries = 0;
  size_stream >> rows >> cols >> stored_entries;

  SparseMatrixMarketMatrix<S> matrix{.rows = rows, .cols = cols, .entries = {}};
  matrix.entries.reserve(stored_entries);
  for (std::size_t entry_index = 0; entry_index < stored_entries; ++entry_index)
  {
    std::size_t row = 0;
    std::size_t col = 0;
    R real{}, imaginary{};
    input >> row >> col;
    uni20::read_real(input, real);
    if constexpr (uni20::Complex<S>) uni20::read_real(input, imaginary);
    if (!input) throw std::invalid_argument("invalid Matrix Market fixture entry");
    if (row == 0 || row > rows || col == 0 || col > cols)
    {
      throw std::invalid_argument("Matrix Market fixture contains an out-of-range entry");
    }
    if constexpr (uni20::Complex<S>)
      matrix.entries.push_back({row - 1, col - 1, {real, imaginary}});
    else
      matrix.entries.push_back({row - 1, col - 1, real});
  }
  return matrix;
}

template <class S> uni20::make_real_t<S> vector_norm(DenseHostVector<S> const& vector)
{
  uni20::make_real_t<S> squared{};
  for (auto const& value : vector.values)
    squared += uni20::math::abs_squared(value);
  return uni20::math::sqrt(squared);
}

template <class R>
DenseHostVector<R> projected_column(std::vector<DenseHostVector<R>> const& basis,
                                    uni20::DenseMatrix<R> const& hessenberg, std::size_t column)
{
  DenseHostVector<R> result{std::vector<R>(basis.front().values.size(), R{0})};
  for (std::size_t basis_index = 0; basis_index < basis.size(); ++basis_index)
  {
    R const coefficient = hessenberg[basis_index, column];
    for (std::size_t row = 0; row < result.values.size(); ++row)
    {
      result.values[row] += coefficient * basis[basis_index].values[row];
    }
  }
  return result;
}

template <class R>
uni20::complex<R> nearest_eigenvalue(std::vector<uni20::complex<R>> const& values, uni20::complex<R> target)
{
  if (values.empty())
  {
    throw std::invalid_argument("nearest_eigenvalue requires at least one value");
  }

  uni20::complex<R> nearest = values.front();
  R best_distance = uni20::math::abs(nearest - target);
  for (auto const& value : values)
  {
    R const distance = uni20::math::abs(value - target);
    if (distance < best_distance)
    {
      nearest = value;
      best_distance = distance;
    }
  }
  return nearest;
}

template <class Ops, class S>
uni20::make_real_t<S> relative_eigen_residual(Ops& ops, DenseHostVector<S> const& vector, S eigenvalue)
{
  using R = uni20::make_real_t<S>;
  auto applied = ops.allocate_like(vector);
  ops.matvec(applied, vector);
  for (std::size_t i = 0; i < applied.values.size(); ++i)
    applied.values[i] -= eigenvalue * vector.values[i];
  return vector_norm(applied) / std::max(R{1}, uni20::math::abs(eigenvalue) * vector_norm(vector));
}

UNI20_PRECISION_TEST_FOR(KrylovNonsymmetricArnoldi, DenseHostVectorOpsUsesConjugatedComplexInnerProduct,
                         KrylovCases::Complex)
{
  using C = TypeParam;
  using R = typename C::real_type;
  using Complex = typename C::scalar_type;

  DenseHostVectorOps<Complex> ops(2, {C::scalar(1), Complex{}, Complex{}, C::scalar(1)});
  DenseHostVector<Complex> x{{C::scalar(1, 2), C::scalar(-3, 4)}};
  DenseHostVector<Complex> y{{C::scalar(5, -7), C::scalar(2, 11)}};

  Complex const expected = uni20::conj(x.values[0]) * y.values[0] + uni20::conj(x.values[1]) * y.values[1];
  Complex const actual = ops.inner_product(x, y);

  expect_error_at_most(actual.real(), expected.real(), R{8} * C::epsilon());
  expect_error_at_most(actual.imag(), expected.imag(), R{8} * C::epsilon());
}

UNI20_PRECISION_TEST_FOR(KrylovNonsymmetricArnoldi, SolvesDenseComplexNonsymmetricProjectedProblem,
                         KrylovCases::ProjectedComplex)
{
  using C = TypeParam;
  using R = typename C::real_type;
  using Complex = uni20::complex<R>;

  uni20::DenseMatrix<Complex> matrix(2, 2);
  matrix[0, 0] = Complex{R{1}, R{2}};
  matrix[1, 0] = Complex{};
  matrix[0, 1] = Complex{R{3}, -R{1}};
  matrix[1, 1] = Complex{-R{2}, R{1} / R{2}};

  auto eigensystem = uni20::krylov::complex_nonsymmetric_eigensystem<R>(std::move(matrix), true);

  ASSERT_EQ(eigensystem.eigenvalues.size(), 2);
  auto const first = nearest_eigenvalue<R>(eigensystem.eigenvalues, Complex{R{1}, R{2}});
  auto const second = nearest_eigenvalue<R>(eigensystem.eigenvalues, Complex{-R{2}, R{1} / R{2}});
  expect_error_at_most(uni20::math::abs(first - Complex{R{1}, R{2}}), R{0}, R{64} * C::epsilon());
  expect_error_at_most(uni20::math::abs(second - Complex{-R{2}, R{1} / R{2}}), R{0}, R{64} * C::epsilon());
  ASSERT_EQ(eigensystem.right_eigenvectors.rows(), 2);
  ASSERT_EQ(eigensystem.right_eigenvectors.cols(), 2);
}

UNI20_PRECISION_TEST_FOR(KrylovNonsymmetricArnoldi, BuildsOrthonormalBasisAndArnoldiRelation,
                         KrylovCases::ProjectedReal)
{
  using C = TypeParam;
  using R = typename C::real_type;
  std::vector<R> const matrix{
      R{3},        R{2}, R{0}, R{0}, //
      R{0},        R{2}, R{1}, R{0}, //
      R{0},        R{0}, R{1}, R{4}, //
      R{1} / R{2}, R{0}, R{0}, R{1} / R{4},
  };
  DenseHostVectorOps<R> ops(4, matrix);
  DenseHostVector<R> initial{{R{1}, R{2}, R{3}, R{5}}};

  auto factorization = uni20::krylov::arnoldi_factorize<R>(ops, initial, 3);

  ASSERT_EQ(factorization.step_count, 3);
  ASSERT_FALSE(factorization.happy_breakdown);
  ASSERT_EQ(factorization.basis.size(), 4);
  ASSERT_EQ(factorization.hessenberg.rows(), 4);
  ASSERT_EQ(factorization.hessenberg.cols(), 3);
  EXPECT_EQ(factorization.op_count, 3);
  EXPECT_EQ(ops.matvec_count(), 3);

  for (std::size_t i = 0; i < factorization.basis.size(); ++i)
  {
    for (std::size_t j = 0; j < factorization.basis.size(); ++j)
    {
      R const expected = i == j ? R{1} : R{0};
      expect_error_at_most(ops.inner_product(factorization.basis[i], factorization.basis[j]), expected,
                           R{64} * C::epsilon());
    }
  }

  for (std::size_t column = 0; column < static_cast<std::size_t>(factorization.step_count); ++column)
  {
    auto applied = ops.allocate_like(initial);
    ops.matvec(applied, factorization.basis[column]);
    auto projected = projected_column(factorization.basis, factorization.hessenberg, column);
    for (std::size_t row = 0; row < applied.values.size(); ++row)
    {
      applied.values[row] -= projected.values[row];
    }
    EXPECT_LT(vector_norm(applied), R{256} * C::epsilon());
  }
}

UNI20_PRECISION_TEST_FOR(KrylovNonsymmetricArnoldi, CompressesArnoldiFactorizationThroughRealSchurRestart,
                         KrylovCases::ProjectedReal)
{
  using C = TypeParam;
  using R = typename C::real_type;
  std::vector<R> const matrix{
      R{3},        R{2}, R{0}, R{0}, //
      R{0},        R{2}, R{1}, R{0}, //
      R{0},        R{0}, R{1}, R{4}, //
      R{1} / R{2}, R{0}, R{0}, R{1} / R{4},
  };
  DenseHostVectorOps<R> ops(4, matrix);
  DenseHostVector<R> initial{{R{1}, R{2}, R{3}, R{5}}};

  auto factorization = uni20::krylov::arnoldi_factorize<R>(ops, initial, 3);
  NonsymmetricEigenParams<R> params;
  params.eigenvalue_count = 1;
  params.retained_ritz_count = 2;
  params.spectrum = SpectrumPart::LargestMagnitude;

  auto compressed = uni20::krylov::compress_real_schur_arnoldi_restart<R>(ops, factorization, params);

  ASSERT_EQ(compressed.basis.size(), compressed.schur_form.rows());
  ASSERT_EQ(compressed.schur_form.rows(), compressed.schur_form.cols());
  ASSERT_EQ(compressed.residual_coupling.size(), compressed.basis.size());
  ASSERT_EQ(compressed.eigenvalues.size(), compressed.basis.size());
  EXPECT_FALSE(compressed.happy_breakdown);
  EXPECT_GT(compressed.residual_norm, R{0});

  for (std::size_t i = 0; i < compressed.basis.size(); ++i)
  {
    for (std::size_t j = 0; j < compressed.basis.size(); ++j)
    {
      R const expected = i == j ? R{1} : R{0};
      expect_error_at_most(ops.inner_product(compressed.basis[i], compressed.basis[j]), expected,
                           R{256} * C::epsilon());
    }
  }

  for (std::size_t column = 0; column < compressed.basis.size(); ++column)
  {
    auto applied = ops.allocate_like(initial);
    ops.matvec(applied, compressed.basis[column]);

    auto expected = ops.allocate_like(initial);
    ops.set_zero(expected);
    for (std::size_t row = 0; row < compressed.basis.size(); ++row)
    {
      ops.axpy(expected, compressed.schur_form[row, column], compressed.basis[row]);
    }
    ops.axpy(expected, compressed.residual_coupling[column], compressed.residual);

    for (std::size_t row = 0; row < applied.values.size(); ++row)
    {
      applied.values[row] -= expected.values[row];
    }
    EXPECT_LT(vector_norm(applied), R{256} * C::epsilon());
  }
}

UNI20_PRECISION_TEST_FOR(KrylovNonsymmetricArnoldi, ExpandsRealSchurRestartBackToArnoldiRelation,
                         KrylovCases::ProjectedReal)
{
  using C = TypeParam;
  using R = typename C::real_type;
  std::vector<R> const matrix{
      R{3},        R{2}, R{0}, R{0}, //
      R{0},        R{2}, R{1}, R{0}, //
      R{0},        R{0}, R{1}, R{4}, //
      R{1} / R{2}, R{0}, R{0}, R{1} / R{4},
  };
  DenseHostVectorOps<R> ops(4, matrix);
  DenseHostVector<R> initial{{R{1}, R{2}, R{3}, R{5}}};

  auto factorization = uni20::krylov::arnoldi_factorize<R>(ops, initial, 3);
  NonsymmetricEigenParams<R> params;
  params.eigenvalue_count = 1;
  params.retained_ritz_count = 2;
  params.spectrum = SpectrumPart::LargestMagnitude;

  auto compressed = uni20::krylov::compress_real_schur_arnoldi_restart<R>(ops, factorization, params);
  auto retained_only = uni20::krylov::expand_real_schur_arnoldi_restart<R>(ops, compressed, 2);
  auto expanded = uni20::krylov::expand_real_schur_arnoldi_restart<R>(ops, compressed, 3);

  // Stopping immediately after compression must retain the dense residual row.
  auto stopped = uni20::krylov::expand_real_schur_arnoldi_restart<R>(ops, compressed, 2, R{1});
  ASSERT_TRUE(stopped.happy_breakdown);
  EXPECT_EQ(stopped.op_count, 0);
  auto const ritz = uni20::krylov::extract_arnoldi_ritz(stopped);
  for (std::size_t col = 0; col < 2; ++col)
  {
    auto const& y = ritz.projected_right_eigenvectors;
    auto const projection = compressed.residual_coupling[0] * y[0, col] + compressed.residual_coupling[1] * y[1, col];
    R const norm = uni20::math::hypot(uni20::math::abs(y[0, col]), uni20::math::abs(y[1, col]));
    R const expected = compressed.residual_norm * uni20::math::abs(projection) / norm;
    EXPECT_GT(expected, R{});
    expect_error_at_most(ritz.residual_bounds[col], expected, R{32} * C::epsilon());
  }

  ASSERT_EQ(retained_only.step_count, 2);
  ASSERT_FALSE(retained_only.happy_breakdown);
  ASSERT_EQ(retained_only.basis.size(), 3);
  ASSERT_EQ(retained_only.hessenberg.rows(), 3);
  ASSERT_EQ(retained_only.hessenberg.cols(), 2);
  EXPECT_EQ(retained_only.op_count, 0);

  for (std::size_t column = 0; column < static_cast<std::size_t>(retained_only.step_count); ++column)
  {
    auto applied = ops.allocate_like(initial);
    ops.matvec(applied, retained_only.basis[column]);
    auto projected = projected_column(retained_only.basis, retained_only.hessenberg, column);
    for (std::size_t row = 0; row < applied.values.size(); ++row)
    {
      applied.values[row] -= projected.values[row];
    }
    EXPECT_LT(vector_norm(applied), R{256} * C::epsilon());
  }

  ASSERT_EQ(expanded.step_count, 3);
  ASSERT_FALSE(expanded.happy_breakdown);
  ASSERT_EQ(expanded.basis.size(), 4);
  ASSERT_EQ(expanded.hessenberg.rows(), 4);
  ASSERT_EQ(expanded.hessenberg.cols(), 3);
  EXPECT_EQ(expanded.op_count, 1);

  for (std::size_t i = 0; i < expanded.basis.size(); ++i)
  {
    for (std::size_t j = 0; j < expanded.basis.size(); ++j)
    {
      R const expected = i == j ? R{1} : R{0};
      expect_error_at_most(ops.inner_product(expanded.basis[i], expanded.basis[j]), expected, R{256} * C::epsilon());
    }
  }

  for (std::size_t column = 0; column < static_cast<std::size_t>(expanded.step_count); ++column)
  {
    auto applied = ops.allocate_like(initial);
    ops.matvec(applied, expanded.basis[column]);
    auto projected = projected_column(expanded.basis, expanded.hessenberg, column);
    for (std::size_t row = 0; row < applied.values.size(); ++row)
    {
      applied.values[row] -= projected.values[row];
    }
    EXPECT_LT(vector_norm(applied), R{256} * C::epsilon());
  }
}

UNI20_PRECISION_TEST_FOR(KrylovNonsymmetricArnoldi, ReportsHappyBreakdownOnInvariantSubspace,
                         KrylovCases::ProjectedReal)
{
  using C = TypeParam;
  using R = typename C::real_type;
  std::vector<R> const matrix{
      R{2},
      R{0},
      R{0},
      R{3},
  };
  DenseHostVectorOps<R> ops(2, matrix);
  DenseHostVector<R> initial{{R{1}, R{0}}};

  auto factorization = uni20::krylov::arnoldi_factorize<R>(ops, initial, 2);

  EXPECT_EQ(factorization.step_count, 1);
  EXPECT_TRUE(factorization.happy_breakdown);
  EXPECT_EQ(factorization.basis.size(), 1);
  expect_error_at_most((factorization.hessenberg[0, 0]), R{2}, R{8} * C::epsilon());
  expect_error_at_most(factorization.residual_norm, R{0}, R{8} * C::epsilon());
}

UNI20_PRECISION_TEST_FOR(KrylovNonsymmetricArnoldi, UsesSingleArnoldiReorthogonalizationPassWhenStable,
                         KrylovCases::ProjectedReal)
{
  using C = TypeParam;
  using R = typename C::real_type;
  std::vector<R> const matrix{
      R{0},
      R{0}, //
      R{1},
      R{0},
  };
  DenseHostVectorOps<R> ops(2, matrix);
  DenseHostVector<R> initial{{R{1}, R{0}}};

  auto factorization = uni20::krylov::arnoldi_factorize<R>(ops, initial, 1);

  EXPECT_FALSE(factorization.happy_breakdown);
  EXPECT_EQ(factorization.step_count, 1);
  EXPECT_EQ(ops.inner_product_count(), 1);
  EXPECT_EQ(factorization.basis.size(), 2);
}

UNI20_PRECISION_TEST_FOR(KrylovNonsymmetricArnoldi, BreakdownThresholdScalesWithLocalRelation,
                         KrylovCases::ProjectedReal)
{
  using C = TypeParam;
  using R = typename C::real_type;
  R const scale = R{1} / C::epsilon();
  R const unit_threshold = uni20::krylov::detail::arnoldi_breakdown_threshold(R{}, R{1});
  R const large_threshold = uni20::krylov::detail::arnoldi_breakdown_threshold(R{}, scale);
  EXPECT_EQ(unit_threshold, R{10} * C::epsilon());
  EXPECT_EQ(large_threshold, unit_threshold * scale);
}

UNI20_PRECISION_TEST_FOR(KrylovNonsymmetricArnoldi, ExtractsRealRitzValuesFromInvariantSubspace,
                         KrylovCases::ProjectedReal)
{
  using C = TypeParam;
  using R = typename C::real_type;
  std::vector<R> const matrix{
      R{2}, R{0}, R{0}, //
      R{0}, R{3}, R{0}, //
      R{0}, R{0}, R{5},
  };
  DenseHostVectorOps<R> ops(3, matrix);
  DenseHostVector<R> initial{{R{1}, R{1}, R{1}}};

  auto factorization = uni20::krylov::arnoldi_factorize<R>(ops, initial, 3);
  auto ritz = uni20::krylov::extract_arnoldi_ritz(factorization, R{64} * C::epsilon());

  ASSERT_EQ(factorization.step_count, 3);
  ASSERT_TRUE(factorization.happy_breakdown);
  ASSERT_EQ(ritz.ritz_values.size(), 3);
  ASSERT_EQ(ritz.residual_bounds.size(), 3);
  ASSERT_EQ(ritz.reality.size(), 3);
  for (R const eigenvalue : {R{2}, R{3}, R{5}})
  {
    auto const nearest = nearest_eigenvalue<R>(ritz.ritz_values, uni20::complex<R>{eigenvalue, R{0}});
    expect_error_at_most(nearest.real(), eigenvalue, R{64} * C::epsilon());
    expect_error_at_most(nearest.imag(), R{0}, R{64} * C::epsilon());
  }
  for (std::size_t i = 0; i < ritz.ritz_values.size(); ++i)
  {
    EXPECT_EQ(ritz.reality[i], RitzReality::Real);
    expect_error_at_most(ritz.residual_bounds[i], R{0}, R{64} * C::epsilon());
  }
}

UNI20_PRECISION_TEST_FOR(KrylovNonsymmetricArnoldi, ExtractsComplexConjugateRitzPairFromRealOperator,
                         KrylovCases::ProjectedReal)
{
  using C = TypeParam;
  using R = typename C::real_type;
  std::vector<R> const matrix{
      R{1},
      R{2}, //
      -R{2},
      R{1},
  };
  DenseHostVectorOps<R> ops(2, matrix);
  DenseHostVector<R> initial{{R{1}, R{0}}};

  auto factorization = uni20::krylov::arnoldi_factorize<R>(ops, initial, 2);
  auto ritz = uni20::krylov::extract_arnoldi_ritz(factorization, R{64} * C::epsilon());

  ASSERT_EQ(factorization.step_count, 2);
  ASSERT_TRUE(factorization.happy_breakdown);
  ASSERT_EQ(ritz.ritz_values.size(), 2);

  auto const upper = nearest_eigenvalue<R>(ritz.ritz_values, uni20::complex<R>{R{1}, R{2}});
  auto const lower = nearest_eigenvalue<R>(ritz.ritz_values, uni20::complex<R>{R{1}, -R{2}});
  expect_error_at_most(upper.real(), R{1}, R{64} * C::epsilon());
  expect_error_at_most(upper.imag(), R{2}, R{64} * C::epsilon());
  expect_error_at_most(lower.real(), R{1}, R{64} * C::epsilon());
  expect_error_at_most(lower.imag(), -R{2}, R{64} * C::epsilon());

  for (std::size_t i = 0; i < ritz.ritz_values.size(); ++i)
  {
    EXPECT_EQ(ritz.reality[i], RitzReality::Complex);
    expect_error_at_most(ritz.residual_bounds[i], R{0}, R{64} * C::epsilon());
  }
}

UNI20_PRECISION_TEST_FOR(KrylovNonsymmetricArnoldi, MeasuresProjectedDepartureFromNormality, KrylovCases::ProjectedReal)
{
  using C = TypeParam;
  using R = typename C::real_type;
  uni20::DenseMatrix<R> normal(2, 2);
  normal[0, 0] = R{1};
  normal[1, 0] = -R{2};
  normal[0, 1] = R{2};
  normal[1, 1] = R{1};

  uni20::DenseMatrix<R> nonnormal(2, 2);
  nonnormal[0, 0] = R{1};
  nonnormal[1, 0] = R{0};
  nonnormal[0, 1] = R{10};
  nonnormal[1, 1] = R{1};

  expect_error_at_most(uni20::krylov::projected_departure_from_normality(normal), R{0}, R{8} * C::epsilon());
  EXPECT_GT(uni20::krylov::projected_departure_from_normality(nonnormal), R{1});
}

UNI20_PRECISION_TEST_FOR(KrylovNonsymmetricArnoldi, SelectsNonsymmetricRitzValuesByRequestedSpectrum,
                         KrylovCases::ProjectedReal)
{
  using C = TypeParam;
  using R = typename C::real_type;
  std::vector<uni20::complex<R>> const values{
      {R{2}, R{0}},
      {-R{4}, R{0}},
      {R{1}, R{3}},
      {R{1}, -R{3}},
  };
  NonsymmetricEigenParams<R> params;
  params.eigenvalue_count = 2;

  params.spectrum = SpectrumPart::LargestMagnitude;
  auto indices = uni20::krylov::select_nonsymmetric_ritz_indices(values, params);
  ASSERT_EQ(indices.size(), 2);
  EXPECT_EQ(indices[0], 1);
  EXPECT_EQ(indices[1], 2);

  params.spectrum = SpectrumPart::SmallestReal;
  indices = uni20::krylov::select_nonsymmetric_ritz_indices(values, params);
  ASSERT_EQ(indices.size(), 2);
  EXPECT_EQ(indices[0], 1);
  EXPECT_EQ(indices[1], 2);

  params.eigenvalue_count = 1;
  params.spectrum = SpectrumPart::LargestImaginary;
  indices = uni20::krylov::select_nonsymmetric_ritz_indices(values, params);
  ASSERT_EQ(indices.size(), 1);
  EXPECT_EQ(indices[0], 2);

  params.spectrum = SpectrumPart::LargestAlgebraic;
  EXPECT_THROW((void)uni20::krylov::select_nonsymmetric_ritz_indices(values, params), std::invalid_argument);
}

UNI20_PRECISION_TEST_FOR(KrylovNonsymmetricArnoldi, SelectsRealSchurRestartBlocksWithoutSplittingComplexPairs,
                         KrylovCases::ProjectedReal)
{
  using C = TypeParam;
  using R = typename C::real_type;
  std::vector<uni20::krylov::RealSchurBlock<R>> const blocks{
      {.begin = 0, .size = 1, .first_eigenvalue = {R{5}, R{0}}, .second_eigenvalue = {}},
      {.begin = 1, .size = 2, .first_eigenvalue = {R{1}, R{2}}, .second_eigenvalue = {R{1}, -R{2}}},
      {.begin = 3, .size = 1, .first_eigenvalue = {-R{7}, R{0}}, .second_eigenvalue = {}},
  };

  NonsymmetricEigenParams<R> params;
  params.eigenvalue_count = 2;
  params.retained_ritz_count = 2;
  params.spectrum = SpectrumPart::LargestMagnitude;
  auto selection = uni20::krylov::select_real_schur_restart_blocks(blocks, params);
  ASSERT_EQ(selection.block_indices.size(), 2);
  EXPECT_EQ(selection.block_indices[0], 2);
  EXPECT_EQ(selection.block_indices[1], 0);
  EXPECT_EQ(selection.scalar_count, 2);
  EXPECT_FALSE(selection.enlarged_to_preserve_block);

  params.eigenvalue_count = 1;
  params.retained_ritz_count = 1;
  params.spectrum = SpectrumPart::LargestImaginary;
  selection = uni20::krylov::select_real_schur_restart_blocks(blocks, params);
  ASSERT_EQ(selection.block_indices.size(), 1);
  EXPECT_EQ(selection.block_indices[0], 1);
  EXPECT_EQ(selection.scalar_count, 2);
  EXPECT_TRUE(selection.enlarged_to_preserve_block);

  params.eigenvalue_count = 1;
  params.retained_ritz_count = 3;
  params.spectrum = SpectrumPart::LargestReal;
  selection = uni20::krylov::select_real_schur_restart_blocks(blocks, params);
  ASSERT_EQ(selection.block_indices.size(), 2);
  EXPECT_EQ(selection.block_indices[0], 0);
  EXPECT_EQ(selection.block_indices[1], 1);
  EXPECT_EQ(selection.scalar_count, 3);
  EXPECT_FALSE(selection.enlarged_to_preserve_block);

  params.spectrum = SpectrumPart::LargestAlgebraic;
  EXPECT_THROW((void)uni20::krylov::select_real_schur_restart_blocks(blocks, params), std::invalid_argument);
}

UNI20_PRECISION_TEST_FOR(KrylovNonsymmetricArnoldi, ReportsPolicySpecificComplexWantedStatus,
                         KrylovCases::ProjectedReal)
{
  using C = TypeParam;
  using R = typename C::real_type;
  std::vector<R> const matrix{
      R{1},
      R{2}, //
      -R{2},
      R{1},
  };
  DenseHostVector<R> initial{{R{1}, R{0}}};

  auto solve_with_policy = [&](uni20::krylov::RealNonsymmetricPolicy policy) {
    DenseHostVectorOps<R> ops(2, matrix);
    NonsymmetricEigenParams<R> params;
    params.eigenvalue_count = 1;
    params.krylov_dimension = 2;
    params.spectrum = SpectrumPart::LargestImaginary;
    params.tolerance = R{32} * C::epsilon();
    params.compute_eigenvectors = true;
    params.real_policy = policy;
    return uni20::krylov::real_nonsymmetric_arnoldi_standard(ops, initial, params);
  };

  EXPECT_EQ(solve_with_policy(uni20::krylov::RealNonsymmetricPolicy::RequireRealEigenpairs).status,
            NonsymmetricStatus::ComplexPairEncountered);
  EXPECT_EQ(solve_with_policy(uni20::krylov::RealNonsymmetricPolicy::PromoteToComplexSuggested).status,
            NonsymmetricStatus::ComplexPromotionRecommended);
  EXPECT_EQ(solve_with_policy(uni20::krylov::RealNonsymmetricPolicy::AllowRealSchurPairs).status,
            NonsymmetricStatus::RealSchurPairRequired);
}

UNI20_PRECISION_TEST_FOR(KrylovNonsymmetricArnoldi, RealPathSuppressesEigenvectorsForMixedRealitySelection,
                         KrylovCases::ProjectedReal)
{
  using C = TypeParam;
  using R = typename C::real_type;
  std::vector<R> const matrix{
      R{5}, R{0},  R{0}, //
      R{0}, R{1},  R{2}, //
      R{0}, -R{2}, R{1},
  };
  DenseHostVectorOps<R> ops(3, matrix);
  DenseHostVector<R> initial{{R{1}, R{1}, R{0}}};
  NonsymmetricEigenParams<R> params;
  params.eigenvalue_count = 2;
  params.krylov_dimension = 3;
  params.spectrum = SpectrumPart::LargestMagnitude;
  params.tolerance = R{32} * C::epsilon();
  params.compute_eigenvectors = true;

  auto result = uni20::krylov::real_nonsymmetric_arnoldi_standard(ops, initial, params);

  ASSERT_EQ(result.eigenvalues.size(), 2);
  ASSERT_EQ(result.reality.size(), 2);
  EXPECT_EQ(result.status, NonsymmetricStatus::ComplexPairEncountered);
  EXPECT_TRUE(std::ranges::contains(result.reality, RitzReality::Real));
  EXPECT_TRUE(std::ranges::contains(result.reality, RitzReality::Complex));
  EXPECT_TRUE(result.right_eigenvectors.empty());
}

UNI20_PRECISION_TEST_FOR(KrylovNonsymmetricArnoldi, SolvesNonrestartedRealNonsymmetricDiagonalProblem,
                         KrylovCases::ProjectedReal)
{
  using C = TypeParam;
  using R = typename C::real_type;
  std::vector<R> const matrix{
      R{2}, R{0}, R{0}, //
      R{0}, R{3}, R{0}, //
      R{0}, R{0}, R{5},
  };
  DenseHostVectorOps<R> ops(3, matrix);
  DenseHostVector<R> initial{{R{1}, R{1}, R{1}}};
  NonsymmetricEigenParams<R> params;
  params.eigenvalue_count = 2;
  params.krylov_dimension = 3;
  params.spectrum = SpectrumPart::LargestReal;
  params.tolerance = R{32} * C::epsilon();
  params.compute_eigenvectors = true;
  params.diagnostics = KrylovDiagnosticsLevel::Summary;

  auto result = uni20::krylov::real_nonsymmetric_arnoldi_standard(ops, initial, params);

  ASSERT_EQ(result.status, NonsymmetricStatus::Converged);
  ASSERT_EQ(result.eigenvalues.size(), 2);
  ASSERT_EQ(result.residual_bounds.size(), 2);
  ASSERT_EQ(result.reality.size(), 2);
  ASSERT_EQ(result.right_eigenvectors.size(), 2);
  EXPECT_EQ(result.converged_count, 2);
  EXPECT_EQ(result.iteration_count, 3);
  EXPECT_EQ(result.matvec_count, 3);
  expect_error_at_most(result.eigenvalues[0].real(), R{5}, R{64} * C::epsilon());
  expect_error_at_most(result.eigenvalues[1].real(), R{3}, R{64} * C::epsilon());
  expect_error_at_most(result.eigenvalues[0].imag(), R{0}, R{64} * C::epsilon());
  expect_error_at_most(result.eigenvalues[1].imag(), R{0}, R{64} * C::epsilon());
  EXPECT_EQ(result.reality[0], RitzReality::Real);
  EXPECT_EQ(result.reality[1], RitzReality::Real);
  EXPECT_LT(relative_eigen_residual(ops, result.right_eigenvectors[0], result.eigenvalues[0].real()),
            R{64} * C::epsilon());
  EXPECT_LT(relative_eigen_residual(ops, result.right_eigenvectors[1], result.eigenvalues[1].real()),
            R{64} * C::epsilon());
  ASSERT_TRUE(result.diagnostics.has_value());
  expect_error_at_most(result.diagnostics->projected_departure_from_normality, R{0}, R{64} * C::epsilon());
}

UNI20_PRECISION_TEST_FOR(KrylovNonsymmetricArnoldi, ReportsRealHappyBreakdownBeforeRequestedEigenvalueCount,
                         KrylovCases::ProjectedReal)
{
  using C = TypeParam;
  using R = typename C::real_type;
  std::vector<R> const matrix{
      R{2}, R{0}, R{0}, //
      R{0}, R{3}, R{0}, //
      R{0}, R{0}, R{5},
  };
  DenseHostVectorOps<R> ops(3, matrix);
  DenseHostVector<R> initial{{R{0}, R{0}, R{1}}};
  NonsymmetricEigenParams<R> params;
  params.eigenvalue_count = 2;
  params.krylov_dimension = 3;
  params.spectrum = SpectrumPart::LargestReal;
  params.tolerance = R{32} * C::epsilon();
  params.compute_eigenvectors = false;
  params.diagnostics = KrylovDiagnosticsLevel::Summary;

  auto result = uni20::krylov::real_nonsymmetric_arnoldi_standard(ops, initial, params);

  EXPECT_EQ(result.status, NonsymmetricStatus::Breakdown);
  ASSERT_EQ(result.eigenvalues.size(), 1);
  ASSERT_EQ(result.residual_bounds.size(), 1);
  EXPECT_EQ(result.converged_count, 1);
  expect_error_at_most(result.eigenvalues[0].real(), R{5}, R{64} * C::epsilon());
  expect_error_at_most(result.eigenvalues[0].imag(), R{0}, R{64} * C::epsilon());
  ASSERT_TRUE(result.diagnostics.has_value());
  EXPECT_EQ(result.diagnostics->final_projected_dimension, 1);
}

UNI20_PRECISION_TEST_FOR(KrylovNonsymmetricArnoldi, SolvesNonrestartedComplexNonsymmetricDiagonalProblem,
                         KrylovCases::ProjectedComplex)
{
  using C = TypeParam;
  using R = typename C::real_type;
  using Complex = uni20::complex<R>;

  std::vector<Complex> const matrix{
      Complex{R{1}, R{1}},
      Complex{},
      Complex{},
      Complex{}, //
      Complex{},
      Complex{R{3}, R{1} / R{2}},
      Complex{},
      Complex{}, //
      Complex{},
      Complex{},
      Complex{-R{2}, R{5} / R{2}},
      Complex{}, //
      Complex{},
      Complex{},
      Complex{},
      Complex{R{1} / R{4}, -R{1} / R{10}},
  };
  DenseHostVectorOps<Complex> ops(4, matrix);
  DenseHostVector<Complex> initial{
      {Complex{R{1}, R{0}}, Complex{R{1}, -R{1} / R{2}}, Complex{-R{1} / R{4}, R{1}}, Complex{R{2}, R{1} / R{4}}}};
  NonsymmetricEigenParams<R> params;
  params.eigenvalue_count = 2;
  params.krylov_dimension = 4;
  params.spectrum = SpectrumPart::LargestMagnitude;
  params.tolerance = R{32} * C::epsilon();
  params.compute_eigenvectors = true;
  params.diagnostics = KrylovDiagnosticsLevel::Summary;

  auto result = uni20::krylov::complex_nonsymmetric_arnoldi_standard<R>(ops, initial, params);

  ASSERT_EQ(result.status, NonsymmetricStatus::Converged);
  ASSERT_EQ(result.converged_count, 2);
  ASSERT_EQ(result.eigenvalues.size(), 2);
  ASSERT_EQ(result.residual_bounds.size(), 2);
  ASSERT_EQ(result.right_eigenvectors.size(), 2);
  EXPECT_EQ(result.matvec_count, 4);
  ASSERT_TRUE(result.diagnostics.has_value());
  EXPECT_EQ(result.diagnostics->final_projected_dimension, 4);

  auto const dominant = nearest_eigenvalue<R>(result.eigenvalues, Complex{-R{2}, R{5} / R{2}});
  auto const subdominant = nearest_eigenvalue<R>(result.eigenvalues, Complex{R{3}, R{1} / R{2}});
  expect_error_at_most(uni20::math::abs(dominant - Complex{-R{2}, R{5} / R{2}}), R{0}, R{64} * C::epsilon());
  expect_error_at_most(uni20::math::abs(subdominant - Complex{R{3}, R{1} / R{2}}), R{0}, R{64} * C::epsilon());

  for (std::size_t i = 0; i < result.eigenvalues.size(); ++i)
  {
    EXPECT_LT(result.residual_bounds[i], R{64} * C::epsilon());
    EXPECT_LT(relative_eigen_residual(ops, result.right_eigenvectors[i], result.eigenvalues[i]), R{256} * C::epsilon());
  }
}

UNI20_PRECISION_TEST_FOR(KrylovNonsymmetricArnoldi, SolvesOneDimensionalComplexFullSubspaceProblem,
                         KrylovCases::ProjectedComplex)
{
  using C = TypeParam;
  using R = typename C::real_type;
  using Complex = uni20::complex<R>;

  DenseHostVectorOps<Complex> ops(1, {Complex{R{2}, -R{1} / R{2}}});
  DenseHostVector<Complex> initial{{Complex{R{1}, R{1}}}};

  NonsymmetricEigenParams<R> params;
  params.eigenvalue_count = 1;
  params.tolerance = R{32} * C::epsilon();
  params.compute_eigenvectors = true;
  params.diagnostics = KrylovDiagnosticsLevel::Summary;

  auto result = uni20::krylov::complex_nonsymmetric_arnoldi_standard<R>(ops, initial, params);

  ASSERT_EQ(result.status, NonsymmetricStatus::Converged);
  ASSERT_EQ(result.converged_count, 1);
  ASSERT_EQ(result.eigenvalues.size(), 1);
  ASSERT_EQ(result.residual_bounds.size(), 1);
  ASSERT_EQ(result.right_eigenvectors.size(), 1);
  EXPECT_EQ(result.iteration_count, 1);
  EXPECT_EQ(result.matvec_count, 1);
  EXPECT_EQ(ops.matvec_count(), 1);
  expect_error_at_most(uni20::math::abs(result.eigenvalues[0] - Complex{R{2}, -R{1} / R{2}}), R{0},
                       R{64} * C::epsilon());
  EXPECT_LT(result.residual_bounds[0], R{64} * C::epsilon());
  EXPECT_LT(relative_eigen_residual(ops, result.right_eigenvectors[0], result.eigenvalues[0]), R{64} * C::epsilon());
  ASSERT_TRUE(result.diagnostics.has_value());
  EXPECT_EQ(result.diagnostics->final_projected_dimension, 1);
}

UNI20_PRECISION_TEST_FOR(KrylovNonsymmetricArnoldi, ReportsComplexHappyBreakdownBeforeRequestedEigenvalueCount,
                         KrylovCases::ProjectedComplex)
{
  using C = TypeParam;
  using R = typename C::real_type;
  using Complex = uni20::complex<R>;

  std::vector<Complex> const matrix{
      Complex{R{1}, R{1}},
      Complex{},
      Complex{}, //
      Complex{},
      Complex{R{3}, R{1} / R{2}},
      Complex{}, //
      Complex{},
      Complex{},
      Complex{R{5}, -R{1} / R{4}},
  };
  DenseHostVectorOps<Complex> ops(3, matrix);
  DenseHostVector<Complex> initial{{Complex{}, Complex{}, Complex{R{1}, R{0}}}};
  NonsymmetricEigenParams<R> params;
  params.eigenvalue_count = 2;
  params.krylov_dimension = 3;
  params.spectrum = SpectrumPart::LargestReal;
  params.tolerance = R{32} * C::epsilon();
  params.compute_eigenvectors = false;
  params.diagnostics = KrylovDiagnosticsLevel::Summary;

  auto result = uni20::krylov::complex_nonsymmetric_arnoldi_standard<R>(ops, initial, params);

  EXPECT_EQ(result.status, NonsymmetricStatus::Breakdown);
  ASSERT_EQ(result.eigenvalues.size(), 1);
  ASSERT_EQ(result.residual_bounds.size(), 1);
  EXPECT_EQ(result.converged_count, 1);
  expect_error_at_most(result.eigenvalues[0].real(), R{5}, R{64} * C::epsilon());
  expect_error_at_most(result.eigenvalues[0].imag(), -R{1} / R{4}, R{64} * C::epsilon());
  ASSERT_TRUE(result.diagnostics.has_value());
  EXPECT_EQ(result.diagnostics->final_projected_dimension, 1);
}

UNI20_PRECISION_TEST_FOR(KrylovNonsymmetricArnoldi, ExtractsRitzValuesWithDefaultTolerances,
                         KrylovCases::ProjectedComplex)
{
  using C = TypeParam;
  using R = typename C::real_type;
  using Complex = typename C::scalar_type;
  Complex const eigenvalue{R{2}, R{3}};
  DenseHostVectorOps<Complex> ops(1, {eigenvalue});
  DenseHostVector<Complex> initial{{Complex{1}}};
  auto factorization = uni20::krylov::arnoldi_factorize<Complex>(ops, initial, 1);
  ASSERT_TRUE(factorization.happy_breakdown);

  auto ritz = uni20::krylov::extract_complex_arnoldi_ritz(factorization);

  ASSERT_EQ(ritz.ritz_values.size(), 1);
  expect_error_at_most(uni20::math::abs(ritz.ritz_values[0] - eigenvalue), R{0}, R{128} * C::epsilon());
  ASSERT_EQ(ritz.residual_bounds.size(), 1);
  EXPECT_EQ(ritz.residual_bounds[0], R{});
  ASSERT_EQ(ritz.reality.size(), 1);
  EXPECT_EQ(ritz.reality[0], RitzReality::Complex);
}

UNI20_PRECISION_TEST_FOR(KrylovNonsymmetricArnoldi, RestartedSolveConvergesOnComplexNonsymmetricDiagonalProblem,
                         KrylovCases::ProjectedComplex)
{
  using C = TypeParam;
  using R = typename C::real_type;
  using Complex = typename C::scalar_type;

  std::vector<Complex> const matrix{
      Complex{R{1}, R{1}},
      Complex{},
      Complex{},
      Complex{}, //
      Complex{},
      Complex{R{3}, R{1} / R{2}},
      Complex{},
      Complex{}, //
      Complex{},
      Complex{},
      Complex{R{-2}, R{5} / R{2}},
      Complex{}, //
      Complex{},
      Complex{},
      Complex{},
      Complex{R{1} / R{4}, R{-1} / R{10}},
  };
  DenseHostVectorOps<Complex> ops(4, matrix);
  DenseHostVector<Complex> initial{
      {Complex{R{1}, R{}}, Complex{R{1}, R{-1} / R{2}}, Complex{R{-1} / R{4}, R{1}}, Complex{R{2}, R{1} / R{4}}}};
  NonsymmetricEigenParams<R> params;
  params.eigenvalue_count = 2;
  params.retained_ritz_count = 2;
  params.krylov_dimension = 3;
  params.max_iterations = 80;
  params.spectrum = SpectrumPart::LargestMagnitude;
  params.tolerance = R{32} * C::epsilon();
  params.compute_eigenvectors = true;
  params.diagnostics = KrylovDiagnosticsLevel::Summary;

  auto result = uni20::krylov::complex_nonsymmetric_arnoldi_standard<R>(ops, initial, params);

  ASSERT_EQ(result.status, NonsymmetricStatus::Converged);
  ASSERT_EQ(result.converged_count, 2);
  ASSERT_EQ(result.eigenvalues.size(), 2);
  ASSERT_EQ(result.residual_bounds.size(), 2);
  ASSERT_EQ(result.right_eigenvectors.size(), 2);
  EXPECT_GT(result.matvec_count, params.krylov_dimension);
  ASSERT_TRUE(result.diagnostics.has_value());
  EXPECT_GT(result.diagnostics->restart_count, 0);

  NonsymmetricEigenParams<R> no_vector_params = params;
  no_vector_params.compute_eigenvectors = false;
  DenseHostVectorOps<Complex> no_vector_ops(4, matrix);
  auto no_vector_result =
      uni20::krylov::complex_nonsymmetric_arnoldi_standard<R>(no_vector_ops, initial, no_vector_params);
  ASSERT_EQ(no_vector_result.status, NonsymmetricStatus::Converged);
  EXPECT_TRUE(no_vector_result.right_eigenvectors.empty());
  int const reconstruction_axpy_count = ops.axpy_count() - no_vector_ops.axpy_count();
  EXPECT_GE(reconstruction_axpy_count, 0);
  EXPECT_LE(reconstruction_axpy_count, params.eigenvalue_count * params.krylov_dimension);

  auto nearest = [&](Complex target) {
    return uni20::math::abs(result.eigenvalues[0] - target) < uni20::math::abs(result.eigenvalues[1] - target)
               ? result.eigenvalues[0]
               : result.eigenvalues[1];
  };
  Complex const dominant = nearest(Complex{R{-2}, R{5} / R{2}});
  Complex const subdominant = nearest(Complex{R{3}, R{1} / R{2}});
  expect_error_at_most(uni20::math::abs(dominant - Complex{R{-2}, R{5} / R{2}}), R{0}, R{128} * C::epsilon());
  expect_error_at_most(uni20::math::abs(subdominant - Complex{R{3}, R{1} / R{2}}), R{0}, R{128} * C::epsilon());
}

UNI20_PRECISION_TEST_FOR(KrylovNonsymmetricArnoldi, RestartedSolveConvergesOnTransferLikeClusteredSpectrum,
                         KrylovCases::ProjectedComplex)
{
  using C = TypeParam;
  using R = typename C::real_type;
  using Complex = typename C::scalar_type;

  constexpr std::size_t dimension = 64;
  std::vector<Complex> const spectrum = transfer_like_clustered_spectrum<Complex>(dimension);
  std::vector<Complex> const matrix = transfer_like_nonnormal_matrix<Complex>(dimension);
  DenseHostVectorOps<Complex> ops(dimension, matrix);
  DenseHostVector<Complex> initial{std::vector<Complex>(dimension)};
  for (std::size_t i = 0; i < dimension; ++i)
  {
    R const real = static_cast<R>((13 * i + 5) % 29 + 1);
    R const imaginary = (static_cast<R>((7 * i + 3) % 23) - R{11}) / R{10};
    initial.values[i] = Complex{real, imaginary};
  }

  NonsymmetricEigenParams<R> params;
  params.eigenvalue_count = 3;
  params.retained_ritz_count = 8;
  params.krylov_dimension = 32;
  params.max_iterations = 900;
  params.spectrum = SpectrumPart::LargestMagnitude;
  params.tolerance = R{32} * C::epsilon();
  params.compute_eigenvectors = true;
  params.diagnostics = KrylovDiagnosticsLevel::Summary;

  auto result = uni20::krylov::complex_nonsymmetric_arnoldi_standard<R>(ops, initial, params);

  R const eigen_tolerance = R{256} * C::epsilon();
  R const residual_tolerance = R{256} * C::epsilon();
  ASSERT_EQ(result.status, NonsymmetricStatus::Converged);
  ASSERT_EQ(result.converged_count, params.eigenvalue_count);
  ASSERT_EQ(result.eigenvalues.size(), static_cast<std::size_t>(params.eigenvalue_count));
  ASSERT_EQ(result.right_eigenvectors.size(), static_cast<std::size_t>(params.eigenvalue_count));
  EXPECT_GT(result.matvec_count, params.krylov_dimension);
  EXPECT_EQ(ops.matvec_count(), result.matvec_count);
  ASSERT_TRUE(result.diagnostics.has_value());
  EXPECT_GT(result.diagnostics->restart_count, 0);
  EXPECT_TRUE(uni20::isfinite(result.diagnostics->projected_departure_from_normality));
  EXPECT_GT(result.diagnostics->projected_departure_from_normality, R{1} / R{100000});

  for (std::size_t i = 0; i < static_cast<std::size_t>(params.eigenvalue_count); ++i)
  {
    auto const nearest = std::ranges::min_element(result.eigenvalues, [&](Complex lhs, Complex rhs) {
      return uni20::math::abs(lhs - spectrum[i]) < uni20::math::abs(rhs - spectrum[i]);
    });
    ASSERT_NE(nearest, result.eigenvalues.end());
    EXPECT_LT(uni20::math::abs(*nearest - spectrum[i]), eigen_tolerance);
  }

  for (std::size_t i = 0; i < result.eigenvalues.size(); ++i)
  {
    EXPECT_LT(result.residual_bounds[i], residual_tolerance);
    EXPECT_LT(relative_eigen_residual(ops, result.right_eigenvectors[i], result.eigenvalues[i]),
              R{20} * residual_tolerance);
  }
}

UNI20_PRECISION_TEST_FOR(KrylovNonsymmetricArnoldi, RestartsUntilZeroEigenvalueConverges, KrylovCases::Projected)
{
  using C = TypeParam;
  using R = typename C::real_type;
  using S = typename C::scalar_type;
  constexpr std::size_t n = 12;
  std::vector<S> matrix(n * n);
  for (std::size_t i = 0; i < n; ++i)
    matrix[i * n + i] = S{static_cast<R>(i)};
  DenseHostVectorOps<S> ops(n, std::move(matrix));
  DenseHostVector<S> start{std::vector<S>(n, S{1})};
  NonsymmetricEigenParams<R> params;
  params.spectrum = SpectrumPart::SmallestReal;
  params.krylov_dimension = 5;
  params.retained_ritz_count = params.eigenvalue_count;
  params.max_iterations = 500;
  auto result = [&] {
    if constexpr (C::is_complex)
      return uni20::krylov::complex_nonsymmetric_arnoldi_standard<R>(ops, start, params);
    else
      return uni20::krylov::real_nonsymmetric_arnoldi_restarted_standard<R>(ops, start, params);
  }();
  ASSERT_EQ(result.status, NonsymmetricStatus::Converged);
  ASSERT_EQ(result.converged_count, 1);
  EXPECT_GT(result.matvec_count, params.krylov_dimension);
  R const tolerance = R{128} * R{11} * C::epsilon();
  expect_error_at_most(uni20::math::abs(result.eigenvalues.at(0)), R{}, tolerance);
  EXPECT_LE(result.residual_bounds.at(0), tolerance);
  auto const& vector = result.right_eigenvectors.at(0).values;
  expect_error_at_most(uni20::math::abs(vector.at(0)), R{1}, tolerance);
  R squared{};
  for (std::size_t i = 0; i < n; ++i)
    squared += uni20::math::abs_squared((static_cast<R>(i) - result.eigenvalues.at(0)) * vector.at(i));
  expect_error_at_most(uni20::math::sqrt(squared), R{}, tolerance);
}

UNI20_PRECISION_TEST_FOR(KrylovNonsymmetricArnoldi, RestartedSolveConvergesOnRealNonsymmetricDiagonalProblem,
                         KrylovCases::ProjectedReal)
{
  using C = TypeParam;
  using R = typename C::real_type;
  std::vector<R> const matrix{
      R{2}, R{0}, R{0}, R{0}, //
      R{0}, R{3}, R{0}, R{0}, //
      R{0}, R{0}, R{5}, R{0}, //
      R{0}, R{0}, R{0}, R{7},
  };
  DenseHostVectorOps<R> ops(4, matrix);
  DenseHostVector<R> initial{{R{1}, R{1}, R{1}, R{1}}};
  NonsymmetricEigenParams<R> params;
  params.eigenvalue_count = 2;
  params.retained_ritz_count = 2;
  params.krylov_dimension = 3;
  params.max_iterations = 60;
  params.spectrum = SpectrumPart::LargestReal;
  params.tolerance = R{32} * C::epsilon();
  params.compute_eigenvectors = true;
  params.diagnostics = KrylovDiagnosticsLevel::Summary;

  auto result = uni20::krylov::real_nonsymmetric_arnoldi_restarted_standard(ops, initial, params);

  ASSERT_EQ(result.status, NonsymmetricStatus::Converged);
  ASSERT_EQ(result.eigenvalues.size(), 2);
  ASSERT_EQ(result.residual_bounds.size(), 2);
  ASSERT_EQ(result.reality.size(), 2);
  ASSERT_EQ(result.right_eigenvectors.size(), 2);
  EXPECT_EQ(result.converged_count, 2);
  EXPECT_GT(result.iteration_count, params.krylov_dimension);
  EXPECT_EQ(result.matvec_count, result.iteration_count);
  EXPECT_EQ(ops.matvec_count(), result.matvec_count);
  expect_error_at_most(result.eigenvalues[0].real(), R{7}, R{256} * C::epsilon());
  expect_error_at_most(result.eigenvalues[1].real(), R{5}, R{256} * C::epsilon());
  expect_error_at_most(result.eigenvalues[0].imag(), R{0}, R{64} * C::epsilon());
  expect_error_at_most(result.eigenvalues[1].imag(), R{0}, R{64} * C::epsilon());
  NonsymmetricEigenParams<R> no_vector_params = params;
  no_vector_params.compute_eigenvectors = false;
  DenseHostVectorOps<R> no_vector_ops(4, matrix);
  auto no_vector_result =
      uni20::krylov::real_nonsymmetric_arnoldi_restarted_standard(no_vector_ops, initial, no_vector_params);
  ASSERT_EQ(no_vector_result.status, NonsymmetricStatus::Converged);
  EXPECT_TRUE(no_vector_result.right_eigenvectors.empty());
  int const reconstruction_axpy_count = ops.axpy_count() - no_vector_ops.axpy_count();
  EXPECT_GE(reconstruction_axpy_count, 0);
  EXPECT_LE(reconstruction_axpy_count, params.eigenvalue_count * params.krylov_dimension);
  EXPECT_LT(relative_eigen_residual(ops, result.right_eigenvectors[0], result.eigenvalues[0].real()),
            R{256} * C::epsilon());
  EXPECT_LT(relative_eigen_residual(ops, result.right_eigenvectors[1], result.eigenvalues[1].real()),
            R{256} * C::epsilon());
  ASSERT_TRUE(result.diagnostics.has_value());
  EXPECT_GT(result.diagnostics->restart_count, 0);
  EXPECT_EQ(result.diagnostics->op_count, result.matvec_count);
}

UNI20_PRECISION_TEST_FOR(KrylovNonsymmetricArnoldi, ReportsComplexWantedRitzValueFromRealOperator,
                         KrylovCases::ProjectedReal)
{
  using C = TypeParam;
  using R = typename C::real_type;
  std::vector<R> const matrix{
      R{1},
      R{2}, //
      -R{2},
      R{1},
  };
  DenseHostVectorOps<R> ops(2, matrix);
  DenseHostVector<R> initial{{R{1}, R{0}}};
  NonsymmetricEigenParams<R> params;
  params.eigenvalue_count = 1;
  params.krylov_dimension = 2;
  params.spectrum = SpectrumPart::LargestImaginary;
  params.tolerance = R{32} * C::epsilon();
  params.compute_eigenvectors = true;

  auto result = uni20::krylov::real_nonsymmetric_arnoldi_standard(ops, initial, params);

  ASSERT_EQ(result.status, NonsymmetricStatus::ComplexPairEncountered);
  ASSERT_EQ(result.eigenvalues.size(), 1);
  ASSERT_EQ(result.residual_bounds.size(), 1);
  ASSERT_EQ(result.reality.size(), 1);
  EXPECT_EQ(result.converged_count, 1);
  expect_error_at_most(result.eigenvalues[0].real(), R{1}, R{64} * C::epsilon());
  expect_error_at_most(result.eigenvalues[0].imag(), R{2}, R{64} * C::epsilon());
  EXPECT_EQ(result.reality[0], RitzReality::Complex);
  EXPECT_TRUE(result.right_eigenvectors.empty());
}

UNI20_PRECISION_TEST_FOR(KrylovNonsymmetricArnoldi, BuildsShortFactorizationForNepLop163Fixture,
                         KrylovCases::ProjectedReal)
{
  using C = TypeParam;
  using R = typename C::real_type;
  auto const matrix =
      read_general_matrix_market<R>(std::string(UNI20_KRYLOV_MATRIX_MARKET_DIR) + "/nep/stoch/lop163.mtx");
  ASSERT_EQ(matrix.rows, 163);
  ASSERT_EQ(matrix.cols, 163);
  ASSERT_EQ(matrix.entries.size(), 935);

  SparseHostVectorOps ops(matrix);
  DenseHostVector<R> initial{std::vector<R>(matrix.rows)};
  for (std::size_t i = 0; i < initial.values.size(); ++i)
  {
    initial.values[i] = static_cast<R>((7 * i + 3) % 17 + 1);
  }

  auto factorization = uni20::krylov::arnoldi_factorize<R>(ops, initial, 6);

  EXPECT_EQ(factorization.step_count, 6);
  EXPECT_FALSE(factorization.happy_breakdown);
  EXPECT_EQ(factorization.basis.size(), 7);
  EXPECT_EQ(factorization.op_count, 6);
  EXPECT_EQ(ops.matvec_count(), 6);
  EXPECT_GT(factorization.residual_norm, R{0});

  for (std::size_t i = 0; i < factorization.basis.size(); ++i)
  {
    for (std::size_t j = 0; j < factorization.basis.size(); ++j)
    {
      R const expected = i == j ? R{1} : R{0};
      expect_error_at_most(ops.inner_product(factorization.basis[i], factorization.basis[j]), expected,
                           R{256} * C::epsilon());
    }
  }

  auto ritz = uni20::krylov::extract_arnoldi_ritz(factorization);
  ASSERT_EQ(ritz.ritz_values.size(), 6);
  ASSERT_EQ(ritz.residual_bounds.size(), 6);
  ASSERT_EQ(ritz.reality.size(), 6);
  for (R const bound : ritz.residual_bounds)
  {
    EXPECT_TRUE(uni20::isfinite(bound));
    EXPECT_GE(bound, R{0});
  }
}

TEST(KrylovNonsymmetricArnoldi, LoadsImportedNepFixturesWithExpectedDimensions)
{
  struct Fixture
  {
      std::string path;
      std::size_t dimension = 0;
      std::size_t entry_count = 0;
  };

  std::vector<Fixture> const fixtures{
      {.path = "nep/brussel/rdb200.mtx", .dimension = 200, .entry_count = 1120},
      {.path = "nep/dwave/dwa512.mtx", .dimension = 512, .entry_count = 2480},
      {.path = "nep/dwave/dw2048.mtx", .dimension = 2048, .entry_count = 10114},
      {.path = "nep/mhd/mhd416a.mtx", .dimension = 416, .entry_count = 8562},
      {.path = "nep/olmstead/olm100.mtx", .dimension = 100, .entry_count = 396},
      {.path = "nep/olmstead/olm500.mtx", .dimension = 500, .entry_count = 1996},
      {.path = "nep/stoch/lop163.mtx", .dimension = 163, .entry_count = 935},
      {.path = "nep/tubular/tub1000.mtx", .dimension = 1000, .entry_count = 3996},
  };

  for (auto const& fixture : fixtures)
  {
    SCOPED_TRACE(fixture.path);
    auto const matrix =
        read_general_matrix_market<double>(std::string(UNI20_KRYLOV_MATRIX_MARKET_DIR) + "/" + fixture.path);
    EXPECT_EQ(matrix.rows, fixture.dimension);
    EXPECT_EQ(matrix.cols, fixture.dimension);
    EXPECT_EQ(matrix.entries.size(), fixture.entry_count);
  }
}

UNI20_PRECISION_TEST_FOR(KrylovNonsymmetricArnoldi, LoadsGeneratedComplexMatrixMarketFixture,
                         KrylovCases::ProjectedComplex)
{
  using C = TypeParam;
  using R = typename C::real_type;
  auto const matrix = read_general_matrix_market<uni20::complex<R>>(std::string(UNI20_KRYLOV_MATRIX_MARKET_DIR) +
                                                                    "/complex_phase_triangular_4.mtx");

  ASSERT_EQ(matrix.rows, 4);
  ASSERT_EQ(matrix.cols, 4);
  ASSERT_EQ(matrix.entries.size(), 7);
  EXPECT_EQ(matrix.entries.front().row, 0);
  EXPECT_EQ(matrix.entries.front().col, 0);
  expect_equal(matrix.entries.front().value, uni20::complex<R>(R{1}, R{1}));
  EXPECT_EQ(matrix.entries.back().row, 3);
  EXPECT_EQ(matrix.entries.back().col, 3);
  expect_equal(matrix.entries.back().value, uni20::complex<R>(R{1} / R{4}, -R{1} / R{10}));
}

UNI20_PRECISION_TEST_FOR(KrylovNonsymmetricArnoldi, RunsNonrestartedSolverOnNepLop163Fixture,
                         KrylovCases::ProjectedReal)
{
  using C = TypeParam;
  using R = typename C::real_type;
  auto const matrix =
      read_general_matrix_market<R>(std::string(UNI20_KRYLOV_MATRIX_MARKET_DIR) + "/nep/stoch/lop163.mtx");
  SparseHostVectorOps ops(matrix);
  DenseHostVector<R> initial{std::vector<R>(matrix.rows)};
  for (std::size_t i = 0; i < initial.values.size(); ++i)
  {
    initial.values[i] = (11 * i + 5) % 23 + 1;
  }

  NonsymmetricEigenParams<R> params;
  params.eigenvalue_count = 3;
  params.krylov_dimension = 10;
  params.spectrum = SpectrumPart::LargestMagnitude;
  params.compute_eigenvectors = false;
  params.diagnostics = KrylovDiagnosticsLevel::Summary;

  auto result = uni20::krylov::real_nonsymmetric_arnoldi_standard(ops, initial, params);

  ASSERT_EQ(result.eigenvalues.size(), 3);
  ASSERT_EQ(result.residual_bounds.size(), 3);
  ASSERT_EQ(result.reality.size(), 3);
  EXPECT_EQ(result.iteration_count, 10);
  EXPECT_EQ(result.matvec_count, 10);
  EXPECT_EQ(ops.matvec_count(), 10);
  EXPECT_TRUE(result.right_eigenvectors.empty());
  ASSERT_TRUE(result.diagnostics.has_value());
  EXPECT_EQ(result.diagnostics->op_count, 10);
  EXPECT_EQ(result.diagnostics->final_projected_dimension, 10);
  ASSERT_EQ(result.diagnostics->final_ritz_values.size(), 10);
  ASSERT_EQ(result.diagnostics->final_ritz_bounds.size(), 10);
  EXPECT_TRUE(uni20::isfinite(result.diagnostics->projected_departure_from_normality));
  EXPECT_GE(result.diagnostics->projected_departure_from_normality, R{0});
  for (R const bound : result.residual_bounds)
  {
    EXPECT_TRUE(uni20::isfinite(bound));
    EXPECT_GE(bound, R{0});
  }
}

UNI20_PRECISION_TEST_FOR(KrylovNonsymmetricArnoldi, RunsComplexSolverOnGeneratedMatrixMarketFixture,
                         KrylovCases::ProjectedComplex)
{
  using C = TypeParam;
  using R = typename C::real_type;
  using Complex = uni20::complex<R>;

  auto const matrix = read_general_matrix_market<uni20::complex<R>>(std::string(UNI20_KRYLOV_MATRIX_MARKET_DIR) +
                                                                    "/complex_phase_triangular_4.mtx");
  SparseHostVectorOps ops(matrix);
  DenseHostVector<Complex> initial{
      {Complex{R{1}, R{0}}, Complex{R{1}, -R{1} / R{2}}, Complex{-R{1} / R{4}, R{1}}, Complex{R{2}, R{1} / R{4}}}};

  NonsymmetricEigenParams<R> params;
  params.eigenvalue_count = 2;
  params.krylov_dimension = 4;
  params.spectrum = SpectrumPart::LargestMagnitude;
  params.tolerance = R{32} * C::epsilon();
  params.compute_eigenvectors = true;
  params.diagnostics = KrylovDiagnosticsLevel::Summary;

  auto result = uni20::krylov::complex_nonsymmetric_arnoldi_standard<R>(ops, initial, params);

  ASSERT_EQ(result.status, NonsymmetricStatus::Converged);
  ASSERT_EQ(result.converged_count, 2);
  ASSERT_EQ(result.eigenvalues.size(), 2);
  ASSERT_EQ(result.residual_bounds.size(), 2);
  ASSERT_EQ(result.right_eigenvectors.size(), 2);
  EXPECT_EQ(result.iteration_count, 4);
  EXPECT_EQ(result.matvec_count, 4);
  EXPECT_EQ(ops.matvec_count(), 4);

  auto const dominant = nearest_eigenvalue<R>(result.eigenvalues, Complex{-R{2}, R{5} / R{2}});
  auto const subdominant = nearest_eigenvalue<R>(result.eigenvalues, Complex{R{3}, R{1} / R{2}});
  expect_error_at_most(uni20::math::abs(dominant - Complex{-R{2}, R{5} / R{2}}), R{0}, R{64} * C::epsilon());
  expect_error_at_most(uni20::math::abs(subdominant - Complex{R{3}, R{1} / R{2}}), R{0}, R{64} * C::epsilon());

  ASSERT_TRUE(result.diagnostics.has_value());
  EXPECT_EQ(result.diagnostics->op_count, 4);
  EXPECT_EQ(result.diagnostics->final_projected_dimension, 4);
  EXPECT_TRUE(uni20::isfinite(result.diagnostics->projected_departure_from_normality));
  for (std::size_t i = 0; i < result.eigenvalues.size(); ++i)
  {
    EXPECT_LT(result.residual_bounds[i], R{64} * C::epsilon());
    EXPECT_LT(relative_eigen_residual(ops, result.right_eigenvectors[i], result.eigenvalues[i]), R{256} * C::epsilon());
  }
}

} // namespace
