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

UNI20_PRECISION_TEST_FOR(KrylovDenseSubspace, SolvesSymmetricTridiagonalProjection, KrylovCases::LanczosReal)
{
  using C = TypeParam;
  using R = typename C::real_type;
  auto result = uni20::krylov::symmetric_tridiagonal_eigensystem(std::vector<R>{C::real(2), C::real(2)},
                                                                 std::vector<R>{C::real(1)}, true, C::precision());

  ASSERT_EQ(result.eigenvalues.size(), 2);
  ASSERT_EQ(result.eigenvectors.rows(), 2);
  ASSERT_EQ(result.eigenvectors.cols(), 2);
  expect_error_at_most(result.eigenvalues[0], R{1}, R{8} * C::epsilon());
  expect_error_at_most(result.eigenvalues[1], R{3}, R{8} * C::epsilon());
}

#if UNI20_HAS_FLOAT80 && !UNI20_HAS_MPLAPACK_FLOAT80
static_assert(!uni20::krylov::LanczosScalar<uni20::float80>);
static_assert(!uni20::krylov::LanczosScalar<uni20::complex<uni20::float80>>);
#endif
#if UNI20_HAS_MPREAL && !UNI20_HAS_MPLAPACK_MPREAL
static_assert(!uni20::krylov::LanczosScalar<uni20::mpreal>);
static_assert(!uni20::krylov::LanczosScalar<uni20::complex<uni20::mpreal>>);
#endif

UNI20_PRECISION_TEST_FOR(KrylovDenseSubspace, TridiagonalOrdersDisconnectedBlocksAtScale, KrylovCases::LanczosReal)
{
  using C = TypeParam;
  using R = typename C::real_type;
  constexpr auto p = C::precision();
  auto const singleton = uni20::krylov::symmetric_tridiagonal_eigensystem<R>({C::real(-3)}, {}, true, p);
  expect_equal(singleton.eigenvalues.at(0), C::real(-3));
  expect_equal((singleton.eigenvectors[0, 0]), C::real(1));
  for (R const& scale : {C::epsilon() * C::epsilon(), C::real(1) / C::epsilon()})
  {
    // A separated 2x2 block with negative coupling has eigenvalues 1 and 3.
    // The isolated site lies between them in the ordered spectrum.
    std::vector<R> d(3, C::real(2) * scale);
    std::vector<R> e{-scale, C::real(0)};
    auto const [w, z] = uni20::krylov::symmetric_tridiagonal_eigensystem(d, e, true, p);
    auto const values = uni20::krylov::symmetric_tridiagonal_eigenvalues(d, e, p);
    EXPECT_EQ(uni20::precision_of(z), p);
    R const tolerance = C::real(16) * C::epsilon();
    for (int j = 0; j < 3; ++j)
    {
      C::expect_precision(w[j]);
      C::expect_precision(values[j]);
      expect_error_at_most(w[j] / scale, C::real(j + 1), tolerance);
      expect_error_at_most(values[j] / scale, C::real(j + 1), tolerance);
      R length = C::real(0);
      for (int i = 0; i < 3; ++i)
      {
        C::expect_precision(z[i, j]);
        length += z[i, j] * z[i, j];
        R const action = C::real(2) * z[i, j] - (i < 2 ? z[1 - i, j] : C::real(0));
        expect_error_at_most(action, C::real(j + 1) * z[i, j], tolerance);
      }
      expect_error_at_most(length, C::real(1), tolerance);
    }
  }
}

#if UNI20_HAS_MPLAPACK_MPREAL
TEST(KrylovDenseSubspace, TridiagonalValidatesInputsBeforeOverwritingOutputs)
{
  using R = uni20::mpreal;
  auto const low = uni20::Precision::bits(80);
  auto const p = uni20::Precision::bits(160);
  auto const high = uni20::Precision::bits(192);
  std::vector<R> d(2, R(2, high));
  std::vector<R> e{R(1, low)};
  uni20::DenseMatrix<R> z(2, 2, low);
  z[0, 0] = R(-7, low);
  auto solve = [&](bool vectors) {
    uni20::linalg::symmetric_tridiagonal_eigen(std::span(d), std::span(e), z, vectors, p);
  };
  EXPECT_THROW(solve(true), std::invalid_argument);
  EXPECT_EQ(uni20::precision_of(z), low);
  EXPECT_EQ((z[0, 0]), -7);
  EXPECT_EQ(d.front().precision(), high);
  R(1, high).swap(e[0]);
  R(2, low).swap(d[1]);
  EXPECT_THROW(solve(false), std::invalid_argument);
  R(2, high).swap(d[1]);
  solve(false);
  EXPECT_EQ(d.front().precision(), p);
  EXPECT_EQ(uni20::precision_of(z), low);
  EXPECT_EQ((z[0, 0]), -7);
  d = std::vector<R>(2, R(2, high));
  R(1, high).swap(e[0]);
  solve(true);
  EXPECT_EQ(uni20::precision_of(z), p);
  EXPECT_EQ((z[0, 0].precision()), p);

  uni20::DenseMatrix<R> empty(0, 0, low);
  uni20::linalg::symmetric_tridiagonal_eigen(std::span<R>{}, std::span<R>{}, empty, true, p);
  EXPECT_EQ(uni20::precision_of(empty), low);
}
#endif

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
