#include "krylov_precision.hpp"
#include <uni20/core/math.hpp>
#include <uni20/krylov/dense_host_vector.hpp>
#include <uni20/krylov/dense_subspace.hpp>
#include <uni20/krylov/nonsymmetric_arnoldi.hpp>
#include <uni20/linalg/ops/matrix_set.hpp>

#include <algorithm>
#include <gtest/gtest.h>

#include <cmath>
#include <complex>
#include <stdexcept>
#include <utility>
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

TEST(KrylovDenseSubspace, RejectsInconsistentTridiagonalSizes)
{
  std::vector<double> const diagonal{1, 2}, too_long{1, 2};
  EXPECT_THROW(uni20::krylov::symmetric_tridiagonal_eigenvalues(diagonal, too_long), std::invalid_argument);
  EXPECT_THROW(uni20::krylov::symmetric_tridiagonal_eigensystem(diagonal, too_long, false), std::invalid_argument);
}

UNI20_PRECISION_TEST_FOR(KrylovDenseSubspace, TridiagonalEigenpairsResolveSmallGap, KrylovCases::LanczosReal)
{
  using C = TypeParam;
  using R = typename C::real_type;
  auto const gap = C::gap();
  auto const one = C::real(1);
  R const coupling = gap / C::real(4);
  std::vector<R> const d{one, one + gap}, e{coupling};
  auto const p = C::precision();
  auto const values = uni20::krylov::symmetric_tridiagonal_eigenvalues(d, e, p);
  auto const without = uni20::krylov::symmetric_tridiagonal_eigensystem(d, e, false, p);
  EXPECT_EQ(without.eigenvectors.rows(), 0);
  EXPECT_EQ(without.eigenvectors.cols(), 0);
  auto const [w, z] = uni20::krylov::symmetric_tridiagonal_eigensystem(d, e, true, p);
  ASSERT_EQ(z.rows(), 2);
  ASSERT_EQ(z.cols(), 2);
  R const center = one + gap / C::real(2);
  R const radius = coupling * uni20::math::sqrt(C::real(5));
  R const bound = C::real(16) * C::epsilon();
  for (auto const* spectrum : {&values, &without.eigenvalues, &w})
  {
    ASSERT_EQ(spectrum->size(), 2);
    EXPECT_TRUE((*spectrum)[1] - (*spectrum)[0] > gap);
    expect_error_at_most((*spectrum)[0], center - radius, bound);
    expect_error_at_most((*spectrum)[1], center + radius, bound);
  }
  for (int j = 0; j < 2; ++j)
  {
    for (int i = 0; i < 2; ++i)
      expect_error_at_most(d[i] * z[i, j] + coupling * z[1 - i, j], w[j] * z[i, j], bound);
    expect_error_at_most(z[0, j] * z[0, j] + z[1, j] * z[1, j], one, bound);
  }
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

// Check the logical matrix, including the row-major Schur adapter.
template <class Matrix, class Schur, class Real>
void expect_schur_reconstruction(Matrix const& a, Schur const& schur, Real tolerance)
{
  auto const& q = schur.schur_vectors;
  auto const& t = schur.schur_form;
  auto const n = a.rows();
  ASSERT_EQ(q.rows(), n);
  ASSERT_EQ(q.cols(), n);
  ASSERT_EQ(t.rows(), n);
  ASSERT_EQ(t.cols(), n);
  for (uni20::index_type i = 0; i < n; ++i)
    for (uni20::index_type j = 0; j < n; ++j)
    {
      typename Matrix::value_type value{};
      for (uni20::index_type k = 0; k < n; ++k)
        for (uni20::index_type l = 0; l < n; ++l)
          value += q[i, k] * t[k, l] * uni20::conj(q[j, l]);
      expect_error_at_most(value, a[i, j], tolerance);
    }
}

UNI20_PRECISION_TEST_FOR(KrylovDenseSubspace, RealSchurPreservesComplexBlocks, KrylovCases::ProjectedReal)
{
  using C = TypeParam;
  using R = typename C::real_type;
  using Z = uni20::complex<R>;
  auto const tol = R{32} * C::epsilon();
  uni20::DenseMatrix<R> a(2, 2);
  a[0, 0] = a[1, 1] = R{1};
  a[0, 1] = R{2};
  a[1, 0] = -R{2};
  auto const schur = uni20::krylov::real_schur(a, true);
  ASSERT_EQ(schur.blocks.size(), 1);
  EXPECT_EQ(schur.blocks.front().begin, 0);
  EXPECT_EQ(schur.blocks.front().size, 2);
  ASSERT_EQ(schur.eigenvalues.size(), 2);
  expect_error_at_most(schur.eigenvalues[0], Z{1, 2}, tol);
  expect_error_at_most(schur.eigenvalues[1], Z{1, -2}, tol);
  expect_schur_reconstruction(a, schur, tol);

  uni20::DenseMatrix<R> h(3, 3);
  h[0, 0] = h[1, 1] = R{1};
  h[0, 1] = R{2};
  h[1, 0] = -R{2};
  h[0, 2] = R{0.5};
  h[1, 2] = R{3};
  h[2, 2] = R{4};
  auto const hess = uni20::krylov::real_hessenberg_schur(h, true);
  ASSERT_EQ(hess.blocks.size(), 2);
  ASSERT_EQ(hess.eigenvalues.size(), 3);
  expect_error_at_most(hess.eigenvalues[0], Z{1, 2}, tol);
  expect_error_at_most(hess.eigenvalues[1], Z{1, -2}, tol);
  expect_error_at_most(hess.eigenvalues[2], Z{4}, tol);
  expect_schur_reconstruction(h, hess, tol);
}

UNI20_PRECISION_TEST_FOR(KrylovDenseSubspace, ComputesLayoutRightSchurForLogicalMatrix, KrylovCases::ProjectedReal)
{
  using C = TypeParam;
  using R = typename C::real_type;
  uni20::krylov::RightMatrix<R> a(2, 2);
  a[0, 0] = R{1};
  a[0, 1] = R{10};
  a[1, 0] = R{0};
  a[1, 1] = R{2};
  auto const result = uni20::krylov::real_schur_layout_right(a, true);
  ASSERT_EQ(result.eigenvalues.size(), 2);
  for (auto const& value : result.eigenvalues)
    expect_error_at_most(value.imag(), R{}, R{8} * C::epsilon());
  expect_schur_reconstruction(a, result, R{32} * C::epsilon());
}

UNI20_PRECISION_TEST_FOR(KrylovDenseSubspace, ReordersRealSchurComplexBlockAsUnit, KrylovCases::ProjectedReal)
{
  using C = TypeParam;
  using R = typename C::real_type;
  using Z = uni20::complex<R>;
  // Supply the Schur form directly so the provider cannot put the pair first.
  uni20::DenseMatrix<R> a(3, 3), q(3, 3);
  a[0, 0] = R{5};
  a[1, 1] = a[2, 2] = R{1};
  a[2, 1] = -R{2};
  a[1, 2] = R{2};
  q[0, 0] = q[1, 1] = q[2, 2] = R{1};
  uni20::krylov::RealSchurDecomposition<R> schur{
      .schur_form = a,
      .schur_vectors = std::move(q),
      .eigenvalues = {Z{5}, Z{1, 2}, Z{1, -2}},
      .blocks = {{.begin = 0, .size = 1, .first_eigenvalue = Z{5}},
                 {.begin = 1, .size = 2, .first_eigenvalue = Z{1, 2}, .second_eigenvalue = Z{1, -2}}}};
  auto const reordered = uni20::krylov::reorder_real_schur(std::move(schur), {1});
  ASSERT_EQ(reordered.blocks.size(), 2);
  EXPECT_EQ(reordered.blocks[0].begin, 0);
  EXPECT_EQ(reordered.blocks[0].size, 2);
  EXPECT_EQ(reordered.blocks[1].begin, 2);
  ASSERT_EQ(reordered.eigenvalues.size(), 3);
  auto const tol = R{32} * C::epsilon();
  expect_error_at_most(reordered.eigenvalues[0], Z{1, 2}, tol);
  expect_error_at_most(reordered.eigenvalues[1], Z{1, -2}, tol);
  // The block list and eigenvalues are permuted separately from the factors.
  expect_error_at_most(reordered.schur_form[2, 2], R{5}, tol);
  expect_schur_reconstruction(a, reordered, tol);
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

  auto result = uni20::krylov::real_nonsymmetric_eigensystem(matrix, true);

  ASSERT_EQ(result.eigenvalues.size(), 2);
  expect_error_at_most(result.eigenvalues[0].real(), R{1}, R{8} * C::epsilon());
  expect_error_at_most(uni20::math::abs(result.eigenvalues[0].imag()), R{2}, R{8} * C::epsilon());
  expect_error_at_most(result.eigenvalues[1].real(), R{1}, R{8} * C::epsilon());
  expect_error_at_most(uni20::math::abs(result.eigenvalues[1].imag()), R{2}, R{8} * C::epsilon());
  EXPECT_EQ(result.right_eigenvectors.rows(), 2);
  EXPECT_EQ(result.right_eigenvectors.cols(), 2);
  expect_error_at_most(result.eigenvalues[1], uni20::conj(result.eigenvalues[0]), R{8} * C::epsilon());
  for (int j = 0; j < 2; ++j)
  {
    auto const& vectors = result.right_eigenvectors;
    for (int i = 0; i < 2; ++i)
      expect_error_at_most(matrix[i, 0] * vectors[0, j] + matrix[i, 1] * vectors[1, j],
                           result.eigenvalues[j] * vectors[i, j], R{32} * C::epsilon());
  }
}

UNI20_PRECISION_TEST_FOR(KrylovDenseSubspace, RealEigenvaluesWithoutVectors, KrylovCases::ProjectedReal)
{
  using C = TypeParam;
  using R = typename C::real_type;
  uni20::DenseMatrix<R> matrix(3, 3);
  matrix[0, 0] = R{3};
  matrix[1, 1] = -R{1};
  matrix[2, 2] = R{2};
  auto result = uni20::krylov::real_nonsymmetric_eigensystem(matrix, false);
  ASSERT_EQ(result.eigenvalues.size(), 3);
  EXPECT_EQ(result.right_eigenvectors.rows(), 0);
  EXPECT_EQ(result.right_eigenvectors.cols(), 0);
  std::ranges::sort(result.eigenvalues, [](auto const& lhs, auto const& rhs) { return lhs.real() < rhs.real(); });
  expect_error_at_most(result.eigenvalues[0].real(), -R{1}, R{8} * C::epsilon());
  expect_error_at_most(result.eigenvalues[1].real(), R{2}, R{8} * C::epsilon());
  expect_error_at_most(result.eigenvalues[2].real(), R{3}, R{8} * C::epsilon());

  uni20::DenseMatrix<R> pair(2, 2);
  pair[0, 0] = pair[0, 1] = R{1};
  pair[1, 1] = R{1} + C::gap();
  auto values = uni20::krylov::real_nonsymmetric_eigensystem(pair, false).eigenvalues;
  ASSERT_EQ(values.size(), 2);
  if (values[0].real() > values[1].real()) std::swap(values[0], values[1]);
  expect_error_at_most(values[0].real(), R{1}, R{8} * C::epsilon());
  expect_error_at_most(values[1].real(), R{1} + C::gap(), R{8} * C::epsilon());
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

UNI20_PRECISION_TEST_FOR(KrylovDenseSubspace, ComplexTriangularEigenvaluesAndSchurForm, KrylovCases::ProjectedComplex)
{
  using C = TypeParam;
  using R = typename C::real_type;
  using Z = uni20::complex<R>;
  R const gap = C::gap();
  auto const check = [&](Z first, Z second, Z offdiagonal) {
    uni20::DenseMatrix<Z> a(2, 2);
    a[0, 0] = first;
    a[1, 1] = second;
    a[0, 1] = offdiagonal;
    auto const eig = uni20::krylov::complex_nonsymmetric_eigensystem<R>(a, true);
    auto const schur = uni20::krylov::complex_schur<R>(a, true);
    ASSERT_EQ(eig.right_eigenvectors.rows(), 2);
    ASSERT_EQ(eig.right_eigenvectors.cols(), 2);
    for (auto const* values : {&eig.eigenvalues, &schur.eigenvalues})
    {
      ASSERT_EQ(values->size(), 2);
      for (auto const& expected : {first, second})
        EXPECT_TRUE(std::min(uni20::math::abs((*values)[0] - expected), uni20::math::abs((*values)[1] - expected)) <=
                    R{8} * C::epsilon());
    }
    expect_schur_reconstruction(a, schur, R{32} * C::epsilon());
  };
  check(Z{1, 2}, Z{-2, 0.5}, Z{3, -1});
  check(Z{1 + gap, 1 + gap}, Z{1 + 2 * gap, 1 + 2 * gap}, Z{gap, -gap});
}

UNI20_PRECISION_TEST_FOR(KrylovDenseSubspace, ReordersComplexSchurEntries, KrylovCases::ProjectedComplex)
{
  using C = TypeParam;
  using R = typename C::real_type;
  using Z = uni20::complex<R>;
  auto const gap = C::gap();
  for (bool nearby : {false, true})
  {
    uni20::DenseMatrix<Z> a(3, 3);
    if (nearby)
    {
      for (int i = 0; i < 3; ++i)
      {
        R const value = R{1} + (i + 1) * gap;
        a[i, i] = Z{value, value};
      }
    }
    else
    {
      a[0, 0] = Z{1, 2};
      a[1, 1] = Z{-2, 0.5};
      a[2, 2] = Z{3, -1};
      a[0, 1] = Z{0.5, -0.25};
      a[0, 2] = Z{-1, 0.75};
      a[1, 2] = Z{0.25, 1};
    }
    auto schur = uni20::krylov::complex_schur<R>(a, true);
    ASSERT_EQ(schur.eigenvalues.size(), 3);
    auto const target = a[2, 2];
    auto const match = std::ranges::find_if(schur.eigenvalues,
                                            [&](Z x) { return uni20::math::abs(x - target) <= R{8} * C::epsilon(); });
    ASSERT_NE(match, schur.eigenvalues.end());
    auto const index = static_cast<std::size_t>(match - schur.eigenvalues.begin());
    auto const reordered = uni20::krylov::reorder_complex_schur(std::move(schur), {index});
    ASSERT_EQ(reordered.eigenvalues.size(), 3);
    expect_error_at_most(reordered.eigenvalues.front(), target, R{16} * C::epsilon());
    expect_schur_reconstruction(a, reordered, R{64} * C::epsilon());
  }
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
  ASSERT_EQ(reordered.blocks.size(), 3);
  EXPECT_EQ(reordered.blocks.front().size, 1);
  expect_schur_reconstruction(matrix, reordered, R{64} * C::epsilon());

  // The leading block must be distinguishable from its neighbour at this precision.
  uni20::DenseMatrix<R> diagonal(3, 3);
  diagonal[0, 0] = R{1};
  diagonal[1, 1] = R{1} + delta;
  diagonal[2, 2] = R{2};
  auto close = uni20::krylov::real_schur(diagonal, true);
  ASSERT_EQ(close.blocks.size(), 3);
  auto const target = std::ranges::find_if(close.blocks, [&](auto const& block) {
    return uni20::math::abs(block.first_eigenvalue.real() - diagonal[1, 1]) <= R{8} * C::epsilon();
  });
  ASSERT_NE(target, close.blocks.end());
  auto const index = static_cast<std::size_t>(target - close.blocks.begin());
  auto const leading = uni20::krylov::reorder_real_schur(std::move(close), {index});
  ASSERT_EQ(leading.eigenvalues.size(), 3);
  expect_error_at_most(leading.eigenvalues.front().real(), diagonal[1, 1], R{8} * C::epsilon());
  expect_schur_reconstruction(diagonal, leading, R{32} * C::epsilon());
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
  ASSERT_EQ(schur.blocks.size(), 3);
  expect_schur_reconstruction(hessenberg, schur, R{32} * C::epsilon());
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
