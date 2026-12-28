#pragma once

#include <array>
#include <gtest/gtest.h>
#include <uni20/linalg/ops/self_adjoint_eigh.hpp>

namespace uni20::test
{
// OpenBLAS 0.3.26 SSYEVR on [1, 5) returns INFO = 1 on the first matrix
// and INFO = 0 with nonorthogonal eigenvectors on the second (#530).
inline auto graded_gram_matrices()
{
  DenseMatrix<float> a(5, 5);
  a[0, 0] = 0x1.a63418p+1f;
  a[1, 1] = 0x1.9e5aaep-13f;
  a[2, 2] = 0x1.07bf7cp-23f;
  a[3, 3] = 0x1.a7621ep-36f;
  a[4, 4] = 0x1.151facp-47f;
  a[0, 2] = a[2, 0] = 0x1.78af22p-13f;
  a[0, 4] = a[4, 0] = -0x1.8fc31ep-24f;
  a[1, 3] = a[3, 1] = 0x1.0d75c8p-27f;
  a[2, 4] = a[4, 2] = 0x1.654fdcp-39f;
  DenseMatrix<float> b(5, 5);
  b[0, 0] = 0x1.543296p+2f;
  b[1, 1] = 0x1.b60958p-11f;
  b[2, 2] = 0x1.8fb848p-23f;
  b[3, 3] = 0x1.ae6918p-34f;
  b[4, 4] = 0x1.26d652p-45f;
  b[0, 2] = b[2, 0] = -0x1.308a64p-11f;
  b[0, 4] = b[4, 0] = 0x1.7f1p-35f;
  b[1, 3] = b[3, 1] = -0x1.e86968p-23f;
  b[2, 4] = b[4, 2] = 0x1.5a996cp-37f;
  return std::array{std::move(a), std::move(b)};
}

inline void check_graded_gram_eigenpairs(DenseMatrix<float> const& a, auto const& values, auto const& vectors)
{
  auto const full = linalg::eigh(a, linalg::EighDriver::DivideAndConquer);
  ASSERT_EQ(values.extent(0), 4);
  ASSERT_EQ(vectors.extent(0), 5);
  ASSERT_EQ(vectors.extent(1), 4);
  auto const unit = 5 * numeric_limits<float>::epsilon();
  auto const tolerance = 4 * unit * full.eigenvalues[4];
  for (int j = 0; j < 4; ++j)
  {
    auto const lambda = full.eigenvalues[j + 1];
    EXPECT_NEAR(values[j], lambda, tolerance);
    if (j > 0)
    {
      EXPECT_LE(values[j - 1], values[j]);
    }
    for (int i = 0; i < 5; ++i)
    {
      float product = 0;
      for (int k = 0; k < 5; ++k)
        product += a[i, k] * vectors[k, j];
      EXPECT_LE(math::abs(product - values[j] * vectors[i, j]), tolerance);
    }
    for (int k = 0; k <= j; ++k)
    {
      float inner = 0;
      for (int i = 0; i < 5; ++i)
        inner += vectors[i, j] * vectors[i, k];
      EXPECT_NEAR(inner, float(j == k), 4 * unit);
    }
  }
}
} // namespace uni20::test
