#pragma once

#include <gtest/gtest.h>
#include <uni20/linalg/ops/self_adjoint_eigh.hpp>

namespace uni20::test
{
// The upper triangle gives INFO = 1 in OpenBLAS 0.3.26 SSYEVR for indices [1, 5) (#530).
inline auto graded_gram_matrix()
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
  return a;
}

inline void check_graded_gram_eigenpairs(DenseMatrix<float> const& a, auto const& values, auto const& vectors)
{
  auto const full = linalg::eigh(a, linalg::EighDriver::DivideAndConquer);
  ASSERT_EQ(values.extent(0), 4);
  ASSERT_EQ(vectors.extent(0), 5);
  ASSERT_EQ(vectors.extent(1), 4);
  auto const tolerance = 16 * numeric_limits<float>::epsilon() * full.eigenvalues[4];
  for (int j = 0; j < 4; ++j)
  {
    auto const lambda = full.eigenvalues[j + 1];
    EXPECT_NEAR(values[j], lambda, tolerance);
    float norm = 0;
    for (int i = 0; i < 5; ++i)
    {
      float product = 0;
      for (int k = 0; k < 5; ++k)
        product += a[i, k] * vectors[k, j];
      EXPECT_LE(math::abs(product - lambda * vectors[i, j]), tolerance);
      norm += vectors[i, j] * vectors[i, j];
    }
    EXPECT_NEAR(norm, 1.f, 16 * numeric_limits<float>::epsilon());
  }
}
} // namespace uni20::test
