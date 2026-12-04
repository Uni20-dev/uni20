#pragma once

#include <uni20/core/math.hpp>
#include <uni20/linalg/ops/nonsymmetric_eigen.hpp>
#include <uni20/tensor/tensor.hpp>

#include <gtest/gtest.h>

#include <array>
#include <span>

namespace uni20::test
{

template <class R> void expect_geev_conjugate_columns(R const& one)
{
  using C = complex<R>;
  auto const p = precision_of(one);
  auto const zero = scalar_at_precision<R>(0, p);
  // The unscaled eigenvalues are near 100 and 1 +/- 0.1i. Scaling preserves their vectors.
  for (R const& scale : {one, math::nextafter(zero, one)})
  {
    SCOPED_TRACE(scale == one ? "unit scale" : "smallest positive scale");
    DenseMatrix<R> a(3, 3, p);
    a[1, 0] = a[2, 1] = scale;
    a[0, 2] = 101 * scale;
    a[1, 2] = -201 * scale;
    a[2, 2] = 102 * scale;
    std::array<C, 3> w;
    DenseMatrix<C> v(3, 3, p);
    linalg::nonsymmetric_eigen(linalg::LapackBackend{}, a, std::span<C>{w}, v, true);

    int const first = w[0].real() > 50 * scale ? 1 : 0;
    EXPECT_EQ(w[first + 1], uni20::conj(w[first]));
    EXPECT_FALSE(math::signbit(w[first].imag()));
    EXPECT_TRUE(math::signbit(w[first + 1].imag()));
    if (scale == one)
    {
      EXPECT_GT(w[first].imag(), zero);
    }
    else
    {
      EXPECT_EQ(w[first].imag(), zero);
    }
    R imaginary_norm_squared = zero;
    for (int i = 0; i < 3; ++i)
    {
      EXPECT_EQ((v[i, first + 1]), uni20::conj(v[i, first]));
      imaginary_norm_squared += v[i, first].imag() * v[i, first].imag();
    }
    EXPECT_GT(1000 * imaginary_norm_squared, one);
    for (int j = 0; j < 3; ++j)
    {
      R norm_squared = zero;
      for (int i = 0; i < 3; ++i)
        norm_squared += math::abs_squared(v[i, j]);
      EXPECT_LE(math::abs(norm_squared - one), 64 * numeric_limits<R>::epsilon(one));
    }
  }
}

} // namespace uni20::test
