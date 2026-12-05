#include <gtest/gtest.h>
#include <uni20/linalg/ops/matrix_exponential.hpp>
#include <uni20/tensor/allocate_like.hpp>
#include <uni20/tensor/copy.hpp>

#include <array>
#include <cmath>
#include <limits>

namespace
{
using namespace uni20;
using namespace uni20::linalg;

template <class S, class Evaluate> void check_pade_degrees(Evaluate evaluate)
{
  using R = make_real_t<S>;
  // A Jordan block has exp(zI + N) = exp(z)(I + N), since N squared is zero.
  // Its one-norm after multiplication by time is exactly the chosen norm.
  DenseMatrix<S> a(2, 2);
  a[0, 0] = a[1, 1] = S{-0.5};
  a[0, 1] = S{0.5};
  for (R norm : {R{0}, R(0.01), R(0.1), R(0.5), R(1.5), R(4), R(32)})
  {
    SCOPED_TRACE(norm);
    S const time = [&] {
      if constexpr (Complex<S>)
        return S{R{}, norm};
      else
        return norm;
    }();
    auto got = evaluate(a, time);
    S const diagonal = std::exp(S{-0.5} * time);
    auto reference = backends::cpu::matrix_exponential(a, time);
    for (int i = 0; i < 2; ++i)
      for (int j = 0; j < 2; ++j)
      {
        S expected = i == j ? diagonal : (i < j ? S{0.5} * time * diagonal : S{});
        R tolerance = R{64} * numeric_limits<R>::epsilon() * std::max(std::abs(expected), std::abs(diagonal));
        EXPECT_LE(std::abs(got[i, j] - expected), tolerance);
        EXPECT_LE(std::abs(got[i, j] - reference[i, j]), tolerance);
      }
  }
}

template <class S> class MatrixExponentialDispatch : public testing::Test {};
using HostTypes = testing::Types<float, double, long double, cfloat, cdouble, complex<long double>>;
TYPED_TEST_SUITE(MatrixExponentialDispatch, HostTypes);

TYPED_TEST(MatrixExponentialDispatch, EvaluatesJordanBlockAcrossPadeDegrees)
{
  check_pade_degrees<TypeParam>([](auto const& a, auto time) {
    DenseMatrix<TypeParam> out(2, 2);
    matrix_exponential(out, a, time);
    return out;
  });
}

template <class S, class Evaluate> void check_prescaled_nilpotents(Evaluate evaluate)
{
  for (bool lower : {false, true})
  {
    SCOPED_TRACE(lower ? "lower triangular" : "upper triangular");
    for (int n : {2, 3})
    {
      SCOPED_TRACE(n);
      S large{1e100};
      if constexpr (Complex<S>)
      {
        if (n == 3) large += S{0., -2e99};
      }
      DenseMatrix<S> a(n, n);
      a[lower ? 1 : 0, lower ? 0 : 1] = large;
      if (n == 3) a[lower ? 2 : 1, lower ? 1 : 2] = S{2};
      auto result = evaluate(a);
      // A^3 = 0, so exp(A) = I + A + A^2/2.
      for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j)
        {
          SCOPED_TRACE(::testing::Message() << "entry (" << i << ", " << j << ")");
          S expected = i == j ? S{1} : a[i, j];
          if ((lower ? i - j : j - i) == 2) expected = large;
          if (i == j || expected == S{})
            EXPECT_EQ((result[i, j]), expected);
          else
            EXPECT_LE(std::abs(result[i, j] - expected), 8 * numeric_limits<double>::epsilon() * std::abs(expected));
        }
    }
  }
}

template <class Matrix> auto exponential_at_unit_time(Matrix const& a)
{
  auto out = make_tensor_like(uninitialized, a, a.rows(), a.cols());
  matrix_exponential(out, a, 1.);
  return out;
}

template <class Evaluate> void check_unprescaled_lower_triangular(Evaluate evaluate)
{
  auto check_chain = [&]<class S>(S c) {
    SCOPED_TRACE(::testing::Message() << "subdiagonal " << c);
    DenseMatrix<S> a(5, 5);
    for (int i = 1; i < 5; ++i)
      a[i, i - 1] = c;
    // A^5 is zero. Subdiagonal k of the exponential is c^k/k!.
    std::array<S, 5> series{S{1}};
    for (int k = 1; k < 5; ++k)
      series[k] = series[k - 1] * c / make_real_t<S>(k);
    auto result = evaluate(a);
    for (int i = 0; i < 5; ++i)
      for (int j = 0; j < 5; ++j)
      {
        SCOPED_TRACE(::testing::Message() << "entry (" << i << ", " << j << ")");
        if (i <= j)
          EXPECT_EQ((result[i, j]), i == j ? S{1} : S{});
        else
        {
          auto const expected = series[i - j];
          EXPECT_LE(std::abs(result[i, j] - expected),
                    8 * numeric_limits<make_real_t<S>>::epsilon() * std::abs(expected));
        }
      }
  };
  check_chain(1e6);
  check_chain(1e9);
  check_chain(cdouble{1e9, -2.5e8});

  // The fourth power has one-norm 625 and infinity-norm 1250. Using the latter
  // for the original matrix adds one squaring and rounds the isolated scalar to 1.
  DenseMatrix<double> a(7, 7);
  a[2, 0] = a[2, 1] = a[3, 2] = a[4, 3] = a[5, 4] = 5.;
  a[6, 6] = -0x1.8p-54;
  auto result = evaluate(a);
  EXPECT_EQ((result[6, 6]), std::nextafter(1., 0.));
}

template <class Evaluate> void check_graded_exponentials(Evaluate evaluate)
{
  for (auto [n, c] : {std::pair{5, 1e6}, {5, 1e9}, {10, 1e9}, {20, 1e12}})
    for (bool transpose : {false, true})
    {
      SCOPED_TRACE(::testing::Message() << "n=" << n << " c=" << c << " transposed=" << transpose);
      DenseMatrix<double> a(n, n);
      auto next = [&](int j) { return (j + (transpose ? n - 1 : 1)) % n; };
      for (int j = 0; j < n; ++j)
        a[next(j), j] = (transpose ? j == 0 : j == n - 1) ? 1e-300 : c;
      auto exp = evaluate(a);
      // Each column follows a single path. Every full turn contributes an
      // additional factor 1e-300*c^(n-1) <= 1e-72 before factorial division.
      for (int j = 0; j < n; ++j)
      {
        int i = j;
        double expected = 1.;
        for (int k = 0; k < n; ++k)
        {
          EXPECT_NEAR((exp[i, j] / expected), 1., 1e-12) << "entry " << i << ", " << j;
          expected *= a[next(i), i] / (k + 1);
          i = next(i);
        }
      }
    }

  // MPFR scaled Taylor references agree at 110 and 220 decimal digits.
  // Retain the tiny upper entries as well as the large signed lower entries.
  for (bool transpose : {false, true})
  {
    DenseMatrix<double> a(8, 8);
    for (int i = 0; i < 8; ++i)
      for (int j = 0; j < 8; ++j)
      {
        auto& value = a[transpose ? j : i, transpose ? i : j];
        if (i == j) value = i / 8. - 0.5;
        if (i > j) value = ((i + j / 2) % 2 ? -1. : 1.) * (1 + (i + 2 * j) % 5) * 2.5e5;
        if (i < j) value = (j % 2 ? -1. : 1.) * (1 + (i + j) % 3) * 1e-90;
      }
    auto out = evaluate(a);
    EXPECT_NEAR((out[0, 0] / 0.60653065971263342), 1., 1e-11);
    EXPECT_NEAR((out[transpose ? 7 : 0, transpose ? 0 : 7] / -1.9393388683555838e-90), 1., 1e-11);
    EXPECT_NEAR((out[transpose ? 0 : 7, transpose ? 7 : 0] / -1.3714285346443841e37), 1., 1e-11);
  }

  // Both orientations pivot on this diagonal similarity of a bounded matrix.
  // An unconditional right solve loses more than 0.5% in the dominant entry.
  DenseMatrix<double> dense(8, 8);
  constexpr std::array<int, 8> order{2, 7, 0, 4, 6, 1, 5, 3};
  for (int i = 0; i < 8; ++i)
    for (int j = 0; j < 8; ++j)
    {
      double value = ((3 * i + 5 * j + 2 * i * j) % 11 - 5 + (i == j ? i + 1 : 0)) / 16.;
      dense[i, j] = std::ldexp(value, 16 * (order[i] - order[j]));
    }
  auto out = evaluate(dense);
  EXPECT_NEAR((out[1, 2] / -1.1967762716876692e32), 1., 1e-7);
}

TEST(GradedMatrixExponential, Host)
{
  check_graded_exponentials([](auto const& a) { return exponential_at_unit_time(a); });
}

TEST(UnprescaledLowerTriangularExponential, Host)
{
  check_unprescaled_lower_triangular([](auto const& a) { return exponential_at_unit_time(a); });
}

template <class S> class PrescaledNilpotentExponential : public testing::Test {};
using PrescaledTypes = testing::Types<double, cdouble>;
TYPED_TEST_SUITE(PrescaledNilpotentExponential, PrescaledTypes);

TYPED_TEST(PrescaledNilpotentExponential, Host)
{
  check_prescaled_nilpotents<TypeParam>([](auto const& a) { return exponential_at_unit_time(a); });
}

#if UNI20_BACKEND_CUSOLVER
template <class S> class CudaMatrixExponential : public testing::Test {};
using DeviceTypes = testing::Types<float, double, cfloat, cdouble>;
TYPED_TEST_SUITE(CudaMatrixExponential, DeviceTypes);

TYPED_TEST(CudaMatrixExponential, MatchesAnalyticAndHostAcrossPadeDegrees)
{
  int count{};
  if (cudaGetDeviceCount(&count) != cudaSuccess || !count) GTEST_SKIP() << "requires a CUDA device";
  auto const device = count - 1;
  auto runtime = uni20::cuda::initialize({.device_ordinals = {device}});
  check_pade_degrees<TypeParam>([&](auto const& a, auto time) {
    auto in = to_device(a, device);
    auto out = make_tensor_like(uninitialized, in, 2, 2);
    matrix_exponential(out, in, time);
    return to_host(out);
  });
}

TYPED_TEST(PrescaledNilpotentExponential, Cuda)
{
  int count{};
  if (cudaGetDeviceCount(&count) != cudaSuccess || !count) GTEST_SKIP() << "requires a CUDA device";
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}});
  check_prescaled_nilpotents<TypeParam>(
      [](auto const& a) { return to_host(exponential_at_unit_time(to_device(a, 0))); });
}

TEST(GradedMatrixExponential, Cuda)
{
  int count{};
  if (cudaGetDeviceCount(&count) != cudaSuccess || !count) GTEST_SKIP() << "requires a CUDA device";
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}});
  check_graded_exponentials([](auto const& a) { return to_host(exponential_at_unit_time(to_device(a, 0))); });
}

TEST(UnprescaledLowerTriangularExponential, Cuda)
{
  int count{};
  if (cudaGetDeviceCount(&count) != cudaSuccess || !count) GTEST_SKIP() << "requires a CUDA device";
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}});
  check_unprescaled_lower_triangular([](auto const& a) { return to_host(exponential_at_unit_time(to_device(a, 0))); });
}

TEST(CudaMatrixExponentialBoundaries, PrescalesLargeFiniteEntriesAndRejectsNonfiniteInput)
{
  int count{};
  if (cudaGetDeviceCount(&count) != cudaSuccess || !count) GTEST_SKIP() << "requires a CUDA device";
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}});
  DenseMatrix<double> a(2, 2);
  a[0, 1] = 0x1p200; // Nilpotent, so exp(A) is exactly I+A.
  auto device = to_device(a, 0);
  auto out = make_tensor_like(uninitialized, device, 2, 2);
  matrix_exponential(out, device, 1.);
  auto result = to_host(out);
  EXPECT_DOUBLE_EQ((result[0, 0]), 1.);
  EXPECT_DOUBLE_EQ((result[0, 1]), (a[0, 1]));
  EXPECT_DOUBLE_EQ((result[1, 0]), 0.);
  EXPECT_DOUBLE_EQ((result[1, 1]), 1.);
  a[0, 1] = std::numeric_limits<double>::quiet_NaN();
  device = to_device(a, 0);
  EXPECT_THROW(matrix_exponential(out, device, 1.), std::overflow_error);
}
#endif
} // namespace
