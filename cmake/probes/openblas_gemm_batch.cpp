// A linkable OpenBLAS batch symbol can reject column-major inputs or give
// incorrect results. Exercise the ABI and pointer arithmetic on two products.
#include <array>
#include <cblas.h>
#include <complex>
#include <type_traits>

template <class T, class Routine> bool check_batch(Routine routine)
{
  constexpr bool complex = !std::is_arithmetic_v<T>;
  auto scalar = [](int re, int im) -> T {
    if constexpr (complex)
      return T(typename T::value_type(re), typename T::value_type(im));
    else
      return T(re);
  };
  auto ta = CblasNoTrans, tb = CblasNoTrans;
  blasint m = 2, n = 2, k = 3, lda = 2, ldb = 3, count = 2;
#ifdef UNI20_PROBE_STRIDED
  blasint ldc = 2, stride_b = 6, stride_c = 4;
#else
  blasint ldc = 4, stride_b = 0, stride_c = 2;
#endif
  std::array<T, 12> a, b;
  std::array<T, 8> c;
  for (int i = 0; i < 12; ++i)
  {
    a[i] = scalar(i % 5 - 2, i % 3);
    b[i] = scalar(i % 7 - 2, 1 - i % 4);
  }
  c.fill(scalar(2, 1));
  T alpha = scalar(2, -1), beta = scalar(-1, 2);
  auto expected = c;
  for (int t = 0; t < count; ++t)
    for (int j = 0; j < n; ++j)
      for (int i = 0; i < m; ++i)
      {
        auto& value = expected[t * stride_c + j * ldc + i];
        value *= beta;
        for (int p = 0; p < k; ++p)
          value += alpha * a[t * 6 + p * lda + i] * b[t * stride_b + j * ldb + p];
      }
#ifdef UNI20_PROBE_STRIDED
  auto arg = [](T const& v) {
    if constexpr (complex)
      return &v;
    else
      return v;
  };
  routine(CblasColMajor, ta, tb, m, n, k, arg(alpha), a.data(), lda, 6, b.data(), ldb, stride_b, arg(beta), c.data(),
          ldc, stride_c, count);
#else
  using Element = std::conditional_t<complex, void, T>;
  Element const* ap[] = {a.data(), a.data() + 6};
  Element const* bp[] = {b.data(), b.data()};
  Element* cp[] = {c.data(), c.data() + stride_c};
  routine(CblasColMajor, &ta, &tb, &m, &n, &k, &alpha, ap, &lda, bp, &ldb, &beta, cp, &ldc, 1, &count);
#endif
  return c == expected;
}
#ifdef UNI20_PROBE_STRIDED
#define BATCH(p) cblas_##p##gemm_batch_strided
#else
#define BATCH(p) cblas_##p##gemm_batch
#endif
int main()
{
  return !(check_batch<float>(BATCH(s)) && check_batch<double>(BATCH(d)) &&
           check_batch<std::complex<float>>(BATCH(c)) && check_batch<std::complex<double>>(BATCH(z)));
}
