// Exercise the exact Fortran entry point and integer ABI used by host GEMM.
#include <complex>
#include <cstdint>
#include <cstdio>
#include <type_traits>

using Int = std::conditional_t<PROBE_INTEGER_BYTES == 8, std::int64_t, std::int32_t>;
using Scalar = std::complex<PROBE_REAL>;

extern "C" void PROBE_ROUTINE(char const*, char const*, Int const*, Int const*, Int const*, Scalar const*,
                              Scalar const*, Int const*, Scalar const*, Int const*, Scalar const*, Scalar*, Int const*);

int main()
{
  // Rectangular matrices distinguish R from C. Small integer data and
  // coefficients make the comparison exact in either precision.
  constexpr Int m = 2, n = 4, k = 3, ld = 5;
  Scalar const alpha{1, -2}, beta{-1, 1};
  Scalar a[ld * n], b[ld * n], c[ld * n];
  for (Int i = 0; i < ld * n; ++i)
  {
    a[i] = Scalar(i - 2, 3 - i % 7);
    b[i] = Scalar(4 - i % 5, i - 7);
  }
  auto get = [](Scalar const* x, char op, Int i, Int j) {
    auto value = op == 'C' || op == 'T' ? x[j + ld * i] : x[i + ld * j];
    return op == 'C' || op == 'R' ? std::conj(value) : value;
  };
  constexpr char ops[] = {'N', 'T', 'C', 'R'};
  for (char ta : ops)
    for (char tb : ops)
    {
      if (ta != 'R' && tb != 'R') continue;
      Scalar const initial{5, -3};
      for (auto& value : c)
        value = initial;
      PROBE_ROUTINE(&ta, &tb, &m, &n, &k, &alpha, a, &ld, b, &ld, &beta, c, &ld);
      for (Int j = 0; j < n; ++j)
        for (Int i = 0; i < m; ++i)
        {
          Scalar sum{};
          for (Int r = 0; r < k; ++r)
            sum += get(a, ta, i, r) * get(b, tb, r, j);
          if (c[i + ld * j] != alpha * sum + beta * initial) return 1;
        }
    }
  std::printf("passed");
}
