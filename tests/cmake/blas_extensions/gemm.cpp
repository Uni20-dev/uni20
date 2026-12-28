// The two linkable GEMM symbols support different transpose options.
#include <complex>

using C = std::complex<float>;
using Z = std::complex<double>;

extern "C" void cgemm_(char const* ta, char const* tb, int const* m, int const* n, int const* k, C const* alpha,
                       C const* a, int const* lda, C const* b, int const* ldb, C const* beta, C* c, int const* ldc)
{
  auto element = [](C const* p, int ld, int i, int j, char op) {
    switch (op)
    {
      case 'R':
        return std::conj(p[i + j * ld]);
      case 'C':
        return std::conj(p[j + i * ld]);
      case 'T':
        return p[j + i * ld];
      default:
        return p[i + j * ld];
    }
  };
  for (int j = 0; j < *n; ++j)
    for (int i = 0; i < *m; ++i)
    {
      C sum{};
      for (int r = 0; r < *k; ++r)
        sum += element(a, *lda, i, r, *ta) * element(b, *ldb, r, j, *tb);
      C& dest = c[i + j * *ldc];
      dest = *alpha * sum + *beta * dest;
    }
}

// A rejected option returns normally and leaves C unchanged.
extern "C" void zgemm_(char const*, char const*, int const*, int const*, int const*, Z const*, Z const*, int const*,
                       Z const*, int const*, Z const*, Z*, int const*)
{}
