// Qualify the selected symbol and ABI using the same column-major N/T calls
// as the adapter. Padded copies can take a different, arithmetic path.
#include <algorithm>
#include <array>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <type_traits>
#include <utility>
#include <vector>

#include "omatcopy_call.hpp"

#if UNI20_BACKEND_MKL
#include <mkl_service.h>
#else
static_assert(sizeof(blasint) == PROBE_INTEGER_BYTES);
#endif

using Real = PROBE_REAL;
using Word = std::conditional_t<sizeof(Real) == 4, std::uint32_t, std::uint64_t>;
using Scalar = std::conditional_t<PROBE_COMPLEX, std::complex<Real>, Real>;

Word component(unsigned i)
{
  // Positive/negative signaling and quiet NaNs with payloads, signed zeros,
  // infinities, a subnormal and a finite non-unit value.
  constexpr std::array<std::uint32_t, 10> f{0x7f800123, 0xff800456, 0x7fc000ab, 0xffc000cd, 0x80000000,
                                            0,          0x7f800000, 0xff800000, 1,          0xc0200000};
  constexpr std::array<std::uint64_t, 10> d{0x7ff0000000000123, 0xfff0000000000456, 0x7ff80000000000ab,
                                            0xfff80000000000cd, 0x8000000000000000, 0,
                                            0x7ff0000000000000, 0xfff0000000000000, 1,
                                            0xc004000000000000};
  return static_cast<Word>(sizeof(Real) == 4 ? f[i % f.size()] : d[i % d.size()]);
}

// Pick known address residues, independent of the allocation alignment. Each
// allocation has room for alignment, element offsets and untouched guards.
constexpr int lanes = 64 / sizeof(Scalar);
Scalar* aligned_base(std::vector<Scalar>& storage, int count)
{
  void* base = storage.data() + 1;
  std::size_t space = (storage.size() - 1) * sizeof(Scalar);
  return static_cast<Scalar*>(std::align(64, (count + lanes) * sizeof(Scalar), base, space));
}

bool exact_shape(bool transpose, int rows, int cols)
{
  int const count = rows * cols;
  std::vector<Scalar> a(count + 2 * lanes + 2), b(a.size()), expected(a.size());
  auto src_base = aligned_base(a, count);
  auto dst_base = aligned_base(b, count);
  // With float, double and either complex type, all four pairs name distinct
  // alignments. The first pair exercises two cache-line-aligned pointers.
  constexpr std::array offsets{std::pair{0, 0}, std::pair{1, 3}, std::pair{lanes - 1, 0}, std::pair{0, 1}};
  constexpr std::array markers{std::pair{0, 6}, std::pair{6, 1}, std::pair{9, 4}, std::pair{4, 7}};
  for (unsigned phase = 0; phase < offsets.size(); ++phase)
  {
    auto src = src_base + offsets[phase].first;
    auto dst = dst_base + offsets[phase].second;
    std::fill(b.begin(), b.end(), Scalar(17));
    expected = b;
    auto put = [&](int k, unsigned re, unsigned im) {
      std::array<Word, sizeof(Scalar) / sizeof(Word)> bits;
      bits[0] = component(re);
      if constexpr (PROBE_COMPLEX) bits[1] = component(im);
      std::memcpy(static_cast<void*>(src + k), bits.data(), sizeof(Scalar));
    };
    for (int k = 0; k < count; ++k)
      put(k, k, k / 10 + 3);
    // Rotate sNaNs, -0 and mixed complex infinities through the first,
    // middle and last logical elements, including vector tails.
    unsigned anchor = phase;
    for (int k : {0, count / 2, count - 1})
    {
      auto [re, im] = markers[anchor++ % markers.size()];
      put(k, re, im);
    }
    auto reference = expected.data() + (dst - b.data());
    for (int j = 0; j < cols; ++j)
      for (int i = 0; i < rows; ++i)
        std::memcpy(static_cast<void*>(reference + (transpose ? j + i * cols : i + j * rows)), src + i + j * rows,
                    sizeof(Scalar));

    uni20::linalg::detail::blas_backend::call_omatcopy(PROBE_ROUTINE, transpose, rows, cols, src, rows, dst,
                                                       transpose ? cols : rows);
    if (std::memcmp(b.data(), expected.data(), b.size() * sizeof(Scalar)) != 0) return false;
  }
  return true;
}

bool exact(bool transpose)
{
  constexpr int limit = UNI20_OMATCOPY_MAX_EXTENT;
  for (auto [m, n] : {std::pair{1, 1},
                      {1, 17},
                      {3, 5},
                      {8, 8},
                      {13, 9},
                      {33, 65},
                      {64, 64},
                      {513, 257},
                      {1, limit},
                      {limit, limit - 1},
                      {limit, limit}})
  {
    if (!exact_shape(transpose, m, n)) return false;
    if (m != n && !exact_shape(transpose, n, m)) return false;
  }
  return true;
}

int main()
{
  // Match the thread setting of the production BLAS wrapper. OpenMP remains
  // under application control; only an OpenBLAS pthread server is adjusted.
#if UNI20_BACKEND_MKL
  mkl_set_num_threads_local(1);
#else
  if (openblas_get_parallel() == OPENBLAS_THREAD) openblas_set_num_threads(1);
#endif
  std::printf("%d %d", int(exact(false)), int(exact(true)));
}
