// Qualify the selected symbol and ABI using the same column-major N/T calls
// as the adapter. Padded copies can take a different, arithmetic path.
#include <array>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <type_traits>
#include <utility>
#include <vector>

#include "omatcopy_call.hpp"

#if !UNI20_BACKEND_MKL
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

bool exact(bool transpose)
{
  for (auto [rows, cols] :
       {std::pair{1, 1}, {1, 17}, {19, 1}, {2, 3}, {8, 8}, {13, 9}, {33, 65}, {64, 32}, {513, 257}, {255, 512}})
    for (auto [src_offset, dst_offset] : {std::pair{0, 0}, {1, 3}, {3, 0}, {0, 1}})
    {
      // Include offset subviews and sentinels immediately outside the destination.
      std::vector<Scalar> a(rows * cols + 3), b(rows * cols + 4, Scalar(17));
      auto expected = b;
      for (int j = 0; j < cols; ++j)
        for (int i = 0; i < rows; ++i)
        {
          unsigned const k = i + j * rows;
          std::array<Word, sizeof(Scalar) / sizeof(Word)> bits;
          bits[0] = component(k);
          if constexpr (PROBE_COMPLEX) bits[1] = component(k / 10 + 3);
          std::memcpy(static_cast<void*>(&a[k + src_offset]), bits.data(), sizeof(Scalar));
          auto const out = transpose ? j + i * cols : i + j * rows;
          std::memcpy(static_cast<void*>(&expected[out + dst_offset]), bits.data(), sizeof(Scalar));
        }
      uni20::linalg::detail::blas_backend::call_omatcopy(PROBE_ROUTINE, transpose, rows, cols, a.data() + src_offset,
                                                         rows, b.data() + dst_offset, transpose ? cols : rows);
      if (std::memcmp(b.data(), expected.data(), b.size() * sizeof(Scalar)) != 0) return false;
    }
  return true;
}

int main() { std::printf("%d %d", int(exact(false)), int(exact(true))); }
