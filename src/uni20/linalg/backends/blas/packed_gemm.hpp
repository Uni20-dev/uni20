#pragma once

#include <uni20/config.hpp>
#if UNI20_HAS_MPLAPACK_FLOAT80 || UNI20_HAS_MPLAPACK_MPREAL
#if UNI20_HAS_MPLAPACK_FLOAT80
#include <uni20/linalg/backends/binary80_common.hpp>
#endif
#if UNI20_HAS_MPLAPACK_MPREAL
#include <uni20/backend/mplapack/mpfr.hpp>
#include <uni20/linalg/backends/mpfr_common.hpp>
#endif
#include <uni20/linalg/blas/gemm_tiles.hpp>

#include <type_traits>

namespace uni20::linalg::packed_detail
{
// Both scalar families pack the logical values before the provider converts
// them. A scheduled batch can pass a null runner to keep each entry whole.
template <class C, class S, class A, class B, class... P>
void gemm(C& c, S const& alpha, A& a, B& b, S const& beta, mplapack::GemmTileRunner run, P... precision)
{
  auto const p = [&] {
    if constexpr (sizeof...(P) == 0)
      return native_precision<S>();
    else
      return (precision, ...);
  }();
  // Compare runtime scalars to an integer without constructing an exact rational.
  std::conditional_t<sizeof...(P) == 0, S, int> const zero{};
  bool const read = alpha != zero && a.extent(1) != 0;
  auto av = pack(a, p, read);
  auto bv = pack(b, p, read);
  auto cv = pack(c, p, beta != zero);
  mplapack::gemm(a.extent(0), b.extent(1), a.extent(1), alpha, values(av), values(bv), beta, values(cv), precision...,
                 run);
  unpack(cv, c);
}
} // namespace uni20::linalg::packed_detail
#endif
