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
#include <uni20/tensor/reshape.hpp>

#include <optional>
#include <span>
#include <type_traits>

namespace uni20::linalg::packed_detail
{
// The caller holds both the host access guards and any scratch until the
// synchronous adapter has converted the inputs and copied back the result.
template <class T, class Matrix>
std::span<T> gemm_values(Matrix const& matrix, Precision p, bool read,
                         std::optional<DenseMatrix<std::remove_const_t<T>>>& scratch)
{
  if constexpr (DefaultAccessorMdspanLike<Matrix> && StridedMdspanLike<Matrix>)
    if (uni20::detail::has_column_major_contiguous_mapping(matrix))
      return {matrix.data_handle(), std::size_t(matrix.extent(0)) * matrix.extent(1)};
  return values(scratch.emplace(pack(matrix, p, read)));
}

// A scheduled batch can pass a null runner to keep each entry whole.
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
  std::optional<DenseMatrix<S>> packed_a, packed_b, packed_c;
  auto av = gemm_values<S const>(a, p, read, packed_a);
  auto bv = gemm_values<S const>(b, p, read, packed_b);
  auto cv = gemm_values<S>(c, p, beta != zero, packed_c);
  mplapack::gemm(a.extent(0), b.extent(1), a.extent(1), alpha, av, bv, beta, cv, precision..., run);
  if (packed_c) unpack(*packed_c, c);
}
} // namespace uni20::linalg::packed_detail
#endif
