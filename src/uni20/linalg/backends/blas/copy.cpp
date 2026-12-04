#include "copy.hpp"
#include "omatcopy_call.hpp"
#include <uni20/backend/blas/threading.hpp>
#include <uni20/config.hpp>

namespace uni20::linalg::detail::blas_backend
{
template <class S>
void omatcopy(bool transpose, blas_int rows, blas_int cols, S const* input, blas_int lda, S* output, blas_int ldb)
{
  auto routine = [] {
#if UNI20_EXACT_SMATCOPY_N || UNI20_EXACT_SMATCOPY_T
    if constexpr (std::same_as<S, float>) return UNI20_OMATCOPY_NAME(s);
#endif
#if UNI20_EXACT_DMATCOPY_N || UNI20_EXACT_DMATCOPY_T
    if constexpr (std::same_as<S, double>) return UNI20_OMATCOPY_NAME(d);
#endif
#if UNI20_EXACT_CMATCOPY_N || UNI20_EXACT_CMATCOPY_T
    if constexpr (std::same_as<S, cfloat>) return UNI20_OMATCOPY_NAME(c);
#endif
#if UNI20_EXACT_ZMATCOPY_N || UNI20_EXACT_ZMATCOPY_T
    if constexpr (std::same_as<S, cdouble>) return UNI20_OMATCOPY_NAME(z);
#endif
  }();
  UNI20_EXTERNAL_API_CALL(BLAS, omatcopy, transpose, rows, cols, lda, ldb);
  uni20::blas::detail::serial_provider_call(
      [&] { call_omatcopy(routine, transpose, rows, cols, input, lda, output, ldb); });
}

#if UNI20_EXACT_SMATCOPY_N || UNI20_EXACT_SMATCOPY_T
template void omatcopy(bool, blas_int, blas_int, float const*, blas_int, float*, blas_int);
#endif

#if UNI20_EXACT_DMATCOPY_N || UNI20_EXACT_DMATCOPY_T
template void omatcopy(bool, blas_int, blas_int, double const*, blas_int, double*, blas_int);
#endif

#if UNI20_EXACT_CMATCOPY_N || UNI20_EXACT_CMATCOPY_T
template void omatcopy(bool, blas_int, blas_int, cfloat const*, blas_int, cfloat*, blas_int);
#endif

#if UNI20_EXACT_ZMATCOPY_N || UNI20_EXACT_ZMATCOPY_T
template void omatcopy(bool, blas_int, blas_int, cdouble const*, blas_int, cdouble*, blas_int);
#endif
} // namespace uni20::linalg::detail::blas_backend
