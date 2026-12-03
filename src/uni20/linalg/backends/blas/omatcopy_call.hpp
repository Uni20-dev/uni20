#pragma once

// The configure-time probe supplies the provider switch before config.hpp exists.
#ifndef UNI20_BACKEND_MKL
#include <uni20/config.hpp>
#endif

#include <complex>
#include <type_traits>

#if UNI20_BACKEND_MKL
#define MKL_Complex8 std::complex<float>
#define MKL_Complex16 std::complex<double>
#include <mkl_trans.h>
#define UNI20_OMATCOPY_NAME(prefix) mkl_##prefix##omatcopy
#else
#include <cblas.h>
#define UNI20_OMATCOPY_NAME(prefix) cblas_##prefix##omatcopy
#endif

namespace uni20::linalg::detail::blas_backend
{
template <class Routine, class I, class S>
void call_omatcopy(Routine routine, bool transpose, I rows, I cols, S const* src, I lda, S* dst, I ldb)
{
#if UNI20_BACKEND_MKL
  routine('C', transpose ? 'T' : 'N', rows, cols, S(1), src, lda, dst, ldb);
#else
  auto op = transpose ? CblasTrans : CblasNoTrans;
  if constexpr (std::is_floating_point_v<S>)
    routine(CblasColMajor, op, rows, cols, S(1), src, lda, dst, ldb);
  else
  {
    using Real = typename S::value_type;
    Real const one[] = {1, 0};
    routine(CblasColMajor, op, rows, cols, one, reinterpret_cast<Real const*>(src), lda, reinterpret_cast<Real*>(dst),
            ldb);
  }
#endif
}
} // namespace uni20::linalg::detail::blas_backend
