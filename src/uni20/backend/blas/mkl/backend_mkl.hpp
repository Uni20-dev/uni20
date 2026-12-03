#pragma once

#include <uni20/config.hpp>

#include <mkl_service.h>
#include <string>
#include <string_view>

/**
 * \defgroup backend_blas_mkl Intel MKL BLAS backend
 * \ingroup backend_blas
 * \brief Runtime helpers for integrating Intel MKL with Uni20 BLAS abstractions.
 */

#if !UNI20_BACKEND_MKL
#error "backend_mkl.hpp requires UNI20_BACKEND_MKL"
#endif

namespace uni20
{
namespace blas::mkl
{
/// \brief Threading layer identified on the selected BLAS link line.
constexpr std::string_view threading_layer() { return UNI20_MKL_THREADING_LAYER; }

/// \brief MKL computation domains accepted by domain-specific thread controls.
/// \ingroup backend_blas_mkl
enum class Domain : int
{
  all = MKL_DOMAIN_ALL,
  blas = MKL_DOMAIN_BLAS,
  fft = MKL_DOMAIN_FFT,
  vml = MKL_DOMAIN_VML,
  pardiso = MKL_DOMAIN_PARDISO,
  lapack = MKL_DOMAIN_LAPACK
};

/// \brief Return the oneMKL version string.
/// \return Human-readable oneMKL version text.
/// \ingroup backend_blas_mkl
inline std::string version_string()
{
  char buffer[198]{};
  MKL_Get_Version_String(buffer, static_cast<int>(sizeof(buffer)));
  return std::string(buffer);
}

/// \brief Set the global maximum number of oneMKL threads.
/// \param threads Requested thread count.
/// \ingroup backend_blas_mkl
inline void set_num_threads(int threads) { MKL_Set_Num_Threads(threads); }

/// \brief Return the current global maximum number of oneMKL threads.
/// \return Current maximum thread count.
/// \ingroup backend_blas_mkl
inline int max_threads() { return MKL_Get_Max_Threads(); }

/// \brief Set the maximum number of oneMKL threads for a specific domain.
/// \param threads Requested thread count.
/// \param domain oneMKL computation domain to configure.
/// \return oneMKL status code from `MKL_Domain_Set_Num_Threads`.
/// \ingroup backend_blas_mkl
inline int set_num_threads(int threads, Domain domain)
{
  return MKL_Domain_Set_Num_Threads(threads, static_cast<int>(domain));
}

/// \brief Return the maximum oneMKL thread count for a specific domain.
/// \param domain oneMKL computation domain to query.
/// \return Current maximum thread count for the requested domain.
/// \ingroup backend_blas_mkl
inline int max_threads(Domain domain) { return MKL_Domain_Get_Max_Threads(static_cast<int>(domain)); }
} // namespace blas::mkl
} // namespace uni20
