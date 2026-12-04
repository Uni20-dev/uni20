#include "operations.hpp"
#include <blis.h>
#include <cstddef>
#include <type_traits>
#include <uni20/backend/blas/threading.hpp>
#include <uni20/core/types.hpp>

namespace uni20::blas::blis
{
namespace
{
template <class T> struct Routines;
#define UNI20_BLIS_ROUTINES(T, NATIVE, P, RK, R2K)                                                                     \
  template <> struct Routines<T>                                                                                       \
  {                                                                                                                    \
      using Native = NATIVE;                                                                                           \
      static constexpr auto gemm = bli_##P##gemm_ex;                                                                   \
      static constexpr auto gemv = bli_##P##gemv_ex;                                                                   \
      static constexpr auto ger = bli_##P##ger_ex;                                                                     \
      static constexpr auto rank_k = bli_##P##RK##_ex;                                                                 \
      static constexpr auto rank_2k = bli_##P##R2K##_ex;                                                               \
  }
UNI20_BLIS_ROUTINES(float, float, s, syrk, syr2k);
UNI20_BLIS_ROUTINES(double, double, d, syrk, syr2k);
UNI20_BLIS_ROUTINES(complex<float>, scomplex, c, herk, her2k);
UNI20_BLIS_ROUTINES(complex<double>, dcomplex, z, herk, her2k);
#undef UNI20_BLIS_ROUTINES

// Select the probed typed entry point by the vendor scalar type.
#define UNI20_BLIS_TYPED_OVERLOAD(T, P, FN)                                                                            \
  constexpr auto FN(T*) { return &bli_##P##FN; }
#define UNI20_BLIS_TYPED(FN)                                                                                           \
  UNI20_BLIS_TYPED_OVERLOAD(float, s, FN)                                                                              \
  UNI20_BLIS_TYPED_OVERLOAD(double, d, FN)                                                                             \
  UNI20_BLIS_TYPED_OVERLOAD(scomplex, c, FN)                                                                           \
  UNI20_BLIS_TYPED_OVERLOAD(dcomplex, z, FN)
#if UNI20_HAS_BLIS_GEMM
UNI20_BLIS_TYPED(gemm)
#endif
#if UNI20_HAS_BLIS_COPYM
UNI20_BLIS_TYPED(copym)
#endif
#undef UNI20_BLIS_TYPED
#undef UNI20_BLIS_TYPED_OVERLOAD

template <class T> auto native(T const* p)
{
  using Native = typename Routines<T>::Native;
  static_assert(sizeof(T) == sizeof(Native) && alignof(T) >= alignof(Native));
  // BLIS's typed API takes mutable pointers for both inputs and outputs.
  return reinterpret_cast<Native*>(const_cast<T*>(p));
}

template <class T> auto vector_start(T const* p, blas_int size, blas_int stride)
{
  // Fortran BLAS passes the low address even for a negative increment.
  if (size > 0 && stride < 0) p -= static_cast<std::ptrdiff_t>(size - 1) * stride;
  return native(p);
}

trans_t transpose(char value)
{
  trans_t result;
  bli_param_map_netlib_to_blis_trans(value, &result);
  return result;
}

uplo_t triangle(char value)
{
  uplo_t result;
  bli_param_map_netlib_to_blis_uplo(value, &result);
  return result;
}

rntm_t runtime(int threads)
{
  detail::initialize_blas_threads();
  rntm_t result;
  bli_rntm_init_from_global(&result);
  bli_rntm_set_num_threads(threads, &result);
  return result;
}
} // namespace

template <class T>
void Operations<T>::gemm(int threads, char ta, char tb, blas_int m, blas_int n, blas_int k, T alpha, T const* a,
                         blas_int lda, T const* b, blas_int ldb, T beta, T* c, blas_int ldc)
{
  auto rt = runtime(threads);
  Routines<T>::gemm(transpose(ta), transpose(tb), m, n, k, native(&alpha), native(a), 1, lda, native(b), 1, ldb,
                    native(&beta), native(c), 1, ldc, nullptr, &rt);
}

#if UNI20_HAS_BLIS_GEMM
template <class T>
void Operations<T>::strided_gemm(bool conj_a, bool conj_b, blas_int m, blas_int n, blas_int k, T alpha, T const* a,
                                 blas_int rsa, blas_int csa, T const* b, blas_int rsb, blas_int csb, T beta, T* c,
                                 blas_int rsc, blas_int csc)
{
  detail::serial_provider_call(blis::gemm(native(c)), conj_a ? BLIS_CONJ_NO_TRANSPOSE : BLIS_NO_TRANSPOSE,
                               conj_b ? BLIS_CONJ_NO_TRANSPOSE : BLIS_NO_TRANSPOSE, m, n, k, native(&alpha), native(a),
                               rsa, csa, native(b), rsb, csb, native(&beta), native(c), rsc, csc);
}
#endif

#if UNI20_HAS_BLIS_COPYM
template <class T>
void Operations<T>::copy(blas_int m, blas_int n, T const* a, blas_int rsa, blas_int csa, T* b, blas_int rsb,
                         blas_int csb)
{
  detail::serial_provider_call(copym(native(b)), 0, BLIS_NONUNIT_DIAG, BLIS_DENSE, BLIS_NO_TRANSPOSE, m, n, native(a),
                               rsa, csa, native(b), rsb, csb);
}
#endif

template <class T>
void Operations<T>::gemv(int threads, char trans, blas_int m, blas_int n, T alpha, T const* a, blas_int lda, T const* x,
                         blas_int incx, T beta, T* y, blas_int incy)
{
  if (m == 0 || n == 0) return;
  auto rt = runtime(threads);
  auto op = transpose(trans);
  bool const swapped = bli_does_trans(op);
  Routines<T>::gemv(op, BLIS_NO_CONJUGATE, m, n, native(&alpha), native(a), 1, lda,
                    vector_start(x, swapped ? m : n, incx), incx, native(&beta), vector_start(y, swapped ? n : m, incy),
                    incy, nullptr, &rt);
}

template <class T>
void Operations<T>::ger(int threads, bool conjugate_y, blas_int m, blas_int n, T alpha, T const* x, blas_int incx,
                        T const* y, blas_int incy, T* a, blas_int lda)
{
  if (m == 0 || n == 0 || alpha == T{}) return;
  auto rt = runtime(threads);
  Routines<T>::ger(BLIS_NO_CONJUGATE, conjugate_y ? BLIS_CONJUGATE : BLIS_NO_CONJUGATE, m, n, native(&alpha),
                   vector_start(x, m, incx), incx, vector_start(y, n, incy), incy, native(a), 1, lda, nullptr, &rt);
}

template <class T>
void Operations<T>::rank_k(int threads, char uplo, char trans, blas_int n, blas_int k, Real alpha, T const* a,
                           blas_int lda, Real beta, T* c, blas_int ldc)
{
  auto rt = runtime(threads);
  Routines<T>::rank_k(triangle(uplo), transpose(trans), n, k, &alpha, native(a), 1, lda, &beta, native(c), 1, ldc,
                      nullptr, &rt);
}

template <class T>
void Operations<T>::rank_2k(int threads, char uplo, char trans, blas_int n, blas_int k, T alpha, T const* a,
                            blas_int lda, T const* b, blas_int ldb, Real beta, T* c, blas_int ldc)
{
  auto rt = runtime(threads);
  auto op = transpose(trans);
  Routines<T>::rank_2k(triangle(uplo), op, op, n, k, native(&alpha), native(a), 1, lda, native(b), 1, ldb, &beta,
                       native(c), 1, ldc, nullptr, &rt);
}

template struct Operations<float>;
template struct Operations<double>;
template struct Operations<complex<float>>;
template struct Operations<complex<double>>;
} // namespace uni20::blas::blis
