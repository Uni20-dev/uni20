#pragma once

#include <uni20/config.hpp>

#include <complex>

namespace uni20::blas::blis
{
/// Native BLIS implementations of the column-major BLAS wrappers. Keeping the
/// vendor types in the implementation also keeps blis.h out of CUDA translation units.
template <class T> struct Operations
{
    using Real = decltype(std::real(T{}));
    static void gemm(int threads, char ta, char tb, blas_int m, blas_int n, blas_int k, T alpha, T const* a,
                     blas_int lda, T const* b, blas_int ldb, T beta, T* c, blas_int ldc);
#if UNI20_HAS_BLIS_GEMM
    static void strided_gemm(bool conj_a, bool conj_b, blas_int m, blas_int n, blas_int k, T alpha, T const* a,
                             blas_int rsa, blas_int csa, T const* b, blas_int rsb, blas_int csb, T beta, T* c,
                             blas_int rsc, blas_int csc);
#endif
#if UNI20_HAS_BLIS_COPYM
    static void copy(blas_int m, blas_int n, T const* a, blas_int rsa, blas_int csa, T* b, blas_int rsb, blas_int csb);
#endif
    static void gemv(int threads, char trans, blas_int m, blas_int n, T alpha, T const* a, blas_int lda, T const* x,
                     blas_int incx, T beta, T* y, blas_int incy);
    static void ger(int threads, bool conjugate_y, blas_int m, blas_int n, T alpha, T const* x, blas_int incx,
                    T const* y, blas_int incy, T* a, blas_int lda);
    static void rank_k(int threads, char uplo, char trans, blas_int n, blas_int k, Real alpha, T const* a, blas_int lda,
                       Real beta, T* c, blas_int ldc);
    static void rank_2k(int threads, char uplo, char trans, blas_int n, blas_int k, T alpha, T const* a, blas_int lda,
                        T const* b, blas_int ldb, Real beta, T* c, blas_int ldc);
};
} // namespace uni20::blas::blis
