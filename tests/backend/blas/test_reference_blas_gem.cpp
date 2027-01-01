#include <uni20/backend/blas/backend_blas.hpp>
#include <uni20/common/gtest.hpp>
#include <uni20/core/types.hpp>

#include <gtest/gtest.h>

#include <atomic>
#include <complex>
#include <limits>
#include <thread>
#include <vector>

using namespace uni20;
using namespace std;

//----------------------------------------------------------------------
// Reference implementations
//----------------------------------------------------------------------

/// Simple reference GEMM: C = alpha * op(A) * op(B) + beta * C
template <typename T>
void gemm_ref(char transA, char transB, int m, int n, int k, T alpha, const T* A, int lda, const T* B, int ldb, T beta,
              T* C, int ldc)
{
  for (int i = 0; i < m; ++i)
  {
    for (int j = 0; j < n; ++j)
    {
      T sum = T{};
      for (int p = 0; p < k; ++p)
      {
        // column-major indexing:
        T a = (transA == 'T' || transA == 't') ? A[p + i * lda] : A[i + p * lda];
        T b = (transB == 'T' || transB == 't') ? B[j + p * ldb] : B[p + j * ldb];
        sum += a * b;
      }
      C[i + j * ldc] = alpha * sum + beta * C[i + j * ldc];
    }
  }
}

/// Simple reference GEMV: y = alpha * op(A) * x + beta * y
template <typename T>
void gemv_ref(char trans, int m, int n, T alpha, const T* A, int lda, const T* x, int incx, T beta, T* y, int incy)
{
  if (trans == 'N' || trans == 'n')
  {
    // y_i = α ∑_j A(i,j)*x_j + β*y_i    for i=0..m-1
    for (int i = 0; i < m; ++i)
    {
      T sum = T{};
      for (int j = 0; j < n; ++j)
      {
        sum += A[i + j * lda] * x[j * incx]; // col-major: A(i,j)=A[i+j*lda]
      }
      y[i * incy] = alpha * sum + beta * y[i * incy];
    }
  }
  else
  {
    // y_i = α ∑_j A(j,i)*x_j + β*y_i    for i=0..m-1
    for (int i = 0; i < n; ++i)
    {
      T sum = T{};
      for (int j = 0; j < m; ++j)
      {
        sum += A[j + i * lda] * x[j * incx]; // A^T entry
      }
      y[i * incy] = alpha * sum + beta * y[i * incy];
    }
    // leave y[n..m-1] untouched, as BLAS does
  }
}

//----------------------------------------------------------------------
TEST(BLAS_Wrapper, AxpyUsesBothIncrements)
{
  auto check = []<typename S>(S alpha) {
    S const x[] = {S{2}, S{99}, S{-1}, S{99}, S{4}};
    S y[] = {S{3}, S{7}, S{7}, S{5}, S{7}, S{7}, S{-2}};
    uni20::blas::axpy(3, alpha, x, 2, y, 3);
    EXPECT_EQ(y[0], S{3} + alpha * S{2});
    EXPECT_EQ(y[3], S{5} - alpha);
    EXPECT_EQ(y[6], S{-2} + alpha * S{4});
    for (int i : {1, 2, 4, 5})
      EXPECT_EQ(y[i], S{7});
  };
  check(0.5f);
  check(-0.5);
  check(uni20::complex<float>{1, -2});
  check(uni20::complex<double>{-2, 1});
}

// Tests: real gemm/gemv
//----------------------------------------------------------------------

TEST(BLAS_Wrapper, GemmFloat32)
{
  using T = float32;
  const int m = 2, n = 2, k = 2;
  T alpha = 2, beta = 3;

  std::vector<T> A = {1, 2, 3, 4}; // 2×2 row-major
  std::vector<T> B = {5, 6, 7, 8};
  std::vector<T> C = {1, 1, 1, 1}; // initial C

  // make a copy for reference
  std::vector<T> Creference = C;

  // compute
  uni20::blas::gemm('N', 'N', m, n, k, alpha, A.data(), m, B.data(), k, beta, C.data(), m);

  gemm_ref('N', 'N', m, n, k, alpha, A.data(), m, B.data(), k, beta, Creference.data(), m);

  for (int i = 0; i < m * n; ++i)
    EXPECT_FLOATING_EQ(C[i], Creference[i]);
}

TEST(BLAS_Wrapper, GemmFloat64)
{
  using T = float64;
  const int m = 2, n = 2, k = 2;
  T alpha = 1.5, beta = -0.5;

  std::vector<T> A = {1.0, 2.0, 3.0, 4.0};
  std::vector<T> B = {5.0, 6.0, 7.0, 8.0};
  std::vector<T> C = {2.0, 2.0, 2.0, 2.0};
  auto Creference = C;

  uni20::blas::gemm('N', 'T', m, n, k, alpha, A.data(), m, B.data(), n, // note transpose B
                    beta, C.data(), m);

  gemm_ref('N', 'T', m, n, k, alpha, A.data(), m, B.data(), n, beta, Creference.data(), m);

  for (int i = 0; i < m * n; ++i)
    EXPECT_FLOATING_EQ(C[i], Creference[i]);
}

TEST(BLAS_Wrapper, GemvFloat32)
{
  using T = float32;
  const int m = 2, n = 2;
  T alpha = 2, beta = 1;

  // A is 2×2:
  std::vector<T> A = {1, 2, 3, 4};
  std::vector<T> x = {1, -1};
  std::vector<T> y = {0, 5};
  auto yref = y;

  uni20::blas::gemv('N', m, n, alpha, A.data(), m, x.data(), 1, beta, y.data(), 1);

  gemv_ref('N', m, n, alpha, A.data(), m, x.data(), 1, beta, yref.data(), 1);

  for (int i = 0; i < m; ++i)
    EXPECT_FLOATING_EQ(y[i], yref[i]);
}

TEST(BLAS_Wrapper, GemvFloat64)
{
  using T = double;
  const int m = 3, n = 2;
  T alpha = 0.5, beta = 2;

  std::vector<T> A = {1, 2, 3, 4, 5, 6}; // 3×2, column-major
  std::vector<T> x = {1, 2, 3};          // length m = 3
  std::vector<T> y = {0, 1};             // length n = 2
  auto yref = y;

  uni20::blas::gemv('T', m, n, alpha, A.data(), m, x.data(), 1, beta, y.data(), 1);

  gemv_ref('T', m, n, alpha, A.data(), m, x.data(), 1, beta, yref.data(), 1);

  for (int i = 0; i < n; ++i) // y has length n
    EXPECT_FLOATING_EQ(y[i], yref[i]);
}

//----------------------------------------------------------------------
// Tests: complex gemm/gemv
//----------------------------------------------------------------------

TEST(BLAS_Wrapper, GemmComplex64)
{
  using T = complex64;
  const int m = 2, n = 2, k = 2;
  T alpha{1, 1}, beta{0, 1};

  std::vector<T> A = {{1, 1}, {2, 0}, {0, 3}, {-1, 2}};
  std::vector<T> B = {{1, 0}, {0, 1}, {2, 2}, {-2, 0}};
  std::vector<T> C = {{1, 0}, {0, 1}, {1, 1}, {1, -1}};
  auto Cref = C;

  uni20::blas::gemm('N', 'N', m, n, k, alpha, A.data(), m, B.data(), k, beta, C.data(), m);

  gemm_ref('N', 'N', m, n, k, alpha, A.data(), m, B.data(), k, beta, Cref.data(), m);

  for (int i = 0; i < m * n; ++i)
    EXPECT_FLOATING_EQ(C[i], Cref[i]);
}

TEST(BLAS_Wrapper, GemvComplex128)
{
  using T = complex128;
  const int m = 2, n = 2;
  T alpha{2, -1}, beta{-1, 2};

  std::vector<T> A = {{1, 0}, {0, 1}, {1, -1}, {2, 2}};
  std::vector<T> x = {{1, 1}, {-1, 0}};
  std::vector<T> y = {{0, 0}, {1, 1}};
  auto yref = y;

  uni20::blas::gemv('T', m, n, alpha, A.data(), m, x.data(), 1, beta, y.data(), 1);

  gemv_ref('T', m, n, alpha, A.data(), m, x.data(), 1, beta, yref.data(), 1);

  for (int i = 0; i < m; ++i)
    EXPECT_FLOATING_EQ(y[i], yref[i]);
}

TEST(BLAS_Wrapper, NegativeIncrementsAndConjugation)
{
  using T = uni20::complex<double>;
  T const a[]{1., 2., 3., 4., 5., 6.};
  T const x[]{{1., 1.}, {2., 3.}};
  T y[3]{};
  uni20::blas::gemv('C', 2, 3, T{1}, a, 2, x, -1, T{}, y, -1);
  EXPECT_EQ(y[2], x[1] + 2. * x[0]);
  EXPECT_EQ(y[1], 3. * x[1] + 4. * x[0]);
  EXPECT_EQ(y[0], 5. * x[1] + 6. * x[0]);

  T c[6]{};
  uni20::blas::gerc(2, 3, T{1}, x, -1, y, -1, c, 2);
  for (int j = 0; j < 3; ++j)
    for (int i = 0; i < 2; ++i)
      EXPECT_EQ(c[i + j * 2], x[1 - i] * std::conj(y[2 - j]));
}

TEST(BLAS_Wrapper, HermitianRankUpdatesRespectTriangleAndRealDiagonal)
{
  using T = uni20::complex<double>;
  T const a[]{{1, 2}, {3, -1}}, b[]{{2, 1}, {-1, 3}};
  T c[]{T{}, T{17}, T{}, T{}};
  uni20::blas::herk('U', 'N', 2, 1, 1., a, 2, 0., c, 2);
  EXPECT_EQ(c[0], T{std::norm(a[0])});
  EXPECT_EQ(c[1], T{17});
  EXPECT_EQ(c[2], a[0] * std::conj(a[1]));
  EXPECT_EQ(c[3], T{std::norm(a[1])});

  T const alpha{1, 2};
  uni20::blas::her2k('U', 'N', 2, 1, alpha, a, 2, b, 2, 0., c, 2);
  EXPECT_EQ(c[1], T{17});
  for (int j = 0; j < 2; ++j)
    for (int i = 0; i <= j; ++i)
      EXPECT_EQ(c[i + j * 2], alpha * a[i] * std::conj(b[j]) + std::conj(alpha) * b[i] * std::conj(a[j]));
}

TEST(BLAS_Wrapper, ConcurrentTransposedGemmWritesOnlyItsOutput)
{
  // OpenBLAS 0.3.32 shares an index table between threads for the last m % 4
  // rows. It needs different leading dimensions to show.
  constexpr uni20::blas_int columns = 20;
  constexpr uni20::blas_int inner = 8;
  std::vector<float> const a(inner * 15, 1.0f), b(columns * inner, 1.0f);
  std::atomic<int> wrong = 0;
  std::vector<std::thread> threads;
  for (int id = 0; id < 8; ++id)
    threads.emplace_back([&, id] {
      for (int call = 0; call < 20000; ++call)
      {
        uni20::blas_int const rows = 1 + call % 15;
        uni20::blas_int const stride = 16 + (call + id) % 7;
        std::vector<float> c(stride * columns, -1.0f);
        uni20::blas::gemm('T', 'T', rows, columns, inner, 1.0f, a.data(), inner, b.data(), columns, 0.0f, c.data(),
                          stride);
        bool correct = true;
        for (uni20::blas_int i = 0; i < stride * columns; ++i)
          correct = correct && c[i] == (i % stride < rows ? 8.0f : -1.0f);
        if (!correct) ++wrong;
      }
    });
  for (auto& thread : threads)
    thread.join();
  EXPECT_EQ(wrong, 0);
}

TEST(BLAS_Wrapper, TransposedGemmAppliesBetaToEveryRow)
{
  std::vector<float> const a{1, 2, 3, 4, 5, 6, 7, 8, 9, 10}; // 2 x 5, op(a) is 5 x 2
  std::vector<float> const b{1, 2, 3, 4};                    // 2 x 2
  auto const nan = std::numeric_limits<float>::quiet_NaN();

  std::vector<float> c(10, nan);
  uni20::blas::gemm('T', 'T', 5, 2, 2, 1.0f, a.data(), 2, b.data(), 2, 0.0f, c.data(), 5);
  EXPECT_EQ(c, (std::vector<float>{7, 15, 23, 31, 39, 10, 22, 34, 46, 58}));

  c.assign(10, 1.0f);
  uni20::blas::gemm('T', 'C', 5, 2, 2, 2.0f, a.data(), 2, b.data(), 2, 3.0f, c.data(), 5);
  EXPECT_EQ(c, (std::vector<float>{17, 33, 49, 65, 81, 23, 47, 71, 95, 119}));

  c.assign(10, 2.0f);
  uni20::blas::gemm('T', 'T', 5, 2, 0, 1.0f, a.data(), 2, b.data(), 2, 3.0f, c.data(), 5);
  EXPECT_EQ(c, std::vector<float>(10, 6.0f));
}
