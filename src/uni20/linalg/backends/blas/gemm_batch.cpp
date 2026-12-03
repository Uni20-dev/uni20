#include "gemm_batch.hpp"

#if UNI20_BACKEND_MKL
#include <mkl_cblas.h>
#elif UNI20_BACKEND_BLIS
#include <blis.h>
#else
#include <cblas.h>
#endif

#include <algorithm>
#include <uni20/backend/blas/blas_int.hpp>
#include <uni20/backend/blas/threading.hpp>
#include <utility>
#include <vector>

namespace uni20::linalg::detail::blas_backend
{
namespace
{
// Use the vendor integer type for pointer parameters (two equal-width signed
// integer types need not be the same C++ type in an ILP64 build).
#if UNI20_BACKEND_MKL
using VendorInt = MKL_INT;
#elif UNI20_BACKEND_BLIS
using VendorInt = f77_int;
#else
using VendorInt = blasint;
#endif
static_assert(sizeof(VendorInt) == sizeof(blas_int));

auto transpose(char op)
{
  if (op == 'N') return CblasNoTrans;
  if (op == 'T') return CblasTrans;
  return CblasConjTrans;
}

#if UNI20_USE_CBLAS_GEMM_BATCH_STRIDED
template <class Matrix> bool packed_stride(Matrix const& matrix, std::size_t stride)
{
  // The descriptor promises only the last addressed element. Exact packing
  // proves that a full stride is available even after the final matrix.
  auto const rows = static_cast<std::size_t>(matrix.rows);
  return matrix.rows == matrix.leading_dimension && std::in_range<VendorInt>(stride) && stride % rows == 0 &&
         stride / rows == static_cast<std::size_t>(matrix.cols);
}

template <class S> auto strided_gemm()
{
  if constexpr (std::same_as<S, float>)
    return cblas_sgemm_batch_strided;
  else if constexpr (std::same_as<S, double>)
    return cblas_dgemm_batch_strided;
  else if constexpr (std::same_as<S, cfloat>)
    return cblas_cgemm_batch_strided;
  else
    return cblas_zgemm_batch_strided;
}

template <class S> auto strided_coefficient(S const& value)
{
  if constexpr (is_complex_v<S>)
    return &value;
  else
    return value;
}
#endif

#if UNI20_USE_CBLAS_GEMM_BATCH
template <class S> auto grouped_gemm()
{
  if constexpr (std::same_as<S, float>)
    return cblas_sgemm_batch;
  else if constexpr (std::same_as<S, double>)
    return cblas_dgemm_batch;
  else if constexpr (std::same_as<S, cfloat>)
    return cblas_cgemm_batch;
  else
    return cblas_zgemm_batch;
}
#endif
// Minimum of M, N and K. An empty threshold keeps the prepared GEMM loop.
// Recalibrate with uni20_blas_batch_benchmarks when upgrading a provider.
template <class S> constexpr std::optional<blas_int> batch_crossover([[maybe_unused]] GemmBatchCall path)
{
#if UNI20_BACKEND_MKL
  // Polaron, oneMKL 2024.0, TBB and sequential. Grouped wins from 4,
  // while tightly packed strided batches first show a common gain at 8.
  return path == GemmBatchCall::strided ? 8 : 4;
#elif UNI20_BACKEND_BLIS
  // Fracton, AOCL 6.0. Only DGEMM showed a repeatable grouped advantage,
  // starting at 128 for both packed and HOTRG layouts.
  if constexpr (std::same_as<S, double>)
    if (path == GemmBatchCall::grouped) return 128;
#endif
  // OpenBLAS 0.3.32 on Fracton failed both numerical probes. A version
  // that passes can exercise either native path in the calibration benchmark.
  return std::nullopt;
}
} // namespace

template <class S>
GemmBatchCall try_native_batch(gemm_batch_op batch, blas::detail::GemmPlan<S> const& plan, S alpha, S beta,
                               std::optional<GemmBatchCall> requested)
{
  if (batch.count < 2 || !std::in_range<VendorInt>(batch.count)) return GemmBatchCall::loop;
  auto const& a = plan.lhs;
  auto const& b = plan.rhs;
  auto const& c = plan.output;
  auto ta = transpose(blas::blas_trans_char<S>(a.transform));
  auto tb = transpose(blas::blas_trans_char<S>(b.transform));
  VendorInt m = c.rows, n = c.cols, k = blas::transformed_cols(a.rows, a.cols, a.transform);
  VendorInt lda = a.leading_dimension, ldb = b.leading_dimension, ldc = c.leading_dimension;
  VendorInt count = static_cast<VendorInt>(batch.count);
  auto path = GemmBatchCall::grouped;
#if UNI20_USE_CBLAS_GEMM_BATCH_STRIDED
  if (requested != GemmBatchCall::grouped && packed_stride(a, batch.lhs_stride) && packed_stride(b, batch.rhs_stride) &&
      packed_stride(c, batch.output_stride))
    path = GemmBatchCall::strided;
#endif
  if (requested)
  {
    if (*requested != path) return GemmBatchCall::loop;
  }
  else
  {
    auto const threshold = batch_crossover<S>(path);
    if (!threshold || std::min({m, n, k}) < *threshold) return GemmBatchCall::loop;
  }
#if UNI20_BACKEND_BLIS
  // Grouped CBLAS has no per-call rntm_t. Preserve the one-thread policy by
  // retaining the prepared GEMM loop when this runtime is parallel.
  if (bli_info_get_enable_threading() && bli_thread_get_num_threads() != 1) return GemmBatchCall::loop;
#endif
#if UNI20_USE_CBLAS_GEMM_BATCH_STRIDED
  if (path == GemmBatchCall::strided)
  {
    UNI20_EXTERNAL_API_CALL(BLAS, cblas_gemm_batch_strided, m, n, k, count);
    uni20::blas::detail::serial_provider_call(
        strided_gemm<S>(), CblasColMajor, ta, tb, m, n, k, strided_coefficient(alpha), a.data, lda,
        static_cast<VendorInt>(batch.lhs_stride), b.data, ldb, static_cast<VendorInt>(batch.rhs_stride),
        strided_coefficient(beta), c.data, ldc, static_cast<VendorInt>(batch.output_stride), count);
    return GemmBatchCall::strided;
  }
#endif
#if UNI20_USE_CBLAS_GEMM_BATCH
  // One homogeneous group. Only pointer arrays are allocated. Duplicate read
  // pointers and independent output elements follow the gemm_batch_op contract.
  using Element = std::conditional_t<is_complex_v<S>, void, S>;
  std::vector<Element const*> lhs(batch.count), rhs(batch.count);
  std::vector<Element*> output(batch.count);
  for (std::size_t i = 0; i < batch.count; ++i)
  {
    lhs[i] = a.data + i * batch.lhs_stride;
    rhs[i] = b.data + i * batch.rhs_stride;
    output[i] = c.data + i * batch.output_stride;
  }
  UNI20_EXTERNAL_API_CALL(BLAS, cblas_gemm_batch, m, n, k, count);
  uni20::blas::detail::serial_provider_call(grouped_gemm<S>(), CblasColMajor, &ta, &tb, &m, &n, &k, &alpha, lhs.data(),
                                            &lda, rhs.data(), &ldb, &beta, output.data(), &ldc, VendorInt{1}, &count);
  return GemmBatchCall::grouped;
#else
  return GemmBatchCall::loop;
#endif
}

#define INSTANTIATE(S)                                                                                                 \
  template GemmBatchCall try_native_batch(gemm_batch_op, blas::detail::GemmPlan<S> const&, S, S,                       \
                                          std::optional<GemmBatchCall>)
INSTANTIATE(float);
INSTANTIATE(double);
INSTANTIATE(cfloat);
INSTANTIATE(cdouble);
#undef INSTANTIATE
} // namespace uni20::linalg::detail::blas_backend
