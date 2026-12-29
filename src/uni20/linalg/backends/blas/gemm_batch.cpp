#include "gemm_batch.hpp"

#include <uni20/async/debug_scheduler.hpp>

#if UNI20_USE_CBLAS_GEMM_BATCH || UNI20_USE_CBLAS_GEMM_BATCH_STRIDED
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
#endif

namespace uni20::linalg::detail::blas_backend
{
namespace
{
// The lowered output is nonempty and column-major, with ld >= rows.
// Prove either that whole matrix spans are separate, or that every slice
// fits side by side within a column (the interleaved HOTRG layout).
template <class Matrix> bool disjoint_outputs(gemm_batch_op batch, Matrix const& output)
{
  auto const rows = static_cast<std::size_t>(output.rows);
  auto const cols = static_cast<std::size_t>(output.cols);
  auto const ld = static_cast<std::size_t>(output.leading_dimension);
  auto const stride = batch.output_stride;
  if (stride < rows) return false;
  return cols - 1 <= (stride - rows) / ld || batch.count - 1 <= (ld - rows) / stride;
}
} // namespace

#if UNI20_USE_CBLAS_GEMM_BATCH || UNI20_USE_CBLAS_GEMM_BATCH_STRIDED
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
  if (op == 'C') return CblasConjTrans;
  PANIC("unsupported CBLAS batch transpose", op);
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

struct BatchCrossover
{
    blas_int min_dimension;
    std::size_t min_count;
};

// An empty threshold keeps the prepared GEMM loop.
// Recalibrate with uni20_blas_batch_benchmarks when upgrading a provider.
template <class S> constexpr std::optional<BatchCrossover> batch_crossover([[maybe_unused]] GemmBatchCall path)
{
#if UNI20_BACKEND_MKL
  // Polaron, oneMKL 2024.0, TBB and sequential. At dimension 8 the median
  // loop/strided ratio was 0.69-0.81 at count two and 1.03-1.10 at six.
  // At dimension 4 the loop/grouped ratio reached 1.04-1.13 at count four.
  if (path == GemmBatchCall::strided) return BatchCrossover{.min_dimension = 8, .min_count = 6};
  return BatchCrossover{.min_dimension = 4, .min_count = 4};
#elif UNI20_BACKEND_BLIS
  // Fracton, AOCL 6.0: grouped DGEMM slowed sector contractions at 128.
  // With one arena participant they were close at 256, and grouping won at 320 and 384.
  if constexpr (std::same_as<S, double>)
    if (path == GemmBatchCall::grouped) return BatchCrossover{.min_dimension = 320, .min_count = 2};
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
  // Fortran GEMM qualification does not cover either CBLAS batch routine.
  // Keep R on the prepared loop, including forced calibration calls.
  if (blas::blas_trans_char<S>(a.transform) == 'R' || blas::blas_trans_char<S>(b.transform) == 'R')
    return GemmBatchCall::loop;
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
    if (!threshold || batch.count < threshold->min_count || std::min({m, n, k}) < threshold->min_dimension)
      return GemmBatchCall::loop;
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
  // Packed strides already prove independence for the strided path.
  // Only grouped candidates need this check before allocating pointer arrays.
  if (!disjoint_outputs(batch, c)) return GemmBatchCall::loop;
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
#endif

template <class S>
GemmBatchCall run_large_batch(gemm_batch_op batch, blas::detail::GemmPlan<S> const& plan, S alpha, S beta)
{
  if (!disjoint_outputs(batch, plan.output))
  {
    run_prepared_batch_loop(batch, plan, alpha, beta);
    return GemmBatchCall::loop;
  }
  // Only subdivide large entries when whole products leave participants idle.
  bool const tile_entries = batch.count < async::batch_concurrency();
  async::execute_batch(
      batch.count,
      [&](std::size_t i) {
        auto entry = plan;
        entry.output.data += i * batch.output_stride;
        entry.lhs.data += i * batch.lhs_stride;
        entry.rhs.data += i * batch.rhs_stride;
        if (tile_entries)
          blas::detail::execute_gemm(entry, alpha, beta);
        else
          blas::detail::execute_whole_gemm(entry, alpha, beta);
      },
      async::BatchIsolation::isolated);
  return GemmBatchCall::scheduled;
}

#define INSTANTIATE(S) template GemmBatchCall run_large_batch(gemm_batch_op, blas::detail::GemmPlan<S> const&, S, S)
INSTANTIATE(float);
INSTANTIATE(double);
INSTANTIATE(cfloat);
INSTANTIATE(cdouble);
#if UNI20_HAS_MPLAPACK_FLOAT128 && defined(MPLAPACK_BINARY128_MODE) &&                                                 \
    (MPLAPACK_BINARY128_MODE != MPLAPACK_BINARY128_MODE_LDBL)
INSTANTIATE(float128);
INSTANTIATE(complex<float128>);
#endif
#undef INSTANTIATE
} // namespace uni20::linalg::detail::blas_backend
