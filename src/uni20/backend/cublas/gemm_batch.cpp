#include "gemm_batch.hpp"
#include "gemm_batch_pointers.hpp"

#include <bit>
#include <uni20/backend/cuda/stream_allocation.hpp>
#include <utility>

namespace uni20::cublas::detail
{
namespace
{
auto routines(float) { return std::pair{&cublasSgemmStridedBatched, &cublasSgemmBatched}; }
auto routines(double) { return std::pair{&cublasDgemmStridedBatched, &cublasDgemmBatched}; }
auto routines(cuComplex) { return std::pair{&cublasCgemmStridedBatched, &cublasCgemmBatched}; }
auto routines(cuDoubleComplex) { return std::pair{&cublasZgemmStridedBatched, &cublasZgemmBatched}; }
} // namespace

template <CublasScalar S>
void gemm_batch_call(ExecutionLease& execution, bool strided, cublasOperation_t ta, cublasOperation_t tb, int m, int n,
                     int k, S alpha, S const* lhs, int lda, std::size_t stride_a, S const* rhs, int ldb,
                     std::size_t stride_b, S beta, S* output, int ldc, std::size_t stride_c, int count)
{
  using T = std::conditional_t<std::same_as<S, cfloat>, cuComplex,
                               std::conditional_t<std::same_as<S, cdouble>, cuDoubleComplex, S>>;
  auto const scale = std::bit_cast<T>(alpha), accum = std::bit_cast<T>(beta);
  auto const [strided_call, pointer_call] = routines(scale);
  auto const* a = reinterpret_cast<T const*>(lhs);
  auto const* b = reinterpret_cast<T const*>(rhs);
  auto* c = reinterpret_cast<T*>(output);
  auto handle = execution.handle().native_handle();
  auto const& stream = execution.stream();
  if (strided)
  {
    UNI20_EXTERNAL_API_CALL(CUBLAS, cublasGemmStridedBatched, m, n, k, count);
    check(strided_call(handle, ta, tb, m, n, k, &scale, a, lda, static_cast<long long>(stride_a), b, ldb,
                       static_cast<long long>(stride_b), &accum, c, ldc, static_cast<long long>(stride_c), count),
          "cublasGemmStridedBatched", stream.device());
    return;
  }

  // One stream-ordered allocation holds three typed arrays. Free is enqueued
  // after the provider, including when a checked CUDA call throws.
  auto const size = static_cast<std::size_t>(count);
  cuda::StreamAllocation<T*> table(stream, 3 * size, true);
  auto** ap = static_cast<T const**>(static_cast<void*>(table.data()));
  auto** bp = ap + size;
  auto** cp = table.data() + 2 * size;
  fill_batch_pointers(ap, bp, cp, a, stride_a, b, stride_b, c, stride_c, count, stream.native_handle(),
                      stream.device());
  UNI20_EXTERNAL_API_CALL(CUBLAS, cublasGemmBatched, m, n, k, count);
  check(pointer_call(handle, ta, tb, m, n, k, &scale, ap, lda, bp, ldb, &accum, cp, ldc, count), "cublasGemmBatched",
        stream.device());
}

#define INSTANTIATE(S)                                                                                                 \
  template void gemm_batch_call(ExecutionLease&, bool, cublasOperation_t, cublasOperation_t, int, int, int, S,         \
                                S const*, int, std::size_t, S const*, int, std::size_t, S, S*, int, std::size_t, int)
INSTANTIATE(float);
INSTANTIATE(double);
INSTANTIATE(cfloat);
INSTANTIATE(cdouble);
#undef INSTANTIATE
} // namespace uni20::cublas::detail
