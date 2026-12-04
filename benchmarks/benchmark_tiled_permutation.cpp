#include <uni20/async/debug_scheduler.hpp>
#include <uni20/async/tbb_scheduler.hpp>
#include <uni20/tensor/copy.hpp>
#include <uni20/tensor/permute.hpp>
#include <uni20/tensor/transform.hpp>

#include <benchmark/benchmark.h>

#include <algorithm>
#include <cstdint>

namespace
{
using namespace uni20;
using namespace uni20::linalg;

// The view axes match the materializations in dense_hotrg.hpp. The scheduler
// arena limits the parallel run to the number of slots named in each case.
template <class Backend, std::size_t... Axes>
void measure(benchmark::State& state, Backend backend, std::index_sequence<Axes...>)
{
  constexpr auto rank = sizeof...(Axes);
  auto const n = state.range(0);
  async::TbbScheduler scheduler(static_cast<int>(state.range(1)));
  async::ScopedScheduler scope(&scheduler);
  Tensor<double, rank> a(((void)Axes, n)...), b(uninitialized, ((void)Axes, n)...);
  auto view = permute<Axes...>(a);
  for (auto _ : state)
  {
    copy(backend, b, view);
    benchmark::ClobberMemory();
  }
  state.SetBytesProcessed(state.iterations() * 2 * static_cast<std::int64_t>(a.size()) * sizeof(double));
}

#define HOTRG_CASE(name, ...)                                                                                          \
  BENCHMARK_CAPTURE(measure, name##_reference, CpuReferenceBackend{}, (std::index_sequence<__VA_ARGS__>{}))            \
      ->Args({16, 1})                                                                                                  \
      ->Args({64, 1})                                                                                                  \
      ->Args({32, 1})                                                                                                  \
      ->UseRealTime();                                                                                                 \
  BENCHMARK_CAPTURE(measure, name##_tiled, CpuTilingBackend{}, (std::index_sequence<__VA_ARGS__>{}))                   \
      ->Args({16, 1})                                                                                                  \
      ->Args({64, 1})                                                                                                  \
      ->Args({32, 1})                                                                                                  \
      ->Args({64, 4})                                                                                                  \
      ->Args({32, 4})                                                                                                  \
      ->UseRealTime()

HOTRG_CASE(exchange_axes, 1, 0, 3, 2);
HOTRG_CASE(gram_regroup, 1, 3, 0, 2);
HOTRG_CASE(lower_regroup, 1, 0, 2, 3);
HOTRG_CASE(h1_regroup, 0, 1, 4, 3, 2);
HOTRG_CASE(h2_regroup, 2, 4, 0, 1, 3);
#undef HOTRG_CASE

// omatcopy accepts rank-two packed views. This grouped-leg transpose provides
// the direct three-way comparison at the same matrix dimensions.
using Transpose = std::index_sequence<1, 0>;
#if UNI20_EXACT_DOMATCOPY_T
constexpr int small_matrix = std::min(256, UNI20_OMATCOPY_MAX_EXTENT);
constexpr int large_matrix = std::min(1024, UNI20_OMATCOPY_MAX_EXTENT);
#else
constexpr int small_matrix = 256;
constexpr int large_matrix = 1024;
#endif
BENCHMARK_CAPTURE(measure, matrix_reference, CpuReferenceBackend{}, Transpose{})
    ->Args({small_matrix, 1})
    ->Args({large_matrix, 1})
    ->UseRealTime();
BENCHMARK_CAPTURE(measure, matrix_tiled, CpuTilingBackend{}, Transpose{})
    ->Args({small_matrix, 1})
    ->Args({large_matrix, 1})
    ->Args({large_matrix, 4})
    ->UseRealTime();
#if UNI20_EXACT_DOMATCOPY_T
BENCHMARK_CAPTURE(measure, matrix_omatcopy, BlasBackend{}, Transpose{})
    ->Args({small_matrix, 1})
    ->Args({large_matrix, 1})
    ->UseRealTime();
#endif
// All four tensors have the same shape. Only the middle input changes its
// physical order. Device timings include submission and completion of each call.
template <class Backend> void HostMultiplyAdd(benchmark::State& state, Backend backend)
{
  auto const n = state.range(0);
  async::TbbScheduler scheduler(1);
  async::ScopedScheduler scope(&scheduler);
  DenseMatrix<double> out(uninitialized, n, n), x(n, n), y(n, n), z(n, n);
  auto transposed = permute<1, 0>(y);
  for (auto _ : state)
  {
    assign_transform(backend, out, multiply_add{}, x, transposed, z);
    benchmark::ClobberMemory();
  }
  state.SetBytesProcessed(state.iterations() * 4 * n * n * sizeof(double));
}
BENCHMARK_CAPTURE(HostMultiplyAdd, linear, CpuReferenceBackend{})->Arg(1024)->Arg(2048)->UseRealTime();
BENCHMARK_CAPTURE(HostMultiplyAdd, tiled, CpuTilingBackend{})->Arg(1024)->Arg(2048)->UseRealTime();

#if UNI20_BACKEND_CUDA
template <class Backend> void DeviceMultiplyAdd(benchmark::State& state, Backend backend)
{
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess || !count)
  {
    state.SkipWithError("CUDA device unavailable");
    return;
  }
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}});
  auto& device = runtime.device_resources(0);
  auto const n = state.range(0);
  CudaMatrix<double> out(device, n, n), x(device, n, n), y(device, n, n), z(device, n, n);
  auto transposed = permute<1, 0>(y);
  auto run = [&] {
    assign_transform(backend, out, multiply_add{}, x, transposed, z);
    device.streams().synchronize();
  };
  run();
  for (auto _ : state)
    run();
  state.SetBytesProcessed(state.iterations() * 4 * n * n * sizeof(double));
}
BENCHMARK_CAPTURE(DeviceMultiplyAdd, linear, CudaReferenceBackend{})->Arg(1024)->Arg(2048)->UseRealTime();
BENCHMARK_CAPTURE(DeviceMultiplyAdd, tiled, CudaTilingBackend{})->Arg(1024)->Arg(2048)->UseRealTime();
#endif
} // namespace
