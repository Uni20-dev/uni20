#include <uni20/linalg/ops/contract.hpp>
#include <uni20/linalg/ops/gemm_batch.hpp>
#include <uni20/tensor/tensor.hpp>
#include <uni20/tensor/transform.hpp>

#include <benchmark/benchmark.h>

namespace
{
using namespace uni20;
using namespace uni20::linalg;

template <class F> void measure(benchmark::State& state, uni20::cuda::DeviceResources& device, F submit)
{
  submit();
  device.streams().synchronize();
  for (auto _ : state)
  {
    submit();
    device.streams().synchronize();
  }
}

bool has_space(benchmark::State& state, std::size_t bytes)
{
  int devices{};
  if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices)
  {
    state.SkipWithError("CUDA device unavailable");
    return false;
  }
  uni20::cuda::ScopedDevice guard(0);
  std::size_t free{}, total{};
  uni20::cuda::check(cudaMemGetInfo(&free, &total), "cudaMemGetInfo", 0);
  if (free / 4 * 3 < bytes)
  {
    state.SkipWithError("insufficient device memory for tensors and workspace");
    return false;
  }
  return true;
}

template <class Backend> void Adjacent(benchmark::State& state, Backend backend)
{
  std::size_t n = state.range(0);
  if (!has_space(state, 3 * n * n * sizeof(double))) return;
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}});
  auto& device = runtime.device_resources(0);
  CudaMatrix<double> a(device, n, n), b(device, n, n), c(device, n, n);
  fill(a, 0.5);
  fill(b, 0.25);
  auto axes = make_contraction_axes<2, 2>(std::array<std::pair<std::size_t, std::size_t>, 1>{{{1, 0}}});
  measure(state, device, [&] { contract(backend, c, 1., a, b, axes, 0.); });
}

enum class MiddleBackend
{
  cutensor,
  loop,
  batch
};

// H2[u,r,k,q,d] = sum(s,b) H1[u,r,s,b,k] T[s,b,q,d] in the original column-major layouts.
void HotrgMiddle(benchmark::State& state, MiddleBackend backend)
{
  std::size_t n = state.range(0);
  if (!has_space(state, n * n * n * n * (2 * n + 1) * sizeof(double))) return;
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}});
  auto& device = runtime.device_resources(0);
  CudaTensor<double, 5, ColumnMajor> a(device, n, n, n, n, n), c(device, n, n, n, n, n);
  CudaTensor<double, 4, ColumnMajor> b(device, n, n, n, n);
  fill(a, 0.5);
  fill(b, 0.25);
  auto axes = make_contraction_axes<5, 4>(std::array<std::pair<std::size_t, std::size_t>, 2>{{{2, 0}, {3, 1}}});
  if (backend == MiddleBackend::cutensor)
    measure(state, device, [&] { contract(CutensorBackend{}, c, 1., a, b, axes, 0.); });
  else if (backend == MiddleBackend::loop)
    measure(state, device, [&] { contract(LoopedGemmContractionBackend{CublasBackend{}}, c, 1., a, b, axes, 0.); });
  else
  {
    auto out = mdspec_of(c);
    auto lhs = mdspec_of(std::as_const(a));
    auto rhs = mdspec_of(std::as_const(b));
    auto plan = try_make_looped_contraction_gemm_plan(out, lhs, rhs, axes);
    CHECK(plan.has_value());
    auto cm = make_offset_contraction_matrix_mdspec(out, plan->gemm.output, 0);
    auto am = make_offset_contraction_matrix_mdspec(lhs, plan->gemm.lhs, 0);
    auto bm = make_offset_contraction_matrix_mdspec(rhs, plan->gemm.rhs, 0);
    gemm_batch_op batch{n, static_cast<std::size_t>(plan->lhs_offset_stride),
                        static_cast<std::size_t>(plan->rhs_offset_stride),
                        static_cast<std::size_t>(plan->output_offset_stride)};
    measure(state, device, [&] { dispatch_kernel(CublasBackend{}, batch, cm, 1., am, bm, 0.); });
  }
}
BENCHMARK_CAPTURE(Adjacent, direct_cublas, DirectGemmContractionBackend{CublasBackend{}})
    ->Arg(64)
    ->Arg(256)
    ->Arg(1024)
    ->UseRealTime();
BENCHMARK_CAPTURE(Adjacent, cutensor, CutensorBackend{})->Arg(64)->Arg(256)->Arg(1024)->UseRealTime();
BENCHMARK_CAPTURE(HotrgMiddle, looped_cublas, MiddleBackend::loop)->Arg(16)->Arg(32)->Arg(64)->UseRealTime();
BENCHMARK_CAPTURE(HotrgMiddle, batch_cublas, MiddleBackend::batch)->Arg(16)->Arg(32)->Arg(64)->UseRealTime();
BENCHMARK_CAPTURE(HotrgMiddle, cutensor, MiddleBackend::cutensor)->Arg(16)->Arg(32)->Arg(64)->UseRealTime();
} // namespace
