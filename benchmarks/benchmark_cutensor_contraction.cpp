#include <uni20/linalg/ops/contract.hpp>
#include <uni20/linalg/ops/gemm_batch.hpp>
#include <uni20/tensor/copy.hpp>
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
    measure(state, device, [&] {
      contract(LoopedGemmContractionBackend{PortableGemmBatchBackend{CublasBackend{}}}, c, 1., a, b, axes, 0.);
    });
  else
    measure(state, device, [&] { contract(LoopedGemmContractionBackend{CublasBackend{}}, c, 1., a, b, axes, 0.); });
}
// Materializations of the column-major operands surrounding the HOTRG middle contraction.
enum class PermutationOperation
{
  copy,
  scale,
  weighted
};

template <PermutationOperation Op, class Backend, std::size_t... Axis>
void HotrgPermutation(benchmark::State& state, Backend backend, std::index_sequence<Axis...>)
{
  auto n = state.range(0);
  auto elements = (std::size_t{1} * ... * ((void)Axis, static_cast<std::size_t>(n)));
  if (!has_space(state, 2 * elements * sizeof(double))) return;
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}});
  auto& device = runtime.device_resources(0);
  CudaTensor<double, sizeof...(Axis), ColumnMajor> a(device, ((void)Axis, n)...), b(device, ((void)Axis, n)...);
  fill(a, 0.5);
  fill(b, 1.);
  auto view = permute<Axis...>(a);
  measure(state, device, [&] {
    if constexpr (Op == PermutationOperation::copy)
      copy(backend, b, view);
    else if constexpr (Op == PermutationOperation::scale)
      assign_transform(backend, b, scale{2.}, view);
    else
      transform_inplace(backend, b, axpby{2., 0.25}, view);
  });
  state.SetBytesProcessed(state.iterations() * elements * sizeof(double) *
                          (Op == PermutationOperation::weighted ? 3 : 2));
}

template <class Axes, class Backend> void register_permutations(std::string shape, Backend backend)
{
  auto add = [&]<PermutationOperation Op>(char const* name) {
    benchmark::RegisterBenchmark(("HotrgPermutation/" + shape + "/" + name + "/" + std::string(Backend::name)).c_str(),
                                 [backend](benchmark::State& state) { HotrgPermutation<Op>(state, backend, Axes{}); })
        ->Arg(32)
        ->Arg(64)
        ->UseRealTime();
  };
  if constexpr (!std::same_as<Backend, CutensorBackend>) add.template operator()<PermutationOperation::copy>("copy");
  add.template operator()<PermutationOperation::scale>("scale");
  add.template operator()<PermutationOperation::weighted>("axpby");
}
[[maybe_unused]] bool const registered_permutations = [] {
  auto add = []<class Axes>(char const* shape) {
    register_permutations<Axes>(shape, CudaReferenceBackend{});
    register_permutations<Axes>(shape, CudaTilingBackend{});
    register_permutations<Axes>(shape, CutensorBackend{});
  };
  add.template operator()<std::index_sequence<0, 1, 4, 3, 2>>("H1");
  add.template operator()<std::index_sequence<1, 0, 2, 3>>("T");
  add.template operator()<std::index_sequence<2, 4, 0, 1, 3>>("H2");
  return true;
}();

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
