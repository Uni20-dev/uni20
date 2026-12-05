#include <uni20/backend/cuda/cuda_error.hpp>
#include <uni20/backend/cuda/runtime.hpp>

#include <benchmark/benchmark.h>

#include <chrono>
#include <memory>

namespace
{
using Clock = std::chrono::steady_clock;

enum class Publication
{
  none,
  record_only,
  fresh_event,
  completion
};

template <Publication publication> void submit(benchmark::State& state)
{
  using namespace uni20::cuda;
  auto const bytes = static_cast<std::size_t>(state.range(0));
  auto runtime = initialize({.device_ordinals = {0}});
  auto stream = runtime.device_resources(0).streams().acquire();
  auto const native = stream.native_handle();
  cudaEvent_t reused{};
  check(cudaEventCreateWithFlags(&reused, cudaEventDisableTiming), "create reusable benchmark event", 0);
  void* src = nullptr;
  void* dst = nullptr;
  if (bytes)
  {
    check(cudaMalloc(&src, bytes), "allocate copy source", 0);
    check(cudaMalloc(&dst, bytes), "allocate copy destination", 0);
    check(cudaMemsetAsync(src, 1, bytes, native), "initialize source", 0);
  }
  auto operation = [&] {
    if (bytes) check(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, native), "submit device copy", 0);
    if constexpr (publication == Publication::record_only)
      check(cudaEventRecord(reused, native), "record reusable benchmark event", 0);
    if constexpr (publication == Publication::fresh_event)
    {
      cudaEvent_t event;
      check(cudaEventCreateWithFlags(&event, cudaEventDisableTiming), "create benchmark event", 0);
      check(cudaEventRecord(event, native), "record benchmark event", 0);
      check(cudaEventDestroy(event), "destroy benchmark event", 0);
    }
    if constexpr (publication == Publication::completion)
    {
      auto token = stream.record_completion();
      benchmark::DoNotOptimize(token);
    }
  };
  int const batch = bytes > 4096 ? 8 : 128;
  for (int i = 0; i < batch; ++i)
    operation();
  stream.synchronize();
  double drained_ns = 0;
  while (state.KeepRunningBatch(batch))
  {
    auto const start = Clock::now();
    for (int i = 0; i < batch; ++i)
      operation();
    auto const submitted = Clock::now();
    stream.synchronize();
    auto const drained = Clock::now();
    state.SetIterationTime(std::chrono::duration<double>(submitted - start).count());
    drained_ns += std::chrono::duration<double, std::nano>(drained - start).count();
  }
  state.counters["drained_ns_per_op"] = drained_ns / state.iterations();
  if (src) check(cudaFree(src), "free copy source", 0);
  if (dst) check(cudaFree(dst), "free copy destination", 0);
  check(cudaEventDestroy(reused), "destroy reusable benchmark event", 0);
}

// Isolate allocation and one publication copy of a shared state of the original size.
void shared_state(benchmark::State& state)
{
  struct State
  {
      int device{};
      cudaEvent_t event{};
  };
  for (auto _ : state)
  {
    auto owner = std::make_shared<State>();
    auto published = owner;
    benchmark::DoNotOptimize(published);
  }
}

BENCHMARK(shared_state)->Iterations(500000);
BENCHMARK(submit<Publication::none>)->Arg(4096)->Arg(16 << 20)->UseManualTime();
BENCHMARK(submit<Publication::record_only>)->Arg(0)->Arg(4096)->Arg(16 << 20)->UseManualTime();
BENCHMARK(submit<Publication::fresh_event>)->Arg(0)->Arg(4096)->Arg(16 << 20)->UseManualTime();
BENCHMARK(submit<Publication::completion>)->Arg(0)->Arg(4096)->Arg(16 << 20)->UseManualTime();
} // namespace
