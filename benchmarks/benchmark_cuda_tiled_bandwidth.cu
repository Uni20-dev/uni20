#include <uni20/linalg/backends/cuda/tiled_permutation_kernel.hpp>
#include <uni20/linalg/elementwise_functions.hpp>

#include <cuda_profiler_api.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string_view>

namespace
{
using namespace uni20;
namespace tile = uni20::linalg::detail::cuda_tiling;
namespace reference = uni20::linalg::detail::cuda_reference;

void check_cuda(cudaError_t status)
{
  if (status == cudaSuccess) return;
  std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
  std::exit(EXIT_FAILURE);
}

// Generate finite, nonuniform values for all four scalar formats without a host transfer.
__global__ void initialize(std::uint32_t* words, std::size_t count)
{
  for (std::size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x)
  {
    auto value = static_cast<std::uint32_t>(i);
    value ^= value >> 16;
    value *= 0x7feb352dU;
    value ^= value >> 15;
    value *= 0x846ca68bU;
    value ^= value >> 16;
    words[i] = 0x3f000000U | (value & 0x007fffffU);
  }
}

__global__ void contiguous_copy(uint4* output, uint4 const* input, std::size_t count)
{
  for (std::size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += std::size_t(gridDim.x) * blockDim.x)
    output[i] = input[i];
}

enum class Operation
{
  device_copy,
  contiguous,
  copy,
  weighted,
  multiply_add
};
constexpr std::array names{"memcpy", "plain", "copy", "weighted", "madd"};

template <class S> void measure(char const* scalar, int n, cudaDeviceProp const& device, bool profile)
{
  auto const elements = std::size_t(n) * n;
  auto const bytes = elements * sizeof(S);
  auto const slots = std::max<std::size_t>(2, 1 + 3 * std::size_t(device.l2CacheSize) / bytes);
  auto const allocated = 4 * slots * bytes;
  S* buffer;
  cudaStream_t stream;
  cudaEvent_t begin, end;
  check_cuda(cudaMalloc(&buffer, allocated));
  check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  check_cuda(cudaEventCreate(&begin));
  check_cuda(cudaEventCreate(&end));
  initialize<<<16 * device.multiProcessorCount, 256, 0, stream>>>(reinterpret_cast<std::uint32_t*>(buffer),
                                                                  allocated / sizeof(std::uint32_t));
  check_cuda(cudaGetLastError());
  check_cuda(cudaStreamSynchronize(stream));

  tile::Outer32 outer{};
  outer.element_count = 1;
  reference::StridedElementwisePlan32<4, tile::outer_rank> ternary_outer{};
  ternary_outer.element_count = 1;
  tile::TileAxes const transpose{{n, {1, n}}, {n, {n, 1}}, 0};
  uni20::detail::ElementwiseTileAxes<4> const ternary{{n, {1, 1, n, 1}}, {n, {n, n, 1, n}}, 1};
  for (auto op :
       {Operation::device_copy, Operation::contiguous, Operation::copy, Operation::weighted, Operation::multiply_add})
  {
    auto submit = [&](std::size_t slot) {
      auto* output = buffer + (slot % slots) * elements;
      S const* a = output + slots * elements;
      S const* b = a + slots * elements;
      S const* c = b + slots * elements;
      switch (op)
      {
        case Operation::device_copy:
          check_cuda(cudaMemcpyAsync(output, a, bytes, cudaMemcpyDeviceToDevice, stream));
          break;
        case Operation::contiguous:
        {
          auto const packets = bytes / sizeof(uint4);
          auto const blocks = std::min<std::size_t>((packets + 255) / 256, 65535);
          contiguous_copy<<<blocks, 256, 0, stream>>>(reinterpret_cast<uint4*>(output),
                                                      reinterpret_cast<uint4 const*>(a), packets);
          break;
        }
        case Operation::copy:
          tile::enqueue_copy(output, a, alignof(S), sizeof(S) / alignof(S), transpose, outer, stream, 0);
          break;
        case Operation::weighted:
          tile::enqueue_arithmetic(output, a, make_real_t<S>{0.75}, make_real_t<S>{0.5}, transpose, outer, stream, 0);
          break;
        case Operation::multiply_add:
          tile::enqueue_transform(output, std::array{a, b, c}, linalg::multiply_add{}, ternary, ternary_outer, stream,
                                  0);
          break;
      }
    };
    if (profile)
    {
      // One profiled launch per kernel, in the same order as the timing report.
      if (op == Operation::device_copy) continue;
      check_cuda(cudaProfilerStart());
      submit(0);
      check_cuda(cudaStreamSynchronize(stream));
      check_cuda(cudaProfilerStop());
      continue;
    }

    // Cycle through disjoint working sets so even a 1024-square FP32 input exceeds L2 in aggregate.
    for (std::size_t i = 0; i < std::max<std::size_t>(16, slots); ++i)
      submit(i);
    check_cuda(cudaStreamSynchronize(stream));
    std::array<float, 9> samples{};
    auto const calls = std::max<std::size_t>(12, slots);
    for (std::size_t rep = 0; rep < samples.size(); ++rep)
    {
      check_cuda(cudaEventRecord(begin, stream));
      for (std::size_t i = 0; i < calls; ++i)
        submit(rep * calls + i);
      check_cuda(cudaEventRecord(end, stream));
      check_cuda(cudaEventSynchronize(end));
      float ms;
      check_cuda(cudaEventElapsedTime(&ms, begin, end));
      samples[rep] = 1000 * ms / calls;
    }
    std::sort(samples.begin(), samples.end());
    auto const median = samples[samples.size() / 2];
    auto const traffic = bytes * (op == Operation::multiply_add ? 4 : op == Operation::weighted ? 3 : 2);
    std::printf("%s,%d,%s,%.4f,%.4f,%.4f,%.3f\n", scalar, n, names[static_cast<std::size_t>(op)], median,
                samples.front(), samples.back(), traffic / (1000. * median));
  }
  check_cuda(cudaEventDestroy(end));
  check_cuda(cudaEventDestroy(begin));
  check_cuda(cudaStreamDestroy(stream));
  check_cuda(cudaFree(buffer));
}
} // namespace

int main(int argc, char** argv)
{
  bool const profile = argc == 2 && std::string_view(argv[1]) == "--profile";
  if (argc != 1 && !profile)
  {
    std::fprintf(stderr, "usage: %s [--profile]\n", argv[0]);
    return EXIT_FAILURE;
  }
  cudaDeviceProp device{};
  check_cuda(cudaGetDeviceProperties(&device, 0));
  std::fprintf(stderr, "%s, %d SMs, %d bytes L2\n", device.name, device.multiProcessorCount, device.l2CacheSize);
  if (!profile) std::puts("type,n,operation,us,min_us,max_us,GBs");
  for (int n : {1024, 2048, 4096})
  {
    measure<float>("f32", n, device, profile);
    measure<double>("f64", n, device, profile);
    measure<cfloat>("c64", n, device, profile);
    measure<cdouble>("c128", n, device, profile);
  }
}
