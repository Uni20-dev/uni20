#include "block_tensor_irregular_cases.hpp"

namespace
{
using namespace irregular_test;

TEST(CudaIrregularBlockTensor, SparseAndCompleteOperations)
{
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess || !count) GTEST_SKIP() << "CUDA device unavailable";
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}, .streams_per_device = 2});
  auto& resources = runtime.device_resources(0);
  DroppedSpin const sample;
  check_drop(sample, to_device(sample.reduced, resources));
  check_coupling(to_device(coupled_matrix(), resources));
}
} // namespace
