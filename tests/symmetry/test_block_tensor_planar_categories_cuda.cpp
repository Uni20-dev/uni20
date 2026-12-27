#include "block_tensor_planar_cases.hpp"

namespace uni20::test::planar
{
TEST(BlockTensorCategoriesCuda, FermionParityMatchesParityWithoutCrossings)
{
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess || !count) GTEST_SKIP() << "CUDA device unavailable";
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}, .streams_per_device = 2});
  auto& resources = runtime.device_resources(0);
  auto const host_a = matrix<Fermionic>();
  auto const host_b = matrix<BosonicAbelian>();
  auto const a = to_device(host_a, resources);
  auto const b = to_device(host_b, resources);
  check_maps(a, b);
  check_linear(a, b);
#if UNI20_BACKEND_CUSOLVER
  check_svd(a, b);
  check_eigh(a, b);
#endif
}
} // namespace uni20::test::planar
