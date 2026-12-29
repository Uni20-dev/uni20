#include "environment_products.hpp"
#include <uni20/async/debug_scheduler.hpp>
#include <uni20/backend/cuda/runtime.hpp>
#include <uni20/storage/cuda_storage.hpp>
#include <uni20/tensor_network/two_site_dmrg.hpp>

namespace
{
TEST(CudaEnvironmentProducts, UnequalBondsInBothDirectionsAndOrders)
{
  int count{};
  if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) GTEST_SKIP() << "CUDA device unavailable";
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}, .streams_per_device = 4});
  uni20::cuda::ScopedDevice guard(0);
  uni20::async::DebugScheduler scheduler;
  uni20::async::ScopedScheduler installed(&scheduler);
  using Storage = uni20::PackedSparseBlockStorage<uni20::CudaStorage>;
  auto upload = [](auto const& input) {
    return uni20::tensor_network::detail::materialize_local_block_tensor<Storage, false>(input);
  };
  auto download = [&](auto const& result) {
    EXPECT_EQ(&result.allocation_context(), &runtime.device_resources(0));
    return uni20::tensor_network::detail::materialize_local_block_tensor<uni20::PackedSparseBlockStorage<>, false>(
        result);
  };
  for (bool left : {false, true})
    for (bool bra_first : {false, true})
    {
      SCOPED_TRACE(testing::Message() << "left=" << left << ", bra_first=" << bra_first);
      uni20::test::check_environment_products<uni20::test::ScalarPrecisionContext<double, false>, Storage>(
          left, bra_first, upload, download);
      uni20::test::check_environment_products<uni20::test::ScalarPrecisionContext<float, true>, Storage>(
          left, bra_first, upload, download);
    }
}
} // namespace
