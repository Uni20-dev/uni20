#include "execution.hpp"

#include <uni20/backend/cuda/cuda_error.hpp>

#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace uni20::cutensornet
{
void detail::check_setup(cutensornetStatus_t status, char const* operation)
{
  if (status == CUTENSORNET_STATUS_SUCCESS) return;
  auto message = std::string(operation) + ": " + cutensornetGetErrorString(status);
  if (status == CUTENSORNET_STATUS_NOT_SUPPORTED || status == CUTENSORNET_STATUS_ARCH_MISMATCH)
    throw UnsupportedPlan(message);
  throw std::runtime_error(message);
}

namespace
{

void destroy_descriptor(cutensornetTensorDescriptor_t descriptor) noexcept
{
  auto const status = cutensornetDestroyTensorDescriptor(descriptor);
  CHECK(status == CUTENSORNET_STATUS_SUCCESS, "cutensornetDestroyTensorDescriptor", static_cast<int>(status));
}
} // namespace

detail::NativeHandle::NativeHandle(int device) : device_(device)
{
  detail::check_setup(cutensornetCreate(&handle_), "cutensornetCreate");
}

detail::NativeHandle::~NativeHandle()
{
  if (cuda::detail::fatal_error_latched(device_.device())) return;
  auto const status = cutensornetDestroy(handle_);
  CHECK(status == CUTENSORNET_STATUS_SUCCESS, "cutensornetDestroy", static_cast<int>(status));
}

std::size_t Handle::version() const
{
  return this->invoke([](cutensornetHandle_t) { return cutensornetGetVersion(); });
}

std::size_t Handle::tensor_storage_bytes(std::span<std::int64_t const> extents, cudaDataType_t type) const
{
  if (!std::in_range<std::int32_t>(extents.size())) throw std::length_error("cuTensorNet descriptor rank");
  return this->invoke([&](cutensornetHandle_t native) {
    std::vector<std::int32_t> modes(extents.size());
    std::iota(modes.begin(), modes.end(), 0);
    cutensornetTensorDescriptor_t descriptor{};
    detail::check_setup(cutensornetCreateTensorDescriptor(native, static_cast<std::int32_t>(modes.size()),
                                                          extents.data(), nullptr, modes.data(), type, &descriptor),
                        "cutensornetCreateTensorDescriptor");
    std::unique_ptr<std::remove_pointer_t<cutensornetTensorDescriptor_t>, decltype(&destroy_descriptor)> cleanup(
        descriptor, &destroy_descriptor);
    std::int32_t rank{};
    std::size_t bytes{};
    detail::check_setup(cutensornetGetTensorDetails(native, descriptor, &rank, &bytes, nullptr, nullptr, nullptr),
                        "cutensornetGetTensorDetails");
    return bytes;
  });
}

HandlePool::HandlePool(cuda::DeviceResources& resources)
    : ResourcePool(resources.max_cutensornet_handles(),
                   [device = resources.device().ordinal()] { return Handle(device); }),
      streams_(resources.streams())
{}

HandlePool& handle_pool(cuda::DeviceResources& resources) { return resources.provider_resource<HandlePool>(resources); }
} // namespace uni20::cutensornet
