#include "execution.hpp"
#include <uni20/backend/cuda/stream_allocation.hpp>

#include <array>
#include <memory>
#include <stdexcept>
#include <string>

namespace uni20::cutensornet
{
namespace
{
template <auto Destroy> struct Deleter
{
    template <class T> void operator()(T* object) const noexcept
    {
      auto const status = Destroy(object);
      CHECK(status == CUTENSORNET_STATUS_SUCCESS, cutensornetGetErrorString(status));
    }
};
template <class T, auto Destroy> using Object = std::unique_ptr<std::remove_pointer_t<T>, Deleter<Destroy>>;

auto descriptor(cutensornetHandle_t handle, detail::TensorLayout const& layout, cudaDataType_t scalar)
{
  cutensornetTensorDescriptor_t raw{};
  detail::check_setup(cutensornetCreateTensorDescriptor(
                          handle, static_cast<int32_t>(layout.modes.size()), layout.extents.data(),
                          layout.strides.empty() ? nullptr : layout.strides.data(), layout.modes.data(), scalar, &raw),
                      "cutensornetCreateTensorDescriptor");
  return Object<cutensornetTensorDescriptor_t, cutensornetDestroyTensorDescriptor>(raw);
}

auto config(cutensornetHandle_t handle, SvdAlgorithm algorithm)
{
  cutensornetTensorSVDConfig_t raw{};
  detail::check_setup(cutensornetCreateTensorSVDConfig(handle, &raw), "cutensornetCreateTensorSVDConfig");
  Object<cutensornetTensorSVDConfig_t, cutensornetDestroyTensorSVDConfig> guard(raw);
  constexpr std::array algorithms{CUTENSORNET_TENSOR_SVD_ALGO_GESVD, CUTENSORNET_TENSOR_SVD_ALGO_GESVDJ,
                                  CUTENSORNET_TENSOR_SVD_ALGO_GESVDP};
  auto const driver = algorithms.at(static_cast<std::size_t>(algorithm));
  detail::check_setup(
      cutensornetTensorSVDConfigSetAttribute(handle, raw, CUTENSORNET_TENSOR_SVD_CONFIG_ALGO, &driver, sizeof(driver)),
      "cutensornetTensorSVDConfigSetAttribute");
  return guard;
}

} // namespace

void Handle::decompose(detail::DecompositionPlan const& plan, cuda::DeviceResources& resources,
                       cuda::Stream const& stream, void const* input, void* left, void* values, void* right)
{
  this->invoke([&](cutensornetHandle_t handle) {
    auto a = descriptor(handle, plan.input, plan.scalar);
    auto u = descriptor(handle, plan.left, plan.scalar);
    auto v = descriptor(handle, plan.right, plan.scalar);
    cutensornetWorkspaceDescriptor_t raw_workspace{};
    detail::check_setup(cutensornetCreateWorkspaceDescriptor(handle, &raw_workspace),
                        "cutensornetCreateWorkspaceDescriptor");
    Object<cutensornetWorkspaceDescriptor_t, cutensornetDestroyWorkspaceDescriptor> work(raw_workspace);
    Object<cutensornetTensorSVDConfig_t, cutensornetDestroyTensorSVDConfig> options;
    if (plan.svd) options = config(handle, *plan.svd);
    auto found = workspace_sizes_.find(plan);
    if (found == workspace_sizes_.end())
    {
      if (plan.svd)
        detail::check_setup(
            cutensornetWorkspaceComputeSVDSizes(handle, a.get(), u.get(), v.get(), options.get(), work.get()),
            "cutensornetWorkspaceComputeSVDSizes");
      else
        detail::check_setup(cutensornetWorkspaceComputeQRSizes(handle, a.get(), u.get(), v.get(), work.get()),
                            "cutensornetWorkspaceComputeQRSizes");
      auto query = [&](cutensornetMemspace_t location) {
        std::int64_t bytes{};
        detail::check_setup(cutensornetWorkspaceGetMemorySize(handle, work.get(), CUTENSORNET_WORKSIZE_PREF_RECOMMENDED,
                                                              location, CUTENSORNET_WORKSPACE_SCRATCH, &bytes),
                            "cutensornetWorkspaceGetMemorySize");
        if (!std::in_range<std::size_t>(bytes)) throw std::length_error("cuTensorNet workspace size");
        return bytes;
      };
      found = workspace_sizes_
                  .emplace(plan,
                           detail::WorkspaceSize{query(CUTENSORNET_MEMSPACE_HOST), query(CUTENSORNET_MEMSPACE_DEVICE)})
                  .first;
    }
    auto const sizes = found->second;
    // Reuse the caller's leased stream for allocation. The owner never acquires a stream or handle.
    cuda::StreamAllocation<std::byte> scratch(stream, sizes.device,
                                              resources.device().capabilities().memory_pools_supported);
    auto host = std::make_unique_for_overwrite<std::byte[]>(sizes.host);
    auto attach = [&](cutensornetMemspace_t space, void* pointer, std::int64_t bytes) {
      if (bytes)
        detail::check_setup(
            cutensornetWorkspaceSetMemory(handle, work.get(), space, CUTENSORNET_WORKSPACE_SCRATCH, pointer, bytes),
            "cutensornetWorkspaceSetMemory");
    };
    attach(CUTENSORNET_MEMSPACE_DEVICE, scratch.data(), sizes.device);
    attach(CUTENSORNET_MEMSPACE_HOST, host.get(), sizes.host);
    auto status = plan.svd ? cutensornetTensorSVD(handle, a.get(), input, u.get(), left, values, v.get(), right,
                                                  options.get(), nullptr, work.get(), stream.native_handle())
                           : cutensornetTensorQR(handle, a.get(), input, u.get(), left, v.get(), right, work.get(),
                                                 stream.native_handle());
    // Even a provider error can follow partial submission. Keep the lease and both workspaces through completion.
    stream.synchronize();
    if (status != CUTENSORNET_STATUS_SUCCESS)
      throw std::runtime_error(std::string(plan.svd ? "cutensornetTensorSVD: " : "cutensornetTensorQR: ") +
                               cutensornetGetErrorString(status));
  });
}
} // namespace uni20::cutensornet
