#include <uni20/backend/cutensor/contraction.hpp>
#include <uni20/common/trace.hpp>

#include <stdexcept>
#include <string>
#include <utility>

namespace uni20::cutensor
{
namespace
{
void check(cutensorStatus_t status, char const* operation)
{
  if (status != CUTENSOR_STATUS_SUCCESS)
    throw std::runtime_error(std::string(operation) + ": " + cutensorGetErrorString(status));
}

bool supported(cutensorStatus_t status, char const* operation)
{
  if (status == CUTENSOR_STATUS_NOT_SUPPORTED || status == CUTENSOR_STATUS_ARCH_MISMATCH ||
      status == CUTENSOR_STATUS_INSUFFICIENT_DRIVER)
    return false;
  check(status, operation);
  return true;
}

template <class T, auto Destroy> struct Object
{
    T value{};
    Object() = default;
    Object(Object const&) = delete;
    Object& operator=(Object const&) = delete;
    ~Object()
    {
      if (value)
      {
        auto status = Destroy(value);
        CHECK(status == CUTENSOR_STATUS_SUCCESS, cutensorGetErrorString(status));
      }
    }
};

class DeviceHandle {
  public:
    explicit DeviceHandle(int device) : device_(device)
    {
      cuda::ScopedDevice guard(device_);
      available_ = supported(cutensorCreate(&handle_), "cutensorCreate");
    }
    ~DeviceHandle()
    {
      if (available_)
      {
        cuda::ScopedDevice guard(device_);
        auto status = cutensorDestroy(handle_);
        CHECK(status == CUTENSOR_STATUS_SUCCESS, cutensorGetErrorString(status));
      }
    }
    DeviceHandle(DeviceHandle const&) = delete;
    DeviceHandle& operator=(DeviceHandle const&) = delete;
    [[nodiscard]] cutensorHandle_t get() const { return available_ ? handle_ : nullptr; }

  private:
    int device_;
    cutensorHandle_t handle_{};
    bool available_;
};
} // namespace

void PlanDeleter::operator()(cutensorPlan_t plan) const noexcept
{
  cuda::ScopedDevice guard(device);
  auto status = cutensorDestroyPlan(plan);
  CHECK(status == CUTENSOR_STATUS_SUCCESS, cutensorGetErrorString(status));
}

ContractionPlan prepare(cuda::DeviceResources& resources, cutensorDataType_t type, TensorLayout lhs, TensorLayout rhs,
                        TensorLayout output)
{
  int const device = resources.device().ordinal();
  cuda::ScopedDevice guard(device);
  auto handle = resources.provider_resource<DeviceHandle>(device).get();
  if (!handle) return {};
  using Tensor = Object<cutensorTensorDescriptor_t, cutensorDestroyTensorDescriptor>;
  Tensor a, b, c;
  auto describe = [&](Tensor& tensor, TensorLayout layout) {
    CHECK_EQUAL(layout.extents.size(), layout.modes.size());
    CHECK_EQUAL(layout.strides.size(), layout.modes.size());
    CHECK(std::in_range<std::uint32_t>(layout.modes.size()));
    return supported(
        cutensorCreateTensorDescriptor(handle, &tensor.value, static_cast<std::uint32_t>(layout.modes.size()),
                                       layout.extents.data(), layout.strides.data(), type, layout.alignment),
        "cutensorCreateTensorDescriptor");
  };
  if (!describe(a, lhs) || !describe(b, rhs) || !describe(c, output)) return {};
  auto compute =
      (type == CUTENSOR_R_64F || type == CUTENSOR_C_64F) ? CUTENSOR_COMPUTE_DESC_64F : CUTENSOR_COMPUTE_DESC_32F;
  Object<cutensorOperationDescriptor_t, cutensorDestroyOperationDescriptor> operation;
  if (!supported(cutensorCreateContraction(handle, &operation.value, a.value, lhs.modes.data(), CUTENSOR_OP_IDENTITY,
                                           b.value, rhs.modes.data(), CUTENSOR_OP_IDENTITY, c.value,
                                           output.modes.data(), CUTENSOR_OP_IDENTITY, c.value, output.modes.data(),
                                           compute),
                 "cutensorCreateContraction"))
    return {};
  Object<cutensorPlanPreference_t, cutensorDestroyPlanPreference> preference;
  check(cutensorCreatePlanPreference(handle, &preference.value, CUTENSOR_ALGO_DEFAULT, CUTENSOR_JIT_MODE_NONE),
        "cutensorCreatePlanPreference");
  std::uint64_t limit{};
  if (!supported(
          cutensorEstimateWorkspaceSize(handle, operation.value, preference.value, CUTENSOR_WORKSPACE_DEFAULT, &limit),
          "cutensorEstimateWorkspaceSize"))
    return {};
  cutensorPlan_t native{};
  if (!supported(cutensorCreatePlan(handle, &native, operation.value, preference.value, limit), "cutensorCreatePlan"))
    return {};
  ContractionPlan result{.handle = handle, .plan = {native, PlanDeleter{device}}};
  check(cutensorPlanGetAttribute(handle, native, CUTENSOR_PLAN_REQUIRED_WORKSPACE, &result.workspace_bytes,
                                 sizeof(result.workspace_bytes)),
        "cutensorPlanGetAttribute");
  return result;
}

void execute(ContractionPlan const& plan, cuda::Stream const& stream, void const* alpha, void const* lhs,
             void const* rhs, void const* beta, void* output, void* workspace)
{
  check(cutensorContract(plan.handle, plan.plan.get(), alpha, lhs, rhs, beta, output, output, workspace,
                         plan.workspace_bytes, stream.native_handle()),
        "cutensorContract");
}
} // namespace uni20::cutensor
