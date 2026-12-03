#include <uni20/backend/cutensor/operations.hpp>
#include <uni20/common/trace.hpp>

#include <array>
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

namespace
{
using Tensor = Object<cutensorTensorDescriptor_t, cutensorDestroyTensorDescriptor>;
using Operation = Object<cutensorOperationDescriptor_t, cutensorDestroyOperationDescriptor>;

bool describe(cutensorHandle_t handle, Tensor& tensor, cutensorDataType_t type, TensorLayout layout)
{
  CHECK_EQUAL(layout.extents.size(), layout.modes.size());
  CHECK_EQUAL(layout.strides.size(), layout.modes.size());
  CHECK(std::in_range<std::uint32_t>(layout.modes.size()));
  return supported(cutensorCreateTensorDescriptor(handle, &tensor.value,
                                                  static_cast<std::uint32_t>(layout.modes.size()),
                                                  layout.extents.data(), layout.strides.data(), type, layout.alignment),
                   "cutensorCreateTensorDescriptor");
}

template <std::size_t N, class DescribeOperation>
Plan prepare_plan(cuda::DeviceResources& resources, cutensorDataType_t type, std::array<TensorLayout, N> layouts,
                  DescribeOperation describe_operation)
{
  int const device = resources.device().ordinal();
  cuda::ScopedDevice guard(device);
  auto handle = resources.provider_resource<DeviceHandle>(device).get();
  if (!handle) return {};
  auto compute =
      (type == CUTENSOR_R_64F || type == CUTENSOR_C_64F) ? CUTENSOR_COMPUTE_DESC_64F : CUTENSOR_COMPUTE_DESC_32F;
  std::array<Tensor, N> tensors;
  for (std::size_t i = 0; i < N; ++i)
    if (!describe(handle, tensors[i], type, layouts[i])) return {};
  Operation operation;
  if (!describe_operation(handle, operation, tensors, compute)) return {};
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
  Plan result{.handle = handle, .plan = {native, PlanDeleter{device}}};
  check(cutensorPlanGetAttribute(handle, native, CUTENSOR_PLAN_REQUIRED_WORKSPACE, &result.workspace_bytes,
                                 sizeof(result.workspace_bytes)),
        "cutensorPlanGetAttribute");
  return result;
}
} // namespace

Plan prepare(cuda::DeviceResources& resources, cutensorDataType_t type, TensorLayout lhs, TensorLayout rhs,
             TensorLayout output)
{
  return prepare_plan(resources, type, std::array{lhs, rhs, output},
                      [&](auto handle, Operation& op, auto const& tensors, auto compute) {
                        auto const& [a, b, c] = tensors;
                        return supported(cutensorCreateContraction(handle, &op.value, a.value, lhs.modes.data(),
                                                                   CUTENSOR_OP_IDENTITY, b.value, rhs.modes.data(),
                                                                   CUTENSOR_OP_IDENTITY, c.value, output.modes.data(),
                                                                   CUTENSOR_OP_IDENTITY, c.value, output.modes.data(),
                                                                   compute),
                                         "cutensorCreateContraction");
                      });
}

Plan prepare(cuda::DeviceResources& resources, cutensorDataType_t type, TensorLayout input, TensorLayout output)
{
  return prepare_plan(
      resources, type, std::array{input, output}, [&](auto handle, Operation& op, auto const& tensors, auto compute) {
        auto const& [a, d] = tensors;
        return supported(cutensorCreateReduction(handle, &op.value, a.value, input.modes.data(), CUTENSOR_OP_IDENTITY,
                                                 d.value, output.modes.data(), CUTENSOR_OP_IDENTITY, d.value,
                                                 output.modes.data(), CUTENSOR_OP_ADD, compute),
                         "cutensorCreateReduction");
      });
}

Plan prepare_permutation(cuda::DeviceResources& resources, cutensorDataType_t type, TensorLayout input,
                         TensorLayout output, PermutationMode mode)
{
  return prepare_plan(
      resources, type, std::array{input, output}, [&](auto handle, Operation& op, auto const& tensors, auto compute) {
        auto const& [a, d] = tensors;
        if (mode == PermutationMode::overwrite)
          return supported(cutensorCreatePermutation(handle, &op.value, a.value, input.modes.data(),
                                                     CUTENSOR_OP_IDENTITY, d.value, output.modes.data(), compute),
                           "cutensorCreatePermutation");
        return supported(cutensorCreateElementwiseBinary(handle, &op.value, a.value, input.modes.data(),
                                                         CUTENSOR_OP_IDENTITY, d.value, output.modes.data(),
                                                         CUTENSOR_OP_IDENTITY, d.value, output.modes.data(),
                                                         CUTENSOR_OP_ADD, compute),
                         "cutensorCreateElementwiseBinary");
      });
}

void permute(Plan const& plan, cuda::Stream const& stream, void const* alpha, void const* input, void const* beta,
             void* output)
{
  if (beta)
    check(cutensorElementwiseBinaryExecute(plan.handle, plan.plan.get(), alpha, input, beta, output, output,
                                           stream.native_handle()),
          "cutensorElementwiseBinaryExecute");
  else
    check(cutensorPermute(plan.handle, plan.plan.get(), alpha, input, output, stream.native_handle()),
          "cutensorPermute");
}

void reduce(Plan const& plan, cuda::Stream const& stream, void const* one, void const* input, void const* zero,
            void* output, void* workspace)
{
  check(cutensorReduce(plan.handle, plan.plan.get(), one, input, zero, output, output, workspace, plan.workspace_bytes,
                       stream.native_handle()),
        "cutensorReduce");
}

void execute(Plan const& plan, cuda::Stream const& stream, void const* alpha, void const* lhs, void const* rhs,
             void const* beta, void* output, void* workspace)
{
  check(cutensorContract(plan.handle, plan.plan.get(), alpha, lhs, rhs, beta, output, output, workspace,
                         plan.workspace_bytes, stream.native_handle()),
        "cutensorContract");
}
} // namespace uni20::cutensor
