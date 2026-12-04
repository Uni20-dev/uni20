#pragma once

#include <uni20/backend/cuda/runtime.hpp>
#include <uni20/core/types.hpp>

#include <cutensor.h>

#include <concepts>
#include <cstdint>
#include <memory>
#include <span>

namespace uni20::cutensor
{

/// \brief One tensor descriptor in logical axis order, with strides in elements and alignment in bytes.
struct TensorLayout
{
    std::span<std::int64_t const> extents;
    std::span<std::int64_t const> strides;
    std::span<std::int32_t const> modes;
    std::uint32_t alignment;
};

template <class S>
concept SupportedScalar = std::same_as<S, float> || std::same_as<S, double> || std::same_as<S, uni20::cfloat> ||
                          std::same_as<S, uni20::cdouble>;

template <SupportedScalar S> consteval cutensorDataType_t data_type()
{
  if constexpr (std::same_as<S, float>)
    return CUTENSOR_R_32F;
  else if constexpr (std::same_as<S, double>)
    return CUTENSOR_R_64F;
  else if constexpr (std::same_as<S, uni20::cfloat>)
    return CUTENSOR_C_32F;
  else
    return CUTENSOR_C_64F;
}

struct PlanDeleter
{
    int device = -1;
    void operator()(cutensorPlan_t plan) const noexcept;
};

/// \brief One execution plan obtained from a device resource's shared cuTENSOR handle.
struct Plan
{
    cutensorHandle_t handle{};
    std::unique_ptr<std::remove_pointer_t<cutensorPlan_t>, PlanDeleter> plan{};
    std::uint64_t workspace_bytes = 0;
};

/// \brief Consult the handle's native plan cache before acquiring any operand or stream.
/// \return An empty plan when the installed provider declines the device or layout.
[[nodiscard]] Plan prepare(cuda::DeviceResources& resources, cutensorDataType_t type, TensorLayout lhs,
                           TensorLayout rhs, TensorLayout output);

/// \brief Enqueue a prepared contraction with host coefficients and device operands on the supplied stream.
void execute(Plan const& plan, cuda::Stream const& stream, void const* alpha, void const* lhs, void const* rhs,
             void const* beta, void* output, void* workspace);
/// \brief Prepare an additive reduction on the shared device handle.
[[nodiscard]] Plan prepare(cuda::DeviceResources& resources, cutensorDataType_t type, TensorLayout input,
                           TensorLayout output);

/// \brief Enqueue the prepared reduction on the caller's stream.
void reduce(Plan const& plan, cuda::Stream const& stream, void const* one, void const* input, void const* zero,
            void* output, void* workspace);

enum class PermutationMode
{
  overwrite,
  accumulate
};

/// \brief Prepare a scaled permutation or a weighted sum with the destination on the shared device handle.
[[nodiscard]] Plan prepare_permutation(cuda::DeviceResources& resources, cutensorDataType_t type, TensorLayout input,
                                       TensorLayout output, PermutationMode mode);

/// \brief Launch a scaled permutation. A null beta selects the overwrite plan.
void permute(Plan const& plan, cuda::Stream const& stream, void const* alpha, void const* input, void const* beta,
             void* output);
} // namespace uni20::cutensor
