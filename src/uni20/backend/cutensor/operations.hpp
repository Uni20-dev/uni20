#pragma once

#include <uni20/backend/cuda/buffer.hpp>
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

/// \brief Cumulative process-wide counts, including completed device lifetimes.
struct PlanCacheStatistics
{
    std::uint64_t hits, misses, creations, evictions;
};

[[nodiscard]] PlanCacheStatistics plan_cache_statistics() noexcept;

namespace detail
{
struct Lease;
}

struct PlanDeleter
{
    int device = -1;
    std::shared_ptr<detail::Lease> lease{};
    void operator()(cutensorPlan_t plan) const noexcept;
};

/// \brief Exclusive use of one plan until submission or abandonment.
/// \pre The owning device resources must outlive the lease.
/// \details Submission consumes the lease and returns the same completion used for buffer accesses.
struct Plan
{
    cutensorHandle_t handle{};
    std::unique_ptr<std::remove_pointer_t<cutensorPlan_t>, PlanDeleter> plan{};
    std::uint64_t workspace_bytes = 0;
};

/// \brief Unary conjugations applied by a native contraction before multiplication.
struct ContractionConjugation
{
    bool lhs = false;
    bool rhs = false;
};

/// \brief Look up or create a plan on the device handle before acquiring any operand or stream.
/// \return An empty plan when the installed provider declines the device or layout.
[[nodiscard]] Plan prepare(cuda::DeviceResources& resources, cutensorDataType_t type, TensorLayout lhs,
                           TensorLayout rhs, TensorLayout output, ContractionConjugation conjugate = {});

/// \brief Enqueue a prepared contraction with host coefficients and device operands on the supplied stream.
[[nodiscard]] cuda::AccessCompletion execute(Plan plan, cuda::Stream const& stream, void const* alpha, void const* lhs,
                                             void const* rhs, void const* beta, void* output, void* workspace);
/// \brief Prepare an additive reduction on the shared device handle.
[[nodiscard]] Plan prepare(cuda::DeviceResources& resources, cutensorDataType_t type, TensorLayout input,
                           TensorLayout output);

/// \brief Enqueue the prepared reduction on the caller's stream.
[[nodiscard]] cuda::AccessCompletion reduce(Plan plan, cuda::Stream const& stream, void const* one, void const* input,
                                            void const* zero, void* output, void* workspace);

enum class PermutationMode
{
  overwrite,
  accumulate
};

/// \brief Prepare a scaled permutation or a weighted sum with the destination on the shared device handle.
[[nodiscard]] Plan prepare_permutation(cuda::DeviceResources& resources, cutensorDataType_t type, TensorLayout input,
                                       TensorLayout output, PermutationMode mode);

/// \brief Launch a scaled permutation. A null beta selects the overwrite plan.
[[nodiscard]] cuda::AccessCompletion permute(Plan plan, cuda::Stream const& stream, void const* alpha,
                                             void const* input, void const* beta, void* output);
} // namespace uni20::cutensor
