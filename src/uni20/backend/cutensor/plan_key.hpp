#pragma once

#include "operations.hpp"

#include <array>
#include <atomic>
#include <functional>
#include <uni20/common/trace.hpp>
#include <utility>
#include <vector>

namespace uni20::cutensor::detail
{
// Process-wide like the serial batch diagnostic. Tests can reset it.
inline constinit std::atomic<bool> plan_eviction_warned{false};

enum class OperationKind
{
  contraction,
  reduction,
  permutation,
  addition
};

/// The same parameters drive both lookup and native descriptor creation.
/// The compute descriptor is one of cuTENSOR's immutable predefined constants.
struct PlanKey
{
    OperationKind kind;
    cutensorDataType_t type;
    cutensorComputeDescriptor_t compute;
    std::array<cutensorOperator_t, 3> unary{CUTENSOR_OP_IDENTITY, CUTENSOR_OP_IDENTITY, CUTENSOR_OP_IDENTITY};
    cutensorOperator_t binary = CUTENSOR_OP_ADD;
    cutensorAlgo_t algorithm = CUTENSOR_ALGO_DEFAULT;
    cutensorJitMode_t jit = CUTENSOR_JIT_MODE_NONE;
    cutensorWorksizePreference_t workspace = CUTENSOR_WORKSPACE_DEFAULT;
    std::vector<std::int64_t> tensors;

    PlanKey(OperationKind kind, cutensorDataType_t type)
        : kind(kind), type(type), compute(type == CUTENSOR_R_64F || type == CUTENSOR_C_64F ? CUTENSOR_COMPUTE_DESC_64F
                                                                                           : CUTENSOR_COMPUTE_DESC_32F)
    {}

    void set_layouts(std::span<TensorLayout const> layouts)
    {
      tensors.clear();
      std::size_t size = 2 * layouts.size();
      for (auto const& layout : layouts)
        size += 3 * layout.modes.size();
      tensors.reserve(size);
      // Rank prefixes make the concatenation unambiguous, including rank zero.
      for (auto const& layout : layouts)
      {
        CHECK_EQUAL(layout.extents.size(), layout.modes.size());
        CHECK_EQUAL(layout.strides.size(), layout.modes.size());
        CHECK(std::in_range<std::uint32_t>(layout.modes.size()));
        tensors.push_back(static_cast<std::int64_t>(layout.modes.size()));
        tensors.push_back(layout.alignment);
        tensors.insert(tensors.end(), layout.extents.begin(), layout.extents.end());
        tensors.insert(tensors.end(), layout.strides.begin(), layout.strides.end());
        tensors.insert(tensors.end(), layout.modes.begin(), layout.modes.end());
      }
    }

    bool operator==(PlanKey const&) const = default;
};

struct PlanHash
{
    std::size_t operator()(PlanKey const& key) const noexcept
    {
      std::size_t result = 0;
      auto mix = [&](auto value) {
        result ^= std::hash<decltype(value)>{}(value) + 0x9e3779b9 + (result << 6) + (result >> 2);
      };
      mix(key.kind);
      mix(key.type);
      mix(key.compute);
      for (auto op : key.unary)
        mix(op);
      mix(key.binary);
      mix(key.algorithm);
      mix(key.jit);
      mix(key.workspace);
      for (auto value : key.tensors)
        mix(value);
      return result;
    }
};
} // namespace uni20::cutensor::detail
