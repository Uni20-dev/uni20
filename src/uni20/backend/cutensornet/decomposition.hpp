#pragma once

#include <compare>
#include <cstdint>
#include <cutensornet.h>
#include <optional>
#include <vector>

namespace uni20::cutensornet
{
/// \brief Exact cuTensorNet SVD drivers available to the Uni20 truncation policy.
enum class SvdAlgorithm
{
  gesvd,
  gesvdj,
  gesvdp
};

namespace detail
{
struct TensorLayout
{
    std::vector<std::int64_t> extents;
    std::vector<std::int64_t> strides;
    std::vector<std::int32_t> modes;
    auto operator<=>(TensorLayout const&) const = default;
};

struct DecompositionPlan
{
    cudaDataType_t scalar;
    TensorLayout input, left, right;
    std::optional<SvdAlgorithm> svd;
    auto operator<=>(DecompositionPlan const&) const = default;
};

struct WorkspaceSize
{
    std::int64_t host;
    std::int64_t device;
};
} // namespace detail
} // namespace uni20::cutensornet
