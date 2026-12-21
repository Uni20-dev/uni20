/**
 * \file spectral_clusters.hpp
 * \ingroup linalg
 * \brief Boundary selection for a spectrum ranked in descending order.
 */
#pragma once

#include <uni20/common/trace.hpp>
#include <uni20/core/math.hpp>
#include <uni20/core/numeric_limits.hpp>
#include <uni20/core/scalar_concepts.hpp>

#include <algorithm>
#include <cstddef>
#include <optional>

namespace uni20::linalg
{
/// \brief Treatment of a cluster crossing the requested rank.
enum class ClusterMode
{
  Keep, ///< Include the whole cluster, even beyond a rank limit.
  Drop, ///< Exclude the whole cluster, even below a minimum rank.
  Split ///< Leave the requested rank unchanged.
};

/// \brief Join adjacent spectral values within a relative gap, by default 32 working epsilons.
/// \details Scale gaps by the leading magnitude or the larger adjacent magnitude if greater.
///          Values within 32 epsilons of zero on that scale never extend a cut.
template <Real R> struct ClusterPolicy
{
    ClusterMode mode = ClusterMode::Keep;
    std::optional<R> relative_tolerance = {};
};

namespace detail
{
template <Real R> void validate_cluster_policy(ClusterPolicy<R> const& policy)
{
  auto const& tolerance = policy.relative_tolerance;
  ERROR_IF(tolerance && (!uni20::isfinite(*tolerance) || *tolerance < R{}),
           "Cluster relative tolerance must be finite and nonnegative");
}

// The projection supplies signed values for algebraic order and magnitudes for modulus order.
// Only the cluster crossing the cut can change the prefix. Follow adjacent gaps transitively.
template <Real R, class ValueAt>
[[nodiscard]] std::size_t clustered_rank(std::size_t size, std::size_t rank, ValueAt value_at,
                                         ClusterPolicy<R> const& policy)
{
  if (policy.mode == ClusterMode::Split || rank == 0 || rank == size) return rank;
  R const leading = math::abs(value_at(0));
  R const noise = uni20::is_exact(leading) ? R{} : numeric_limits<R>::epsilon(leading) * 32;
  R const tolerance = policy.relative_tolerance.value_or(noise);
  auto tied = [&](std::size_t boundary) {
    R const left = value_at(boundary - 1), right = value_at(boundary);
    if ((left < R{}) != (right < R{})) return false;
    R const a = math::abs(left), b = math::abs(right);
    R const scale = std::max({leading, a, b});
    if (std::min(a, b) <= noise * scale) return false;
    R const gap = math::abs(left - right);
    return gap == R{} || (tolerance > R{} && gap / scale <= tolerance);
  };
  if (policy.mode == ClusterMode::Keep)
    while (rank < size && tied(rank))
      ++rank;
  else
    while (rank && tied(rank))
      --rank;
  return rank;
}
} // namespace detail
} // namespace uni20::linalg
