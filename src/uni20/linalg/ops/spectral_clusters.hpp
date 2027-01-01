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
#include <cmath>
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

/// \brief How to place a cut so that it does not divide a cluster of nearly equal values.
/// \details Compare each value with the one next to the requested cut. They are tied if they have the
///          same sign and differ by at most `relative_tolerance` times the larger magnitude, or by at
///          most 32 working epsilons times the leading magnitude, or the larger compared magnitude if
///          greater. The default tolerance is `epsilon^(3/8)`, about 1.3e-6 in fp64. A tolerance of
///          zero ties only equal values. Values within 32 epsilons of zero on the leading scale never tie.
template <Real R> struct ClusterPolicy
{
    ClusterMode mode = ClusterMode::Keep;
    std::optional<R> relative_tolerance = {};
    /// \brief Fraction of the requested rank within which to look for a wide gap. Zero looks for none.
    /// \details `Keep` looks at larger ranks and `Drop` at smaller ones. Take the nearest cut whose gap in
    ///          `sqrt(value)` is at least as large as every later one, or else the cut with the largest
    ///          relative gap. Gaps that differ by at most `relative_tolerance` times the larger one count
    ///          as equal, and then the nearest cut wins. If every cut in reach is tied, treat the cluster
    ///          as without a window. This needs the complete spectrum. Negative values count as zero.
    double gap_window = 0;
};

namespace detail
{
// Use the stored threshold at the spectrum's precision. A supplied spectrum
// can start with exact values or be entirely exact, with no precision to adopt.
template <Real R, class ValueAt> [[nodiscard]] R spectral_threshold(R const& value, std::size_t size, ValueAt& value_at)
{
  if constexpr (has_runtime_precision_v<R>)
  {
    for (std::size_t i = 0; i < size; ++i)
    {
      auto const p = precision_of(value_at(i));
      if (!p.is_exact()) return assume_exact(value).at(p);
    }
  }
  return value;
}

template <Real R> void validate_cluster_policy(ClusterPolicy<R> const& policy)
{
  auto const& tolerance = policy.relative_tolerance;
  ERROR_IF(tolerance && (!uni20::isfinite(*tolerance) || *tolerance < R{}),
           "Cluster relative tolerance must be finite and nonnegative");
  ERROR_IF(!(policy.gap_window >= 0 && policy.gap_window <= 1), "Cluster gap window must lie between zero and one",
           policy.gap_window);
}

// Rounding splits a multiplet further at each step of an iterative algorithm, so the default is much wider than
// one rounding error. 3/8 of the digits leaves it between the splittings and the level spacings measured in #517.
template <Real R> [[nodiscard]] R default_cluster_tolerance(R const& epsilon)
{
  R const eighth_root = math::sqrt(math::sqrt(math::sqrt(epsilon)));
  return eighth_root * eighth_root * eighth_root;
}

// Best cut with a wide gap in reach of `rank`, or zero if every cut there is tied. `positive` replaces the values
// that count as zero. A symmetric spectrum can have equal gaps, which rounding would put in any order: of gaps equal
// within `tolerance`, take the one nearest to `rank`.
template <Real R, class Positive, class Tied>
[[nodiscard]] std::size_t rank_at_wide_gap(std::size_t size, std::size_t rank, ClusterMode mode, double window,
                                           R const& tolerance, Positive positive, Tied tied)
{
  bool const keep = mode == ClusterMode::Keep;
  auto const reach = static_cast<std::size_t>(std::ceil(window * static_cast<double>(rank)));
  auto const first = keep ? rank : std::max<std::size_t>(rank - std::min(rank, reach), 1);
  auto const last = keep ? std::min(size, rank + reach) : rank;
  auto matches = [&](R const& gap, R const& widest) { return widest - gap <= tolerance * widest; };
  // Zero for a cut that does not qualify.
  auto relative_gap = [&](std::size_t cut) -> R {
    R const left = positive(cut - 1);
    return left > R{} && !tied(cut - 1, cut) ? (left - positive(cut)) / left : R{};
  };
  // Nothing is cut at the full rank, so it always qualifies.
  std::size_t nearest = last == size ? size : 0;
  R later{}, widest{};
  R right = positive(size - 1);
  for (std::size_t cut = size - 1; cut >= first; --cut)
  {
    R const left = positive(cut - 1);
    R const gap = math::sqrt(left) - math::sqrt(right);
    if (R const relative = cut <= last ? relative_gap(cut) : R{}; relative > R{})
    {
      if (matches(gap, later) && (keep || nearest == 0)) nearest = cut;
      if (relative > widest) widest = relative;
    }
    if (gap > later) later = gap;
    right = left;
  }
  if (nearest) return nearest;
  for (std::size_t step = 0; step <= last - first; ++step)
  {
    auto const cut = keep ? first + step : last - step;
    if (R const relative = relative_gap(cut); relative > R{} && matches(relative, widest)) return cut;
  }
  return 0;
}

// The projection supplies signed values for algebraic order and magnitudes for modulus order.
// Measure the cluster from the value at the cut. Following neighbours instead has no limit when levels are dense.
template <Real R, class ValueAt>
[[nodiscard]] std::size_t clustered_rank(std::size_t size, std::size_t rank, ValueAt value_at,
                                         ClusterPolicy<R> const& policy)
{
  if (policy.mode == ClusterMode::Split || rank == 0 || rank == size) return rank;
  R const leading = math::abs(value_at(0));
  bool const exact = uni20::is_exact(leading);
  R const epsilon = exact ? R{} : numeric_limits<R>::epsilon(leading);
  R const noise = epsilon * 32;
  R const tolerance = policy.relative_tolerance ? spectral_threshold(*policy.relative_tolerance, size, value_at)
                      : exact                   ? R{}
                                                : default_cluster_tolerance(epsilon);
  auto tied = [&](std::size_t upper, std::size_t lower) {
    R const left = value_at(upper), right = value_at(lower);
    if ((left < R{}) != (right < R{})) return false;
    R const a = math::abs(left), b = math::abs(right);
    R const local = std::max(a, b), scale = std::max(leading, local);
    if (std::min(a, b) <= noise * scale) return false;
    R const gap = math::abs(left - right);
    return gap == R{} || (tolerance > R{} && (gap <= noise * scale || gap / local <= tolerance));
  };
  R const floor = noise * leading;
  if (policy.gap_window > 0 && value_at(rank - 1) > floor)
  {
    auto positive = [&](std::size_t i) -> R {
      R const value = value_at(i);
      return value > floor ? value : R{};
    };
    if (auto const cut = rank_at_wide_gap(size, rank, policy.mode, policy.gap_window, tolerance, positive, tied))
      return cut;
  }
  auto cut = rank;
  if (policy.mode == ClusterMode::Keep)
    while (cut < size && tied(rank - 1, cut))
      ++cut;
  else
    while (cut && tied(cut - 1, rank))
      --cut;
  return cut;
}
} // namespace detail
} // namespace uni20::linalg
