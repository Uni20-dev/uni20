/**
 * \file charge_packing.hpp
 * \brief Dense, graded integer ranks for products of Abelian charge labels.
 */

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace uni20::detail
{
/// \brief Tag reserved for the future out-of-line quantum-number representation.
inline constexpr std::uint64_t qnum_out_of_line_mask = std::uint64_t{1} << 63;
inline constexpr std::uint64_t qnum_inline_code_max = qnum_out_of_line_mask - 1;

/// \brief Rank by total elementary charge steps, then by factor-local codes from right to left.
/// \details Each current factor has codes 0, +1 step, -1 step, ... . A finite factor has
///          one state at its antipode. Parity is the two-state case.
class ChargePacking {
  public:
    explicit ChargePacking(std::span<std::optional<std::uint64_t> const> factor_counts);

    auto is_finite() const -> bool { return finite_; }
    auto charge_count() const -> std::optional<std::uint64_t>;
    auto contains(std::uint64_t code) const -> bool { return code < inline_count_; }
    auto pack(std::span<std::uint64_t const> codes) const -> std::uint64_t;
    auto unpack(std::uint64_t code) const -> std::vector<std::uint64_t>;

  private:
    auto ball(std::size_t factors, std::int64_t radius) const -> std::uint64_t;
    auto preceding(std::size_t prefix, std::int64_t shell, std::uint64_t local) const -> std::uint64_t;
    // Zero denotes an unbounded factor. Finite entries are the distance to the antipode.
    std::vector<std::uint64_t> bounds_;
    static constexpr std::size_t cached_radius = 63;
    std::vector<std::array<std::uint64_t, cached_radius + 1>> prefix_balls_;
    bool finite_ = true;
    std::optional<std::uint64_t> count_ = 1;
    std::uint64_t inline_count_ = 1;
};
} // namespace uni20::detail
