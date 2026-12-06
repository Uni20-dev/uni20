/**
 * \file charge_packing.hpp
 * \brief Dense integer ranks for products of charge labels.
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <utility>
#include <vector>

namespace uni20::detail
{
/// \brief Tag reserved for the future out-of-line quantum-number representation.
inline constexpr std::uint64_t qnum_out_of_line_mask = std::uint64_t{1} << 63;
inline constexpr std::uint64_t qnum_inline_code_max = qnum_out_of_line_mask - 1;

/// \brief Fold local codes from left to right with Cantor pairing, omitting out-of-range tuples.
class ChargePacking {
  public:
    explicit ChargePacking(std::span<std::optional<std::uint64_t> const> factor_counts);

    auto is_finite() const -> bool { return finite_; }
    auto charge_count() const -> std::optional<std::uint64_t>;
    auto contains(std::uint64_t code) const -> bool { return code < inline_count_; }
    auto pack(std::span<std::uint64_t const> codes) const -> std::uint64_t;
    auto unpack(std::uint64_t code) const -> std::vector<std::uint64_t>;

  private:
    // The lengths of the diagonals of a rectangle grow, stay constant, then shrink.
    struct Pair {
        Pair(std::uint64_t left_width, std::uint64_t right_width);
        auto pack(std::uint64_t x, std::uint64_t y) const -> std::uint64_t;
        auto unpack(std::uint64_t rank) const -> std::pair<std::uint64_t, std::uint64_t>;

        std::uint64_t left, right;
        std::uint64_t growing_end, shrinking_begin;
    };
    std::size_t factor_count_;
    std::vector<Pair> pairs_;
    bool finite_ = true;
    std::optional<std::uint64_t> count_ = 1;
    std::uint64_t inline_count_ = 1;
};
} // namespace uni20::detail
