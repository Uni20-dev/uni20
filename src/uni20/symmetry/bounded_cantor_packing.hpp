/**
 * \file bounded_cantor_packing.hpp
 * \brief Reference implementation of bounded Cantor pairing.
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
/// \brief Fold local codes from left to right with Cantor pairing, omitting out-of-range tuples.
class BoundedCantorPacking {
  public:
    explicit BoundedCantorPacking(std::span<std::optional<std::uint64_t> const> factor_counts);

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
    std::uint64_t inline_count_ = 1;
};
} // namespace uni20::detail
