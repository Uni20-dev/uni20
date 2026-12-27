/**
 * \file charge_packing.hpp
 * \brief Dense integer ranks for products of charge labels.
 */

#pragma once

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

/// \brief Number of consecutive local codes introduced at each positive magnitude step.
enum class ChargeSteps : unsigned { nonnegative = 1, signed_pairs = 2 };

/// \brief Local codes start at the identity. Each magnitude step spans 1/denominator charge units.
/// \details A finite count clips the last step, including a cyclic factor's unpaired antipode.
struct ChargeAxis {
    std::optional<std::uint64_t> count;
    ChargeSteps steps;
    std::uint32_t denominator;
};

/// \brief Rank product charges by their scaled maximum magnitude, then by local codes in reverse declaration order.
class ChargePacking {
  public:
    explicit ChargePacking(std::span<ChargeAxis const> axes);

    auto is_finite() const -> bool { return finite_; }
    auto charge_count() const -> std::optional<std::uint64_t>;
    auto contains(std::uint64_t code) const -> bool { return code < inline_count_; }
    auto pack(std::span<std::uint64_t const> codes) const -> std::uint64_t;
    auto unpack(std::uint64_t code) const -> std::vector<std::uint64_t>;

    /// \brief Recover factor codes from a charge already admitted by this packing.
    /// \pre \c contains(code) holds.
    auto unpack_validated(std::uint64_t code) const -> std::vector<std::uint64_t>;

    /// \brief Write the factor codes of an admitted charge into caller storage.
    /// \pre \c contains(code) holds and \c codes has one element per axis.
    void unpack_validated(std::uint64_t code, std::span<std::uint64_t> codes) const;

  private:
    struct Radius {
        std::uint64_t numerator;
        std::uint32_t denominator;
        auto operator<(Radius other) const -> bool;
    };

    struct Widths {
        std::uint64_t inner, outer; // Local codes strictly inside and through the radius.
    };

    struct Axis {
        std::uint64_t limit;
        ChargeSteps steps;
        std::uint32_t denominator;

        auto magnitude(std::uint64_t code) const -> std::uint64_t;
        auto widths(Radius radius) const -> Widths;
    };

    auto volume(Radius radius) const -> std::uint64_t;
    auto shell(std::uint64_t rank) const -> Radius;

    std::vector<Axis> axes_;
    std::vector<Radius> grid_ends_;
    std::uint64_t uniform_box_count_ = 0;
    std::uint64_t tail_begin_ = qnum_out_of_line_mask;
    std::size_t tail_axis_ = 0;
    bool finite_ = true;
    std::optional<std::uint64_t> count_ = 1;
    std::uint64_t inline_count_ = 1;
};
} // namespace uni20::detail
