/**
 * \file ordered_code_hash.hpp
 * \brief Hash ordered sequences of 64-bit codes.
 */
#pragma once

#include <cstddef>
#include <cstdint>
#include <span>

namespace uni20
{

/// \brief Hash codes in argument order, mixing the high bits into the table index.
/// \details The nonzero seed distinguishes runs of leading zero codes. The
///          final shifts bring high bits into the low index bits. Lists whose
///          codes differ only in their top 16 bits can still hash alike, so
///          compare complete keys for equality.
struct OrderedCodeHash
{
    constexpr auto operator()(std::span<std::uint64_t const> codes) const noexcept -> std::size_t
    {
      std::uint64_t hash = 0x243f6a8885a308d3ULL;
      for (auto code : codes)
        hash = (hash ^ code) * 0x9e3779b97f4a7c15ULL;
      return static_cast<std::size_t>(hash ^ (hash >> 32) ^ (hash >> 48));
    }
};

} // namespace uni20
