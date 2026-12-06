#include <uni20/symmetry/charge_packing.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace uni20::detail
{
namespace
{
using Word = std::uint64_t;
using Wide = __uint128_t;

auto triangular(Word n) -> Wide { return Wide{n} * (Wide{n} + 1) / 2; }

auto inline_count(Wide count) -> Word { return static_cast<Word>(std::min<Wide>(count, qnum_out_of_line_mask)); }

auto checked_rank(Wide rank) -> Word
{
  if (rank > qnum_inline_code_max)
    throw std::overflow_error("charge rank requires the reserved out-of-line representation");
  return static_cast<Word>(rank);
}

// For an inline rank the diagonal is below 2^32. Floating point gives a
// starting estimate; the two triangle comparisons settle exact boundaries.
auto unpack_triangle(Word rank) -> std::pair<Word, Word>
{
  auto diagonal = static_cast<Word>((std::sqrt(8.0 * static_cast<double>(rank) + 1.0) - 1.0) / 2.0);
  if (triangular(diagonal) > rank) --diagonal;
  else if (triangular(diagonal + 1) <= rank) ++diagonal;
  Word const y = rank - static_cast<Word>(triangular(diagonal));
  return {diagonal - y, y};
}
} // namespace

ChargePacking::Pair::Pair(Word left_width, Word right_width) : left(left_width), right(right_width)
{
  auto const width = std::min(left, right);
  growing_end = inline_count(triangular(width));
  shrinking_begin = inline_count(Wide{left} * right - triangular(width - 1));
}

auto ChargePacking::Pair::pack(Word x, Word y) const -> Word
{
  Word const diagonal = x + y;
  Word const width = std::min(left, right);
  if (diagonal < width) return checked_rank(triangular(diagonal) + y);
  if (diagonal < std::max(left, right))
  {
    Word const first_y = diagonal < left ? 0 : diagonal - left + 1;
    return checked_rank(growing_end + Wide{diagonal - width} * width + (y - first_y));
  }
  // Reflection in both axes reverses the enumeration. Count the final
  // triangular region from the opposite corner.
  Word const rx = left - 1 - x, ry = right - 1 - y;
  return checked_rank(Wide{left} * right - 1 - (triangular(rx + ry) + ry));
}

auto ChargePacking::Pair::unpack(Word rank) const -> std::pair<Word, Word>
{
  if (rank < growing_end) return unpack_triangle(rank);
  if (rank < shrinking_begin)
  {
    Word const width = std::min(left, right);
    Word const offset = rank - growing_end;
    Word const diagonal = width + offset / width;
    Word const first_y = diagonal < left ? 0 : diagonal - left + 1;
    Word const y = first_y + offset % width;
    return {diagonal - y, y};
  }
  auto const reflected = static_cast<Word>(Wide{left} * right - 1 - rank);
  auto const [rx, ry] = unpack_triangle(reflected);
  return {left - 1 - rx, right - 1 - ry};
}

ChargePacking::ChargePacking(std::span<std::optional<Word> const> counts) : factor_count_(counts.size())
{
  if (!counts.empty()) pairs_.reserve(counts.size() - 1);
  for (std::size_t i = 0; i < counts.size(); ++i)
  {
    auto const count = counts[i];
    if (count == 0) throw std::invalid_argument("a symmetry factor must contain its identity");
    // Each pair rank is at least either coordinate. An axis wider than the
    // inline range can therefore be clipped here without changing any inline rank.
    Word const width = inline_count(count.value_or(qnum_out_of_line_mask));
    if (i != 0) pairs_.emplace_back(inline_count_, width);
    inline_count_ = inline_count(Wide{inline_count_} * width);
    if (!count) finite_ = false;
    if (!count || (count_ && *count_ > std::numeric_limits<Word>::max() / *count))
      count_.reset();
    else if (count_)
      *count_ *= *count;
  }
}

auto ChargePacking::charge_count() const -> std::optional<Word>
{
  if (finite_ && !count_) throw std::overflow_error("finite symmetry charge count exceeds uint64_t");
  return count_;
}

auto ChargePacking::pack(std::span<Word const> codes) const -> Word
{
  if (codes.size() != factor_count_) throw std::invalid_argument("wrong number of factor codes for symmetry packing");
  if (codes.empty()) return 0;
  // Factor encoders establish their local ranges before calling the product packer.
  Word rank = checked_rank(codes.front());
  for (std::size_t i = 0; i < pairs_.size(); ++i)
    rank = pairs_[i].pack(rank, checked_rank(codes[i + 1]));
  return rank;
}

auto ChargePacking::unpack(Word rank) const -> std::vector<Word>
{
  if (!this->contains(rank)) throw std::invalid_argument("charge code outside this symmetry");
  std::vector<Word> codes(factor_count_);
  if (codes.empty()) return codes;
  for (std::size_t i = pairs_.size(); i-- > 0;)
  {
    auto const [prefix, local] = pairs_[i].unpack(rank);
    codes[i + 1] = local;
    rank = prefix;
  }
  codes[0] = rank;
  return codes;
}
} // namespace uni20::detail
