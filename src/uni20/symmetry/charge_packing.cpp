#include <uni20/symmetry/charge_packing.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace uni20::detail
{
namespace
{
using Word = std::uint64_t;
using Wide = __uint128_t;
constexpr auto word_max = std::numeric_limits<Word>::max();

auto capped(Wide value, Word limit) -> Word { return static_cast<Word>(std::min<Wide>(value, limit)); }

auto checked_rank(Wide rank) -> Word
{
  if (rank > qnum_inline_code_max)
    throw std::overflow_error("charge rank requires the reserved out-of-line representation");
  return static_cast<Word>(rank);
}

auto isqrt(Word n) -> Word
{
  auto root = static_cast<Word>(std::sqrt(static_cast<double>(n)));
  if (root * root > n) --root;
  else if ((root + 1) * (root + 1) <= n) ++root;
  return root;
}
} // namespace

auto ChargePacking::Radius::operator<(Radius other) const -> bool
{
  if (denominator == other.denominator) return numerator < other.numerator;
  return Wide{numerator} * other.denominator < Wide{other.numerator} * denominator;
}

auto ChargePacking::Axis::magnitude(Word code) const -> Word
{
  return steps == ChargeSteps::signed_pairs ? (code + 1) / 2 : code;
}

auto ChargePacking::Axis::widths(Radius radius) const -> Widths
{
  // Only positive radii reach here. A boundary introduces one or two codes,
  // subject to the factor's finite width. Between steps the two boxes coincide.
  Word const stride = static_cast<unsigned>(steps);
  Wide step = radius.numerator;
  bool on_grid = true;
  if (denominator != radius.denominator)
  {
    Wide const scaled = step * denominator;
    step = scaled / radius.denominator;
    on_grid = scaled % radius.denominator == 0;
  }
  Wide const outer = 1 + step * stride;
  return {capped(on_grid ? outer - stride : outer, limit), capped(outer, limit)};
}

ChargePacking::ChargePacking(std::span<ChargeAxis const> axes)
{
  axes_.reserve(axes.size());
  bool uniform = axes.size() >= 2 && axes.size() <= 4;
  Word min_width = qnum_out_of_line_mask;
  for (auto const& axis : axes)
  {
    if (axis.count == 0 || axis.denominator == 0)
      throw std::invalid_argument("charge axes require an identity and a positive scale denominator");
    if (!axis.count) finite_ = false;
    if (!axis.count || (count_ && *count_ > word_max / *axis.count))
      count_.reset();
    else if (count_)
      *count_ *= *axis.count;

    Word const limit = std::min(axis.count.value_or(qnum_out_of_line_mask), qnum_out_of_line_mask);
    auto const& normalized = axes_.emplace_back(limit, axis.steps, axis.denominator);
    inline_count_ = capped(Wide{inline_count_} * limit, qnum_out_of_line_mask);
    auto const last = normalized.magnitude(limit - 1);
    auto grid = std::ranges::find(grid_ends_, axis.denominator, &Radius::denominator);
    if (grid == grid_ends_.end()) grid_ends_.push_back({last, axis.denominator});
    else grid->numerator = std::max(grid->numerator, last);

    uniform = uniform && axis.steps == ChargeSteps::signed_pairs && axis.denominator == axes.front().denominator;
    min_width = std::min(min_width, limit);
  }
  if (axes_.size() == 2)
  {
    // Once the shorter grid is exhausted, only the other axis can start a shell.
    auto last = [](Axis const& axis) { return Radius{axis.magnitude(axis.limit - 1), axis.denominator}; };
    tail_axis_ = last(axes_[0]) < last(axes_[1]) ? 1 : 0;
    auto const end = last(axes_[1 - tail_axis_]);
    tail_begin_ = end.numerator == 0 ? 1 : this->volume(end);
  }
  if (uniform)
  {
    // Signed axes have odd width up to the first clipped shell.
    Word const width = (min_width - 1) | Word{1};
    uniform_box_count_ = capped(Wide{width} * width, qnum_out_of_line_mask);
    if (axes.size() == 3) uniform_box_count_ = capped(Wide{uniform_box_count_} * width, qnum_out_of_line_mask);
    if (axes.size() == 4)
      uniform_box_count_ = capped(Wide{uniform_box_count_} * uniform_box_count_, qnum_out_of_line_mask);
  }
}

auto ChargePacking::charge_count() const -> std::optional<Word>
{
  if (finite_ && !count_) throw std::overflow_error("finite symmetry charge count exceeds uint64_t");
  return count_;
}

auto ChargePacking::volume(Radius radius) const -> Word
{
  Word volume = 1;
  for (auto const& axis : axes_)
    volume = capped(Wide{volume} * axis.widths(radius).outer, qnum_out_of_line_mask);
  return volume;
}

auto ChargePacking::shell(Word rank) const -> Radius
{
  if (rank >= tail_begin_)
  {
    // Each step now covers the full width of the saturated axis.
    auto const& axis = axes_[tail_axis_];
    return {axis.magnitude(rank / axes_[1 - tail_axis_].limit), axis.denominator};
  }
  if (rank < uniform_box_count_)
  {
    Word root;
    if (axes_.size() == 3)
    {
      root = static_cast<Word>(std::cbrt(static_cast<double>(rank)));
      auto cube = [](Word x) { return x * x * x; };
      if (cube(root) > rank) --root;
      else if (cube(root + 1) <= rank) ++root;
    }
    else
    {
      root = isqrt(rank);
      if (axes_.size() == 4) root = isqrt(root);
    }
    return {(root + 1) / 2, axes_.front().denominator};
  }

  // The shell starts on at least one axis grid. Search distinct grids in their
  // own integer steps so even relatively prime denominators need no common scale.
  std::optional<Radius> first;
  for (auto end : grid_ends_)
  {
    Word const last = std::min(end.numerator, rank);
    if (last == 0) continue;
    Word low = 1, high = 1;
    while (high < last && this->volume({high, end.denominator}) <= rank)
    {
      low = high + 1;
      high = std::min(2 * high, last);
    }
    if (high == last && this->volume({high, end.denominator}) <= rank) continue;
    while (low < high)
    {
      Word const mid = low + (high - low) / 2;
      if (this->volume({mid, end.denominator}) <= rank) low = mid + 1;
      else high = mid;
    }
    Radius const candidate{low, end.denominator};
    if (!first || candidate < *first) first = candidate;
  }
  return first.value();
}

auto ChargePacking::pack(std::span<Word const> codes) const -> Word
{
  if (codes.size() != axes_.size()) throw std::invalid_argument("wrong number of factor codes for symmetry packing");
  if (codes.size() <= 1) return codes.empty() ? 0 : checked_rank(codes.front());
  Radius radius{0, axes_.front().denominator};
  for (std::size_t i = 0; i < codes.size(); ++i)
  {
    // Component encoders already establish their local ranges. A tuple's
    // rank is at least each of its local codes.
    Radius const local{axes_[i].magnitude(checked_rank(codes[i])), axes_[i].denominator};
    if (radius < local) radius = local;
  }
  if (radius.numerator == 0) return 0;

  Word outer = 1, inner = 1;
  Word rectangle_rank = 0, earlier_inner = 0;
  for (std::size_t i = 0; i < codes.size(); ++i)
  {
    auto const widths = axes_[i].widths(radius);
    Word const code = codes[i];
    rectangle_rank = checked_rank(rectangle_rank + Wide{code} * outer);
    Word const next_inner = checked_rank(Wide{inner} * widths.inner);
    earlier_inner = code < widths.inner ? code * inner + earlier_inner : next_inner;
    inner = next_inner;
    outer = capped(Wide{outer} * widths.outer, qnum_out_of_line_mask);
  }
  // All inner tuples precede this shell. The rectangle rank already includes
  // the inner tuples lexicographically before this tuple.
  return checked_rank(Wide{rectangle_rank} + (inner - earlier_inner));
}

auto ChargePacking::unpack(Word rank) const -> std::vector<Word>
{
  if (!this->contains(rank)) throw std::invalid_argument("charge code outside this symmetry");
  return this->unpack_validated(rank);
}

auto ChargePacking::unpack_validated(Word rank) const -> std::vector<Word>
{
  std::vector<Word> codes(axes_.size());
  this->unpack_validated(rank, codes);
  return codes;
}

void ChargePacking::unpack_validated(Word rank, std::span<Word> codes) const
{
  if (rank == 0)
  {
    std::ranges::fill(codes, Word{});
    return;
  }
  if (codes.size() == 1)
  {
    codes.front() = rank;
    return;
  }

  auto const radius = this->shell(rank);
  struct Prefix {
      Word inner, outer, inner_width;
  };
  std::array<Prefix, 8> local;
  std::vector<Prefix> extra;
  if (codes.size() > local.size()) extra.resize(codes.size());
  auto prefixes = extra.empty() ? std::span{local}.first(codes.size()) : std::span{extra};
  Word inner = 1, outer = 1;
  for (std::size_t i = 0; i < codes.size(); ++i)
  {
    auto const widths = axes_[i].widths(radius);
    prefixes[i] = {inner, outer, widths.inner};
    inner *= widths.inner; // The complete inner box fits before rank.
    // Leave room to subtract an inline inner count from a saturated prefix.
    outer = capped(Wide{outer} * widths.outer, word_max);
  }

  Word offset = rank - inner;
  bool on_boundary = false;
  for (std::size_t i = codes.size() - 1; i > 0; --i)
  {
    auto const& prefix = prefixes[i];
    Word stride = prefix.outer, start = 0;
    if (!on_boundary)
    {
      // An interior digit requires the lower coordinates to reach the shell.
      // A boundary digit admits the entire lower rectangle.
      Word const border = prefix.outer - prefix.inner;
      Wide const split = Wide{prefix.inner_width} * border;
      if (offset < split) stride = border;
      else
      {
        offset -= static_cast<Word>(split);
        start = prefix.inner_width;
        on_boundary = true;
      }
    }
    codes[i] = start + offset / stride;
    offset %= stride;
  }
  codes.front() = offset + (on_boundary ? 0 : prefixes.front().inner_width);
}
} // namespace uni20::detail
