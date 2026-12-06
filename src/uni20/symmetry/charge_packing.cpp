#include <uni20/symmetry/charge_packing.hpp>

#include <algorithm>
#include <bit>
#include <limits>
#include <map>
#include <stdexcept>

namespace uni20::detail
{
namespace
{
using Word = std::uint64_t;
using Wide = __uint128_t;
constexpr Word full = std::numeric_limits<Word>::max();

auto capped(Wide value) -> Word { return static_cast<Word>(std::min<Wide>(value, full)); }
auto grade(Word local) -> Word { return local / 2 + local % 2; }
[[noreturn]] void rank_overflow()
{
  throw std::overflow_error("charge rank requires the reserved out-of-line representation");
}

auto checked_rank(Wide value) -> Word
{
  if (value > qnum_inline_code_max) rank_overflow();
  return static_cast<Word>(value);
}

auto line_ball(Word bound, std::int64_t r) -> Word
{
  if (r < 0) return 0;
  auto const unrestricted = 2 * static_cast<Word>(r) + 1;
  return bound ? std::min(2 * bound, unrestricted) : unrestricted;
}

// Each finite cycle cuts off a shifted copy of the unbounded diamond.
auto plane_ball(Word a, Word b, Word r) -> Word
{
  auto diamond = [](Wide s) -> Wide { return 1 + 2 * s * (s + 1); };
  Wide count = diamond(r);
  if (a && a <= r) count -= diamond(r - a);
  if (b && b <= r) count -= diamond(r - b);
  if (a && b && a + b <= r) count += diamond(r - a - b);
  return capped(count);
}

// Binomial coefficient modulo 2^128. Cancel powers of two separately, then divide
// by the odd denominator using its modular inverse. Newton iteration doubles
// the number of correct low bits on every step.
auto binomial(Word n, Word k) -> Wide
{
  k = std::min(k, n - k);
  Wide numerator = 1, denominator = 1;
  int twos = 0;
  for (Word i = 1; i <= k; ++i)
  {
    Word const a = n - k + i;
    int const va = std::countr_zero(a), vi = std::countr_zero(i);
    numerator *= a >> va;
    denominator *= i >> vi;
    twos += va - vi;
  }
  Wide inverse = 1;
  for (int bits = 1; bits < 128; bits *= 2)
    inverse *= 2 - denominator * inverse;
  return (numerator * inverse) << twos;
}

// Coefficient of x^r in (1+x)^k / (1-x)^(d+1). The extra denominator
// factor counts all charges up to the requested shell.
auto unrestricted_ball(Word k, Word d, Word r) -> Wide
{
  Wide count = 0, choose_signs = 1;
  for (Word j = 0; j <= std::min(k, r); ++j)
  {
    count += choose_signs * binomial(r - j + d, d);
    choose_signs = choose_signs * (k - j) / (j + 1);
  }
  return count;
}

// For an appended parity, an even charge follows all odd states of smaller
// total grade. An odd charge also follows the even states on its own shell.
auto pack_parity(Word bound, Word local, Word parity) -> Word
{
  auto const r = static_cast<std::int64_t>(grade(local));
  return checked_rank(Wide{local} + line_ball(bound, parity ? r + 1 : r - 2));
}

auto unpack_parity(Word bound, Word rank) -> std::vector<Word>
{
  if (bound == 1) return {rank % 2, rank / 2};
  if (rank < 3) return {rank, 0};
  if (rank == 3) return {0, 1};
  if (bound && rank == 4 * bound - 1) return {2 * bound - 1, 1};
  auto const r = 1 + rank / 4;
  auto const offset = rank % 4;
  Word const even_states = r == bound ? 1 : 2;
  if (offset < even_states) return {2 * r - 1 + offset, 0};
  return {2 * r - 3 + (offset - even_states), 1};
}
} // namespace

ChargePacking::ChargePacking(std::span<std::optional<Word> const> counts)
{
  for (auto const count : counts)
  {
    if (count && (*count == 0 || *count % 2))
      throw std::invalid_argument("cyclic charge grading requires a positive even factor cardinality");
    bounds_.push_back(count.value_or(0) / 2);
    if (!count) finite_ = false;
    if (!count || (count_ && *count_ > full / *count))
      count_.reset();
    else if (count_)
      *count_ *= *count;
  }
  inline_count_ = std::min(count_.value_or(qnum_out_of_line_mask), qnum_out_of_line_mask);
  if (counts.size() < 3) return;

  // Cache small cumulative shells for each prefix. A cycle contributes
  // (1+x)(1+x+...+x^(N-1)); the sliding window convolves this in linear time.
  prefix_balls_.resize(counts.size() + 1);
  prefix_balls_[0].fill(1);
  for (std::size_t k = 0; k < counts.size(); ++k)
  {
    auto const bound = bounds_[k];
    auto const& previous = prefix_balls_[k];
    Wide window = 0;
    for (std::size_t r = 0; r <= cached_radius; ++r)
    {
      auto const old = window;
      window += previous[r];
      if (bound && bound <= r) window -= previous[r - bound];
      prefix_balls_[k + 1][r] = capped(old + window);
    }
  }
}

auto ChargePacking::charge_count() const -> std::optional<Word>
{
  if (finite_ && !count_) throw std::overflow_error("finite symmetry charge count exceeds uint64_t");
  return count_;
}

auto ChargePacking::ball(std::size_t k, std::int64_t radius) const -> Word
{
  if (radius < 0) return 0;
  auto const r = static_cast<Word>(radius);
  if (k == 0) return 1;
  if (k == 1) return line_ball(bounds_[0], radius);
  if (k == 2) return plane_ball(bounds_[0], bounds_[1], r);
  if (r <= cached_radius) return prefix_balls_[k][r];
  if (k >= 64) return full; // The 64-dimensional binary cube already fits.

  // A box contained in the ball gives a cheap saturation test. The circumscribed
  // box certifies when the inclusion-exclusion sum below fits in two words.
  Word lower = 1;
  Wide upper = 1;
  bool fits_wide = true;
  bool covers_product = true;
  Word max_grade = 0;
  for (std::size_t i = 0; i < k; ++i)
  {
    auto const bound = bounds_[i];
    lower = capped(Wide{lower} * line_ball(bound, r / k));
    if (lower == full) return full;
    auto const width = line_ball(bound, radius);
    if (fits_wide) fits_wide = !__builtin_mul_overflow(upper, Wide{width}, &upper);
    if (!bound || bound > r - max_grade)
      covers_product = false;
    else
      max_grade += bound;
  }
  if (covers_product) return fits_wide ? capped(upper) : full;
  // If the prefix saturates, the full ball does too. Otherwise at most one
  // uint64_t of prefix states times one uint64_t of last-factor labels can fit.
  if (!fits_wide && this->ball(k - 1, radius) == full) return full;

  // A finite cycle's shell polynomial is (1+x)(1-x^N)/(1-x). Parity
  // contributes just (1+x). Combine equal shifts before evaluating them.
  std::map<Word, Wide> shifts{{0, 1}};
  Word dimensions = k;
  for (std::size_t i = 0; i < k; ++i)
  {
    auto const bound = bounds_[i];
    if (bound == 1)
      --dimensions;
    else if (bound && bound <= r)
    {
      auto next = shifts;
      for (auto [s, weight] : shifts)
        if (s <= r - bound) next[s + bound] -= weight;
      std::erase_if(next, [](auto const& term) { return term.second == 0; });
      shifts = std::move(next);
    }
  }
  Wide count = 0;
  for (auto [s, weight] : shifts)
    count += weight * unrestricted_ball(k, dimensions, r - s);
  // Unsigned wrap in the polynomial arithmetic is intentional. The two-word
  // bound above makes its final residue the exact nonnegative count.
  return capped(count);
}

auto ChargePacking::preceding(std::size_t prefix, std::int64_t shell, Word local) const -> Word
{
  if (!local) return 0;
  auto const r = static_cast<std::int64_t>(grade(local));
  auto const previous = this->ball(prefix, shell - 1);
  auto const at_grade = this->ball(prefix, shell - r);
  Wide offset = this->ball(prefix, shell) - previous; // The identity in the last factor.
  offset += 2 * Wide{previous - at_grade};            // Two signs at every smaller positive grade.
  if (local % 2 == 0) offset += at_grade - this->ball(prefix, shell - r - 1);
  return capped(offset);
}

auto ChargePacking::pack(std::span<Word const> codes) const -> Word
{
  if (codes.size() != bounds_.size()) throw std::invalid_argument("wrong number of factor codes for symmetry packing");
  if (codes.empty()) return 0;
  // Factor encoders establish the local ranges; every dense rank is at least
  // the local rank of each of its components.
  Wide sum = 0;
  for (auto code : codes)
  {
    if (code > qnum_inline_code_max) rank_overflow();
    sum += grade(code);
  }
  if (codes.size() == 1) return codes[0];
  if (codes.size() == 2 && bounds_[1] == 1) return pack_parity(bounds_[0], codes[0], codes[1]);
  auto r = static_cast<std::int64_t>(checked_rank(sum));
  Word result = checked_rank(this->ball(codes.size(), r - 1));
  for (std::size_t k = codes.size(); k-- > 1;)
  {
    result = checked_rank(Wide{result} + this->preceding(k, r, codes[k]));
    r -= static_cast<std::int64_t>(grade(codes[k]));
  }
  // The first factor has at most two labels on the remaining shell.
  return checked_rank(Wide{result} + (codes[0] != 0 && codes[0] % 2 == 0));
}

auto ChargePacking::unpack(Word rank) const -> std::vector<Word>
{
  if (!this->contains(rank)) throw std::invalid_argument("charge code outside this symmetry");
  if (bounds_.empty()) return {};
  if (bounds_.size() == 1) return {rank};
  if (bounds_.size() == 2 && bounds_[1] == 1) return unpack_parity(bounds_[0], rank);

  std::int64_t lo = 0, hi = 0;
  while (this->ball(bounds_.size(), hi) <= rank)
  {
    lo = hi + 1;
    hi = static_cast<std::int64_t>(std::min(rank, 2 * static_cast<Word>(lo)));
  }
  while (lo < hi)
  {
    auto const mid = lo + (hi - lo) / 2;
    if (this->ball(bounds_.size(), mid) <= rank)
      lo = mid + 1;
    else
      hi = mid;
  }
  std::int64_t r = lo;
  rank -= this->ball(bounds_.size(), r - 1);

  std::vector<Word> codes(bounds_.size());
  for (std::size_t k = bounds_.size(); k-- > 1;)
  {
    Word first = 0, last = line_ball(bounds_[k], r) - 1;
    while (first < last)
    {
      auto const mid = first + (last - first + 1) / 2;
      if (this->preceding(k, r, mid) <= rank)
        first = mid;
      else
        last = mid - 1;
    }
    codes[k] = first;
    rank -= this->preceding(k, r, first);
    r -= static_cast<std::int64_t>(grade(first));
  }
  codes[0] = r ? 2 * static_cast<Word>(r) - 1 + rank : 0;
  return codes;
}
} // namespace uni20::detail
