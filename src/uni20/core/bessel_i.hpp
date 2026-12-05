#pragma once

#include <uni20/core/detail/math_integer.hpp>
#include <uni20/core/detail/native_two_word.hpp>
#include <uni20/core/math.hpp>

#include <algorithm>
#include <array>
#include <span>
#include <utility>
#include <vector>

namespace uni20::detail::modified_bessel
{
inline std::uint64_t magnitude(std::int64_t n)
{
  return n < 0 ? std::uint64_t{0} - static_cast<std::uint64_t>(n) : static_cast<std::uint64_t>(n);
}

// Add the exponential before rounding the scaled value into the result's exponent range.
template <Real R> R restore_exponential(R fraction, std::int64_t exponent, R x)
{
  // Keep exp(x) and all subsequent squarings in significand/exponent form.
  // A finite MPFR exponent limit is a property of the current MPFR environment.
  auto const safe_exponent = [&] {
#if UNI20_HAS_MPREAL
    if constexpr (has_runtime_precision_v<R>)
      return mpfr_get_emax() / 2;
    else
#endif
      return numeric_limits<R>::max_exponent / 2;
  }();
  unsigned halvings = 0;
  while (x > R(std::max<decltype(+safe_exponent)>(safe_exponent, 1)))
  {
    x /= R(2);
    ++halvings;
  }
  auto f = math::frexp(math::exp(x));
  while (halvings-- > 0)
  {
    auto square = math::frexp(f.fraction * f.fraction);
    f = {square.fraction, 2 * f.exponent + square.exponent};
  }
  return math::ldexp(fraction * f.fraction, exponent + f.exponent);
}

template <Real R> R small_series(std::uint64_t n, R const& x, R leading)
{
  R sum = leading, term = leading;
  R const quarter_square = (x / R(2)) * (x / R(2));
  for (std::uint64_t j = 1;; ++j)
  {
    term *= quarter_square / (R(j) * (R(n) + R(j)));
    R next = sum + term;
    if (next == sum) return sum;
    sum = next;
  }
}

// DLMF 10.40.1. In this region the terms decrease past working precision.
template <Real R> R large_argument(std::uint64_t n, R const& x, bool scaled)
{
  R const one = scalar_at_precision<R>(1, precision_of(x));
  R const twice_order = R(2) * R(n);
  R term = one, sum = one;
  for (std::uint64_t k = 1;; ++k)
  {
    R const odd = R(2) * R(k) - one;
    term *= (((odd - twice_order) / x) * (odd + twice_order)) / (R(8) * R(k));
    R next = sum + term;
    if (next == sum) break;
    sum = next;
  }
  R value = sum / math::sqrt(x) / math::sqrt(R(2) * (pi<R> * one));
  if (scaled) return value;
  // The prefactor is algebraic here. If exp(x/2) overflows, so does I_n(x).
  R const half_exp = math::exp(x / R(2));
  return (value * half_exp) * half_exp;
}

namespace guarded = native_math::guarded;

// One Newton correction recovers the low word of the positive square root.
template <native_math::NativeReal R> auto guarded_sqrt(guarded::two_word<R> x)
{
  R root = math::sqrt(x.hi);
  return guarded::two_word<R>::sum(root, (math::fma(-root, root, x.hi) + x.lo) / (R(2) * root));
}

// The saddle formulas below use -1/4 < x <= sqrt(2). Keep small x relative
// throughout: forming 1+x first can lose the term that survives scaling by n.
template <native_math::NativeReal R> auto guarded_log1p(guarded::two_word<R> x)
{
  return guarded::twice_atanh(x / (guarded::two_word<R>(2) + x));
}

// eta(z) = hypot(1,z) - asinh(1/z) vanishes at z0. Subtracting its two
// terms loses up to 63 bits when x/n is close to z0. Multiply n by the
// first 256 binary fraction bits of z0 exactly, then subtract x's integer
// and fraction separately. 256 bits cover binary128 plus the order bits.
template <native_math::NativeReal R>
auto exponent_near_root(std::uint64_t n, R x, guarded::two_word<R> order, guarded::two_word<R> radius)
{
  using P = guarded::two_word<R>;
  constexpr std::array<unsigned, 16> digits{0xa9a9, 0x8d7f, 0xbe73, 0x6896, 0x706d, 0x7f66, 0x47d7, 0x91b9,
                                            0x1ae6, 0x16ad, 0xf0e3, 0x5ea1, 0xc4b6, 0xfae7, 0xf9f6, 0xb0ab};
  std::array<std::uint64_t, 20> product{};
  P z0;
  for (std::size_t i = 0; i < digits.size(); ++i)
  {
    auto digit = digits[digits.size() - 1 - i];
    z0 = (z0 + P(R(digit))).scaled(-16);
    for (unsigned j = 0; j < 4; ++j)
      product[i + j] += digit * ((n >> (16 * j)) & 0xffff);
  }
  for (std::size_t i = 0; i + 1 < product.size(); ++i)
  {
    product[i + 1] += product[i] >> 16;
    product[i] &= 0xffff;
  }
  std::uint64_t integral = 0;
  for (std::size_t i = product.size(); i > digits.size(); --i)
    integral = (integral << 16) + product[i - 1];
  P fraction;
  for (std::size_t i = 0; i < digits.size(); ++i)
    fraction = (fraction + P(R(product[i]))).scaled(-16);
  // The caller requires 0 < x < R(n) <= 2^63. Also, integral is floor(n times
  // the truncated z0), with z0 < 1. Both integers and their difference fit int64_t.
  auto parts = math::modf(x);
  auto whole_difference = static_cast<std::int64_t>(parts.integer) - static_cast<std::int64_t>(integral);
  P delta = P(R(whole_difference)) + (P(parts.fraction) - fraction);
  P z = P(x) / order, h0 = guarded_sqrt(P(1) + z0 * z0);
  P dh = delta * ((z + z0) / (radius / order + h0));
  return dh + order * (guarded_log1p(delta / (order * z0)) - guarded_log1p(dh / (order * (P(1) + h0))));
}

// Evaluate half the exponential separately from its algebraic prefactor.
// The saddle uses x <= 2(n+1)^2 here and float inputs enter in double, so
// both squares fit. Splitting n keeps all 64 order bits in the two-word path.
template <native_math::NativeReal R> R native_half_exponential(std::uint64_t order, R x, bool scaled)
{
  using P = guarded::two_word<R>;
  P n = P(R(order >> 32)).scaled(32) + P(R(static_cast<std::uint32_t>(order)));
  P radius = guarded_sqrt(n * n + P(x) * P(x));
  P exponent;
  if (!scaled && x > R(order) / R(2) && x < R(order))
    exponent = exponent_near_root(order, x, n, radius);
  else
  {
    P shift = n / (radius + P(x)); // (radius-x)/n
    P angle =
        x >= R(order) ? guarded_log1p((n / P(x)) * (P(1) + shift)) : guarded::log_pair(n + radius) - guarded::log(x);
    exponent = scaled ? n * (shift - angle) : radius - n * angle;
  }
  return guarded::exp(exponent.scaled(-1));
}

// Uniform large-order expansion, DLMF 10.41.3 and 10.41.9. Carry the
// coefficients of U_k(t)/n^k as a polynomial in t^2, with t=n/hypot(n,x).
template <Real R> R large_order(std::uint64_t order, R const& x, bool scaled)
{
  R const one = scalar_at_precision<R>(1, precision_of(x));
  R const n = scalar_at_precision<R>(order, precision_of(x));
  R const radius = math::hypot(n, x), t = n / radius;
  std::vector<R> coeff{one};
  R sum = one;
  for (std::size_t k = 0;; ++k)
  {
    std::vector<R> next(coeff.size() + 1, R(0));
    for (std::size_t j = 0; j < coeff.size(); ++j)
    {
      R const m = R(k + 2 * j);
      R const a = coeff[j] / radius;
      next[j] += a * (m / R(2) + one / (R(8) * (m + one)));
      next[j + 1] -= a * (m / R(2) + R(5) / (R(8) * (m + R(3))));
    }
    R term = next.back();
    for (std::size_t j = next.size() - 1; j > 0; --j)
      term = math::fma(term, t * t, next[j - 1]);
    sum += term;
    // Use coefficient magnitudes too. An individual Debye polynomial can vanish.
    R bound = R(0);
    for (auto const& c : next)
      bound += math::abs(c);
    if (bound <= numeric_limits<R>::epsilon(x)) break;
    coeff = std::move(next);
  }
  R const prefactor = sum / math::sqrt(radius) / math::sqrt(R(2) * (pi<R> * one));
  R const half = [&] {
    if constexpr (native_math::NativeReal<R>)
      return native_half_exponential(order, x, scaled);
    else
    {
      R const ratio = n / x;
      R const angle = isfinite(ratio) ? math::asinh(ratio) : math::log(n) - math::log(x) + log_two<R> * one;
      R exponent = scaled ? n * (t / (one + x / radius) - angle) : math::fma(-n, angle, radius);
      return math::exp(exponent / R(2));
    }
  }();
  return (prefactor * half) * half;
}

template <Real R> bool use_large_argument(std::uint64_t n, R const& x)
{
  R const order = R(n) + R(1);
  return x > R(2) * order * order && x > R(numeric_limits<R>::digits(x) + 8);
}

// Split a guarded product without dropping its low word when the binary exponent changes.
template <class W> auto miller_frexp(W const& value)
{
  if constexpr (Real<W>)
    return math::frexp(value);
  else
  {
    int exponent;
    std::frexp(value.hi, &exponent);
    return frexp_result<W>{value.scaled(-exponent), exponent};
  }
}

// Miller's recurrence in ratios. tail is (I_k + I_{k+1} + ...)/I_k.
// Ratios, normalization and the full product share guard precision. Rounding
// a ratio to the output type at every order can accumulate a systematic error.
template <class W, Real X, Real R>
R miller_sweep(std::uint64_t n, X const& x, bool scaled, std::span<R> sequence, Precision output_precision)
{
  auto word = [](W const& v) -> decltype(auto) {
    if constexpr (Real<W>)
      return (v);
    else
      return v.rounded();
  };
  auto narrow = [output_precision](X const& v) { return scalar_at_precision<R>(v, output_precision); };
  // MPFR entries can hold their own guarded ratios until consumed.
  std::vector<W> storage;
  std::span<W> ratios;
  if constexpr (std::same_as<W, R>)
    ratios = sequence;
  else
  {
    storage.resize(sequence.size());
    ratios = storage;
  }

  W const one = scalar_at_precision<X>(1, precision_of(x));
  W const argument(x);
  auto const bits = numeric_limits<X>::digits(x) + 8;
  // The generating function bounds the normalized positive-order tail by
  // exp(x*(cosh(s)-1)-m*s). Taking s=min(1,sqrt(bits/x)) gives this cutoff.
  auto const tail_order = static_cast<std::uint64_t>(
      2 * std::sqrt(static_cast<long double>(x)) * std::sqrt(static_cast<long double>(bits)) + 2 * bits);
  // Leave the whole guard interval above the highest requested order too.
  // A cutoff adequate for the normalization can still corrupt tiny I_n/I_0.
  auto const start = n + tail_order + bits;
  W ratio = X(0), tail = one, fraction = one;
  std::int64_t exponent = 0;
  for (auto k = start; k > 0; --k)
  {
    if constexpr (Real<W>)
    {
      ratio = one / (X(2 * k) / argument + ratio);
      tail = math::fma(ratio, tail, one);
    }
    else
    {
      // The native Miller cutoff bounds x and k far below overflow.
      // Multiplying through by x saves a two-word division here.
      ratio = argument / (W(X(2 * k)) + argument * ratio);
      tail = ratio * tail + one;
    }
    if (k <= n)
    {
      if (!sequence.empty())
        ratios[k] = ratio;
      else
      {
        auto product = miller_frexp(fraction * ratio);
        fraction = product.fraction;
        exponent += product.exponent;
      }
    }
  }
  W const zero_order = one / (W(X(2)) * tail - one);
  if (!sequence.empty())
  {
    sequence[0] = narrow(word(zero_order));
    fraction = zero_order;
    for (std::size_t k = 1; k < sequence.size(); ++k)
    {
      auto product = miller_frexp(fraction * ratios[k]);
      fraction = product.fraction;
      exponent += product.exponent;
      sequence[k] = narrow(math::ldexp(word(fraction), exponent));
      if (sequence[k] == R(0))
      {
        std::fill(sequence.begin() + k + 1, sequence.end(), sequence[k]);
        break;
      }
    }
    return sequence.back();
  }
  auto const significand = word(fraction * zero_order);
  return narrow(scaled ? math::ldexp(significand, exponent) : restore_exponential(significand, exponent, x));
}

template <Real R> R miller(std::uint64_t n, R const& x, bool scaled, std::span<R> sequence)
{
  auto p = precision_of(x);
  if constexpr (has_runtime_precision_v<R>)
    return miller_sweep<R>(n, x.at(Precision::bits(p.bit_count() + 80)), scaled, sequence, p);
  else if constexpr (std::same_as<R, float>)
    return miller_sweep<double>(n, static_cast<double>(x), scaled, sequence, p);
  else
    return miller_sweep<guarded::two_word<R>>(n, x, scaled, sequence, p);
}

template <Real R> std::uint64_t miller_order_limit(R const& x)
{
  return std::max<std::uint64_t>(2048, 8 * numeric_limits<R>::digits(x));
}

template <Real R> R positive_order(std::uint64_t n, R const& x, bool scaled)
{
  auto p = precision_of(x);
  if (math::isnan(x)) return x;
  if (x == R(0)) return scalar_at_precision<R>(n == 0 ? 1 : 0, p);
  (void)p.bit_count();
  if (math::isinf(x)) return scaled ? scalar_at_precision<R>(0, p) : x;
  if (use_large_argument(n, x)) return large_argument(n, x, scaled);
  if (n > miller_order_limit(x))
  {
    if constexpr (has_runtime_precision_v<R>)
    {
      // Keep the order bits through cancellation of the unscaled saddle exponent.
      auto work = Precision::bits(p.bit_count() + 80);
      return large_order(n, x.at(work), scaled).at(p);
    }
    else if constexpr (std::same_as<R, float>)
      return static_cast<float>(large_order(n, static_cast<double>(x), scaled));
    else
      return large_order(n, x, scaled);
  }
  if (x <= R(1))
  {
    R leading = scalar_at_precision<R>(1, p);
    for (std::uint64_t k = 1; k <= n; ++k)
      leading *= (x / R(2)) / R(k);
    auto value = small_series(n, x, leading);
    return scaled ? value * math::exp(-x) : value;
  }
  return miller(n, x, scaled, {});
}

// Work backwards in short blocks from independently evaluated endpoint
// values. Every recurrence step is a sum of nonnegative terms, and the
// number of rounding errors reaching any output is bounded by the block size.
template <Real R> void scaled_blocks(std::size_t first, R const& x, std::span<R> out)
{
  auto const minimum = [&] {
    if constexpr (has_runtime_precision_v<R>)
      return math::next_up(scalar_at_precision<R>(0, precision_of(x)));
    else
      return numeric_limits<R>::min();
  }();
  constexpr std::size_t block_size = 64;
  for (; first < out.size(); first += block_size)
  {
    auto last = first + std::min(block_size, out.size() - first) - 1;
    R current = positive_order(last, x, true);
    // A subnormal or a value rounded to the MPFR exponent floor can lose
    // relative precision. Evaluate this transition directly. I_k(x)
    // decreases with k for positive x, so a zero starts the rounded tail.
    if (current <= minimum)
    {
      for (auto k = first; k <= last; ++k)
      {
        out[k] = positive_order(k, x, true);
        if (out[k] == R(0))
        {
          std::fill(out.begin() + k + 1, out.end(), out[k]);
          return;
        }
      }
      continue;
    }
    out[last] = current;
    if (last == first) continue;
    R higher = current;
    current = positive_order(last - 1, x, true);
    out[last - 1] = current;
    for (auto k = last - 1; k > first; --k)
    {
      R lower = math::fma(R(2) * R(k) / x, current, higher);
      out[k - 1] = lower;
      higher = std::move(current);
      current = std::move(lower);
    }
  }
}

// Run Miller once for the entire prefix in its scalar order/argument region.
// Above this prefix the block endpoints have fixed-argument or uniform
// asymptotic evaluations, independent of the requested sequence length.
template <Real R> void scaled_sequence(std::uint64_t n, R const& x, std::span<R> out)
{
  auto last = std::min(n, miller_order_limit(x));
  std::size_t first = 0;
  if (!use_large_argument(last, x))
  {
    auto prefix = out.first(last + 1);
    miller(last, x, true, prefix);
    first = prefix.size();
  }
  scaled_blocks(first, x, out);
}

template <MathInteger I, Real R> R value(I order, R const& x, bool scaled)
{
  auto const n = magnitude(math_integer(order));
  R result = positive_order(n, math::abs(x), scaled);
  return (n % 2 && math::signbit(x)) ? -result : result;
}
/// \brief Integer-order modified Bessel function of the first kind.
template <MathInteger I, Real R> R bessel_i(I n, R const& x) { return value(n, x, false); }

/// \brief Evaluate exp(-abs(x)) times I_n(x) directly.
template <MathInteger I, Real R> R bessel_i_scaled(I n, R const& x) { return value(n, x, true); }

/// \brief Fill out[0..n] with exponentially scaled modified Bessel values.
/// \throws std::invalid_argument If n is negative or the destination is too short.
template <MathInteger I, Real R> void bessel_i_scaled_sequence(I last, R x, std::span<std::type_identity_t<R>> out)
{
  auto const order = math_integer(last);
  if (order < 0 || static_cast<std::uint64_t>(order) >= out.size())
    throw std::invalid_argument("bessel_i_scaled_sequence needs n >= 0 and n+1 output elements");
  auto const n = static_cast<std::uint64_t>(order);
  out = out.first(n + 1);
  auto const a = math::abs(x);
  if (!isfinite(a) || a == R(0))
  {
    for (std::size_t k = 0; k < out.size(); ++k)
      out[k] = positive_order(k, a, true);
  }
  else if (a <= R(1))
  {
    R leading = math::exp(-a);
    for (std::size_t k = 0; k < out.size(); ++k)
    {
      out[k] = small_series(k, a, leading);
      leading *= (a / R(2)) / R(k + 1);
    }
  }
  else
    scaled_sequence(n, a, out);
  if (math::signbit(x))
    for (std::size_t k = 1; k < out.size(); k += 2)
      out[k] = -out[k];
}
#if UNI20_HAS_MPREAL
/// \brief Round the argument to finite precision p before evaluating I_n.
template <MathInteger I, std::same_as<mpreal> R> mpreal bessel_i(I n, R const& x, Precision p)
{
  (void)p.bit_count();
  return bessel_i(n, x.at(p));
}
/// \brief Round the argument to finite precision p before evaluating the scaled I_n.
template <MathInteger I, std::same_as<mpreal> R> mpreal bessel_i_scaled(I n, R const& x, Precision p)
{
  (void)p.bit_count();
  return bessel_i_scaled(n, x.at(p));
}
/// \brief Fill the scaled sequence at the selected finite precision.
template <MathInteger I, std::same_as<mpreal> R>
void bessel_i_scaled_sequence(I n, R const& x, std::span<mpreal> out, Precision p)
{
  (void)p.bit_count();
  bessel_i_scaled_sequence(n, x.at(p), out);
}
#endif
} // namespace uni20::detail::modified_bessel
