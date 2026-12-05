#pragma once

#include <uni20/core/detail/math_integer.hpp>
#include <uni20/core/math.hpp>

#include <algorithm>
#include <array>
#include <span>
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

// eta(z) = hypot(1,z) - asinh(1/z) vanishes at z0. Subtracting its two
// terms loses up to 63 bits when x/n is close to z0. Multiply n by the
// first 256 binary fraction bits of z0 exactly, then subtract x's integer
// and fraction separately. 256 bits cover binary128 plus the order bits.
template <native_math::NativeReal R> R exponent_near_root(std::uint64_t n, R x)
{
  constexpr std::array<unsigned, 16> digits{0xa9a9, 0x8d7f, 0xbe73, 0x6896, 0x706d, 0x7f66, 0x47d7, 0x91b9,
                                            0x1ae6, 0x16ad, 0xf0e3, 0x5ea1, 0xc4b6, 0xfae7, 0xf9f6, 0xb0ab};
  std::array<std::uint64_t, 20> product{};
  R z0 = 0;
  for (std::size_t i = 0; i < digits.size(); ++i)
  {
    auto digit = digits[digits.size() - 1 - i];
    z0 = math::ldexp(z0 + R(digit), -16);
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
  R fraction = 0;
  for (std::size_t i = 0; i < digits.size(); ++i)
    fraction = math::ldexp(fraction + R(product[i]), -16);
  // The caller requires 0 < x < R(n) <= 2^63. Also, integral is floor(n times
  // the truncated z0), with z0 < 1. Both integers and their difference fit int64_t.
  auto parts = math::modf(x);
  auto whole_difference = static_cast<std::int64_t>(parts.integer) - static_cast<std::int64_t>(integral);
  R delta = R(whole_difference) + (parts.fraction - fraction);
  R z = x / R(n), h0 = math::hypot(R(1), z0);
  R dh = delta * ((z + z0) / (math::hypot(R(1), z) + h0));
  return dh + R(n) * (math::log1p(delta / (R(n) * z0)) - math::log1p(dh / (R(n) * (R(1) + h0))));
}

// Uniform large-order expansion, DLMF 10.41.3 and 10.41.9. Carry the
// coefficients of U_k(t)/n^k as a polynomial in t^2, with t=n/hypot(n,x).
template <Real R> R large_order(std::uint64_t order, R const& x, bool scaled)
{
  R const one = scalar_at_precision<R>(1, precision_of(x));
  R const n = scalar_at_precision<R>(order, precision_of(x));
  R const radius = math::hypot(n, x), t = n / radius;
  R const ratio = n / x;
  R const angle = isfinite(ratio) ? math::asinh(ratio) : math::log(n) - math::log(x) + log_two<R> * one;
  R exponent = scaled ? n * (t / (one + x / radius) - angle) : math::fma(-n, angle, radius);
  if constexpr (native_math::NativeReal<R>)
    if (!scaled && x > n / R(2) && x < n) exponent = exponent_near_root(order, x);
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
  R const half = math::exp(exponent / R(2));
  return (prefactor * half) * half;
}

template <Real R> bool use_large_argument(std::uint64_t n, R const& x)
{
  R const order = R(n) + R(1);
  return x > R(2) * order * order && x > R(numeric_limits<R>::digits(x) + 8);
}

// Miller's recurrence in ratios. tail is (I_k + I_{k+1} + ...)/I_k.
// At k=0 its normalized denominator is 2*tail-1. Store only requested ratios.
template <Real R> R miller(std::uint64_t n, R const& x, bool scaled, std::span<R> sequence)
{
  R const one = scalar_at_precision<R>(1, precision_of(x));
  auto const bits = numeric_limits<R>::digits(x) + 8;
  // The generating function bounds the normalized positive-order tail by
  // exp(x*(cosh(s)-1)-m*s). Taking s=min(1,sqrt(bits/x)) gives this cutoff.
  auto const tail_order = static_cast<std::uint64_t>(
      2 * std::sqrt(static_cast<long double>(x)) * std::sqrt(static_cast<long double>(bits)) + 2 * bits);
  // Leave the whole guard interval above the highest requested order too.
  // A cutoff adequate for the normalization can still corrupt tiny I_n/I_0.
  auto const start = n + tail_order + bits;
  R ratio = R(0), tail = one, fraction = one;
  std::int64_t exponent = 0;
  for (auto k = start; k > 0; --k)
  {
    ratio = one / (R(2) * R(k) / x + ratio);
    tail = math::fma(ratio, tail, one);
    if (k <= n)
    {
      if (!sequence.empty())
        sequence[k] = ratio;
      else
      {
        auto product = math::frexp(fraction * ratio);
        fraction = product.fraction;
        exponent += product.exponent;
      }
    }
  }
  R const zero_order = one / (R(2) * tail - one);
  if (!sequence.empty())
  {
    sequence[0] = zero_order;
    fraction = zero_order;
    for (std::size_t k = 1; k < sequence.size(); ++k)
    {
      auto product = math::frexp(fraction * sequence[k]);
      fraction = product.fraction;
      exponent += product.exponent;
      sequence[k] = math::ldexp(fraction, exponent);
      if (sequence[k] == R(0))
      {
        std::fill(sequence.begin() + k + 1, sequence.end(), sequence[k]);
        break;
      }
    }
    return sequence.back();
  }
  fraction *= zero_order;
  return scaled ? math::ldexp(fraction, exponent) : restore_exponential(fraction, exponent, x);
}

template <Real R> R positive_order(std::uint64_t n, R const& x, bool scaled)
{
  auto p = precision_of(x);
  if (math::isnan(x)) return x;
  if (x == R(0)) return scalar_at_precision<R>(n == 0 ? 1 : 0, p);
  (void)p.bit_count();
  if (math::isinf(x)) return scaled ? scalar_at_precision<R>(0, p) : x;
  if (use_large_argument(n, x)) return large_argument(n, x, scaled);
  if (n > std::max<std::uint64_t>(2048, 8 * numeric_limits<R>::digits(x)))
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

template <MathInteger I, Real R> R value(I order, R const& x, bool scaled)
{
  auto const n = magnitude(math_integer(order));
  R result = positive_order(n, math::abs(x), scaled);
  return (n % 2 && math::signbit(x)) ? -result : result;
}

template <MathInteger I, Real R> void scaled_sequence(I last, R x, std::span<std::type_identity_t<R>> out)
{
  auto const order = math_integer(last);
  if (order < 0 || static_cast<std::uint64_t>(order) >= out.size())
    throw std::invalid_argument("bessel_i_scaled_sequence needs n >= 0 and n+1 output elements");
  auto const n = static_cast<std::uint64_t>(order);
  out = out.first(n + 1);
  auto const a = math::abs(x);
  if (!math::isfinite(a) || a == R(0) || use_large_argument(n, a))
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
    miller(n, a, true, out);
  if (math::signbit(x))
    for (std::size_t k = 1; k < out.size(); k += 2)
      out[k] = -out[k];
}
} // namespace uni20::detail::modified_bessel

namespace uni20::detail::scalar_math
{
template <bool Scaled> struct bessel_i_fn
{
    template <MathInteger I, Real R> R operator()(I n, R const& x) const
    {
      return modified_bessel::value(n, x, Scaled);
    }
#if UNI20_HAS_MPREAL
    template <MathInteger I> mpreal operator()(I n, mpreal const& x, Precision p) const
    {
      (void)p.bit_count();
      return (*this)(n, x.at(p));
    }
#endif
};

struct bessel_i_scaled_sequence_fn
{
    template <MathInteger I, Real R> void operator()(I n, R const& x, std::span<std::type_identity_t<R>> out) const
    {
      modified_bessel::scaled_sequence(n, x, out);
    }
#if UNI20_HAS_MPREAL
    template <MathInteger I> void operator()(I n, mpreal const& x, std::span<mpreal> out, Precision p) const
    {
      (void)p.bit_count();
      (*this)(n, x.at(p), out);
    }
#endif
};
} // namespace uni20::detail::scalar_math

namespace uni20::math
{
/// \brief Integer-order modified Bessel function of the first kind, with order first.
/// \details An optional trailing precision evaluates an mpreal argument at that finite precision.
inline constexpr detail::scalar_math::bessel_i_fn<false> bessel_i{};

/// \brief Evaluate exp(-abs(x)) times I_n(x) directly, optionally at explicit finite mpreal precision.
inline constexpr detail::scalar_math::bessel_i_fn<true> bessel_i_scaled{};

/// \brief Fill out[0..n] with exponentially scaled modified Bessel values.
/// \details An optional trailing precision sets the working precision for an mpreal sequence.
/// \throws std::invalid_argument If n is negative or the destination is too short.
inline constexpr detail::scalar_math::bessel_i_scaled_sequence_fn bessel_i_scaled_sequence{};
} // namespace uni20::math
