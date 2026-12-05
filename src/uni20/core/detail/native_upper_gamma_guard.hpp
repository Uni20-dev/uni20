#pragma once

#include <uni20/core/detail/native_two_word.hpp>

namespace uni20::detail::native_math::upper_gamma_guard
{
using guarded::epsilon;
using guarded::exp;
using guarded::log;
using guarded::log_pair;
using guarded::log_two;
using guarded::two_word;

// Contracted upper-Gamma fraction; positive-input integral bounds justify
// the small-x limiting shortcuts before iteration.
template <NativeReal R> two_word<R> fraction(R av, R xv)
{
  using P = two_word<R>;
  P a(av), x(xv), previous;
  R eps = epsilon<R>();
  if (av < -1 && xv / (-av - 1) < eps / 4) return P(1) / (-a);
  if (av <= R(-.5) && xv < eps * eps / 64) return P(1) / (-a);
  // For b=-a>0, U=integral exp(-x*t)/(1+t)^(b+1) dt. Integrating
  // Taylor's remainder bounds the error after n terms by the next term,
  // x^n/[b*(b-1)*...*(b-n)], provided n<b. This converges quickly near
  // a small-x range boundary where the fraction can converge too slowly.
  if (av < -1 && xv <= 1)
  {
    P term = P(1) / (-a), sum = term;
    for (int n = 1; n < 2 * numeric_limits<R>::digits() && R(n) < -av; ++n)
    {
      P next = -term * x / (-a - P(R(n)));
      if (std::abs(next.hi) <= eps * std::abs(sum.hi) / 16) return sum;
      if (std::abs(next.hi) >= std::abs(term.hi)) break;
      sum = sum + next;
      term = next;
    }
  }
  for (int depth = 8; depth <= 128 * numeric_limits<R>::digits(); depth *= 2)
  {
    P value;
    for (int k = depth; k >= 1; --k)
      value = (a - P(R(k))) * (P(R(k)) / (x - a + P(R(2 * k + 1)) + value));
    value = P(1) / (x - a + P(1) + value);
    if (std::abs((value - previous).hi) <= eps * std::abs(value.hi)) return value;
    previous = value;
  }
  return P(numeric_limits<R>::quiet_NaN());
}
template <NativeReal R> R upper_gamma(R a, R x)
{
  using P = two_word<R>;
  using L = numeric_limits<R>;
  P lx = log(x);
  int shift;
  std::frexp(std::max(R(1), std::abs(lx.hi)), &shift);
  // Keep both terms below the native range before the two-word product:
  // a finite fused difference does not imply that its product is finite.
  // Decide the range while scaled, then restore the bounded exponent.
  P half = P(a / 2) * lx.scaled(-shift) - P(std::ldexp(x / 2, -shift));
  R limit = std::ldexp(R(4 * L::max_exponent), -shift);
  if (half.hi > limit) return L::infinity();
  if (half.hi < -limit) return R(0);
  half = half.scaled(shift);
  P u = fraction(a, x);
  if (std::isnan(u.hi)) return u.hi;
  P lu = log(u.hi) + P(u.lo) / P(u.hi);
  return exp(P(2) * half + lu);
}
template <NativeReal R> two_word<R> log_two_pi()
{
  constexpr unsigned chunks[] = {0xd67f, 0x1c86, 0x4beb, 0x4a69, 0x2979, 0x2002, 0x8832, 0x4047,
                                 0x9f61, 0x1f1a, 0x268b, 0x169b, 0xbd8d, 0x4626, 0x7b54, 0x2aba};
  two_word<R> s(R(1));
  constexpr int n = (2 * numeric_limits<R>::digits() + 15) / 16;
  for (int i = 0; i < n; ++i)
    s = s + two_word<R>(std::ldexp(R(chunks[i]), -16 * (i + 1)));
  return s;
}
template <NativeReal R> two_word<R> log_gamma(R a)
{
  using P = two_word<R>;
  constexpr int p = numeric_limits<R>::digits(),
                cutoff = p <= 24   ? 32
                         : p <= 64 ? 64
                                   : 128,
                terms = p <= 24   ? 4
                        : p <= 53 ? 8
                        : p <= 64 ? 10
                                  : 16;
  constexpr long long nums[] = {1,
                                -1,
                                1,
                                -1,
                                1,
                                -691,
                                1,
                                -3617,
                                43867,
                                -174611,
                                77683,
                                -236364091LL,
                                657931,
                                -3392780147LL,
                                1723168255201LL,
                                -7709321041217LL};
  constexpr long long dens[] = {12,     360,    1260, 1680,    1188, 360360, 156,     122400,
                                244188, 125400, 5796, 1506960, 300,  93960,  2492028, 505920};
  P z(a), prefix;
  while (z.hi < cutoff)
  {
    prefix = prefix + log_pair(z);
    z = z + P(1);
  }
  P inverse = P(1) / z, square = inverse * inverse, c = P(R(nums[terms - 1])) / P(R(dens[terms - 1]));
  for (int k = terms - 2; k >= 0; --k)
    c = c * square + P(R(nums[k])) / P(R(dens[k]));
  return (z - P(R(.5))) * log_pair(z) - z + log_two_pi<R>() / P(2) + inverse * c - prefix;
}
template <NativeReal R> two_word<R> exp_pair(two_word<R> v)
{
  using L = numeric_limits<R>;
  using P = two_word<R>;
  if (v.hi < R(2 * (L::min_exponent - L::digits()))) return P(0);
  P ln2 = log_two<R>();
  int n = int(std::nearbyint(v.hi / ln2.hi));
  P r = v - P(R(n)) * ln2, s(1), t(1);
  for (int k = 1; k < 2 * L::digits(); ++k)
  {
    t = t * r / P(R(k));
    s = s + t;
    if (std::abs(t.hi) < epsilon<R>() / 16) break;
  }
  return s.scaled(n);
}
template <NativeReal R> R lower_complement(R av, R xv)
{
  using P = two_word<R>;
  using L = numeric_limits<R>;
  P a(av), x(xv), g = log_gamma(av), sum(1), term(1);
  for (int k = 1; k <= 128 * L::digits(); ++k)
  {
    term = term * x / (a + P(R(k)));
    sum = sum + term;
    if (std::abs(term.hi) <= epsilon<R>() * std::abs(sum.hi) / 16)
    {
      P lower = exp_pair(a * log(xv) - x - log(av) - g) * sum;
      return exp(g + log_pair(P(1) - lower));
    }
  }
  return L::quiet_NaN();
}

} // namespace uni20::detail::native_math::upper_gamma_guard
