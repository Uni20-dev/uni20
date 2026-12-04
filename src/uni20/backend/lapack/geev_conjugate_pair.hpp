#pragma once

#include <uni20/core/math.hpp>

namespace uni20::lapack::detail
{

// Real GEEV packs conjugate eigenvectors before its final rescaling can round their imaginary parts to +0 and -0.
template <Complex C> bool is_geev_conjugate_pair(C const& first, C const& second)
{
  if (first.real() != second.real()) return false;
  auto const im = first.imag();
  auto const next_im = second.imag();
  return !math::signbit(im) && math::signbit(next_im) && im == -next_im;
}

} // namespace uni20::lapack::detail
