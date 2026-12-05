#pragma once

#include "workspace.hpp"
#include <cuComplex.h>
#include <uni20/core/scalar_traits.hpp>

namespace uni20::linalg::detail::cusolver_backend
{
template <class S>
concept QrScalar = CusolverRealScalar<S> || std::same_as<S, complex<float>> || std::same_as<S, complex<double>>;

template <QrScalar S, auto F, auto D, auto C, auto Z>
inline constexpr auto qr_routine = [] {
  if constexpr (std::same_as<S, float>)
    return F;
  else if constexpr (std::same_as<S, double>)
    return D;
  else if constexpr (std::same_as<S, complex<float>>)
    return C;
  else
    return Z;
}();

template <QrScalar S> auto* qr_native(S* p)
{
  if constexpr (std::same_as<S, complex<float>>)
    return reinterpret_cast<cuComplex*>(p);
  else if constexpr (std::same_as<S, complex<double>>)
    return reinterpret_cast<cuDoubleComplex*>(p);
  else
    return p;
}

} // namespace uni20::linalg::detail::cusolver_backend
