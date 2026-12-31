#pragma once

#include <uni20/core/math.hpp>
#include <uni20/core/types.hpp>
#include <uni20/random/transform_group.hpp>

#include <cmath>
#include <concepts>
#include <numbers>

namespace uni20::random
{
namespace detail
{
template <class Real> UNI20_HOST_DEVICE ValueBlock<Real, 2> standard_normal_pair(Real u1, Real u2)
{
  Real const x = 2 * u2;
#ifdef __CUDA_ARCH__
  // Double is the device normal precision supported by the current backend.
  static_assert(std::same_as<Real, double>);
  double const radius = std::sqrt(-2.0 * std::log(u1));
#else
  Real const radius = math::sqrt(-2 * math::log(u1));
#endif
  auto const trig = math::sincospi(x);
  return {{radius * trig.cos, radius * trig.sin}};
}
} // namespace detail

/// \brief Transform unit uniforms to values between low and high.
/// \pre The endpoints are finite and ordered, and their difference is representable.
template <class T>
  requires requires { UnitUniform<T>::word_count; }
struct Uniform
{
    using group_type = TransformGroup<T, ValueBlock<T, 1>, UnitInterval::closed_open>;
    using input_type = typename group_type::input_type;
    using result_type = typename group_type::result_type;
    T low{0};
    T high{1};
    // CUDA 12.9 mispasses by-value fill arguments when an empty converter uses [[no_unique_address]].
    UnitUniform<T> converter = {};

    UNI20_HOST_DEVICE constexpr ValueBlock<T, 1> from_uniforms(T u) const { return {{low + (high - low) * u}}; }
    UNI20_HOST_DEVICE constexpr result_type operator()(input_type const& group) const
    {
      return group_type::apply(group, *this, converter);
    }
};

namespace detail
{
/// \brief Transform two unit uniforms into two real normals with mean mu and standard deviation sigma.
/// \pre sigma is finite and nonnegative.
template <class Real> struct RealNormalDistribution
{
    using group_type = TransformGroup<Real, ValueBlock<Real, 2>, UnitInterval::open_closed, UnitInterval::closed_open>;
    using input_type = group_type::input_type;
    using result_type = group_type::result_type;
    Real mu{0};
    Real sigma{1};
    UnitUniform<Real> converter = {};

    UNI20_HOST_DEVICE ValueBlock<Real, 2> from_uniforms(Real u1, Real u2) const
    {
      auto pair = detail::standard_normal_pair(u1, u2);
      for (auto& x : pair.values)
        x = mu + sigma * x;
      return pair;
    }
    UNI20_HOST_DEVICE result_type operator()(input_type const& group) const
    {
      return group_type::apply(group, *this, converter);
    }
};

/// \brief Transform two unit uniforms into one circular complex normal with E|z - mu|² = sigma².
/// \pre sigma is finite and nonnegative.
template <class Real> struct ComplexNormalDistribution
{
    using group_type =
        TransformGroup<Real, ValueBlock<complex<Real>, 1>, UnitInterval::open_closed, UnitInterval::closed_open>;
    using input_type = group_type::input_type;
    using result_type = group_type::result_type;
    complex<Real> mu = {};
    Real sigma{1};
    UnitUniform<Real> converter = {};

    UNI20_HOST_DEVICE ValueBlock<complex<Real>, 1> from_uniforms(Real u1, Real u2) const
    {
      auto const pair = detail::standard_normal_pair(u1, u2);
#ifdef __CUDA_ARCH__
      constexpr double inverse_sqrt_two = std::numbers::sqrt2 / 2;
#else
      // The uniform supplies finite working precision even when sigma is exact.
      Real const inverse_sqrt_two = math::sqrt(scalar_like(u1, 1) / 2);
#endif
      Real const scale = sigma * inverse_sqrt_two;
      return {{complex<Real>{mu.real() + scale * pair.values[0], mu.imag() + scale * pair.values[1]}}};
    }
    UNI20_HOST_DEVICE result_type operator()(input_type const& group) const
    {
      return group_type::apply(group, *this, converter);
    }
};
} // namespace detail

/// \brief Real Box–Muller pair at the selected precision.
template <class Real>
  requires(!std::same_as<Real, float>)
using NormalFor = detail::RealNormalDistribution<Real>;
/// \brief Circular complex normal with components at the selected precision.
template <class Real>
  requires(!std::same_as<Real, float>)
using ComplexNormalFor = detail::ComplexNormalDistribution<Real>;

/// \brief Two real Box–Muller values per Philox block at double precision.
using Normal = NormalFor<double>;
/// \brief One circular complex Box–Muller value per Philox block at double precision.
using ComplexNormal = ComplexNormalFor<double>;

namespace detail
{
// Float range finders reuse the double Gaussian sketch and round each draw once.
struct RoundedNormalSketch
{
    using input_type = Normal::input_type;
    using result_type = ValueBlock<float, 2>;
    UNI20_HOST_DEVICE result_type operator()(input_type const& block) const
    {
      auto const pair = Normal{}(block);
      return {{static_cast<float>(pair.values[0]), static_cast<float>(pair.values[1])}};
    }
};
template <class R>
using SketchNormal = std::conditional_t<std::same_as<R, float>, RoundedNormalSketch, RealNormalDistribution<R>>;
} // namespace detail

} // namespace uni20::random
