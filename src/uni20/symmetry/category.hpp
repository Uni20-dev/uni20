/**
 * \file category.hpp
 * \ingroup symmetry
 * \brief Fusion and braiding styles supplied by symmetries and admitted by block tensors.
 */
#pragma once

namespace uni20::symmetry
{

/// \brief Fusion styles in increasing order of the sector and multiplicity data required.
enum class FusionStyle
{
  unique,
  multiplicity_free,
  generic
};

/// \brief Crossing data, with the three braided styles ordered by generality.
enum class BraidingStyle
{
  none,
  bosonic,
  fermionic,
  general
};

/// \brief Compile-time bounds on the styles a block tensor admits.
template <FusionStyle F, BraidingStyle B> struct Category
{
    static constexpr FusionStyle fusion = F;
    static constexpr BraidingStyle braiding = B;
};

/// \brief Categories with one fusion output per pair, independent of braiding.
template <class C>
concept UniqueFusionCategory = C::fusion == FusionStyle::unique;

/// \brief Default tensor category, also required by operations that cross legs.
using BosonicAbelian = Category<FusionStyle::unique, BraidingStyle::bosonic>;

/// \brief A product needs the more general fusion style of its factors.
constexpr auto product_style(FusionStyle a, FusionStyle b) -> FusionStyle { return a < b ? b : a; }

/// \brief A product has braiding only if both factors supply it.
constexpr auto product_style(BraidingStyle a, BraidingStyle b) -> BraidingStyle
{
  if (a == BraidingStyle::none || b == BraidingStyle::none) return BraidingStyle::none;
  return a < b ? b : a;
}

/// \brief Test whether the tensor can represent the supplied fusion style.
constexpr bool admits(FusionStyle tensor, FusionStyle supplied) { return supplied <= tensor; }

/// \brief A tensor requiring no crossings can ignore any supplied braiding.
constexpr bool admits(BraidingStyle tensor, BraidingStyle supplied)
{
  return tensor == BraidingStyle::none || (supplied != BraidingStyle::none && supplied <= tensor);
}

} // namespace uni20::symmetry
