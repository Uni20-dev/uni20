#pragma once

/**
 * \file mpfr_scratch.hpp
 * \brief Storage beyond the scalar objects in packed MPFR and MPC tensors.
 */

#include <uni20/core/mpcomplex.hpp>
#include <uni20/mdspan/conjugate_accessor.hpp>

#include <array>
#include <cstddef>
#include <limits>
#include <optional>

namespace uni20::linalg::detail::packed_contraction
{

template <class S> std::size_t significand_bytes(Precision p)
{
  return (Complex<S> ? 2u : 1u) * mpfr_custom_get_size(p.bit_count());
}

inline std::size_t rational_bytes(mpreal const& value)
{
  auto q = value.exact_value().native_handle();
  return (mpz_size(mpq_numref(q)) + mpz_size(mpq_denref(q))) * sizeof(mp_limb_t);
}

template <class S> std::size_t payload_bytes(S const& value)
{
  if (!value.is_exact()) return significand_bytes<S>(value.precision());
  if constexpr (Complex<S>)
    return rational_bytes(value.real()) + rational_bytes(value.imag());
  else
    return rational_bytes(value);
}

// Count logical elements once per packed operand, excluding padding. Conjugation
// preserves the component sizes, so measuring it needs no transformed copies.
template <class Span> std::size_t packed_payload(Span const& span, std::size_t limit)
{
  if constexpr (mdspan_needs_conjugation_v<Span>)
    return packed_payload(uni20::conj(span), limit);
  else
  {
    std::size_t bytes = 0;
    std::array<typename Span::index_type, Span::rank()> index{};
    for (auto left = span.size(); left != 0; --left)
    {
      auto const cost = payload_bytes(span[index]);
      if (cost > limit - bytes) return std::numeric_limits<std::size_t>::max();
      bytes += cost;
      for (std::size_t axis = 0; axis < Span::rank(); ++axis)
      {
        if (++index[axis] < span.extent(axis)) break;
        index[axis] = 0;
      }
    }
    return bytes;
  }
}

// The planner has already charged sizeof(S) for each distinct packed slot.
// A different ordering can trade a smaller high-precision pack for a larger
// low-precision one. Check candidates before choosing between them.
template <class A, class B> auto mpfr_scratch_limit(A const& a, B const& b, std::size_t limit, Precision p)
{
  using S = typename A::value_type;
  return [&, limit, p, left = std::optional<std::size_t>{},
          right = std::optional<std::size_t>{}](auto const& plan) mutable {
    auto remaining = limit - plan.elements * sizeof(S);
    auto charge = [&](auto& bytes, auto const& input) {
      if (!bytes) bytes = packed_payload(input, limit);
      if (*bytes > remaining) return false;
      remaining -= *bytes;
      return true;
    };
    if (plan.lhs.elements && !charge(left, a)) return false;
    if (plan.rhs.elements && !plan.share && !charge(right, b)) return false;
    return plan.output.elements <= remaining / significand_bytes<S>(p);
  };
}

} // namespace uni20::linalg::detail::packed_contraction
