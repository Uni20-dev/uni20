/**
 * \file zn.hpp
 * \brief Defines `ZN`, the value-level quantum number type of a cyclic factor `Z(N)`, and the factor itself.
 *
 * \details See `docs/symmetry/qnum.md` for the role of `Z(N)` inside the current `Symmetry`/`QNum` design.
 */

#pragma once

#include <uni20/common/half_int.hpp>
#include <uni20/symmetry/symmetryfactor.hpp>

#include <charconv>
#include <cstddef>
#include <cstdint>
#include <format>
#include <functional>
#include <mutex>
#include <ostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <unordered_map>

namespace uni20::detail
{

/// \brief Largest supported order of a cyclic factor.
/// \details A charge is stored as twice its residue, an unsigned value below 2N, and the arithmetic
///          works on that value.  Up to this order the sum of two stored values, at most 4N-2, fits
///          in 64 bits, so no operation needs an overflow check.  Every factor-local code, at most
///          2N-1, and every residue read as a `half_int` stay in range too.
inline constexpr std::uint64_t zn_order_max = std::uint64_t{1} << 62;

/// \brief Throw for an order that no cyclic factor has.
/// \param order Rejected order.
[[noreturn]] inline void throw_invalid_zn_order(std::uint64_t order)
{
  throw std::invalid_argument("the order of a Z(N) symmetry factor must be at least 1 and at most 2^62: Z(" +
                              std::to_string(order) + ")");
}

/// \brief Throw for two cyclic charges that do not belong to one group.
/// \param lhs Order of the left charge.
/// \param rhs Order of the right charge.
[[noreturn]] inline void throw_zn_order_mismatch(std::uint64_t lhs, std::uint64_t rhs)
{
  throw std::invalid_argument("cyclic charges of different orders do not combine: Z(" + std::to_string(lhs) +
                              ") and Z(" + std::to_string(rhs) + ")");
}

/// \brief Check the order of a cyclic factor.
/// \throws std::invalid_argument If `order` is 0 or above `zn_order_max`.
/// \param order Order N of the group.
/// \return The same order.
constexpr auto checked_zn_order(std::uint64_t order) -> std::uint64_t
{
  if (order == 0 || order > zn_order_max)
  {
    throw_invalid_zn_order(order);
  }
  return order;
}

/// \brief Reduce twice a charge modulo 2N.
/// \param twice Twice a charge of either sign.
/// \param order Order N of the group.
/// \return Twice the residue, in 0, ..., 2N-1.
constexpr auto zn_reduce_twice(half_int::value_type twice, std::uint64_t order) -> std::uint64_t
{
  auto const period = 2 * order;
  if (twice >= 0)
  {
    return static_cast<std::uint64_t>(twice) % period;
  }
  // -(twice + 1) is representable for every negative twice, the most negative included.
  return period - 1 - static_cast<std::uint64_t>(-(twice + 1)) % period;
}

/// \brief Add two doubled residues modulo 2N.
/// \param lhs Twice a residue, in 0, ..., 2N-1.
/// \param rhs Twice a residue, in 0, ..., 2N-1.
/// \param order Order N of the group, at most `zn_order_max`.
/// \return Twice the residue of the sum, in 0, ..., 2N-1.
constexpr auto zn_add_twice(std::uint64_t lhs, std::uint64_t rhs, std::uint64_t order) -> std::uint64_t
{
  auto const period = 2 * order;
  auto const sum = lhs + rhs;
  return sum < period ? sum : sum - period;
}

/// \brief Return the doubled residue of the dual charge.
/// \param twice Twice a residue, in 0, ..., 2N-1.
/// \param order Order N of the group.
/// \return Twice the residue of the dual, in 0, ..., 2N-1.
constexpr auto zn_dual_twice(std::uint64_t twice, std::uint64_t order) -> std::uint64_t
{
  return twice == 0 ? 0 : 2 * order - twice;
}

/// \brief Return the factor-local code of a cyclic charge.
/// \details Codes follow the cyclic distance from the identity.  At one distance the residue q at
///          most N/2 comes first and its dual N-q second, so the charges in code order are the
///          residues 0, 1/2, N-1/2, 1, N-1, ...  The charge N/2 is its own dual, appears once, and
///          has the last code 2N-1.
/// \param twice Twice the residue, in 0, ..., 2N-1.
/// \param order Order N of the group.
/// \return Packed factor-local code in 0, ..., 2N-1.
constexpr auto zn_code_from_twice(std::uint64_t twice, std::uint64_t order) -> std::uint64_t
{
  if (twice == 0)
  {
    return 0;
  }
  if (twice <= order)
  {
    return 2 * twice - 1;
  }
  return 2 * (2 * order - twice);
}

/// \brief Return the factor-local code of the dual charge, without decoding.
/// \details In code order the charges with codes 2t-1 and 2t are duals of each other.  The identity,
///          code 0, and the charge N/2, code 2N-1, are their own duals.
/// \param code Packed factor-local code in 0, ..., 2N-1.
/// \param order Order N of the group.
/// \return Packed factor-local code of the dual charge.
constexpr auto zn_dual_code(std::uint64_t code, std::uint64_t order) -> std::uint64_t
{
  if (code == 0 || code == 2 * order - 1)
  {
    return code;
  }
  return code % 2 == 1 ? code + 1 : code - 1;
}

/// \brief Return twice the residue of a factor-local code.
/// \param code Packed factor-local code in 0, ..., 2N-1.
/// \param order Order N of the group.
/// \return Twice the residue, in 0, ..., 2N-1.
constexpr auto zn_twice_from_code(std::uint64_t code, std::uint64_t order) -> std::uint64_t
{
  if (code % 2 == 1)
  {
    return (code + 1) / 2;
  }
  return code == 0 ? 0 : 2 * order - code / 2;
}

} // namespace uni20::detail

namespace uni20::symmetry
{

/// \brief Value-level quantum number type representing one irrep of a cyclic factor `Z(N)`.
/// \details A charge is an integer or a half-integer taken modulo N, so a factor of order N has the
///          2N charges 0, 1/2, 1, ..., N-1/2; `Z(1)` has the two charges 0 and 1/2.  A value carries its order, and
///          values of different orders do not combine.  `Z(N)(n)` is the usual way to write one.
class ZN {
  public:
    /// \brief Construct a charge of a cyclic factor.
    /// \throws std::invalid_argument If `order` is 0 or above `detail::zn_order_max`.
    /// \param order Order N of the group.
    /// \param value Charge of either sign, reduced modulo N.
    constexpr ZN(std::uint64_t order, half_int value)
        : order_(detail::checked_zn_order(order)), twice_(detail::zn_reduce_twice(value.twice(), order_))
    {}

    /// \brief Return the order of the group.
    /// \return The order N.
    constexpr auto order() const -> std::uint64_t { return order_; }

    /// \brief Return the stored charge.
    /// \return The residue, an integer or half-integer in 0, ..., N-1/2.
    constexpr auto value() const -> half_int { return from_twice(static_cast<half_int::value_type>(twice_)); }

    /// \brief Return twice the stored residue.
    /// \return Twice the residue, in 0, ..., 2N-1.
    constexpr auto twice() const -> std::uint64_t { return twice_; }

    /// \brief Compare two cyclic charges for the same order and residue.
    /// \param other Other cyclic charge.
    /// \return `true` if both order and residue match.
    constexpr auto operator==(ZN const& other) const -> bool = default;

    friend constexpr auto dual(ZN value) -> ZN;
    friend constexpr auto operator+(ZN lhs, ZN rhs) -> ZN;

  private:
    struct reduced_twice
    {};

    /// \brief Construct a charge from a doubled residue already in 0, ..., 2N-1.
    constexpr ZN(std::uint64_t order, std::uint64_t twice, reduced_twice) : order_(order), twice_(twice) {}

    std::uint64_t order_;
    std::uint64_t twice_;
};

/// \brief The cyclic group of a given order, as the maker of its charges.
/// \details `Z(3)(1)` is the charge 1 of `Z(3)`, and `Z(3)(half_int{0.5})` its charge 1/2.  The
///          spelling follows the factor type `Z(3)` of a symmetry specification.
class Z {
  public:
    /// \brief Name the cyclic group of a given order.
    /// \throws std::invalid_argument If `order` is 0 or above `detail::zn_order_max`.
    /// \param order Order N of the group.
    constexpr explicit Z(std::uint64_t order) : order_(detail::checked_zn_order(order)) {}

    /// \brief Return the order of the group.
    /// \return The order N.
    constexpr auto order() const -> std::uint64_t { return order_; }

    /// \brief Make a charge of this group.
    /// \param value Charge of either sign, reduced modulo N.
    /// \return The cyclic charge with this order.
    constexpr auto operator()(half_int value) const -> ZN { return ZN{order_, value}; }

  private:
    std::uint64_t order_;
};

/// \brief Return the dual cyclic irrep.
/// \param value Cyclic irrep to dualize.
/// \return Cyclic irrep with the negated charge, modulo N.
constexpr auto dual(ZN value) -> ZN
{
  return ZN{value.order_, detail::zn_dual_twice(value.twice_, value.order_), ZN::reduced_twice{}};
}

/// \brief Add two cyclic irreps of one order.
/// \throws std::invalid_argument If the orders differ.
/// \param lhs Left cyclic irrep.
/// \param rhs Right cyclic irrep.
/// \return Cyclic irrep with the summed charge, modulo N.
constexpr auto operator+(ZN lhs, ZN rhs) -> ZN
{
  if (lhs.order_ != rhs.order_)
  {
    detail::throw_zn_order_mismatch(lhs.order_, rhs.order_);
  }
  return ZN{lhs.order_, detail::zn_add_twice(lhs.twice_, rhs.twice_, lhs.order_), ZN::reduced_twice{}};
}

/// \brief Subtract two cyclic irreps of one order.
/// \throws std::invalid_argument If the orders differ.
/// \param lhs Left cyclic irrep.
/// \param rhs Right cyclic irrep.
/// \return Cyclic irrep with the subtracted charge, modulo N.
inline constexpr auto operator-(ZN lhs, ZN rhs) -> ZN { return lhs + dual(rhs); }

/// \brief Format a cyclic irrep as its residue in decimal half-integer form.
/// \param value Cyclic irrep to format.
/// \return Decimal half-integer string of the residue.
inline auto to_string(ZN value) -> std::string { return uni20::to_string(value.value()); }

/// \brief Apply the half-integer format specifiers to the charge value.
inline auto format_as(ZN value) -> half_int { return value.value(); }

/// \brief Stream a cyclic irrep as its residue in decimal half-integer form.
/// \param out Output stream.
/// \param value Cyclic irrep to stream.
/// \return Output stream.
inline auto operator<<(std::ostream& out, ZN value) -> std::ostream&
{
  out << to_string(value);
  return out;
}

} // namespace uni20::symmetry

namespace uni20::detail
{

/// \brief Symmetry factor for the cyclic group Z_N.
/// \details The irreps are the integer and half-integer charges taken modulo N.  The factor-local
///          codes 0, ..., 2N-1 follow the cyclic distance from the identity; see `zn_code_from_twice`.
class ZnFactor final : public SymmetryFactorBase {
  public:
    auto fusion_style() const -> symmetry::FusionStyle override { return symmetry::FusionStyle::unique; }
    auto braiding_style() const -> symmetry::BraidingStyle override { return symmetry::BraidingStyle::bosonic; }
    bool has_trivial_associator() const override { return true; }

    auto packing_axis() const -> ChargeAxis override { return {2 * order_, ChargeSteps::signed_pairs, 2}; }

    /// \brief Construct the factor of a given order.
    /// \throws std::invalid_argument If `order` is 0 or above `zn_order_max`.
    /// \param order Order N of the group.
    explicit ZnFactor(std::uint64_t order)
        : order_(checked_zn_order(order)), type_name_("Z(" + std::to_string(order) + ")")
    {}

    /// \brief Return the order of the group.
    /// \return The order N.
    auto order() const -> std::uint64_t { return order_; }

    /// \brief Encode a cyclic charge into its packed factor-local representation.
    /// \throws std::invalid_argument If `value` has another order.
    /// \param value Cyclic charge of this order.
    /// \return Packed factor-local code.
    auto encode(symmetry::ZN const& value) const -> std::uint64_t
    {
      if (value.order() != order_)
      {
        throw_zn_order_mismatch(value.order(), order_);
      }
      return zn_code_from_twice(value.twice(), order_);
    }

    /// \brief Decode a packed factor-local code into a cyclic charge.
    /// \throws std::invalid_argument If `code` is not a code of this factor.
    /// \param code Packed factor-local code.
    /// \return Cyclic charge of this order.
    auto decode(std::uint64_t code) const -> symmetry::ZN
    {
      return symmetry::ZN{order_, this->charge(this->twice(code))};
    }

    /// \brief Return the canonical type name used in symmetry specifications.
    /// \return `Z(N)` with N in decimal.
    auto type_name() const -> std::string_view override { return type_name_; }

    /// \brief Return the dual irrep of a packed factor-local code.
    /// \param code Packed factor-local code.
    /// \return Packed factor-local code of the negated charge.
    auto dual_code(std::uint64_t code) const -> std::uint64_t override
    {
      return zn_dual_code(this->checked_code(code), order_);
    }

    /// \brief Return the quantum dimension of a packed factor-local irrep.
    /// \param code Packed factor-local code.
    /// \return Quantum dimension, always `1.0`.
    auto qdim_code(std::uint64_t code) const -> double override
    {
      static_cast<void>(this->twice(code));
      return 1.0;
    }

    /// \brief Return the integral degree of a packed factor-local irrep.
    /// \param code Packed factor-local code.
    /// \return Integral degree, always `1`.
    auto degree_code(std::uint64_t code) const -> int override
    {
      static_cast<void>(this->twice(code));
      return 1;
    }

    /// \brief Add two packed factor-local codes modulo N.
    /// \param lhs Left packed factor-local code.
    /// \param rhs Right packed factor-local code.
    /// \return Packed factor-local code of the sum of the charges modulo N.
    auto add_codes(std::uint64_t lhs, std::uint64_t rhs) const -> std::uint64_t override
    {
      return zn_code_from_twice(zn_add_twice(this->twice(lhs), this->twice(rhs), order_), order_);
    }

    /// \brief Format a packed factor-local irrep code.
    /// \param code Packed factor-local code.
    /// \return The residue in decimal half-integer form.
    auto format_code(std::uint64_t code, label_notation notation) const -> std::string override
    {
      return uni20::format_label(this->charge(this->twice(code)), notation);
    }

  private:
    /// \brief Return twice the residue of a code of this factor.
    /// \throws std::invalid_argument If `code` is 2N or more.
    /// \param code Packed factor-local code.
    /// \return Twice the residue, in 0, ..., 2N-1.
    auto twice(std::uint64_t code) const -> std::uint64_t
    {
      return zn_twice_from_code(this->checked_code(code), order_);
    }

    /// \brief Check that a code belongs to this factor.
    /// \throws std::invalid_argument If `code` is 2N or more.
    /// \param code Packed factor-local code.
    /// \return The same code.
    auto checked_code(std::uint64_t code) const -> std::uint64_t
    {
      if (code >= 2 * order_)
      {
        throw std::invalid_argument("not a " + type_name_ + " charge code: " + std::to_string(code));
      }
      return code;
    }

    /// \brief Return the charge with a given doubled residue.
    /// \param twice Twice the residue, in 0, ..., 2N-1.
    /// \return The residue as a half-integer.
    static auto charge(std::uint64_t twice) -> half_int { return from_twice(static_cast<half_int::value_type>(twice)); }

    std::uint64_t order_;
    std::string type_name_;
};

/// \brief Return the canonical `Z(N)` symmetry-factor instance of a given order.
/// \details One instance exists per order.  Like the canonical symmetries, the instances are kept
///          for the lifetime of the process, including during static destruction.
/// \throws std::invalid_argument If `order` is 0 or above `zn_order_max`.
/// \param order Order N of the group.
/// \return Process-global factor for that order.
inline auto zn_factor(std::uint64_t order) -> ZnFactor const&
{
  static auto* const mutex = new std::mutex;
  static auto* const factors = new std::unordered_map<std::uint64_t, ZnFactor const*>;

  std::lock_guard<std::mutex> lock(*mutex);
  if (auto const it = factors->find(order); it != factors->end())
  {
    return *it->second;
  }
  auto const* factor = new ZnFactor(order);
  factors->emplace(order, factor);
  return *factor;
}

/// \brief Resolve a factor type name of the form `Z(N)`.
/// \details The form is `Z(` followed by the order in decimal without sign, space or leading zero,
///          and `)`.  This is the factor family registered for the cyclic groups.
/// \throws std::invalid_argument If the name starts with `Z(` and is not of that form, or the
///         order is 0 or above `zn_order_max`.
/// \param type_name Factor type name from a symmetry specification.
/// \return The factor of that order, or `nullptr` if the name does not start with `Z(`.
inline auto zn_factor_family(std::string_view type_name) -> SymmetryFactorBase const*
{
  constexpr std::string_view prefix = "Z(";
  if (!type_name.starts_with(prefix))
  {
    return nullptr;
  }

  auto const malformed = [&] {
    return std::invalid_argument("malformed Z(N) symmetry factor type: " + std::string{type_name});
  };
  if (!type_name.ends_with(')'))
  {
    throw malformed();
  }
  auto const digits = type_name.substr(prefix.size(), type_name.size() - prefix.size() - 1);
  if (digits.empty() || (digits.size() > 1 && digits.front() == '0'))
  {
    throw malformed();
  }

  std::uint64_t order = 0;
  auto const [end, error] = std::from_chars(digits.data(), digits.data() + digits.size(), order);
  if (error != std::errc{} || end != digits.data() + digits.size())
  {
    throw malformed();
  }
  return &zn_factor(order);
}

} // namespace uni20::detail

template <typename CharT> struct std::formatter<uni20::symmetry::ZN, CharT> : std::formatter<uni20::half_int, CharT>
{
    template <typename FormatContext> auto format(uni20::symmetry::ZN const& value, FormatContext& ctx) const
    {
      return std::formatter<uni20::half_int, CharT>::format(value.value(), ctx);
    }
};

template <> struct std::hash<uni20::symmetry::ZN>
{
    /// \brief Hash a cyclic irrep by its order and its stored charge.
    /// \param value Cyclic irrep to hash.
    /// \return Hash of the order combined with the hash of the charge.
    auto operator()(uni20::symmetry::ZN const& value) const noexcept -> std::size_t
    {
      return std::hash<std::uint64_t>{}(value.order()) ^ (std::hash<std::uint64_t>{}(value.twice()) << 1);
    }
};
