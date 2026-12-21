/**
 * \file parity.hpp
 * \ingroup symmetry
 * \brief Bosonic and fermionic parity with characters +1 and -1.
 */

#pragma once

#include <uni20/common/label_format.hpp>
#include <uni20/symmetry/symmetryfactor.hpp>

#include <fmt/format.h>

#include <compare>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <format>
#include <functional>
#include <ostream>
#include <stdexcept>
#include <string>
#include <string_view>

namespace uni20::symmetry
{
/// \brief Irrep of ordinary parity. The even charge is the identity and both charges are self-dual.
class Parity {
  public:
    /// \brief Construct the even charge.
    constexpr Parity() = default;

    /// \brief Construct from the character +1 (even) or -1 (odd).
    /// \throws std::invalid_argument If the sign is any other integer.
    template <std::integral I> explicit constexpr Parity(I sign)
    {
      if (sign == 1) return;
      if constexpr (std::signed_integral<I>)
      {
        if (sign == -1)
        {
          odd_ = true;
          return;
        }
      }
      throw std::invalid_argument("parity must be +1 or -1");
    }

    /// \brief Return the character as a signed integer.
    constexpr auto value() const -> int { return odd_ ? -1 : 1; }

    /// \brief Order the even sector before the odd sector.
    constexpr auto operator<=>(Parity const&) const = default;

  private:
    bool odd_ = false;
};

/// \brief Return the self-dual parity charge.
constexpr auto dual(Parity p) -> Parity { return p; }

/// \brief Both parity irreps are one-dimensional.
constexpr auto degree(Parity) -> int { return 1; }
/// \brief Both parity charges have unit quantum dimension.
constexpr auto qdim(Parity) -> double { return 1.0; }

/// \brief Fuse the charges by multiplying their characters.
constexpr auto operator+(Parity lhs, Parity rhs) -> Parity { return Parity{lhs.value() * rhs.value()}; }

/// \brief Fuse with the dual of the right-hand charge.
constexpr auto operator-(Parity lhs, Parity rhs) -> Parity { return lhs + dual(rhs); }

/// \brief Return the integer spelling of the character.
inline auto to_string(Parity value) -> std::string { return value.value() == 1 ? "1" : "-1"; }

/// \brief Pretty notation uses bare signs. Decimal and fractional notation use integers.
inline auto format_label(Parity value, label_notation notation) -> std::string
{
  if (notation == label_notation::pretty) return value.value() == 1 ? "+" : "-";
  return to_string(value);
}

inline auto operator<<(std::ostream& out, Parity value) -> std::ostream& { return out << to_string(value); }

/// \brief Parity with the Koszul sign for an exchange of two odd sectors.
class FermionParity {
  public:
    constexpr FermionParity() = default;
    template <std::integral I> explicit constexpr FermionParity(I sign) : parity_(sign) {}
    constexpr auto value() const -> int { return parity_.value(); }
    constexpr auto operator<=>(FermionParity const&) const = default;

  private:
    Parity parity_;
};

constexpr auto dual(FermionParity p) -> FermionParity { return p; }
constexpr auto degree(FermionParity) -> int { return 1; }
constexpr auto qdim(FermionParity) -> double { return 1.0; }
constexpr auto operator+(FermionParity a, FermionParity b) -> FermionParity
{
  return FermionParity{a.value() * b.value()};
}
constexpr auto operator-(FermionParity a, FermionParity b) -> FermionParity { return a + b; }
inline auto to_string(FermionParity p) -> std::string { return to_string(Parity{p.value()}); }
inline auto format_label(FermionParity p, label_notation notation) -> std::string
{
  return format_label(Parity{p.value()}, notation);
}
inline auto operator<<(std::ostream& out, FermionParity p) -> std::ostream& { return out << to_string(p); }

} // namespace uni20::symmetry

namespace uni20::detail
{
template <> struct SymmetryFactorTraits<symmetry::Parity>
{
    static constexpr auto fusion_style = symmetry::FusionStyle::unique;
    static constexpr auto braiding_style = symmetry::BraidingStyle::bosonic;
    static constexpr bool has_trivial_associator = true;

    static constexpr auto packing_axis() -> ChargeAxis { return {2, ChargeSteps::nonnegative, 1}; }

    static constexpr auto type_name() -> std::string_view { return "Parity"; }
    static constexpr auto encode(symmetry::Parity value) -> std::uint64_t { return value.value() == 1 ? 0 : 1; }

    /// \brief Decode the even (0) or odd (1) sector.
    static constexpr auto decode(std::uint64_t code) -> symmetry::Parity
    {
      if (code > 1) throw std::invalid_argument("parity charge code must be zero or one");
      return symmetry::Parity{code == 0 ? 1 : -1};
    }
};

template <> struct SymmetryFactorTraits<symmetry::FermionParity> : SymmetryFactorTraits<symmetry::Parity>
{
    static constexpr auto braiding_style = symmetry::BraidingStyle::fermionic;
    static constexpr auto type_name() -> std::string_view { return "FermionParity"; }
    static constexpr auto encode(symmetry::FermionParity p) -> std::uint64_t { return p.value() == 1 ? 0 : 1; }
    static constexpr auto decode(std::uint64_t code) -> symmetry::FermionParity
    {
      return symmetry::FermionParity{SymmetryFactorTraits<symmetry::Parity>::decode(code).value()};
    }
};

template <> struct FactorSymbols<symmetry::FermionParity> : SymmetryFactorBase
{
    auto exact_R_code(Code a, Code b, Code c) const -> Symbol override
    {
      if (this->add_codes(a, b) != c) throw std::invalid_argument("inadmissible fermion parity vertex");
      return Symbol(a && b ? -1 : 1);
    }
    auto exact_twist_code(Code a) const -> Symbol override { return Symbol(this->dual_code(a) ? -1 : 1); }
};

template <class StringFormatter> struct parity_formatter : label_formatter<StringFormatter>
{
    template <class ParseContext> constexpr auto parse(ParseContext& ctx)
    {
      show_plus_ = take_label_option(ctx, "+");
      return label_formatter<StringFormatter>::parse(ctx);
    }

    template <class P, class FormatContext> auto format(P value, FormatContext& ctx) const
    {
      if (show_plus_ && value.value() == 1 && this->notation_ != label_notation::pretty)
        return StringFormatter::format("+1", ctx);
      return label_formatter<StringFormatter>::format(value, ctx);
    }

  private:
    bool show_plus_ = false;
};
} // namespace uni20::detail

template <>
struct fmt::formatter<uni20::symmetry::Parity> : uni20::detail::parity_formatter<fmt::formatter<std::string_view>>
{};

template <>
struct std::formatter<uni20::symmetry::Parity, char> : uni20::detail::parity_formatter<std::formatter<std::string_view>>
{};

template <> struct std::hash<uni20::symmetry::Parity>
{
    auto operator()(uni20::symmetry::Parity value) const noexcept -> std::size_t
    {
      return std::hash<int>{}(value.value());
    }
};

template <>
struct fmt::formatter<uni20::symmetry::FermionParity>
    : uni20::detail::parity_formatter<fmt::formatter<std::string_view>>
{};

template <>
struct std::formatter<uni20::symmetry::FermionParity, char>
    : uni20::detail::parity_formatter<std::formatter<std::string_view>>
{};

template <> struct std::hash<uni20::symmetry::FermionParity>
{
    auto operator()(uni20::symmetry::FermionParity value) const noexcept -> std::size_t
    {
      return std::hash<int>{}(value.value());
    }
};
