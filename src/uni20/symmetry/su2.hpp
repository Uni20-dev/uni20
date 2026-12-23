/**
 * \file su2.hpp
 * \brief Spin labels and multiplicity-free SU(2) fusion.
 */
#pragma once

#include <uni20/config.hpp>
#if UNI20_HAS_MPREAL

#include <uni20/common/half_int.hpp>
#include <uni20/symmetry/symmetryfactor.hpp>

#include <limits>
#include <ostream>

namespace uni20::symmetry
{
/// \brief Nonnegative integer or half-integer spin.
class SU2 {
  public:
    constexpr SU2() = default;
    explicit constexpr SU2(half_int spin) : spin_(spin)
    {
      if (spin.twice() < 0) throw std::invalid_argument("SU(2) requires a nonnegative spin");
    }
    constexpr auto value() const -> half_int { return spin_; }
    constexpr auto operator<=>(SU2 const&) const = default;

  private:
    half_int spin_{};
};

constexpr auto dual(SU2 j) -> SU2 { return j; }
constexpr auto degree(SU2 j) -> int
{
  if (j.value().twice() >= std::numeric_limits<int>::max()) throw std::overflow_error("SU(2) degree exceeds int");
  return int(j.value().twice()) + 1;
}
inline auto to_string(SU2 j) -> std::string { return uni20::to_string(j.value()); }
inline auto format_label(SU2 j, label_notation notation) -> std::string { return format_label(j.value(), notation); }
inline auto format_as(SU2 j) -> half_int { return j.value(); }
inline auto operator<<(std::ostream& out, SU2 j) -> std::ostream& { return out << to_string(j); }
} // namespace uni20::symmetry

namespace uni20::detail
{
template <> struct SymmetryFactorTraits<symmetry::SU2>
{
    static constexpr auto fusion_style = symmetry::FusionStyle::multiplicity_free;
    static constexpr auto braiding_style = symmetry::BraidingStyle::bosonic;
    static constexpr bool has_trivial_associator = false;
    static constexpr auto packing_axis() -> ChargeAxis { return {std::nullopt, ChargeSteps::nonnegative, 2}; }
    static constexpr auto type_name() -> std::string_view { return "SU(2)"; }
    static constexpr auto encode(symmetry::SU2 j) -> std::uint64_t { return j.value().twice(); }
    static constexpr auto decode(std::uint64_t code) -> symmetry::SU2
    {
      if (code > qnum_inline_code_max) throw std::overflow_error("SU(2) spin exceeds half_int");
      return symmetry::SU2{from_twice(static_cast<half_int::value_type>(code))};
    }
};

template <> struct FactorSymbols<symmetry::SU2> : SymmetryFactorBase
{
    auto fuse_codes(Code a, Code b) const -> std::vector<Channel> override
    {
      if (a > qnum_inline_code_max - b) throw std::overflow_error("SU(2) fusion exceeds half_int");
      std::vector<Channel> channels;
      for (Code c = a > b ? a - b : b - a; c <= a + b; c += 2)
        channels.push_back({c, 0});
      return channels;
    }

    auto multiplicity_code(Code a, Code b, Code c) const -> std::size_t override
    {
      return c >= (a > b ? a - b : b - a) && c <= a + b && (a + b - c) % 2 == 0;
    }

    auto exact_F_code(Code a, Code b, Code c, Code d, Code e, Code f) const -> Symbol override;
    auto exact_R_code(Code a, Code b, Code c) const -> Symbol override
    {
      if (!this->multiplicity_code(a, b, c)) throw std::invalid_argument("inadmissible SU(2) vertex");
      return Symbol((a + b - c) / 2 % 2 ? -1 : 1);
    }
    auto exact_kappa_code(Code a) const -> Symbol override { return Symbol(a % 2 ? -1 : 1); }
    auto exact_twist_code(Code) const -> Symbol override { return Symbol(1); }
    auto exact_dimension_code(Code a) const -> Symbol override
    {
      auto const dim = mpreal(a + 1);
      return Symbol::root(1, dim * dim);
    }
};
} // namespace uni20::detail

template <class CharT> struct std::formatter<uni20::symmetry::SU2, CharT> : std::formatter<uni20::half_int, CharT>
{
    template <class Context> auto format(uni20::symmetry::SU2 j, Context& ctx) const
    {
      return std::formatter<uni20::half_int, CharT>::format(j.value(), ctx);
    }
};

template <> struct std::hash<uni20::symmetry::SU2>
{
    auto operator()(uni20::symmetry::SU2 j) const noexcept -> std::size_t
    {
      return std::hash<uni20::half_int>{}(j.value());
    }
};

#endif
