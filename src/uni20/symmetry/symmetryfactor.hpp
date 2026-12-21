/**
 * \file symmetryfactor.hpp
 * \brief Defines the internal runtime interface for concrete symmetry-factor adapters.
 */

#pragma once

#include <uni20/common/label_format.hpp>
#include <uni20/symmetry/category.hpp>
#include <uni20/symmetry/charge_packing.hpp>
#include <uni20/symmetry/exact_symbol.hpp>

#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace uni20::symmetry
{
/// \brief A legal fusion output and the dimension of its vertex space.
template <class Sector> struct FusionChannel
{
    Sector sector;
    std::size_t multiplicity;
    bool operator==(FusionChannel const&) const = default;
};
} // namespace uni20::symmetry

namespace uni20::detail
{

/// \brief Runtime-erased interface for a concrete symmetry factor.
class SymmetryFactorBase {
  public:
    virtual ~SymmetryFactorBase() = default;

    /// \brief Fusion data needed to represent this factor.
    virtual auto fusion_style() const -> symmetry::FusionStyle = 0;
    /// \brief Crossing data supplied by this factor.
    virtual auto braiding_style() const -> symmetry::BraidingStyle = 0;
    /// \brief Whether every recoupling coefficient is one.
    virtual bool has_trivial_associator() const = 0;

    /// \brief Local charge count, code order, and scale used for product packing.
    virtual auto packing_axis() const -> ChargeAxis = 0;

    /// \brief Return the canonical type name used in symmetry specifications.
    /// \return Canonical factor type string.
    virtual auto type_name() const -> std::string_view = 0;

    /// \brief Return the dual irrep of a packed factor-local code.
    /// \param code Packed factor-local code.
    /// \return Packed factor-local code of the dual irrep.
    virtual auto dual_code(std::uint64_t code) const -> std::uint64_t = 0;

    /// \brief Return the quantum dimension of a packed factor-local irrep.
    /// \param code Packed factor-local code.
    /// \return Quantum dimension.
    virtual auto qdim_code(std::uint64_t code) const -> double = 0;

    using Code = std::uint64_t;
    using Channel = symmetry::FusionChannel<Code>;
    using Symbol = ExactSymbol;

    /// \brief Admissible outputs in local code order. Unique fusion uses add_codes.
    virtual auto fuse_codes(Code a, Code b) const -> std::vector<Channel>;

    /// \brief Exact scalar symbols for admissible vertices. The defaults cover the
    ///        ordinary one-dimensional group factors with trivial associator.
    virtual auto exact_F_code(Code a, Code b, Code c, Code d, Code e, Code f) const -> Symbol;
    virtual auto exact_R_code(Code a, Code b, Code c) const -> Symbol;
    virtual auto exact_kappa_code(Code a) const -> Symbol;
    virtual auto exact_twist_code(Code a) const -> Symbol;
    virtual auto exact_qdim_code(Code a) const -> Symbol;

    /// \brief Return the integral degree of a packed factor-local irrep.
    /// \param code Packed factor-local code.
    /// \return Integral degree.
    virtual auto degree_code(std::uint64_t code) const -> int = 0;

    /// \brief Add two packed factor-local codes using the unique-fusion shortcut.
    /// \param lhs Left packed factor-local code.
    /// \param rhs Right packed factor-local code.
    /// \return Packed factor-local code of the unique sum.
    virtual auto add_codes(std::uint64_t lhs, std::uint64_t rhs) const -> std::uint64_t = 0;

    /// \brief Format a packed factor-local irrep code.
    /// \param code Packed factor-local code.
    /// \param notation Shared presentation for numerical parts of this factor's label.
    /// \return Complete factor-local label.
    virtual auto format_code(std::uint64_t code,
                             label_notation notation = label_notation::decimal) const -> std::string = 0;
};

/// \brief Traits that teach `SymmetryFactor<T>` how to encode and decode one concrete factor type.
/// \tparam Q Concrete factor value type.
template <typename Q> struct SymmetryFactorTraits;

// Specialize only the symbol operations that differ from the ordinary group factors.
template <class Q> struct FactorSymbols : SymmetryFactorBase
{};

/// \brief Typed adapter that forwards runtime-erased operations to free functions on `Q`.
/// \tparam Q Concrete factor value type.
template <typename Q> class SymmetryFactor final : public FactorSymbols<Q> {
  public:
    auto fusion_style() const -> symmetry::FusionStyle override { return SymmetryFactorTraits<Q>::fusion_style; }
    auto braiding_style() const -> symmetry::BraidingStyle override { return SymmetryFactorTraits<Q>::braiding_style; }
    bool has_trivial_associator() const override { return SymmetryFactorTraits<Q>::has_trivial_associator; }

    auto packing_axis() const -> ChargeAxis override { return SymmetryFactorTraits<Q>::packing_axis(); }

    /// \brief Encode a concrete factor value into its packed factor-local representation.
    /// \param value Concrete factor value.
    /// \return Packed factor-local code.
    auto encode(Q const& value) const -> std::uint64_t { return SymmetryFactorTraits<Q>::encode(value); }

    /// \brief Decode a packed factor-local representation into a concrete factor value.
    /// \param code Packed factor-local code.
    /// \return Concrete factor value.
    auto decode(std::uint64_t code) const -> Q { return SymmetryFactorTraits<Q>::decode(code); }

    /// \brief Return the canonical type name used in symmetry specifications.
    /// \return Canonical factor type string.
    auto type_name() const -> std::string_view override { return SymmetryFactorTraits<Q>::type_name(); }

    /// \brief Return the dual irrep of a packed factor-local code.
    /// \param code Packed factor-local code.
    /// \return Packed factor-local code of the dual irrep.
    auto dual_code(std::uint64_t code) const -> std::uint64_t override
    {
      return this->encode(dual(this->decode(code)));
    }

    /// \brief Return the quantum dimension of a packed factor-local irrep.
    /// \param code Packed factor-local code.
    /// \return Quantum dimension.
    auto qdim_code(std::uint64_t code) const -> double override { return qdim(this->decode(code)); }

    /// \brief Return the integral degree of a packed factor-local irrep.
    /// \param code Packed factor-local code.
    /// \return Integral degree.
    auto degree_code(std::uint64_t code) const -> int override { return degree(this->decode(code)); }

    /// \brief Add two packed factor-local codes using the unique-fusion shortcut.
    /// \param lhs Left packed factor-local code.
    /// \param rhs Right packed factor-local code.
    /// \return Packed factor-local code of the unique sum.
    auto add_codes(std::uint64_t lhs, std::uint64_t rhs) const -> std::uint64_t override
    {
      if constexpr (SymmetryFactorTraits<Q>::fusion_style == symmetry::FusionStyle::unique)
        return this->encode(this->decode(lhs) + this->decode(rhs));
      else
        throw std::invalid_argument("addition requires unique fusion");
    }

    /// \brief Format a packed factor-local irrep code.
    /// \param code Packed factor-local code.
    /// \param notation Shared presentation for numerical parts of this factor's label.
    /// \return Complete factor-local label.
    auto format_code(std::uint64_t code, label_notation notation) const -> std::string override
    {
      auto const value = this->decode(code);
      if constexpr (requires { format_label(value, notation); })
        return format_label(value, notation);
      else
        return to_string(value);
    }
};

/// \brief Return the process-local symmetry factor registry.
/// \details The registry is kept for the lifetime of the process, including during static
///          destruction, so a symmetry specification still parses in an exit handler.
/// \return Mapping from canonical factor type names to concrete factor adapters.
inline auto symmetry_factor_registry() -> std::unordered_map<std::string, SymmetryFactorBase const*>&
{
  static auto* const registry = new std::unordered_map<std::string, SymmetryFactorBase const*>;
  return *registry;
}

/// \brief Register a concrete symmetry factor adapter in the process-local registry.
/// \param factor Concrete factor adapter.
/// \return The registered factor pointer.
inline auto register_symmetry_factor(SymmetryFactorBase const* factor) -> SymmetryFactorBase const*
{
  symmetry_factor_registry().emplace(std::string{factor->type_name()}, factor);
  return factor;
}

/// \brief Resolver of a parametrized family of symmetry factors, such as `Z(N)`.
/// \details A family is asked about a factor type name that is not in the registry.  It returns
///          the factor for a name of its own form, creating that factor on first use; `nullptr` for
///          a name that is not of its form; and throws `std::invalid_argument` for a name of its
///          form with an invalid parameter.  A family owns its factors for the lifetime of the
///          process and is safe to call from several threads.
using SymmetryFactorFamily = auto (*)(std::string_view type_name) -> SymmetryFactorBase const*;

/// \brief Return the process-local list of symmetry factor families.
/// \details Like the factor registry, the list is kept for the lifetime of the process.
/// \return Families in the order they were registered.
inline auto symmetry_factor_family_registry() -> std::vector<SymmetryFactorFamily>&
{
  static auto* const registry = new std::vector<SymmetryFactorFamily>;
  return *registry;
}

/// \brief Register a symmetry factor family.
/// \details Registering a family that is already registered has no effect.
/// \param family Resolver of the family's factor type names.
inline void register_symmetry_factor_family(SymmetryFactorFamily family)
{
  auto& registry = symmetry_factor_family_registry();
  for (auto const registered : registry)
  {
    if (registered == family) return;
  }
  registry.push_back(family);
}

/// \brief Look up a symmetry factor by its canonical type name.
/// \details A name that is not in the registry is offered to the registered families in turn.
/// \throws std::invalid_argument If no registered factor or family has that name.
/// \param type_name Canonical factor type string.
/// \return Registered factor adapter, or the factor a family resolves the name to.
inline auto find_symmetry_factor(std::string_view type_name) -> SymmetryFactorBase const*
{
  auto const it = symmetry_factor_registry().find(std::string{type_name});
  if (it != symmetry_factor_registry().end())
  {
    return it->second;
  }
  for (auto const family : symmetry_factor_family_registry())
  {
    if (auto const* factor = family(type_name); factor != nullptr)
    {
      return factor;
    }
  }
  throw std::invalid_argument("unsupported symmetry factor type: " + std::string{type_name});
}

} // namespace uni20::detail
