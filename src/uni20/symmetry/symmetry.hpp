/**
 * \file symmetry.hpp
 * \brief Defines the lightweight public handle for canonicalized direct-product symmetries.
 *
 * \details See `docs/symmetry/qnum.md` for symmetry construction, fusion and precision-bound symbols.
 */

#pragma once

#include <uni20/common/label_format.hpp>
#include <uni20/symmetry/symmetryimpl.hpp>

#include <fmt/format.h>

#include <cstdint>
#include <format>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>

namespace uni20::detail
{
template <SymbolReal T> class SymbolStore;
}

namespace uni20::symmetry
{

class QNum;
class FusionChannelList;
template <detail::SymbolReal T> struct FMatrix;
class Symmetry;

/// \brief Lightweight handle to one symmetry's converted symbol table.
/// \details Copies share the same store. Entries and matrix views remain valid for the
///          lifetime of the interned symmetry. Runtime-precision scalars are borrowed
///          by const reference to avoid allocating on a hit. Mismatched symmetries
///          and forbidden scalar channels throw std::invalid_argument.
template <detail::SymbolReal T> class SymbolTable {
    using Result = std::conditional_t<has_runtime_precision_v<T>, T const&, T>;

  public:
    /// \brief Associator entry for ((a b)e c)d and (a (b c)f)d.
    auto F(QNum const& a, QNum const& b, QNum const& c, QNum const& d, QNum const& e, QNum const& f) const -> Result;
    /// \brief View the cached associator with rows e and columns f, including allowed zero entries.
    /// \throws std::logic_error If a basis requires vertex indices in addition to sector labels.
    auto F_matrix(QNum const& a, QNum const& b, QNum const& c, QNum const& d) const -> FMatrix<T>;
    /// \brief Exchange a and b in the channel c.
    auto R(QNum const& a, QNum const& b, QNum const& c) const -> Result;
    /// \brief Frobenius-Schur indicator in the reference vertex convention.
    auto kappa(QNum const& a) const -> Result;
    /// \brief Twist of a sector.
    auto twist(QNum const& a) const -> Result;
    /// \brief Quantum dimension of a sector.
    auto dimension(QNum const& a) const -> Result;

  private:
    friend class Symmetry;
    explicit SymbolTable(detail::SymbolStore<T>& store) : store_(&store) {}
    detail::SymbolStore<T>* store_;
};

/// \brief Public handle to a canonicalized direct-product symmetry specification.
/// \details The intended frontend construction path is string-based, for example
///          `"N:U(1),Sz:U(1)"`. See `docs/symmetry/qnum.md`.
class Symmetry {
  public:
    /// \brief Construct an invalid symmetry handle.
    Symmetry() = default;

    /// \brief Return the zero-factor symmetry, whose only quantum number is the identity.
    static auto trivial() -> Symmetry { return Symmetry{detail::SymmetryImpl::intern({})}; }

    /// \brief Construct a symmetry from its string specification.
    /// \param spec String specification such as `"trivial"` or `"N:U(1),Sz:U(1)"`.
    explicit Symmetry(std::string_view spec) : impl_(detail::SymmetryImpl::parse(spec)) {}

    /// \brief Construct from a canonical implementation pointer.
    /// \param impl Canonical implementation pointer.
    explicit Symmetry(detail::SymmetryImpl const* impl) : impl_(impl) {}

    /// \brief Parse a string specification such as `"N:U(1),Sz:U(1)"`.
    /// \param spec String specification to parse.
    /// \return Canonicalized symmetry handle.
    static auto parse(std::string_view spec) -> Symmetry { return Symmetry{detail::SymmetryImpl::parse(spec)}; }

    /// \brief Return whether this handle refers to a valid symmetry.
    /// \return `true` if this handle refers to canonical symmetry state.
    auto valid() const -> bool { return impl_ != nullptr; }

    /// \brief Combined fusion style of all factors.
    auto fusion_style() const -> FusionStyle { return this->impl()->fusion_style(); }

    /// \brief Combined braiding style, or none if a factor has no braiding.
    auto braiding_style() const -> BraidingStyle { return this->impl()->braiding_style(); }

    /// \brief Whether every factor has a trivial associator.
    bool has_trivial_associator() const { return this->impl()->has_trivial_associator(); }

    /// \brief All fusion vertices in order of packed sector code, then zero-based vertex index.
    /// \details A unique result is the sum. Otherwise the returned view borrows the
    ///          immutable list for this ordered pair for the lifetime of the symmetry.
    /// \throws std::invalid_argument If either input belongs to a different symmetry.
    /// \throws std::length_error If the product has more vertices than the list can hold.
    auto fuse(QNum const& a, QNum const& b) const -> FusionChannelList;

    /// \brief Select the table for a fixed real type at its native precision.
    template <detail::SymbolReal T>
      requires(!has_runtime_precision_v<T>)
    auto symbols() const -> SymbolTable<T>
    {
      return this->symbols<T>(native_precision<T>());
    }

    /// \brief Select a table at finite precision. A fixed type requires its native precision.
    template <detail::SymbolReal T> auto symbols(Precision p) const -> SymbolTable<T>;

    /// \brief Whether this symmetry has finitely many distinct charge labels.
    auto is_finite() const -> bool { return this->impl()->packing().is_finite(); }

    /// \brief Number of distinct charges, or no value for an infinite symmetry.
    /// \throws std::overflow_error If the finite cardinality exceeds the range of a uint64_t.
    auto charge_count() const -> std::optional<std::uint64_t> { return this->impl()->packing().charge_count(); }

    /// \brief Return the number of direct-product factors.
    /// \return Number of named factors.
    auto factor_count() const -> std::size_t
    {
      this->ensure_valid();
      return impl_->factor_count();
    }

    /// \brief Return the named factor list.
    /// \return Read-only view of the factor specifications.
    auto factors() const -> std::span<detail::SymmetryFactorSpec const>
    {
      this->ensure_valid();
      return impl_->factors();
    }

    /// \brief Return the canonical string spelling of this symmetry.
    /// \return Canonical string form.
    auto to_string() const -> std::string
    {
      this->ensure_valid();
      return impl_->to_string();
    }

    /// \brief Return the internal canonical symmetry implementation pointer.
    /// \return Canonical implementation pointer used for equality and dispatch.
    auto impl() const -> detail::SymmetryImpl const*
    {
      this->ensure_valid();
      return impl_;
    }

    /// \brief Compare two symmetry handles for canonical identity.
    /// \param other Other symmetry handle.
    /// \return `true` when both handles refer to the same canonical symmetry.
    auto operator==(Symmetry const& other) const -> bool = default;

  private:
    /// \brief Throw if the symmetry handle is invalid.
    void ensure_valid() const
    {
      if (!this->valid())
      {
        throw std::logic_error("Symmetry handle is not initialized");
      }
    }

    detail::SymmetryImpl const* impl_ = nullptr;
};

/// \brief Format a symmetry handle as its canonical string form.
/// \param symmetry Symmetry handle to format.
/// \return Canonical string spelling of the symmetry.
inline auto to_string(Symmetry const& symmetry) -> std::string { return symmetry.to_string(); }

/// \brief Choose which factor identifiers accompany the charges of a sector.
enum class factor_heading
{
  labels,
  types,
  values
};

} // namespace uni20::symmetry

namespace uni20::detail
{
/// \brief Parse the heading options shared by symmetry specifications and quantum numbers.
template <class ParseContext>
constexpr auto parse_factor_heading(ParseContext& ctx, symmetry::factor_heading fallback) -> symmetry::factor_heading
{
  if (take_label_option(ctx, "labels")) return symmetry::factor_heading::labels;
  if (take_label_option(ctx, "types")) return symmetry::factor_heading::types;
  return fallback;
}

template <class StringFormatter> struct symmetry_formatter : StringFormatter
{
    template <class ParseContext> constexpr auto parse(ParseContext& ctx)
    {
      heading_ = parse_factor_heading(ctx, symmetry::factor_heading::types);
      return StringFormatter::parse(ctx);
    }

    template <class FormatContext> auto format(symmetry::Symmetry const& sym, FormatContext& ctx) const
    {
      if (heading_ == symmetry::factor_heading::types) return StringFormatter::format(sym.impl()->to_string(), ctx);

      std::string labels;
      for (auto const& factor : sym.factors())
      {
        if (!labels.empty()) labels += ',';
        labels += factor.name;
      }
      return StringFormatter::format(labels, ctx);
    }

  private:
    symmetry::factor_heading heading_ = symmetry::factor_heading::types;
};
} // namespace uni20::detail

/// \brief Format a symmetry as its canonical specification or its factor labels.
template <>
struct fmt::formatter<uni20::symmetry::Symmetry> : uni20::detail::symmetry_formatter<fmt::formatter<std::string_view>>
{};

template <>
struct std::formatter<uni20::symmetry::Symmetry, char>
    : uni20::detail::symmetry_formatter<std::formatter<std::string_view>>
{};
