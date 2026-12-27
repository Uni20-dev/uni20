/**
 * \file symmetryimpl.hpp
 * \brief Defines the internal canonicalized representation of direct-product symmetries.
 */

#pragma once

#include <uni20/common/insert_only_table.hpp>
#include <uni20/common/ordered_code_hash.hpp>
#include <uni20/common/trace.hpp>
#include <uni20/symmetry/charge_packing.hpp>
#include <uni20/symmetry/parity.hpp>
#include <uni20/symmetry/su2.hpp>
#include <uni20/symmetry/u1.hpp>
#include <uni20/symmetry/zn.hpp>

#include <array>
#include <cctype>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace uni20::detail
{

class SymbolCache;

/// \brief Register the built-in symmetry factors.
inline void register_builtin_symmetry_factors()
{
  static_cast<void>(u1_factor());
  static auto const* const parity = new SymmetryFactor<symmetry::Parity>;
  static auto const* const registered_parity = register_symmetry_factor(parity);
  static_cast<void>(registered_parity);
  static auto const* const fermion = register_symmetry_factor(new SymmetryFactor<symmetry::FermionParity>);
  static_cast<void>(fermion);
#if UNI20_HAS_MPREAL
  static auto const* const spin = register_symmetry_factor(new SymmetryFactor<symmetry::SU2>);
  static_cast<void>(spin);
#endif
  static auto const families_registered = (register_symmetry_factor_family(&zn_factor_family), true);
  static_cast<void>(families_registered);
}

/// \brief Describe one named factor of a direct-product symmetry.
struct SymmetryFactorSpec
{
    std::string name;
    SymmetryFactorBase const* factor = nullptr;
};

/// \brief Internal canonicalized description of a direct-product symmetry.
///
/// \internal
/// Canonicalization is process-local. The intern map retains its `SymmetryImpl`
/// instances and their charge and symbol caches for the lifetime of the process.
/// \endinternal
class SymmetryImpl {
  public:
    /// \brief Construct a symmetry implementation from factor specifications.
    /// \param factors Named direct-product factors in canonical order.
    explicit SymmetryImpl(std::vector<SymmetryFactorSpec> factors);
    ~SymmetryImpl();

    auto symbols() const -> SymbolCache& { return *symbols_; }

    auto fusion_style() const -> symmetry::FusionStyle { return fusion_style_; }
    auto braiding_style() const -> symmetry::BraidingStyle { return braiding_style_; }
    bool has_trivial_associator() const { return trivial_associator_; }

    /// \brief Return the factor list in positional order.
    /// \return Read-only view of the factor specifications.
    auto factors() const -> std::span<SymmetryFactorSpec const> { return factors_; }

    /// \brief Return the number of direct-product factors.
    /// \return Number of named factors.
    auto factor_count() const -> std::size_t { return factors_.size(); }

    /// \brief Look up the position of a named factor.
    /// \param name Component name to search for.
    /// \return Zero-based factor index if present.
    auto find_factor(std::string_view name) const -> std::optional<std::size_t>
    {
      auto const it = index_by_name_.find(std::string{name});
      if (it == index_by_name_.end())
      {
        return std::nullopt;
      }
      return it->second;
    }

    /// \brief Return the canonical string form of this symmetry.
    /// \return Canonical string representation.
    auto to_string() const -> std::string const& { return canonical_string_; }

    /// \brief Intern a parsed direct-product symmetry.
    /// \param factors Named factor list in canonical order.
    /// \return Canonical process-global `SymmetryImpl` instance.
    static auto intern(std::vector<SymmetryFactorSpec> factors) -> SymmetryImpl const*
    {
      auto const key = build_canonical_string(factors);

      auto& mutex = intern_mutex();
      std::lock_guard<std::mutex> lock(mutex);

      auto& map = intern_map();
      if (auto const it = map.find(key); it != map.end())
      {
        return it->second;
      }

      auto* impl = new SymmetryImpl(std::move(factors));
      map.emplace(impl->to_string(), impl);
      return impl;
    }

    /// \brief Parse a string specification and return the canonical symmetry instance.
    /// \param spec Comma-separated list such as `"N:U(1),Sz:U(1)"` or `"N:U(1),Q:Z(3)"`.
    /// \return Canonical process-global `SymmetryImpl` instance.
    static auto parse(std::string_view spec) -> SymmetryImpl const*
    {
      register_builtin_symmetry_factors();

      auto trimmed = trim(spec);
      if (trimmed == trivial_name) return intern({});
      if (trimmed.empty())
      {
        throw std::invalid_argument("symmetry specification must not be empty");
      }

      std::vector<SymmetryFactorSpec> factors;
      std::size_t cursor = 0;
      while (cursor < trimmed.size())
      {
        auto const next = trimmed.find(',', cursor);
        auto const token =
            trim(trimmed.substr(cursor, next == std::string_view::npos ? std::string_view::npos : next - cursor));
        if (token.empty())
        {
          throw std::invalid_argument("symmetry specification contains an empty factor");
        }

        auto const colon = token.find(':');
        if (colon == std::string_view::npos)
        {
          throw std::invalid_argument("symmetry factor is missing ':' separator: " + std::string{token});
        }

        auto const name = trim(token.substr(0, colon));
        auto const kind = trim(token.substr(colon + 1));
        if (name.empty())
        {
          throw std::invalid_argument("symmetry factor has an empty name");
        }
        if (kind.empty())
        {
          throw std::invalid_argument("symmetry factor has an empty type");
        }

#if !UNI20_HAS_MPREAL
        if (kind == "SU(2)") throw std::invalid_argument("SU(2) requires a build with MPFR (UNI20_ENABLE_MPREAL=ON)");
#endif
        factors.push_back({std::string{name}, find_symmetry_factor(kind)});

        if (next == std::string_view::npos)
        {
          break;
        }
        cursor = next + 1;
      }

      return intern(std::move(factors));
    }

    auto const& packing() const { return packing_; }
    auto pack(std::span<std::uint64_t const> codes) const -> std::uint64_t { return packing_.pack(codes); }
    auto unpack(std::uint64_t code) const -> std::vector<std::uint64_t> { return packing_.unpack(code); }

    /// \brief Add two admitted codes of this unique-fusion symmetry.
    auto add_codes(std::uint64_t lhs, std::uint64_t rhs) const -> std::uint64_t;

    /// \brief Dualize an admitted code of this symmetry.
    auto dual_code(std::uint64_t code) const -> std::uint64_t;

  private:
    struct ChargeCache
    {
        using Code = std::uint64_t;
        InsertOnlyTable<std::array<Code, 2>, Code, OrderedCodeHash> sums;
        InsertOnlyTable<std::array<Code, 1>, Code, OrderedCodeHash> duals;
    };

    static constexpr char trivial_name[] = "trivial";

    static auto packing_axes(std::span<SymmetryFactorSpec const> factors) -> std::vector<ChargeAxis>
    {
      std::vector<ChargeAxis> result;
      result.reserve(factors.size());
      for (auto const& spec : factors) result.push_back(spec.factor->packing_axis());
      return result;
    }

    /// \brief Trim leading and trailing ASCII whitespace from a string view.
    /// \param text Input text view.
    /// \return Trimmed view into the original string.
    static auto trim(std::string_view text) -> std::string_view
    {
      while (!text.empty() && std::isspace(static_cast<unsigned char>(text.front())) != 0)
      {
        text.remove_prefix(1);
      }
      while (!text.empty() && std::isspace(static_cast<unsigned char>(text.back())) != 0)
      {
        text.remove_suffix(1);
      }
      return text;
    }

    /// \brief Build the canonical string representation from the factor list.
    /// \param factors Named factor list.
    /// \return Canonical comma-separated string form.
    static auto build_canonical_string(std::span<SymmetryFactorSpec const> factors) -> std::string
    {
      if (factors.empty()) return trivial_name;
      std::ostringstream out;
      for (std::size_t i = 0; i < factors.size(); ++i)
      {
        if (i != 0)
        {
          out << ',';
        }
        out << factors[i].name << ':' << factors[i].factor->type_name();
      }
      return out.str();
    }

    /// \brief Return the global intern map.
    /// \return Process-global mapping from canonical strings to canonical instances.
    static auto intern_map() -> std::unordered_map<std::string, SymmetryImpl const*>&
    {
      // Canonical instances have process lifetime. Keep their registry alive
      // too, so static destruction does not orphan the retained instances.
      static auto* const map = new std::unordered_map<std::string, SymmetryImpl const*>;
      return *map;
    }

    /// \brief Return the mutex protecting the global intern map.
    /// \return Process-global mutex for canonicalization.
    static auto intern_mutex() -> std::mutex&
    {
      // Kept alive like the map it protects: a destroyed mutex cannot be locked on every platform.
      static auto* const mutex = new std::mutex;
      return *mutex;
    }

    std::vector<SymmetryFactorSpec> factors_;
    ChargePacking packing_;
    std::unique_ptr<SymbolCache> symbols_;
    std::unique_ptr<ChargeCache> charges_;
    std::unordered_map<std::string, std::size_t> index_by_name_;
    std::string canonical_string_;
    // The zero-factor product is the trivial symmetry.
    symmetry::FusionStyle fusion_style_ = symmetry::FusionStyle::unique;
    symmetry::BraidingStyle braiding_style_ = symmetry::BraidingStyle::bosonic;
    bool trivial_associator_ = true;
};

} // namespace uni20::detail
