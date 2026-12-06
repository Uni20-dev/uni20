/**
 * \file zn.hpp
 * \brief Defines the `Z(N)` symmetry factor: U(1) integer charges taken modulo N.
 *
 * \details See `docs/symmetry/qnum.md` for the role of `Z(N)` inside the current `Symmetry`/`QNum` design.
 */

#pragma once

#include <uni20/symmetry/symmetryfactor.hpp>
#include <uni20/symmetry/u1.hpp>

#include <charconv>
#include <cstdint>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <unordered_map>

namespace uni20::detail
{

/// \brief Largest supported order of a cyclic factor.
/// \details A residue below this bound doubles without overflow as a `half_int`, and two residues
///          add without overflow as packed codes.
inline constexpr std::uint64_t zn_modulus_max = std::uint64_t{1} << 62;

/// \brief Symmetry factor for the cyclic group Z_N.
/// \details The irreps are the U(1) integer charges taken modulo N.  The factor-local code of an
///          irrep is its residue 0, ..., N-1, so the identity is 0 and the canonical order is the
///          order of the residues.  Values are read and written as `U1`: a value is reduced
///          modulo N when it is encoded, and a code decodes to its residue.
class ZnFactor final : public SymmetryFactorBase {
  public:
    /// \brief Construct the factor of a given order.
    /// \param modulus Order N of the group.
    /// \throws std::invalid_argument If `modulus` is below 2 or above `zn_modulus_max`.
    explicit ZnFactor(std::uint64_t modulus) : modulus_(modulus), type_name_("Z(" + std::to_string(modulus) + ")")
    {
      if (modulus < 2 || modulus > zn_modulus_max)
      {
        throw std::invalid_argument("the order of a Z(N) symmetry factor must be at least 2 and at most 2^62: " +
                                    type_name_);
      }
    }

    /// \brief Return the order of the group.
    /// \return The modulus N.
    auto modulus() const -> std::uint64_t { return modulus_; }

    /// \brief Encode a U(1) charge as its residue modulo N.
    /// \param value Integral U(1) charge of either sign.
    /// \return Packed factor-local code, the residue in 0, ..., N-1.
    /// \throws std::invalid_argument If `value` is a half-integer.
    auto encode(U1 value) const -> std::uint64_t
    {
      auto const charge = value.value();
      if (!charge.is_integral())
      {
        throw std::invalid_argument("a " + type_name_ + " charge must be an integer: " + to_string(value));
      }
      auto const modulus = static_cast<half_int::value_type>(modulus_);
      auto const remainder = charge.to_int() % modulus;
      return static_cast<std::uint64_t>(remainder < 0 ? remainder + modulus : remainder);
    }

    /// \brief Decode a packed factor-local code into its residue.
    /// \param code Packed factor-local code.
    /// \return The residue as a U(1) charge in 0, ..., N-1.
    /// \throws std::invalid_argument If `code` is not a residue modulo N.
    auto decode(std::uint64_t code) const -> U1 { return U1{static_cast<half_int::value_type>(this->residue(code))}; }

    /// \brief Return the canonical type name used in symmetry specifications.
    /// \return `Z(N)` with N in decimal.
    auto type_name() const -> std::string_view override { return type_name_; }

    /// \brief Return the dual irrep of a packed factor-local code.
    /// \param code Packed factor-local code.
    /// \return Packed factor-local code of the negated residue.
    auto dual_code(std::uint64_t code) const -> std::uint64_t override
    {
      auto const value = this->residue(code);
      return value == 0 ? 0 : modulus_ - value;
    }

    /// \brief Return the quantum dimension of a packed factor-local irrep.
    /// \param code Packed factor-local code.
    /// \return Quantum dimension, always `1.0`.
    auto qdim_code(std::uint64_t code) const -> double override
    {
      static_cast<void>(this->residue(code));
      return 1.0;
    }

    /// \brief Return the integral degree of a packed factor-local irrep.
    /// \param code Packed factor-local code.
    /// \return Integral degree, always `1`.
    auto degree_code(std::uint64_t code) const -> int override
    {
      static_cast<void>(this->residue(code));
      return 1;
    }

    /// \brief Add two packed factor-local codes modulo N.
    /// \param lhs Left packed factor-local code.
    /// \param rhs Right packed factor-local code.
    /// \return Packed factor-local code of the sum of the residues modulo N.
    auto add_codes(std::uint64_t lhs, std::uint64_t rhs) const -> std::uint64_t override
    {
      return (this->residue(lhs) + this->residue(rhs)) % modulus_;
    }

    /// \brief Format a packed factor-local irrep code.
    /// \param code Packed factor-local code.
    /// \return The residue in decimal.
    auto format_code(std::uint64_t code) const -> std::string override { return std::to_string(this->residue(code)); }

  private:
    /// \brief Check that a code is a residue modulo N.
    /// \param code Packed factor-local code.
    /// \return The same code.
    /// \throws std::invalid_argument If `code` is N or more.
    auto residue(std::uint64_t code) const -> std::uint64_t
    {
      if (code >= modulus_)
      {
        throw std::invalid_argument("not a " + type_name_ + " charge code: " + std::to_string(code));
      }
      return code;
    }

    std::uint64_t modulus_;
    std::string type_name_;
};

/// \brief Return the canonical `Z(N)` symmetry-factor instance of a given order.
/// \details One instance exists per order.  Like the canonical symmetries, the instances are kept
///          for the lifetime of the process, including during static destruction.
/// \param modulus Order N of the group.
/// \return Process-global factor for that order.
/// \throws std::invalid_argument If `modulus` is below 2 or above `zn_modulus_max`.
inline auto zn_factor(std::uint64_t modulus) -> ZnFactor const&
{
  static std::mutex mutex;
  static auto* const factors = new std::unordered_map<std::uint64_t, ZnFactor const*>;

  std::lock_guard<std::mutex> lock(mutex);
  if (auto const it = factors->find(modulus); it != factors->end())
  {
    return *it->second;
  }
  auto const* factor = new ZnFactor(modulus);
  factors->emplace(modulus, factor);
  return *factor;
}

/// \brief Resolve a factor type name of the form `Z(N)`.
/// \details The form is `Z(` followed by the order in decimal without sign, space or leading zero,
///          and `)`.  This is the factor family registered for the cyclic groups.
/// \param type_name Factor type name from a symmetry specification.
/// \return The factor of that order, or `nullptr` if the name does not start with `Z(`.
/// \throws std::invalid_argument If the name starts with `Z(` and is not of that form, or the
///         order is below 2 or above `zn_modulus_max`.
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

  std::uint64_t modulus = 0;
  auto const [end, error] = std::from_chars(digits.data(), digits.data() + digits.size(), modulus);
  if (error != std::errc{} || end != digits.data() + digits.size())
  {
    throw malformed();
  }
  return &zn_factor(modulus);
}

/// \brief Encode a `U1` value for a factor whose irreps are U(1) charges.
/// \param factor Symmetry factor of the component.
/// \param value Charge to encode: as it stands for U(1), reduced modulo N for `Z(N)`.
/// \return Packed factor-local code, or no value if the factor takes no `U1` value.
inline auto encode_u1_value(SymmetryFactorBase const* factor, U1 value) -> std::optional<std::uint64_t>
{
  if (auto const* u1 = dynamic_cast<SymmetryFactor<U1> const*>(factor); u1 != nullptr)
  {
    return u1->encode(value);
  }
  if (auto const* zn = dynamic_cast<ZnFactor const*>(factor); zn != nullptr)
  {
    return zn->encode(value);
  }
  return std::nullopt;
}

/// \brief Decode a packed factor-local code of a factor whose irreps are U(1) charges.
/// \param factor Symmetry factor of the component.
/// \param code Packed factor-local code.
/// \return The charge for U(1), the residue in 0, ..., N-1 for `Z(N)`, or no value if the factor
///         has no `U1` value.
inline auto decode_u1_value(SymmetryFactorBase const* factor, std::uint64_t code) -> std::optional<U1>
{
  if (auto const* u1 = dynamic_cast<SymmetryFactor<U1> const*>(factor); u1 != nullptr)
  {
    return u1->decode(code);
  }
  if (auto const* zn = dynamic_cast<ZnFactor const*>(factor); zn != nullptr)
  {
    return zn->decode(code);
  }
  return std::nullopt;
}

} // namespace uni20::detail
