// abelian_hotrg.hpp -- a 2D HOTRG on block tensors with one U(1) or Z(N) symmetry factor.
//
// Scope: bosonic Abelian, multiplicity-free.  Uni20's "Bosonic Abelian BlockTensor Prototype"
// (docs/symmetry/README.md) is the tensor model this engine uses: every sector of a space is one
// charge of one factor, a degree-one quantum number, and every block of a tensor is addressed by
// its charge keys.  The symmetry is a single U(1) or Z(N) factor with integer charges.
//
// `charge_group` is the only code that knows which group the factor is.  Everything else asks it
// for the identity, the dual, the sum and the distance of charges, for the representative of a
// charge and its dual, and for the sign of the twist.
#pragma once

#include <uni20/symmetry/block_space.hpp>
#include <uni20/symmetry/qnum.hpp>
#include <uni20/symmetry/symmetry.hpp>
#include <uni20/symmetry/u1.hpp>
#include <uni20/symmetry/zn.hpp>

#include <algorithm>
#include <charconv>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace uni20::examples::abelian_hotrg
{

/// \brief Which group the symmetry factor is.
enum class group_kind
{
  u1,
  zn
};

namespace detail
{

inline void require(bool ok, char const* what)
{
  if (!ok) throw std::invalid_argument(what);
}

/// The largest Z(N) order a charge_group accepts, so that sums of two labels fit in an int.
inline constexpr std::uint64_t max_order = std::uint64_t{1} << 30;

} // namespace detail

/// \brief One U(1) or Z(N) factor with integer charges.
/// \details U(1) labels are the integer charges themselves; Z(N) labels are the residues 0, ..., N-1.
///          This class is the only place that knows which of the two groups is in use.
class charge_group {
  public:
    /// \brief Describe the single factor of a symmetry.
    /// \throws std::invalid_argument If the symmetry does not have exactly one factor, or the factor
    ///         is not a U(1) or a Z(N) with N at most 2^30.
    [[nodiscard]] static charge_group of(uni20::symmetry::Symmetry const& symmetry)
    {
      detail::require(symmetry.factor_count() == 1, "charge_group: the symmetry must have exactly one factor");
      auto const& spec = symmetry.factors()[0];
      std::string_view const type = spec.factor->type_name();
      charge_group group;
      group.symmetry_ = symmetry;
      group.name_ = spec.name;
      if (type == "U(1)")
      {
        group.kind_ = group_kind::u1;
        group.order_ = 0;
        return group;
      }
      constexpr std::string_view prefix = "Z(";
      bool const cyclic = type.size() > prefix.size() + 1 && type.starts_with(prefix) && type.ends_with(')');
      detail::require(cyclic, "charge_group: the factor must be a U(1) or a Z(N)");
      std::string_view const digits = type.substr(prefix.size(), type.size() - prefix.size() - 1);
      std::uint64_t order = 0;
      auto const parsed = std::from_chars(digits.data(), digits.data() + digits.size(), order);
      detail::require(parsed.ec == std::errc{} && parsed.ptr == digits.data() + digits.size(),
                      "charge_group: unreadable Z(N) order");
      detail::require(order >= 1 && order <= detail::max_order, "charge_group: the Z(N) order is above 2^30");
      group.kind_ = group_kind::zn;
      group.order_ = order;
      return group;
    }

    /// \brief The kind of group.
    [[nodiscard]] group_kind kind() const { return kind_; }

    /// \brief N for Z(N); 0 for U(1).
    [[nodiscard]] std::uint64_t order() const { return order_; }

    /// \brief The factor name.
    [[nodiscard]] std::string const& name() const { return name_; }

    /// \brief The symmetry this group was read from.
    [[nodiscard]] uni20::symmetry::Symmetry const& symmetry() const { return symmetry_; }

    /// \brief The label of a quantum number: the value for U(1), the residue for Z(N).
    /// \throws std::invalid_argument If the charge is a half-integer.
    [[nodiscard]] int label(uni20::symmetry::QNum const& q) const
    {
      uni20::half_int const value = kind_ == group_kind::u1 ? uni20::symmetry::u1_component(q, name_).value()
                                                            : uni20::symmetry::zn_component(q, name_).value();
      detail::require(value.is_integral(), "charge_group: half-integer charges are not supported");
      return static_cast<int>(value.to_int());
    }

    /// \brief The quantum number with a given label.
    [[nodiscard]] uni20::symmetry::QNum qnum(int label) const
    {
      if (kind_ == group_kind::u1) return uni20::symmetry::make_qnum(symmetry_, {{name_, label}});
      return uni20::symmetry::make_qnum(symmetry_, {{name_, uni20::symmetry::Z(order_)(label)}});
    }

    /// \brief The label of the trivial charge.
    [[nodiscard]] int identity() const { return 0; }

    /// \brief The label of the dual charge: -q, or (N - k) mod N.
    [[nodiscard]] int dual(int label) const { return kind_ == group_kind::u1 ? -label : reduce(-std::int64_t{label}); }

    /// \brief The label of a sum of charges: a + b, or (a + b) mod N.
    [[nodiscard]] int add(int a, int b) const
    {
      return kind_ == group_kind::u1 ? a + b : reduce(std::int64_t{a} + std::int64_t{b});
    }

    /// \brief The size of a charge: |q|, or min(k, N - k).
    [[nodiscard]] int distance(int label) const
    {
      if (kind_ == group_kind::u1) return label < 0 ? -label : label;
      int const k = reduce(label);
      return std::min(k, static_cast<int>(order_) - k);
    }

    /// \brief Whether a charge is its own dual.
    [[nodiscard]] bool self_dual(int label) const { return dual(label) == label; }

    /// \brief Whether a charge is the representative of the pair {q, dual(q)}: q >= 0 or k <= N - k.
    [[nodiscard]] bool representative(int label) const
    {
      return kind_ == group_kind::u1 ? label >= 0 : label <= static_cast<int>(order_) - label;
    }

    /// \brief Whether the group has a twist: a U(1), or a Z(N) with N even.
    [[nodiscard]] bool has_twist() const { return kind_ == group_kind::u1 || order_ % 2 == 0; }

    /// \brief Whether the twist (-1)^label is -1 on a charge.
    /// \throws std::invalid_argument If the group has no twist.
    [[nodiscard]] bool twist_flips(int label) const
    {
      detail::require(this->has_twist(), "charge_group: this group has no twist");
      return (label % 2) != 0;
    }

    /// \brief The labels of the sectors of a space, in the space's own sector order.
    /// \throws std::invalid_argument If a sector has a quantum number of degree other than one.
    [[nodiscard]] std::vector<int> labels_of(uni20::BlockSpace const& space) const
    {
      std::vector<int> labels;
      labels.reserve(space.size());
      for (auto const& sector : space.sectors())
      {
        detail::require(uni20::symmetry::degree(sector.q) == 1, "charge_group: every sector must have degree one");
        labels.push_back(this->label(sector.q));
      }
      return labels;
    }

  private:
    charge_group() = default;

    [[nodiscard]] int reduce(std::int64_t value) const
    {
      auto const n = static_cast<std::int64_t>(order_);
      return static_cast<int>(((value % n) + n) % n);
    }

    uni20::symmetry::Symmetry symmetry_;
    std::string name_;
    group_kind kind_ = group_kind::u1;
    std::uint64_t order_ = 0;
};

/// \brief Labels of the sectors of a space, in the space's own sector order.
/// \details The group is read from the symmetry of the space.
[[nodiscard]] inline std::vector<int> charges_of(uni20::BlockSpace const& space)
{
  return charge_group::of(space.symmetry()).labels_of(space);
}

} // namespace uni20::examples::abelian_hotrg
