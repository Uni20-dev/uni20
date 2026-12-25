/**
 * \file charge_labels.hpp
 * \brief Integer labels of the charges of one U(1) or Z(N) symmetry factor.
 * \details Depends on the library's symmetry headers only.
 */
#pragma once

#include <uni20/symmetry/block_space.hpp>
#include <uni20/symmetry/u1.hpp>
#include <uni20/symmetry/zn.hpp>

#include <algorithm>
#include <charconv>
#include <cstdint>
#include <functional>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace uni20::examples::charge_labels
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
///          This class is the only place that knows which of the two groups is in use.  A label passed
///          in is a label in this sense: an integer for U(1), a residue 0, ..., N-1 for Z(N).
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
      detail::require(order >= 1 && order <= detail::max_order,
                      "charge_group: the order of Z(N) must be between 1 and 2^30");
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

    /// \brief The test distance(label(q)) <= d as a function of the charge q.
    /// \details The result holds a copy of the group.  It is never an empty function; a negative d admits
    ///          no charge.
    [[nodiscard]] std::function<bool(uni20::symmetry::QNum const&)> within_distance(int d) const
    {
      return [group = *this, d](uni20::symmetry::QNum const& q) { return group.distance(group.label(q)) <= d; };
    }

    /// \brief The twist sign as a function of the charge: true where (-1)^label is -1.
    /// \details The result holds a copy of the group.
    /// \throws std::invalid_argument If the group has no twist.
    [[nodiscard]] std::function<bool(uni20::symmetry::QNum const&)> twist_sign() const
    {
      detail::require(this->has_twist(), "charge_group: this group has no twist");
      return [group = *this](uni20::symmetry::QNum const& q) { return group.twist_flips(group.label(q)); };
    }

    /// \brief A table keyed by labels as a table keyed by charges.
    template <class V> [[nodiscard]] std::map<uni20::symmetry::QNum, V> by_charge(std::map<int, V> const& table) const
    {
      std::map<uni20::symmetry::QNum, V> result;
      for (auto const& [label, value] : table)
        result.emplace(this->qnum(label), value);
      return result;
    }

    /// \brief A table keyed by charges as a table keyed by labels.
    /// \throws std::invalid_argument If a charge is a half-integer.
    template <class V> [[nodiscard]] std::map<int, V> by_label(std::map<uni20::symmetry::QNum, V> const& table) const
    {
      std::map<int, V> result;
      for (auto const& [q, value] : table)
        result.emplace(this->label(q), value);
      return result;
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

/// \brief Charges of the sectors of a space, in the space's own sector order.
/// \throws std::invalid_argument As charge_group::of and charge_group::labels_of.
[[nodiscard]] inline std::vector<int> charges_of(uni20::BlockSpace const& space)
{
  return charge_group::of(space.symmetry()).labels_of(space);
}

} // namespace uni20::examples::charge_labels
