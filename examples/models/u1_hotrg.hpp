// u1_hotrg.hpp -- a 2D HOTRG on block tensors with one U(1) or Z(N) symmetry factor.
//
// Scope: bosonic Abelian, multiplicity-free.  Uni20's "Bosonic Abelian BlockTensor Prototype"
// (docs/symmetry/README.md) is the tensor model this engine uses: every sector of a space is one
// charge of one factor, a degree-one quantum number, and every block of a tensor is addressed by
// its charge keys.  The symmetry is a single U(1) or Z(N) factor with integer charges.
//
// One engine serves both groups: the XY example (xy_hotrg_example.cpp) runs it on a U(1) vertex,
// and the q-state clock and Potts example (clock_potts_hotrg_example.cpp) on a Z(q) vertex.
// `charge_group` is the only code that knows which group the factor is.  Everything else asks it
// for the identity, the dual, the sum and the distance of charges, for the representative of a
// charge and its dual, and for the sign of the twist.
//
// It is the dense engine of dense_hotrg.hpp with the site tensor replaced by a charge-conserving
// BlockTensor and the cut made per charge sector.  Every contraction, bend and permutation is a
// block-tensor operation, and the cut uses block_svd or host block_eigh on the fused Gram,
// with the states of the new bond chosen by a rule (`cut_rule`): a global bond dimension, the
// same with a charge and its dual kept together, a largest charge distance, or explicit D_q per
// charge.
//
// The site tensor is the morphism
//
//                 u
//                 │
//            ┌────┴────┐
//         l ─┤    T    ├─ r          T : (l, d) <- (u, r),    q_u + q_r = q_l + q_d
//            └────┬────┘
//                 │
//                 d
//
// with key and dense block order [l, d, u, r]: inputs on the top and right, outputs on the left
// and bottom, as in the drawing convention of #388 and the MPO site (a row of the lattice is an
// MPO).  Charges add in the group, modulo N for Z(N).  The two vertical faces share one
// BlockSpace and the two horizontal faces another, so stacked copies contract without any change
// of space.
//
// The engine is the mirror image of dense_hotrg.hpp's: the step along y takes its isometry from
// the Gram of the fused right pair, whose legs are inputs, and closes the left pair with the
// adjoint.  The XY, clock and Potts vertices are symmetric under the mirror, so the two engines
// agree on them.
//
// `ring_levels` and `block_ring_levels` read transfer-matrix spectra of the coarse tensor per
// charge sector, periodic or with the twist (-1)^q on the closing bond: the rotation by pi, the
// U(1) element pi or the Z(N) element N/2.  A Z(N) of odd N has no such twist.  The rings of two
// and three tensors are applied to a block-tensor state and diagonalized by Uni20's restarted
// Arnoldi solver (uni20/krylov).
//
// The contractions, the Gram and the one-tensor reader are written for any real element type
// with an explicit working precision.  The step, the flow and the Arnoldi rings take the element
// types uni20::block_svd and the Krylov solver have providers for (`uni20::LapackScalar`).
#pragma once

#include "hotrg_profile.hpp"

#include <uni20/core/math.hpp>
#include <uni20/core/numeric_limits.hpp>
#include <uni20/core/runtime_precision.hpp>
#include <uni20/krylov/block_tensor_vector.hpp>
#include <uni20/krylov/nonsymmetric_arnoldi.hpp>
#include <uni20/linalg/ops/nonsymmetric_eigen.hpp>
#include <uni20/random/fill.hpp>
#include <uni20/symmetry/block_tensor_adjoint.hpp>
#include <uni20/symmetry/block_tensor_concepts.hpp>
#include <uni20/symmetry/block_tensor_contract.hpp>
#include <uni20/symmetry/block_tensor_eigh.hpp>
#include <uni20/symmetry/block_tensor_linear.hpp>
#include <uni20/symmetry/block_tensor_permute.hpp>
#include <uni20/symmetry/block_tensor_repartition.hpp>
#include <uni20/symmetry/block_tensor_svd.hpp>
#include <uni20/symmetry/block_tensor_trace.hpp>
#include <uni20/symmetry/block_tensor_transfer.hpp>
#include <uni20/symmetry/u1.hpp>
#include <uni20/symmetry/zn.hpp>
#include <uni20/tensor/permute.hpp>

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace uni20::examples::u1_hotrg
{

using idx = std::size_t;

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

/// \brief The site tensor T : (l, d) <- (u, r).
/// \details Pass the storage policy through to each contraction and trace. Their default output
///          policy would select serial packed blocks even for a parallel input.
template <uni20::Real R, class Storage = uni20::PackedSparseBlockStorage<>>
using site_tensor = uni20::BlockTensor<R, uni20::Codomain<uni20::BlockSpace, uni20::BlockSpace>,
                                       uni20::Domain<uni20::BlockSpace, uni20::BlockSpace>, Storage>;

/// \brief Charges of the sectors of a space, in the space's own sector order.
/// \throws std::invalid_argument As charge_group::of and charge_group::labels_of.
[[nodiscard]] inline std::vector<int> charges_of(uni20::BlockSpace const& space)
{
  return charge_group::of(space.symmetry()).labels_of(space);
}

namespace detail
{

/// \brief The working precision of an owning block tensor.
template <class Tensor> [[nodiscard]] uni20::Precision precision_of(Tensor const& t)
{
  using R = typename Tensor::value_type;
  if constexpr (uni20::has_runtime_precision_v<R>)
    return t.default_precision();
  else
    return uni20::native_precision<R>();
}

/// \brief A number of the element type at a working precision.
/// \details Integers need none: a runtime-precision type keeps them exact until they meet a
///          rounded value.  Native floating inputs do.
template <uni20::Real R, class V> [[nodiscard]] R real(V const& value, uni20::Precision p)
{
  return uni20::scalar_at_precision<R>(value, p);
}

} // namespace detail

/// \brief Copy a tensor or a borrowed view into an owning tensor with the same boundary and stored keys.
template <class View> [[nodiscard]] auto owned(View const& view, uni20::Precision p)
{
  constexpr auto phase = hotrg_profile::phase::result_copy;
  hotrg_profile::scope const timer(phase);
  using R = typename View::value_type;
  using Storage = typename View::storage_policy;
  using Out = uni20::BlockTensor<R, typename View::codomain_type, typename View::domain_type, Storage>;
  using Key = typename Out::key_type;
  std::vector<Key> keys(view.stored_keys().begin(), view.stored_keys().end());
  auto out = [&] {
    if constexpr (std::same_as<typename Storage::leaf_storage_policy, uni20::HostStorage>)
      return Out(view.symmetry(), view.codomain(), view.domain(), std::move(keys), p);
    else
      return Out(uni20::uninitialized, view.symmetry(), view.codomain(), view.domain(), std::move(keys),
                 view.allocation_context());
  }();
  uni20::copy(out, view);
  hotrg_profile::add_bytes(phase, out.storage().buffer().size() * sizeof(R));
  return out;
}

// ---------------------------------------------------------------------------------------------
// the XY vertex
// ---------------------------------------------------------------------------------------------

/// \brief A site tensor and the logarithmic factor removed from each vertex.
template <uni20::Real R, class Storage = uni20::PackedSparseBlockStorage<>> struct scaled_vertex
{
    site_tensor<R, Storage> tensor;
    R log_prefactor;
};

/// \brief The XY vertex with Fourier charges -M .. M and finite inverse temperature beta >= 0.
/// \details Each face contributes sqrt(exp(-beta) I_n(beta)); conservation requires
///          q_u + q_r = q_l + q_d. The physical vertex is exp(log_prefactor) times the tensor.
template <uni20::Real R, class Storage = uni20::PackedSparseBlockStorage<>>
[[nodiscard]] scaled_vertex<R, Storage> xy_vertex(R const& beta, int M)
{
  detail::require(M >= 0, "xy_vertex: the Fourier window must be non-negative");
  R const log_prefactor = R(2) * beta;
  detail::require(beta >= R(0) && uni20::isfinite(log_prefactor),
                  "xy_vertex: beta must be non-negative with a finite vertex log prefactor");
  char const* const factor = "N";
  uni20::symmetry::Symmetry const symmetry{std::string(factor) + ":U(1)"};
  std::vector<uni20::BlockSector> sectors;
  for (int n = -M; n <= M; ++n)
    sectors.push_back({uni20::symmetry::make_qnum(symmetry, {{factor, n}}), 1});
  uni20::BlockSpace const vertical(symmetry, sectors, "y");
  uni20::BlockSpace const horizontal(symmetry, sectors, "x");

  using Tensor = site_tensor<R, Storage>;
  using Complete = uni20::BlockTensor<R, typename Tensor::codomain_type, typename Tensor::domain_type,
                                      uni20::PackedCompleteBlockStorage<>>;
  auto const domain = uni20::Domain{vertical, horizontal};
  auto const codomain = uni20::Codomain{horizontal, vertical};
  auto const p = uni20::precision_of(beta);
  auto keys = Complete(symmetry, codomain, domain, p).legal_block_keys();
  Tensor t(symmetry, codomain, domain, std::move(keys), p);

  auto const cv = charges_of(vertical), ch = charges_of(horizontal);
  using uni20::math::sqrt;
  std::vector<R> root(static_cast<std::size_t>(M) + 1);
  uni20::math::bessel_i_scaled_sequence(M, beta, root);
  for (R& weight : root)
    weight = sqrt(weight);
  auto root_of = [&](int charge) -> R const& { return root[static_cast<std::size_t>(charge < 0 ? -charge : charge)]; };
  for (auto const& key : t.stored_keys())
  {
    R const element = root_of(cv[key.coordinate(2)]) * root_of(ch[key.coordinate(3)]) * root_of(ch[key.coordinate(0)]) *
                      root_of(cv[key.coordinate(1)]);
    t.block(key)[0, 0, 0, 0] = element;
  }
  return {std::move(t), log_prefactor};
}

// ---------------------------------------------------------------------------------------------
// scalars of a site tensor
// ---------------------------------------------------------------------------------------------

namespace detail
{
// T[l,d ; u,r] -> sum_l T[l,d ; u,l]. Only the codomain needs reordering.
template <class Site> [[nodiscard]] auto strip(Site const& t)
{
  return uni20::trace<uni20::BoundaryEnd::Right, typename Site::storage_policy>(uni20::permute<1, 0, 2, 3>(t),
                                                                                precision_of(t));
}

// The final scalar and LAPACK's one-site input are the two host observations.
template <class Tensor> [[nodiscard]] auto observe_trace(Tensor&& result)
{
  if constexpr (std::same_as<typename Tensor::storage_policy::leaf_storage_policy, uni20::HostStorage>)
    return std::move(result);
  else
    return to_host(result);
}
} // namespace detail

/// \brief Sum of T[x,y ; y,x] on a 1 x 1 torus. Only the final scalar leaves the device.
template <uni20::Real R, class Storage> [[nodiscard]] R torus_trace(site_tensor<R, Storage> const& t)
{
  auto const p = detail::precision_of(t);
  auto const strip = detail::strip(t);
  auto const scalar = detail::observe_trace(uni20::trace<uni20::BoundaryEnd::Right, Storage>(strip, p));
  auto const block = scalar.find_block(uni20::BlockKey<0>{});
  if (!block) return detail::real<R>(0, p);
  return (*block)[];
}

/// \brief Exchange the two lattice axes: T'[d,l ; r,u] = T[l,d ; u,r].
/// \details The reflection across the diagonal from bottom left to top right; it keeps the inputs
///          on the top and right.
template <uni20::Real R, class Storage>
[[nodiscard]] site_tensor<R, Storage> exchange_axes(site_tensor<R, Storage> const& t)
{
  return owned(uni20::permute<1, 0, 3, 2>(t), detail::precision_of(t));
}

// ---------------------------------------------------------------------------------------------
// the kernel: the step along y
// ---------------------------------------------------------------------------------------------

// The Gram of the fused right pair, theta : (r1', r2') <- (r1, r2), is the dense engine's three
// products, mirrored, each written as a composition of morphisms.  A bar marks a dual space:
//
//   X      : (ū, l) <- (r, d̄)         T with d bent up and u bent down
//   A      = X X^T  : (r1', s̄') <- (r1, s̄)
//   B      = T T^T  : (s', r2') <- (s, r2)
//   theta  = sum_{s, s'} A B           A and B side by side, joined above by s and below by s'
//
// No leg crosses another.  Bending s̄ down at the right end of A and s' up at the left end of B
// leaves (s̄', s) as the last outputs of A and the first inputs of B, which is the other-hand
// pairing.
template <uni20::Real R, class Storage> [[nodiscard]] site_tensor<R, Storage> gram_y(site_tensor<R, Storage> const& t)
{
  hotrg_profile::scope const timer(hotrg_profile::phase::gram);
  using uni20::BorrowedBlockTensorView;
  using uni20::BoundaryEnd;
  using uni20::MorphismSide;
  using uni20::repartition;

  auto const d_bent = repartition<MorphismSide::Codomain, BoundaryEnd::Right>(t); // (l) <- (u, r, d̄)
  BorrowedBlockTensorView auto const x =
      repartition<MorphismSide::Domain, BoundaryEnd::Left>(d_bent); // (ū, l) <- (r, d̄)
  BorrowedBlockTensorView auto const x_adjoint = uni20::adjoint(x); // (r, d̄) <- (ū, l)
  auto const upper = uni20::contract<Storage>(x_adjoint, x);        // (r1', s̄') <- (r1, s̄)
  BorrowedBlockTensorView auto const t_adjoint = uni20::adjoint(t); // (u, r) <- (l, d)
  auto const lower = uni20::contract<Storage>(t_adjoint, t);        // (s', r2') <- (s, r2)

  auto const upper_open = repartition<MorphismSide::Domain, BoundaryEnd::Right>(upper);  // (r1', s̄', s) <- (r1)
  auto const lower_open = repartition<MorphismSide::Codomain, BoundaryEnd::Left>(lower); // (r2') <- (s̄', s, r2)
  // theta : (r1', r2') <- (r1, r2)
  return uni20::contract_adjacent<2, BoundaryEnd::Left, Storage>(lower_open, upper_open);
}

/// \brief Factorization of each charge sector of the Gram.
enum class gram_cut
{
  svd,
  eigh,
  selected_eigh
};

/// \brief How a cut chooses the states of the new bond.
enum class cut_kind
{
  global,          ///< The leading `total` Gram eigenvalues, whatever their charge (the dense rule).
  conjugate_pairs, ///< The same, with the k-th states of q and its dual taken or dropped together.
};

/// \brief How many states to keep, and in which charge sectors.
/// \details `sector_counts`, when not empty, is the whole rule: the leading D_q states of each
///          listed sector and nothing else, whatever `max_charge` says.  Otherwise `kind` chooses
///          among the sectors whose charge distance, abs(q) for U(1) and min(k, N - k) for Z(N), is
///          at most `max_charge`, targeting `total` states. The global rule resolves ties with `clusters`.
///
///          `conjugate_pairs` is the rule of cytnx_rg's XY driver.  A unit is one eigenvalue of a
///          self-dual charge (cost 1) or the k-th eigenvalues of q and its dual together (cost 2,
///          ranked by the smaller of the two).  Units are ranked in descending order, ties by (q, k);
///          consecutive units within `tie` of each other in relative size form a cluster; whole
///          clusters are taken while they fit in `total`, and the first one that does not fit
///          ends the cut.  The kept bond may therefore hold fewer than `total` states.
struct cut_rule
{
    cut_kind kind = cut_kind::global;
    idx total = 0;                         ///< Target bond dimension; 0 leaves it unbounded.
    std::optional<int> max_charge = {};    ///< `kind` skips every sector whose charge distance, abs(q) for
                                           ///< U(1) and min(k, N - k) for Z(N), is above this bound.
    std::map<int, idx> sector_counts = {}; ///< Explicit D_q, taken whatever `max_charge` says.
    double tie = 1e-9;                     ///< Relative width of a cluster of equal units.
    gram_cut method = gram_cut::svd;
    linalg::ClusterMode clusters = linalg::ClusterMode::Keep;
    double relative_cutoff = 0.0;          ///< Drop eigenvalues below this fraction of the largest.
};

/// \brief A base rule and, optionally, explicit D_q for the leading moves.
/// \details Move 2 r is the y step of round r and move 2 r + 1 its x step.
struct cut_schedule
{
    cut_rule rule = {};
    std::vector<std::map<int, idx>> moves = {};

    [[nodiscard]] cut_rule at(std::size_t move) const
    {
      cut_rule out = rule;
      if (move < moves.size()) out.sector_counts = moves[move];
      return out;
    }
};

/// \brief What one cut kept and dropped.
template <uni20::Real R> struct cut_record
{
    std::map<int, std::vector<R>> spectrum = {}; ///< Computed Gram eigenvalues per charge, descending.
    std::map<int, idx> kept = {};                ///< D_q of the new bond.
    R trace = R(0);                              ///< Sum of all Gram eigenvalues.
    R discarded = R(0);                          ///< Dropped eigenvalue sum over the trace.
    R conjugate_asymmetry = R(0);                ///< Largest relative mismatch of kept q and dual partners.

    [[nodiscard]] idx bond() const
    {
      idx total = 0;
      for (auto const& [q, count] : kept)
        total += count;
      return total;
    }
};

namespace detail
{

/// \brief D_q chosen by a rule from per-charge spectra in descending order.
template <uni20::Real R>
[[nodiscard]] std::map<int, idx> counts_for(charge_group const& g, std::map<int, std::vector<R>> const& spectrum,
                                            cut_rule const& rule)
{
  R largest = R(0);
  for (auto const& [q, values] : spectrum)
    if (!values.empty()) largest = std::max(largest, values.front());
  if (!(largest > R(0))) return {};
  auto const p = uni20::precision_of(largest);
  R const floor = largest * real<R>(rule.relative_cutoff, p);
  auto above_floor = [&](int q) {
    auto const found = spectrum.find(q);
    if (found == spectrum.end()) return idx{0};
    idx count = 0;
    for (auto const& value : found->second)
      if (value > floor) ++count;
    return count;
  };
  auto usable = [&](int q) {
    if (rule.max_charge && g.distance(q) > *rule.max_charge) return idx{0};
    return above_floor(q);
  };

  std::map<int, idx> counts;
  if (!rule.sector_counts.empty())
  {
    for (auto const& [q, wanted] : rule.sector_counts)
      if (auto const count = std::min(wanted, above_floor(q)); count > 0) counts[q] = count;
    return counts;
  }

  // One unit is a set of states taken together: one state, or the k-th states of q and its dual.
  struct unit
  {
      R key;
      int q;
      idx k;
      idx cost;
  };
  std::vector<unit> units;
  for (auto const& [q, values] : spectrum)
  {
    if (rule.kind == cut_kind::conjugate_pairs && !g.representative(q)) continue;
    bool const paired = rule.kind == cut_kind::conjugate_pairs && !g.self_dual(q);
    idx const limit = paired ? std::min(usable(q), usable(g.dual(q))) : usable(q);
    for (idx k = 0; k < limit; ++k)
    {
      R const key = paired ? std::min(values[k], spectrum.at(g.dual(q))[k]) : values[k];
      units.push_back({key, q, k, paired ? idx{2} : idx{1}});
    }
  }
  std::sort(units.begin(), units.end(), [](unit const& a, unit const& b) {
    if (a.key != b.key) return a.key > b.key;
    if (a.q != b.q) return a.q < b.q;
    return a.k < b.k;
  });

  if (rule.kind == cut_kind::global)
  {
    auto const budget = rule.total ? std::min(rule.total, units.size()) : units.size();
    auto const count = linalg::detail::clustered_rank(
        units.size(), budget, [&](std::size_t i) { return units[i].key; },
        linalg::ClusterPolicy<R>{.mode = rule.clusters});
    for (idx i = 0; i < count; ++i)
      ++counts[units[i].q];
    return counts;
  }

  // A tie narrower than the rounding of the element type cannot be told from one.
  R const tie = std::max(real<R>(rule.tie, p), R(8) * uni20::numeric_limits<R>::epsilon(p));
  idx total = 0;
  std::size_t first = 0;
  while (first < units.size())
  {
    std::size_t last = first + 1;
    while (last < units.size() &&
           !(units[last - 1].key - units[last].key > tie * std::max(units[last - 1].key, units[last].key)))
      ++last;
    idx cost = 0;
    for (std::size_t i = first; i < last; ++i)
      cost += units[i].cost;
    if (rule.total != 0 && total + cost > rule.total) break;
    total += cost;
    for (std::size_t i = first; i < last; ++i)
    {
      ++counts[units[i].q];
      if (units[i].cost == 2) ++counts[g.dual(units[i].q)];
    }
    first = last;
  }
  return counts;
}

/// \brief From the spectrum and trace of a record: the D_q, the discarded weight, the q / dual mismatch.
template <uni20::Real R>
void tally(charge_group const& g, cut_record<R>& record, cut_rule const& rule, R omitted = R(0))
{
  record.kept = counts_for(g, record.spectrum, rule);
  require(!record.kept.empty(), "cut: the rule keeps no state");
  R discarded_sum = omitted;
  for (auto const& [q, values] : record.spectrum)
  {
    auto const kept = record.kept.find(q);
    idx const first_discarded = kept == record.kept.end() ? 0 : kept->second;
    for (idx k = first_discarded; k < values.size(); ++k)
      discarded_sum += values[k];
  }
  // The Gram is positive semidefinite. Roundoff in its smallest eigenvalues can give a negative tail.
  record.discarded = std::max(R(0), discarded_sum) / record.trace;
  for (auto const& [q, count] : record.kept)
  {
    auto const partner = record.spectrum.find(g.dual(q));
    if (!g.representative(q) || g.self_dual(q) || partner == record.spectrum.end()) continue;
    auto const& plus = record.spectrum.at(q);
    for (idx k = 0; k < std::min(count, static_cast<idx>(partner->second.size())); ++k)
    {
      R const larger = std::max(plus[k], partner->second[k]);
      R const smaller = std::min(plus[k], partner->second[k]);
      if (larger > R(0)) record.conjugate_asymmetry = std::max(record.conjugate_asymmetry, (larger - smaller) / larger);
    }
  }
}

/// \brief Apply a cut rule to a charge-labelled spectrum sorted in descending order.
template <uni20::Real R, class State>
[[nodiscard]] auto choose(charge_group const& g, std::span<State const> spectrum, cut_rule const& rule,
                          cut_record<R>& record, R State::*value, std::optional<R> full_trace = {})
{
  for (auto const& state : spectrum)
  {
    record.spectrum[g.label(state.id.sector)].push_back(state.*value);
    record.trace += state.*value;
  }
  R omitted = R(0);
  if (full_trace)
  {
    omitted = std::max(R(0), *full_trace - record.trace);
    record.trace = *full_trace;
  }
  tally(g, record, rule, omitted);
  std::vector<decltype(State::id)> ids;
  std::map<int, idx> seen;
  for (auto const& state : spectrum)
  {
    int const q = g.label(state.id.sector);
    auto const found = record.kept.find(q);
    if (found == record.kept.end() || seen[q]++ >= found->second) continue;
    ids.push_back(state.id);
  }
  return ids;
}

} // namespace detail

// The update network with the isometry W : (r1, r2) <- (k) and its transpose:
//
//   T'[k2,d ; u,k1] = sum W†[k2 ; l1,l2] Td[l2,d ; s,r2] Tu[l1,s ; u,r1] W[r1,r2 ; k1]
//
// so k2 is the new left bond and k1 the new right bond.
//
// W closes the right bonds of the upper vertex and its adjoint the left bonds of the lower
// vertex.  The two halves then share (l1, s, r2) and compose, so no leg crosses another and
// the largest step is one matrix product for each pair of blocks.
template <uni20::Real R, class Storage, class Isometry>
[[nodiscard]] site_tensor<R, Storage> apply_isometry(site_tensor<R, Storage> const& upper,
                                                     site_tensor<R, Storage> const& lower, Isometry const& w)
{
  hotrg_profile::scope const timer(hotrg_profile::phase::update);
  uni20::BorrowedBlockTensorView auto const w_adjoint = uni20::adjoint(w);
  // upper consumes r1 from W: (l1,s,r2) <- (u,k1).
  auto const upper_projected = uni20::contract_adjacent<1, Storage>(upper, w);
  // lower consumes l2 from the adjoint: (k2,d) <- (l1,s,r2).
  auto const lower_projected = uni20::contract_adjacent<1, Storage>(w_adjoint, lower);
  return uni20::contract<Storage>(lower_projected, upper_projected); // (k2,d) <- (u,k1)
}

/// \brief One coarse-graining step along y and what its cut kept.
template <uni20::Real R, class Storage = uni20::PackedSparseBlockStorage<>> struct step_result
{
    site_tensor<R, Storage> tensor;
    cut_record<R> cut;
};

namespace detail
{
// A selected spectrum omits the tail. Read the trace directly in the original grouped basis.
template <uni20::Real R, class Storage> R gram_trace(site_tensor<R, Storage> const& theta)
{
  R trace = R(0);
  for (auto const& key : theta.stored_keys())
  {
    if (key.coordinate(0) != key.coordinate(2) || key.coordinate(1) != key.coordinate(3)) continue;
    auto block = theta.block(key);
    for (uni20::index_type j = 0; j < block.extent(1); ++j)
      for (uni20::index_type i = 0; i < block.extent(0); ++i)
        trace += block[i, j, i, j];
  }
  return trace;
}

inline std::optional<idx> leading_candidates(cut_rule const& rule)
{
  if (!rule.sector_counts.empty())
  {
    idx largest = 0;
    for (auto const& [q, count] : rule.sector_counts)
      largest = std::max(largest, count);
    return largest;
  }
  if (!rule.total || rule.total == uni20::numeric_limits<idx>::max()) return {};
  // A charge filter changes the global boundary, so take the full spectrum in that case.
  if (rule.kind == cut_kind::global && rule.max_charge && rule.clusters != linalg::ClusterMode::Split) return {};
  // A tie extending past the budget must cause the entire last cluster to be dropped.
  return rule.total + (rule.kind == cut_kind::conjugate_pairs ? 1 : 0);
}

template <uni20::LapackScalar R, class Storage>
[[nodiscard]] auto cut_isometry(site_tensor<R, Storage> const& theta, cut_rule const& rule, cut_record<R>& record)
{
  auto const g = charge_group::of(theta.symmetry());
  using hotrg_profile::phase;
  using hotrg_profile::timed;
  if (rule.method != gram_cut::svd)
  {
    if constexpr (std::same_as<typename Storage::leaf_storage_policy, uni20::HostStorage>)
    {
      BlockEighOptions<R> options;
      options.clusters.mode =
          rule.kind == cut_kind::global && rule.sector_counts.empty() ? rule.clusters : linalg::ClusterMode::Split;
      if (rule.method == gram_cut::selected_eigh) options.leading = leading_candidates(rule);
      auto const decomposition = timed(phase::cut_factorization, [&] { return block_eigh(theta, options); });
      auto const selection = timed(phase::cut_selection, [&] {
        std::optional<R> trace;
        if (options.leading && std::ranges::any_of(decomposition.sectors(), [](auto const& sector) {
              return std::cmp_less(sector.columns.size(), sector.eigenvectors.extent(0));
            }))
          trace = gram_trace(theta);
        auto const states = decomposition.spectrum();
        auto const ids = choose(g, states, rule, record, &BlockEighState<R>::eigenvalue, trace);
        return make_eigh_selection(states, ids);
      });
      return timed(phase::cut_materialization,
                   [&] { return materialize_eigh(decomposition, selection, {.bond_label = "x"}).eigenvectors; });
    }
    else
      throw std::invalid_argument("the block_eigh Gram cut requires host storage");
  }
  auto const decomposition = timed(phase::cut_factorization, [&] { return block_svd(theta); });
  auto const states = decomposition.spectrum();
  auto const selection = timed(phase::cut_selection, [&] {
    auto const ids = choose(g, states, rule, record, &BlockSvdState<R>::singular_value);
    return make_svd_selection(states, ids);
  });
  return timed(phase::cut_materialization,
               [&] { return materialize_svd(decomposition, selection, {.bond_label = "x"}).left_singular_vectors; });
}
} // namespace detail

/// \brief Contract two copies of T along y and truncate the doubled horizontal bond.
/// \details One cut rule selects the leading left singular vectors or Gram eigenvectors in each charge.
template <uni20::Real R, class Storage>
  requires uni20::LapackScalar<R>
[[nodiscard]] step_result<R, Storage> step_y(site_tensor<R, Storage> const& t, cut_rule const& rule)
{
  auto const theta = gram_y(t);
  cut_record<R> record;
  auto const w = detail::cut_isometry(theta, rule, record);
  return {apply_isometry(t, t, w), std::move(record)};
}

/// \brief The step along x: the step along y of the tensor with its axes exchanged.
template <uni20::Real R, class Storage>
  requires uni20::LapackScalar<R>
[[nodiscard]] step_result<R, Storage> step_x(site_tensor<R, Storage> const& t, cut_rule const& rule)
{
  auto result = step_y(exchange_axes(t), rule);
  result.tensor = exchange_axes(result.tensor);
  return result;
}

// ---------------------------------------------------------------------------------------------
// the ladder
// ---------------------------------------------------------------------------------------------

/// \brief One entry per round; the represented square has width 2^log2_width.
template <uni20::Real R> struct flow_record
{
    std::vector<int> log2_width = {};
    std::vector<R> log_norm_y = {}, log_norm_x = {};
    std::vector<cut_record<R>> cut_y = {}, cut_x = {};
    std::vector<R> lnz = {}; ///< log Z per original lattice site.
    std::vector<double> seconds = {};
    R initial_log_scale = R(0); ///< Vertex log prefactor plus the log norm of the input tensor.
    R unit_lnz = R(0);
};

namespace detail
{
template <uni20::Real R, class Storage> [[nodiscard]] R normalize(site_tensor<R, Storage>& t)
{
  hotrg_profile::scope const timer(hotrg_profile::phase::normalization);
  R const norm = uni20::norm_host(t);
  require(norm > R(0) && uni20::isfinite(norm), "flow: each tensor must have a positive finite Frobenius norm");
  R factor = R(1) / norm;
  if (!uni20::isfinite(factor))
  {
    // A subnormal norm can have an unrepresentable reciprocal.
    R const root = uni20::math::sqrt(norm);
    uni20::scale(t, R(1) / root);
    factor = root / norm;
  }
  uni20::scale(t, factor);
  return uni20::math::log(norm);
}
} // namespace detail

/// \brief Coarse-grain the tensor in place and report physical log Z per original site.
/// \details Normalize by the Frobenius norm initially and after each half step. The observer
///          receives the record and the normalized coarse tensor after every round.
/// \param log_prefactor Logarithmic factor removed from one original site, as returned by xy_vertex.
template <uni20::Real R, class Storage, class Observer = std::nullptr_t>
  requires uni20::LapackScalar<R>
[[nodiscard]] flow_record<R> flow(site_tensor<R, Storage>& t, R const& log_prefactor, cut_schedule const& schedule,
                                  int rounds, Observer observe = nullptr)
{
  using uni20::math::log;
  detail::require(rounds >= 0, "flow: a nonnegative number of rounds is required");
  detail::require(uni20::isfinite(log_prefactor), "flow: a finite vertex log prefactor is required");
  flow_record<R> record;
  record.initial_log_scale = log_prefactor + detail::normalize(t);
  record.unit_lnz = record.initial_log_scale + log(torus_trace(t));
  R sum = record.initial_log_scale, weight = R(1);
  for (int round = 0; round < rounds; ++round)
  {
    auto const start = std::chrono::steady_clock::now();
    auto along_y = step_y(t, schedule.at(2 * static_cast<std::size_t>(round)));
    R const log_norm_y = detail::normalize(along_y.tensor);
    auto along_x = step_x(along_y.tensor, schedule.at(2 * static_cast<std::size_t>(round) + 1));
    R const log_norm_x = detail::normalize(along_x.tensor);
    t = std::move(along_x.tensor);

    record.log2_width.push_back(round + 1);
    record.log_norm_y.push_back(log_norm_y);
    record.log_norm_x.push_back(log_norm_x);
    weight /= R(4);
    sum += weight * (R(2) * record.log_norm_y.back() + record.log_norm_x.back());
    record.lnz.push_back(sum + weight * log(torus_trace(t)));
    record.cut_y.push_back(std::move(along_y.cut));
    record.cut_x.push_back(std::move(along_x.cut));
    record.seconds.push_back(std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
    if constexpr (!std::same_as<Observer, std::nullptr_t>) observe(record, t);
  }
  return record;
}

// ---------------------------------------------------------------------------------------------
// the reader
// ---------------------------------------------------------------------------------------------

// One coarse tensor with its two horizontal legs joined, M[u, d] = sum_x T[x,d ; u,x]: the
// transfer matrix of a periodic strip one coarse tensor wide.  Charge conservation makes it
// block diagonal in the charge of the vertical leg, so its spectrum comes out per charge.
// With `twist` the bond carries (-1)^q where it closes: the pi-twisted boundary condition, for a
// group that has the twist (charge_group::has_twist).
// Each sector is diagonalized whole, so every level comes with its multiplicity.  This is the
// least accurate of the rings: a sector holds only the D_q states of the bond, a level is
// exp(-2 pi X), so that levels near X = 1 and above need a large bond, and a circumference is
// reached with one more round than on two tensors.  `block_ring_levels` reads exp(-2 pi X / m).
template <uni20::Real R> struct ring_result
{
    std::map<int, std::vector<R>> eigenvalues = {}; ///< Real parts per charge, descending.
    R imaginary = R(0);                             ///< Largest |Im| over the largest |Re|.
};

/// \brief The tensor with (-1)^q on its left face.
/// \details A ring closed through this face carries the rotation by pi on the closing bond, the
///          U(1) element pi or the Z(N) element N/2 of an even N: the pi-twisted boundary condition.
/// \throws std::invalid_argument If the charge group has no twist.
template <uni20::Real R, class Storage> [[nodiscard]] site_tensor<R, Storage> twisted(site_tensor<R, Storage> const& t)
{
  auto const g = charge_group::of(t.symmetry());
  detail::require(g.has_twist(), "twisted: the charge group has no twist");
  auto out = owned(t, detail::precision_of(t));
  auto const charges = g.labels_of(out.codomain().template space<0>());
  R const minus_one = detail::real<R>(-1, detail::precision_of(t));
  for (auto const& key : out.stored_keys())
  {
    if (!g.twist_flips(charges[key.coordinate(0)])) continue;
    auto block = out.block(key);
    uni20::transform_inplace(block, uni20::linalg::scale{minus_one});
  }
  return out;
}

/// \brief Trace the horizontal legs and transfer only the reduced strip for host LAPACK.
/// \details With `twist` the closing bond carries (-1)^q.
/// \throws std::invalid_argument If the two vertical or the two horizontal faces differ, or if
///         `twist` is set and the charge group has no twist: Z(N) at odd N.
template <uni20::Real R, class Storage>
[[nodiscard]] ring_result<R> ring_levels(site_tensor<R, Storage> const& t, bool twist = false)
{
  hotrg_profile::scope const timer(hotrg_profile::phase::ring_one);
  using uni20::math::abs;
  auto const& vertical = t.domain().template space<0>();
  detail::require(vertical == t.codomain().template space<1>(), "ring_levels: the two vertical faces differ");
  detail::require(t.domain().template space<1>() == t.codomain().template space<0>(),
                  "ring_levels: the two horizontal faces differ");
  auto const g = charge_group::of(t.symmetry());
  detail::require(!twist || g.has_twist(), "ring_levels: the charge group has no twist");
  auto const strip = detail::observe_trace(twist ? detail::strip(twisted(t)) : detail::strip(t));
  auto const p = detail::precision_of(t);
  ring_result<R> result;
  R largest = R(0), worst = R(0);
  for (std::size_t sector = 0; sector < vertical.size(); ++sector)
  {
    auto const n = static_cast<uni20::index_type>(vertical[sector].dim);
    uni20::Tensor<R, 2> ring(n, n, p); // zero-initialized
    if (auto const block = strip.find_block(uni20::BlockKey<2>{{sector, sector}}))
      uni20::copy(ring, uni20::permute<1, 0>(*block));
    using complex = uni20::complex<R>;
    std::vector<complex> values(static_cast<std::size_t>(n), complex(detail::real<R>(0, p)));
    uni20::Tensor<complex, 2> unused(1, 1, p);
    uni20::linalg::nonsymmetric_eigen(ring, std::span<complex>(values), unused, false, p);
    auto& levels = result.eigenvalues[g.label(vertical[sector].q)];
    for (complex const& value : values)
    {
      levels.push_back(value.real());
      largest = std::max(largest, abs(value.real()));
      worst = std::max(worst, abs(value.imag()));
    }
    std::sort(levels.begin(), levels.end(), [](R const& x, R const& y) { return x > y; });
  }
  result.imaginary = largest > R(0) ? worst / largest : R(0);
  return result;
}

// ---------------------------------------------------------------------------------------------
// rings of two and three tensors
// ---------------------------------------------------------------------------------------------

/// \brief A state on the vertical legs of a ring with a fixed total charge: (charge) <- (d1, ..., dm).
template <uni20::Real R, class Storage = uni20::PackedSparseBlockStorage<>>
using ring_state2 = uni20::BlockTensor<R, uni20::Codomain<uni20::QNumSpace>,
                                       uni20::Domain<uni20::BlockSpace, uni20::BlockSpace>, Storage>;
template <uni20::Real R, class Storage = uni20::PackedSparseBlockStorage<>>
using ring_state3 = uni20::BlockTensor<R, uni20::Codomain<uni20::QNumSpace>,
                                       uni20::Domain<uni20::BlockSpace, uni20::BlockSpace, uni20::BlockSpace>, Storage>;

namespace detail
{

/// \brief A zero state holding every block its total charge allows.
template <class State, class Site>
[[nodiscard]] State make_state(Site const& t, typename State::domain_type domain, int charge)
{
  auto const& symmetry = t.symmetry();
  uni20::QNumSpace const sector(charge_group::of(symmetry).qnum(charge), "ring charge");
  auto const codomain = uni20::Codomain{sector};
  auto allocate = [&](std::vector<typename State::key_type> keys) {
    if constexpr (std::same_as<typename State::storage_policy::leaf_storage_policy, uni20::HostStorage>)
      return State(symmetry, codomain, domain, std::move(keys), precision_of(t));
    else
      return State(symmetry, codomain, domain, std::move(keys), t.allocation_context());
  };
  // Enumerate from an empty sparse owner, without allocating all the blocks twice.
  return allocate(allocate({}).legal_block_keys());
}

} // namespace detail

// The ring of two tensors applied to a state, the second tensor closing the ring:
//
//   out[u1, u2] = sum T[b,d1 ; u1,a] Tc[a,d2 ; u2,b] v[d1, d2]
template <uni20::Real R, class Storage>
void ring_apply(ring_state2<R, Storage>& out, site_tensor<R, Storage> const& t, site_tensor<R, Storage> const& closing,
                ring_state2<R, Storage> const& v)
{
  using uni20::BoundaryEnd;
  using uni20::MorphismSide;
  using uni20::repartition;
  auto const x_product =
      uni20::contract_adjacent<1, Storage>(uni20::permute<0, 2, 1>(v), uni20::permute<1, 0, 2, 3>(t));
  auto const x = uni20::permute<1, 0, 3, 4, 2>(x_product);                       // (b, c) <- (u1, a, d2)
  auto const x_bent = repartition<MorphismSide::Codomain, BoundaryEnd::Left>(x); // (c) <- (b̄, u1, a, d2)
  auto const x_ready = uni20::permute<0, 2, 3, 4, 1>(x_bent);                    // (c) <- (u1,a,d2,b̄)
  uni20::BorrowedBlockTensorView auto const last =
      repartition<MorphismSide::Domain, BoundaryEnd::Right>(closing); // (a, d2, b̄) <- (u2)
  auto const result = uni20::contract_adjacent<3, Storage>(x_ready, last);
  uni20::copy(out, result);
}

// The ring of three tensors applied to a state, the third tensor closing the ring:
//
//   out[u1, u2, u3] = sum T[b,d1 ; u1,a] T[e,d2 ; u2,b] Tc[a,d3 ; u3,e] v[d1, d2, d3]
template <uni20::Real R, class Storage>
void ring_apply(ring_state3<R, Storage>& out, site_tensor<R, Storage> const& t, site_tensor<R, Storage> const& closing,
                ring_state3<R, Storage> const& v)
{
  using uni20::BoundaryEnd;
  using uni20::MorphismSide;
  using uni20::repartition;
  auto const x_product =
      uni20::contract_adjacent<1, Storage>(uni20::permute<0, 2, 3, 1>(v), uni20::permute<1, 0, 2, 3>(t));
  auto const x = uni20::permute<1, 0, 4, 5, 2, 3>(x_product);                    // (b, c) <- (u1, a, d2, d3)
  auto const x_bent = repartition<MorphismSide::Codomain, BoundaryEnd::Left>(x); // (c) <- (b̄, u1, a, d2, d3)
  uni20::BorrowedBlockTensorView auto const x_ready = uni20::permute<0, 2, 3, 5, 4, 1>(x_bent); // (c) <- (u1,a,d3,d2,b̄)
  uni20::BorrowedBlockTensorView auto const middle =
      uni20::permute<1, 2, 0, 3>(repartition<MorphismSide::Domain, BoundaryEnd::Right>(t)); // (d2,b̄,e) <- (u2)
  auto const y_product = uni20::contract_adjacent<2, Storage>(x_ready, middle);
  auto const y = uni20::permute<1, 0, 5, 2, 3, 4>(y_product);                    // (e, c) <- (u2, u1, a, d3)
  auto const y_bent = repartition<MorphismSide::Codomain, BoundaryEnd::Left>(y); // (c) <- (ē, u2, u1, a, d3)
  auto const y_ready = uni20::permute<0, 2, 3, 4, 5, 1>(y_bent);                 // (c) <- (u2,u1,a,d3,ē)
  uni20::BorrowedBlockTensorView auto const last =
      repartition<MorphismSide::Domain, BoundaryEnd::Right>(closing); // (a, d3, ē) <- (u3)
  auto const result = uni20::contract_adjacent<3, Storage>(y_ready, last);
  uni20::copy(out, uni20::permute<0, 2, 1, 3>(result));
}

/// \brief The translation of a ring by one tensor: (S v)[x1, ..., xm] = s(x1) v[x2, ..., xm, x1].
/// \details s is 1, and with the twist (-1)^q of x1: the leg that moves across the closing bond
///          takes the bond's sign.  S commutes with the ring applied by ring_apply, and S^m is 1,
///          or (-1)^charge with the twist.  `out` and `v` must be different states.
/// \throws std::invalid_argument If `twist` is set and the charge group has no twist.
template <class State> void ring_translate(State& out, State const& v, bool twist)
{
  if constexpr (State::domain_type::size() == 2)
    uni20::copy(out, uni20::permute<0, 2, 1>(v));
  else
    uni20::copy(out, uni20::permute<0, 3, 1, 2>(v));
  if (!twist) return;
  auto const g = charge_group::of(out.symmetry());
  detail::require(g.has_twist(), "ring_translate: the charge group has no twist");
  using R = typename State::value_type;
  auto const charges = g.labels_of(out.domain().template space<0>());
  R const minus_one = detail::real<R>(-1, detail::precision_of(out));
  for (auto const& key : out.stored_keys())
  {
    if (!g.twist_flips(charges[key.coordinate(0)])) continue;
    auto block = out.block(key);
    uni20::transform_inplace(block, uni20::linalg::scale{minus_one});
  }
}

/// \brief The part of a ring state with zero ring momentum: P_0 v = (1/m) sum_j S^j v.
/// \details A projector where S^m = 1: in every periodic sector, and with the twist in the
///          sectors of even charge.  `out` and `v` must be different states.
template <class State> void ring_project(State& out, State const& v, bool twist)
{
  constexpr std::size_t m = State::domain_type::size();
  using R = typename State::value_type;
  auto const p = detail::precision_of(v);
  uni20::copy(out, v);
  auto once = owned(v, p);
  ring_translate(once, v, twist);
  uni20::add_inplace(out, once);
  if constexpr (m == 3)
  {
    auto twice = owned(v, p);
    ring_translate(twice, once, twist);
    uni20::add_inplace(out, twice);
  }
  uni20::scale(out, detail::real<R>(1, p) / detail::real<R>(static_cast<double>(m), p));
}

/// \brief Which levels of a ring sector are read.
enum class ring_momentum
{
  any,  ///< Every level; an exactly degenerate pair is returned once or twice.
  zero, ///< The levels of zero ring momentum only, each of them once.
};

/// \brief How far the Arnoldi iteration of a ring goes.
/// \details The solver tests convergence when its basis is full and then restarts.  The leading
///          levels of a ring are well separated, so a small basis that is tested often spends
///          fewer ring applications than the solver's default of max(20, 6 count + 8): at bond
///          32 a basis of 8 takes about half the time of the default, with the same levels.
struct ring_options
{
    idx count = 2;              ///< Number of leading eigenvalues wanted.
    idx krylov_dimension = 8;   ///< Krylov dimension between restarts; 0 takes the solver's default.
    int max_applications = 600; ///< Largest number of ring applications.
    double tolerance = 0.0;     ///< Ritz residual over the eigenvalue at which to stop; 0 takes epsilon^(3/4).
    ring_momentum momentum = ring_momentum::any; ///< Read every level, or those of zero ring momentum.
};

/// \brief The leading eigenvalues of one charge sector of a ring.
/// \details The ring commutes with the translation S of its m tensors (ring_translate), where
///          S^m is 1, or (-1)^q with the twist, and every level whose S eigenvalue is not real
///          is an exactly degenerate pair: every level of the pi-twisted odd-charge sectors on a
///          ring of two, and every level of nonzero ring momentum on a ring of three.  The
///          solver starts from one vector and returns such a pair once or twice, as rounding
///          decides, so with ring_momentum::any only the leading level of a sector is reliable.
///          With ring_momentum::zero the iteration stays in the sector S = 1, where the levels
///          the level spectroscopy reads are, and returns each of its levels once.  That sector
///          exists where S^m = 1: not with the twist at odd charge.
template <uni20::Real R> struct ring_spectrum
{
    std::vector<R> eigenvalues = {}; ///< Real parts, in descending order of modulus.
    R residual = R(0);               ///< Largest Ritz residual bound among them over the largest modulus.
    R imaginary = R(0);              ///< Largest |Im| among them over the largest modulus.
    bool converged = false;          ///< Every returned eigenvalue met the tolerance.
    idx dimension = 0;               ///< Dimension of the charge sector.
    idx applications = 0;            ///< Ring applications spent.
};

/// \brief The leading eigenvalues of the ring of two or three tensors in one charge sector.
/// \details The transfer matrix of a periodic strip `blocks` coarse tensors wide, applied to a
///          block-tensor state through block contractions and diagonalized by Uni20's restarted
///          real Arnoldi solver from a fixed starting vector.  With `twist` the ring closes with
///          (-1)^q on its last bond, for a group that has the twist.  `options.momentum` selects
///          every level or the levels of zero ring momentum; a sector without such levels returns none.
/// \throws std::invalid_argument If `blocks` is not 2 or 3, opposite faces differ, or
///         `options.max_applications` is not positive; if `twist` is set and the charge group has
///         no twist (Z(N) at odd N); or if zero ring momentum is asked with the twist in a sector of
///         odd charge.
template <uni20::Real R, class Storage>
  requires uni20::LapackReal<R>
[[nodiscard]] ring_spectrum<R> block_ring_levels(site_tensor<R, Storage> const& t, int blocks, int charge,
                                                 bool twist = false, ring_options const& options = {})
{
  using uni20::math::abs;
  using uni20::math::sqrt;
  hotrg_profile::scope const timer(hotrg_profile::phase::ring_setup);
  detail::require(blocks == 2 || blocks == 3, "block_ring_levels: rings of two or three tensors only");
  detail::require(t.domain().template space<0>() == t.codomain().template space<1>() &&
                      t.domain().template space<1>() == t.codomain().template space<0>(),
                  "block_ring_levels: opposite faces differ");
  detail::require(options.max_applications > 0, "block_ring_levels: a positive number of applications is required");
  bool const project = options.momentum == ring_momentum::zero;
  auto const g = charge_group::of(t.symmetry());
  detail::require(!twist || g.has_twist(), "block_ring_levels: the charge group has no twist");
  detail::require(!project || !twist || !g.twist_flips(charge),
                  "block_ring_levels: with the twist a sector of odd charge has no zero-momentum levels");
  auto const p = detail::precision_of(t);
  auto const closing = twist ? twisted(t) : owned(t, p);
  auto const& vertical = t.codomain().template space<1>();
  auto run = [&](auto start) {
    using State = decltype(start);
    ring_spectrum<R> out;
    // A fixed stream in canonical block order. The offset counts logical elements.
    auto const leaf = uni20::random::root(0x9E3779B97F4A7C15ull);
    auto const converter = [&] {
      if constexpr (uni20::has_runtime_precision_v<R>)
        return uni20::random::UnitUniform<R>{p};
      else
        return uni20::random::UnitUniform<R>{};
    }();
    uni20::random::Uniform<R> const distribution{
        .low = detail::real<R>(0.5, p), .high = detail::real<R>(1.5, p), .converter = converter};
    for (auto const& key : start.stored_keys())
    {
      auto block = start.block(key);
      uni20::random::fill(block, leaf, distribution, out.dimension);
      out.dimension += static_cast<idx>(uni20::mdspec_of(block).size());
    }
    if (out.dimension == 0 || options.count == 0) return out;
    // With the projection the operator is P_0 M, so the Krylov space stays in the sector.
    auto scratch = owned(start, p);
    if (project)
    {
      ring_project(start, scratch, twist);
      if (!(uni20::norm_host(start) > R(0))) return out;
    }

    uni20::krylov::BlockTensorMatrixFreeOps ops(start, [&](State& output, State const& input) {
      hotrg_profile::scope const matvec(hotrg_profile::phase::ring_matvec);
      if (!project) return ring_apply(output, t, closing, input);
      ring_apply(scratch, t, closing, input);
      ring_project(output, scratch, twist);
    });
    uni20::krylov::NonsymmetricEigenParams<R> params;
    params.eigenvalue_count = static_cast<int>(std::min(options.count, out.dimension));
    // Room for the wanted eigenvalues and two more directions, within the sector.
    if (options.krylov_dimension != 0)
      params.krylov_dimension =
          static_cast<int>(std::min(std::max(options.krylov_dimension, options.count + 2), out.dimension));
    params.max_iterations = std::max(options.max_applications, params.eigenvalue_count);
    R const unit = uni20::numeric_limits<R>::epsilon(p);
    params.tolerance = options.tolerance > 0.0 ? detail::real<R>(options.tolerance, p) : sqrt(unit) * sqrt(sqrt(unit));
    params.spectrum = uni20::krylov::SpectrumPart::LargestMagnitude;
    params.compute_eigenvectors = false;
    auto const result = hotrg_profile::timed(hotrg_profile::phase::arnoldi, [&] {
      return uni20::krylov::real_nonsymmetric_arnoldi_restarted_standard<R>(ops, start, params);
    });

    auto modulus = [](uni20::complex<R> const& z) { return sqrt(z.real() * z.real() + z.imag() * z.imag()); };
    std::vector<std::size_t> order(result.eigenvalues.size());
    for (std::size_t i = 0; i < order.size(); ++i)
      order[i] = i;
    std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
      return modulus(result.eigenvalues[a]) > modulus(result.eigenvalues[b]);
    });
    out.applications = static_cast<idx>(result.matvec_count);
    out.converged = !order.empty() && result.converged_count == static_cast<int>(order.size());
    if (order.empty()) return out;
    R const top = modulus(result.eigenvalues[order[0]]);
    for (std::size_t i : order)
    {
      out.eigenvalues.push_back(result.eigenvalues[i].real());
      if (!(top > R(0))) continue;
      out.residual = std::max(out.residual, result.residual_bounds[i] / top);
      out.imaginary = std::max(out.imaginary, abs(result.eigenvalues[i].imag()) / top);
    }
    return out;
  };
  if (blocks == 2)
    return run(detail::make_state<ring_state2<R, Storage>>(t, uni20::Domain{vertical, vertical}, charge));
  return run(detail::make_state<ring_state3<R, Storage>>(t, uni20::Domain{vertical, vertical, vertical}, charge));
}

} // namespace uni20::examples::u1_hotrg
