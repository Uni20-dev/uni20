// abelian_hotrg.hpp -- a 2D HOTRG on block tensors with a bosonic Abelian symmetry.
//
// Scope: bosonic Abelian, multiplicity-free.  Uni20's "Bosonic Abelian BlockTensor Prototype"
// (docs/symmetry/README.md) is the tensor model this engine uses: every sector of a space is one
// charge, a degree-one quantum number, and every block of a tensor is addressed by its charge
// keys.  The symmetry is any bosonic Abelian symmetry of the library, none included: for example
// no symmetry, parity, one U(1) or Z(N) factor, or a product of factors.
//
// One engine serves them all: the XY example (xy_hotrg_example.cpp) runs it on a U(1) vertex,
// and the q-state clock and Potts example (clock_potts_hotrg_example.cpp) on a Z(q) vertex.
// A charge is the library's `QNum`, and charges are compared in the library's order.
// Integer labels for one U(1) or Z(N) factor live in charge_labels.hpp.
//
// It is the dense engine of dense_hotrg.hpp with the site tensor replaced by a charge-conserving
// BlockTensor and the cut made per charge sector.  Every contraction, bend and permutation is a
// block-tensor operation, and the cut uses block_svd or block_eigh on the fused Gram,
// with the states of the new bond chosen by a rule (`cut_rule`): a global bond dimension, the
// same with a charge and its dual kept together, either of them restricted by a test on the
// charge (`allowed`), or explicit D_q per charge.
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
// MPO).  Charges add in the group of the symmetry.  The two vertical faces share one BlockSpace
// and the two horizontal faces another, so stacked copies contract without any change of space.
//
// The engine is the mirror image of dense_hotrg.hpp's: the step along y takes its isometry from
// the Gram of the fused right pair, whose legs are inputs, and closes the left pair with the
// adjoint.  The two engines agree on a vertex that is symmetric under the mirror.
//
// `ring_levels` and `block_ring_levels` read transfer-matrix spectra of the coarse tensor per
// charge sector, periodic or with a twist on the closing bond: a sign per charge (`charge_sign`).
// An example is (-1)^q of a U(1) charge, or (-1)^k of a Z(N) charge at even N.  That sign is the
// rotation by pi, the U(1) element pi or the Z(N) element N/2.  A Z(N) of odd N has no rotation
// by pi.  The rings of two and three tensors are applied to a block-tensor state and diagonalized
// by Uni20's restarted Arnoldi solver (uni20/krylov).
//
// The contractions, the Gram and the one-tensor reader are written for any real element type
// with an explicit working precision.  The step and the flow take the element types that
// uni20::block_svd and uni20::block_eigh factor (`cut_scalar`), fp80 and mpreal among them in a
// build that has their MPLAPACK kernels.  Only the Arnoldi rings, of two and three tensors, need the
// element types of the Krylov solver (`uni20::LapackReal`).
#pragma once

#include "hotrg_profile.hpp"

#include <uni20/core/assume_exact.hpp>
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
#include <uni20/symmetry/block_tensor_pieces.hpp>
#include <uni20/symmetry/block_tensor_repartition.hpp>
#include <uni20/symmetry/block_tensor_svd.hpp>
#include <uni20/symmetry/block_tensor_trace.hpp>
#include <uni20/symmetry/block_tensor_transfer.hpp>
#include <uni20/symmetry/qnum.hpp>
#include <uni20/symmetry/symmetry.hpp>
#include <uni20/tensor/permute.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <functional>
#include <map>
#include <optional>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace uni20::examples::abelian_hotrg
{

using idx = std::size_t;

/// \brief The label of a charge: the library's quantum number, in the library's order.
using QNum = uni20::symmetry::QNum;

/// \brief A test of a charge that the caller supplies: true where a cut may keep the charge.
/// \details An empty function admits every charge.
using charge_test = std::function<bool(QNum const&)>;

/// \brief The sign of a twist as a function of the charge, which the caller supplies: true at a charge whose
///        states the twist multiplies by -1, which is called flipping the charge here.
/// \details An empty function is the periodic ring: it flips no charge.  A sign must act as a symmetry of the
///          tensor it twists, which a sign that multiplies as the charges add always does.  `twisted`,
///          `ring_levels` and `block_ring_levels` check the rules their ring code relies on and refuse any
///          other sign; `ring_translate` and `ring_project` have the same rules as a precondition.
using charge_sign = std::function<bool(QNum const&)>;

namespace detail
{

inline void require(bool ok, char const* what)
{
  if (!ok) throw std::invalid_argument(what);
}

} // namespace detail

/// \brief The site tensor T : (l, d) <- (u, r).
/// \details Pass the storage policy through to each contraction and trace. Their default output
///          policy would select serial packed blocks even for a parallel input.
///          The tensor has the library's default category, `BosonicAbelian`: the library refuses every
///          other symmetry when the tensor is built, so the engine does not check it again.
template <uni20::Real R, class Storage = uni20::PackedSparseBlockStorage<>>
using site_tensor = uni20::BlockTensor<R, uni20::Codomain<uni20::BlockSpace, uni20::BlockSpace>,
                                       uni20::Domain<uni20::BlockSpace, uni20::BlockSpace>, Storage>;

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
// a site tensor and its scale
// ---------------------------------------------------------------------------------------------

/// \brief A site tensor and the logarithmic factor removed from each vertex.
template <uni20::Real R, class Storage = uni20::PackedSparseBlockStorage<>> struct scaled_vertex
{
    site_tensor<R, Storage> tensor;
    R log_prefactor;
};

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
/// \brief The Gram of the fused right pair, theta : (r1', r2') <- (r1, r2).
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
///          listed sector and nothing else, whatever `allowed` says.  Only a positive
///          `relative_cutoff` lowers a count below the number of states in its sector.  A key is a
///          charge of the tensor's symmetry; a cut refuses a table with any other key.  Otherwise `kind` chooses
///          among the sectors whose charge `allowed` admits, every sector when `allowed` is empty,
///          targeting `total` states. The global rule resolves ties with `clusters` and looks for a wide
///          gap near `total` within `gap_window`, as linalg::ClusterPolicy does.
///
///          `conjugate_pairs` is the rule of cytnx_rg's XY driver.  A unit is one eigenvalue of a
///          self-dual charge (cost 1) or the k-th eigenvalues of q and its dual together (cost 2,
///          ranked by the smaller of the two).  Of q and its dual, the earlier in the library's order
///          of charges stands for the pair.  Units are ranked in descending order, ties by (q, k) with
///          q in the library's order;
///          consecutive units within `tie` of each other in relative size form a cluster; whole
///          clusters are taken while they fit in `total`, and the first one that does not fit
///          ends the cut.  The kept bond may therefore hold fewer than `total` states.
struct cut_rule
{
    cut_kind kind = cut_kind::global;
    idx total = 0;                          ///< Target bond dimension; 0 leaves it unbounded.
    charge_test allowed = {};               ///< When set, `kind` skips every sector whose charge it rejects.
    std::map<QNum, idx> sector_counts = {}; ///< Explicit D_q, taken whatever `allowed` says.
    double tie = 1e-9;                      ///< Relative width of a cluster of equal units.
    gram_cut method = gram_cut::svd;
    linalg::ClusterMode clusters = linalg::ClusterMode::Keep;
    double gap_window = 0.0;      ///< Fraction of `total` the global rule may move the cut to a wide gap.
    double relative_cutoff = 0.0; ///< Drop eigenvalues below this fraction of the largest.
    std::optional<index_type> update_piece_size = {}; ///< Maximum states of the new bond in one update contraction.
};

/// \brief A base rule and, optionally, explicit D_q for the leading moves.
/// \details Move 2 r is the y step of round r and move 2 r + 1 its x step.  The keys of a move are
///          charges of the tensor's symmetry, as those of `cut_rule::sector_counts`.
struct cut_schedule
{
    cut_rule rule = {};
    std::vector<std::map<QNum, idx>> moves = {};

    [[nodiscard]] cut_rule at(std::size_t move) const
    {
      cut_rule out = rule;
      if (move < moves.size()) out.sector_counts = moves[move];
      return out;
    }
};

/// \brief What one cut kept and dropped.
/// \details The tables are keyed by charge and iterate in the library's order of charges.
template <uni20::Real R> struct cut_record
{
    std::map<QNum, std::vector<R>> spectrum = {}; ///< Computed Gram eigenvalues per charge, descending.
    std::map<QNum, idx> kept = {};                ///< D_q of the new bond.
    R trace = R(0);                               ///< Sum of all Gram eigenvalues.
    R discarded = R(0);                           ///< Dropped eigenvalue sum over the trace.
    /// \brief Largest relative mismatch between the k-th values of q and of its dual, over the k that both keep.
    R conjugate_asymmetry = R(0);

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

/// \brief Refuse a table of sector counts with a key that is not a charge of the given symmetry.
/// \details The order of QNum has charges of one symmetry as its precondition, so the keys a caller
///          passes are checked here before any of them is looked up or compared.
/// \throws std::invalid_argument If a key is not initialized or belongs to another symmetry.
inline void require_charges_of(uni20::symmetry::Symmetry const& symmetry, std::map<QNum, idx> const& counts)
{
  for (auto const& [q, count] : counts)
    require(q.valid() && q.symmetry() == symmetry, "cut: a sector count is keyed by a charge of another symmetry");
}

/// \brief Refuse a vertex log prefactor that a flow of the tensor `t` cannot add to its own numbers.
/// \details An exact number, such as `mpreal(0)`, has no precision of its own and goes with every tensor.
/// \throws std::invalid_argument If the prefactor is not finite or has another precision than the tensor.
template <uni20::Real R, class Storage>
void require_prefactor_of(site_tensor<R, Storage> const& t, R const& log_prefactor)
{
  require(uni20::isfinite(log_prefactor), "flow: a finite vertex log prefactor is required");
  auto const p = uni20::precision_of(log_prefactor);
  require(p.is_exact() || p == precision_of(t), "flow: the vertex log prefactor and the tensor differ in precision");
}

/// \brief D_q chosen by a rule from per-charge spectra in descending order.
/// \pre Every key of `spectrum` and of `rule.sector_counts` is a charge of one symmetry
///      (require_charges_of).
template <uni20::Real R>
[[nodiscard]] std::map<QNum, idx> counts_for(std::map<QNum, std::vector<R>> const& spectrum, cut_rule const& rule)
{
  R largest = R(0);
  for (auto const& [q, values] : spectrum)
    if (!values.empty()) largest = std::max(largest, values.front());
  if (!(largest > R(0))) return {};
  auto const p = uni20::precision_of(largest);
  R const floor = largest * real<R>(uni20::assume_exact(rule.relative_cutoff), p);
  auto above_floor = [&](QNum const& q) {
    auto const found = spectrum.find(q);
    if (found == spectrum.end()) return idx{0};
    idx count = 0;
    for (auto const& value : found->second)
      if (value > floor) ++count;
    return count;
  };
  auto usable = [&](QNum const& q) {
    if (rule.allowed && !rule.allowed(q)) return idx{0};
    return above_floor(q);
  };

  std::map<QNum, idx> counts;
  if (!rule.sector_counts.empty())
  {
    // Without a cutoff the counts are taken as written. An eigensolver can give a state of zero weight a small
    // negative value, and the sign of that rounding error must not decide whether the state is kept.
    for (auto const& [q, wanted] : rule.sector_counts)
    {
      auto const found = spectrum.find(q);
      if (found == spectrum.end()) continue;
      idx const available = rule.relative_cutoff > 0 ? above_floor(q) : found->second.size();
      if (auto const count = std::min(wanted, available); count > 0) counts[q] = count;
    }
    return counts;
  }

  // One unit is a set of states taken together: one state, or the k-th states of q and its dual.
  struct unit
  {
      R key;
      QNum q;
      idx k;
      idx cost;
  };
  std::vector<unit> units;
  bool const pairs = rule.kind == cut_kind::conjugate_pairs;
  for (auto const& [q, values] : spectrum)
  {
    QNum const partner = uni20::symmetry::dual(q);
    // Of a charge and its dual, the earlier in the library's order stands for the pair.
    if (pairs && q != std::min(q, partner)) continue;
    bool const paired = pairs && q != partner;
    idx const limit = paired ? std::min(usable(q), usable(partner)) : usable(q);
    for (idx k = 0; k < limit; ++k)
    {
      R const key = paired ? std::min(values[k], spectrum.at(partner)[k]) : values[k];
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
        linalg::ClusterPolicy<R>{.mode = rule.clusters, .gap_window = rule.gap_window});
    for (idx i = 0; i < count; ++i)
      ++counts[units[i].q];
    return counts;
  }

  // A tie narrower than the rounding of the element type cannot be told from one.
  R const tie = std::max(real<R>(uni20::assume_exact(rule.tie), p), R(8) * uni20::numeric_limits<R>::epsilon(p));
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
      if (units[i].cost == 2) ++counts[uni20::symmetry::dual(units[i].q)];
    }
    first = last;
  }
  return counts;
}

/// \brief From the spectrum and trace of a record: the D_q, the discarded weight, the q / dual mismatch.
/// \pre As counts_for.
/// \throws std::invalid_argument If the rule keeps no state.
template <uni20::Real R> void tally(cut_record<R>& record, cut_rule const& rule, R omitted = R(0))
{
  record.kept = counts_for(record.spectrum, rule);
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
    QNum const conjugate = uni20::symmetry::dual(q);
    // Each pair once, from the charge that stands for it; a charge that is its own dual has no partner.
    if (q == conjugate || q != std::min(q, conjugate)) continue;
    auto const partner = record.kept.find(conjugate);
    if (partner == record.kept.end()) continue;
    auto const& values = record.spectrum.at(q);
    auto const& partner_values = record.spectrum.at(conjugate);
    for (idx k = 0; k < std::min(count, partner->second); ++k)
    {
      R const larger = std::max(values[k], partner_values[k]);
      R const smaller = std::min(values[k], partner_values[k]);
      if (larger > R(0)) record.conjugate_asymmetry = std::max(record.conjugate_asymmetry, (larger - smaller) / larger);
    }
  }
}

/// \brief Apply a cut rule to a charge-labelled spectrum sorted in descending order.
/// \pre As counts_for.
/// \throws std::invalid_argument If the rule keeps no state.
template <uni20::Real R, class State>
[[nodiscard]] auto choose(std::span<State const> spectrum, cut_rule const& rule, cut_record<R>& record,
                          R State::*value, std::optional<R> full_trace = {})
{
  for (auto const& state : spectrum)
  {
    record.spectrum[state.id.sector].push_back(state.*value);
    record.trace += state.*value;
  }
  R omitted = R(0);
  if (full_trace)
  {
    omitted = std::max(R(0), *full_trace - record.trace);
    record.trace = *full_trace;
  }
  tally(record, rule, omitted);
  std::vector<decltype(State::id)> ids;
  std::map<QNum, idx> seen;
  for (auto const& state : spectrum)
  {
    QNum const& q = state.id.sector;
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
// By default the two halves (W† Td) and (Tu W) compose over (l1, s, r2).
// Cutting k1 instead requires the order W† (Td (Tu W)) so that neither half
// is computed for the whole bond.
/// \brief Two stacked site tensors with their doubled horizontal bonds closed by an isometry.
/// \details With `piece_size`, keep the new right bond in both intermediates so that each
///          contraction works on at most that many states of one charge at a time.
template <uni20::Real R, class Storage, class Isometry>
[[nodiscard]] site_tensor<R, Storage> apply_isometry(site_tensor<R, Storage> const& upper,
                                                     site_tensor<R, Storage> const& lower, Isometry const& w,
                                                     std::optional<index_type> piece_size = {})
{
  hotrg_profile::scope const timer(hotrg_profile::phase::update);
  uni20::BorrowedBlockTensorView auto const w_adjoint = uni20::adjoint(w);
  if (piece_size)
  {
    using uni20::MorphismSide;
    using uni20::repartition;

    // Put the two contracted legs last in x and first in the lower tensor. Each block pair
    // then gives one wide matrix product over (r̄2,s̄) per piece, with (ū,l1,k1) as rows.
    auto const s_bent = repartition<MorphismSide::Codomain, BoundaryEnd::Right>(upper);
    auto const top = owned(repartition<MorphismSide::Domain, BoundaryEnd::Left>(s_bent),
                           detail::precision_of(upper)); // (ū,l1) <- (r1,s̄)
    auto const bottom = owned(repartition<MorphismSide::Domain, BoundaryEnd::Left, 2>(lower),
                              detail::precision_of(lower)); // (r̄2,s̄,l2,d) <- ()
    return uni20::contract_in_pieces(w, *piece_size, [&](auto const& piece) {
      auto const right = owned(repartition<MorphismSide::Codomain, BoundaryEnd::Right>(piece),
                               detail::precision_of(piece));                              // (r1) <- (k1,r̄2)
      auto const x = uni20::contract_adjacent<1, BoundaryEnd::Left, Storage>(top, right); // (ū,l1) <- (k1,r̄2,s̄)
      auto const y = uni20::contract_adjacent<2, Storage>(x, bottom);                     // (ū,l1,l2,d) <- (k1)
      auto const open = repartition<MorphismSide::Codomain, BoundaryEnd::Left>(y);        // (l1,l2,d) <- (u,k1)
      return uni20::contract_adjacent<2, Storage>(w_adjoint, open);                       // (k2,d) <- (u,k1)
    });
  }

  // upper consumes r1 from W: (l1,s,r2) <- (u,k1).
  auto const upper_projected = uni20::contract_adjacent<1, Storage>(upper, w);
  // lower consumes l2 from the adjoint: (k2,d) <- (l1,s,r2).
  auto const lower_projected = uni20::contract_adjacent<1, Storage>(w_adjoint, lower);
  return uni20::contract<Storage>(lower_projected, upper_projected); // (k2,d) <- (u,k1)
}

namespace detail
{
// A selected spectrum omits the tail. Read the trace directly in the original grouped basis.
template <uni20::Real R, class Storage> R gram_trace(site_tensor<R, Storage> const& theta)
{
  if constexpr (std::same_as<typename Storage::leaf_storage_policy, uni20::HostStorage>)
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
  else
  {
    auto const p = precision_of(theta);
    auto const right_closed = uni20::trace<uni20::BoundaryEnd::Right, Storage>(theta, p);
    auto const scalar = observe_trace(uni20::trace<uni20::BoundaryEnd::Right, Storage>(right_closed, p));
    auto const block = scalar.find_block(uni20::BlockKey<0>{});
    if (!block) return real<R>(0, p);
    return (*block)[];
  }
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
  // A charge filter changes the global boundary and a gap window compares all later gaps, so take the full
  // spectrum in both cases.
  if (rule.kind == cut_kind::global && (rule.allowed || rule.gap_window > 0) &&
      rule.clusters != linalg::ClusterMode::Split)
    return {};
  // A tie extending past the budget must cause the entire last cluster to be dropped.
  return rule.total + (rule.kind == cut_kind::conjugate_pairs ? 1 : 0);
}

} // namespace detail

/// \brief A real element type that uni20::block_svd and uni20::block_eigh factor in a host site tensor.
template <class R>
concept cut_scalar = uni20::Real<R> && requires(site_tensor<R> const& theta) {
  uni20::block_svd(theta);
  uni20::block_eigh(theta);
};

namespace detail
{

/// \brief The isometry of a cut of the Gram `theta`, and in `record` what the cut kept and dropped.
/// \throws std::invalid_argument If a key of `rule.sector_counts` is not a charge of the Gram's symmetry, or if
///         the rule keeps no state.
template <cut_scalar R, class Storage>
[[nodiscard]] auto cut_isometry(site_tensor<R, Storage> const& theta, cut_rule const& rule, cut_record<R>& record)
{
  require_charges_of(theta.symmetry(), rule.sector_counts);
  using hotrg_profile::phase;
  using hotrg_profile::timed;
  if (rule.method != gram_cut::svd)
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
      auto const ids = choose(states, rule, record, &BlockEighState<R>::eigenvalue, trace);
      return make_eigh_selection(states, ids);
    });
    return timed(phase::cut_materialization,
                 [&] { return materialize_eigh(decomposition, selection, {.bond_label = "x"}).eigenvectors; });
  }
  auto const decomposition = timed(phase::cut_factorization, [&] { return block_svd(theta); });
  auto const states = decomposition.spectrum();
  auto const selection = timed(phase::cut_selection, [&] {
    auto const ids = choose(states, rule, record, &BlockSvdState<R>::singular_value);
    return make_svd_selection(states, ids);
  });
  return timed(phase::cut_materialization,
               [&] { return materialize_svd(decomposition, selection, {.bond_label = "x"}).left_singular_vectors; });
}
} // namespace detail

/// \brief The axis of a half step.
enum class axis
{
  y,
  x
};

/// \brief The isometry W : (r1, r2) <- (k) of a cut, the tensor detail::cut_isometry returns.
template <uni20::Real R, class Storage = uni20::PackedSparseBlockStorage<>>
  requires cut_scalar<R>
using isometry_tensor = decltype(detail::cut_isometry(std::declval<site_tensor<R, Storage> const&>(),
                                                      std::declval<cut_rule const&>(), std::declval<cut_record<R>&>()));

/// \brief One half step: the coarse tensor, the isometry that made it and what the cut kept.
/// \details A y step returns `apply_isometry(t, t, isometry, rule.update_piece_size)`. An x step
///          exchanges the axes before the y step and exchanges them back on the result tensor.
///          The isometry stays in the y frame. Only `flow` normalizes the tensor before showing
///          it to the step observer.
template <uni20::Real R, class Storage = uni20::PackedSparseBlockStorage<>>
  requires cut_scalar<R>
struct step_result
{
    site_tensor<R, Storage> tensor;
    isometry_tensor<R, Storage> isometry; ///< W : (r1, r2) <- (k), for step_x with the axes exchanged.
    cut_record<R> cut;
    std::optional<index_type> update_piece_size = {};
};

/// \brief Contract two copies of T along y and truncate the doubled horizontal bond.
/// \details One cut rule selects the leading left singular vectors or Gram eigenvectors in each charge.
///          The result holds them as the isometry W : (r1, r2) <- (k) of the update network
///          (apply_isometry).
/// \throws std::invalid_argument If a key of `rule.sector_counts` is not a charge of the tensor's symmetry,
///         if the rule keeps no state or if the update piece size is not positive.
template <uni20::Real R, class Storage>
  requires cut_scalar<R>
[[nodiscard]] step_result<R, Storage> step_y(site_tensor<R, Storage> const& t, cut_rule const& rule)
{
  auto const theta = gram_y(t);
  cut_record<R> record;
  auto w = detail::cut_isometry(theta, rule, record);
  auto coarse = apply_isometry(t, t, w, rule.update_piece_size);
  return {std::move(coarse), std::move(w), std::move(record), rule.update_piece_size};
}

/// \brief The step along x: the step along y of the tensor with its axes exchanged.
/// \details The coarse tensor is exchanged back.  The isometry is not: it is that of the step along y, and
///          applies to tensors with their axes exchanged.
/// \throws std::invalid_argument As step_y.
template <uni20::Real R, class Storage>
  requires cut_scalar<R>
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
/// \brief Divide a tensor by a norm.
/// \details By the reciprocal, and in two factors where the reciprocal of the norm is not representable.
/// \pre `norm` is positive and finite.
template <uni20::Real R, class Storage> void divide(site_tensor<R, Storage>& t, R const& norm)
{
  R factor = R(1) / norm;
  if (!uni20::isfinite(factor))
  {
    // A subnormal norm can have an unrepresentable reciprocal.
    R const root = uni20::math::sqrt(norm);
    uni20::scale(t, R(1) / root);
    factor = root / norm;
  }
  uni20::scale(t, factor);
}

/// \brief Divide a tensor by its Frobenius norm and return that norm.
/// \throws std::invalid_argument If the norm is not positive and finite; the tensor is then unchanged.
template <uni20::Real R, class Storage> [[nodiscard]] R normalize(site_tensor<R, Storage>& t)
{
  hotrg_profile::scope const timer(hotrg_profile::phase::normalization);
  R const norm = uni20::norm_host(t);
  require(norm > R(0) && uni20::isfinite(norm), "flow: each tensor must have a positive finite Frobenius norm");
  divide(t, norm);
  return norm;
}

/// \brief What a flow keeps of a half step.
template <uni20::Real R, class Storage> struct half_step_result
{
    site_tensor<R, Storage> tensor; ///< The coarse tensor, normalized.
    R log_norm;                     ///< The logarithm of the norm it was divided by.
    cut_record<R> cut;
};

/// \brief One half step of a flow: step, normalize, and call the step observer if there is one.
/// \details The isometry is released when `on_step` has returned.  Without a step observer it is released as
///          soon as the step along y has used it, before the coarse tensor is exchanged back or normalized.
/// \throws std::invalid_argument As step_y, or if the coarse tensor has no positive finite norm.
template <uni20::Real R, class Storage, class StepObserver>
  requires cut_scalar<R>
[[nodiscard]] half_step_result<R, Storage> half_step(site_tensor<R, Storage> const& t, axis along, cut_rule const& rule,
                                                     StepObserver& on_step)
{
  using uni20::math::log;
  if constexpr (!std::same_as<StepObserver, std::nullptr_t>)
  {
    auto step = along == axis::y ? step_y(t, rule) : step_x(t, rule);
    R const norm = normalize(step.tensor);
    on_step(along, std::as_const(step), norm);
    return {std::move(step.tensor), log(norm), std::move(step.cut)};
  }
  else
  {
    // step_x would hold the isometry while it exchanges the coarse tensor back.
    auto without_isometry = [&rule](site_tensor<R, Storage> const& input) {
      auto step = step_y(input, rule);
      return half_step_result<R, Storage>{std::move(step.tensor), R(0), std::move(step.cut)};
    };
    auto result = along == axis::y ? without_isometry(t) : without_isometry(exchange_axes(t));
    if (along == axis::x) result.tensor = exchange_axes(result.tensor);
    result.log_norm = log(normalize(result.tensor));
    return result;
  }
}
} // namespace detail

/// \brief Coarse-grain the tensor in place and report physical log Z per original site.
/// \details Normalize by the Frobenius norm initially and after each half step. The observer
///          receives the record and the normalized coarse tensor after every round.  The arguments
///          and the norm of the input tensor are checked before the tensor is touched: a call
///          refused for them leaves it as it was.  A throw from a round, its step observer included,
///          leaves the tensor normalized, as it stood after the last completed round, or as the
///          normalized input if no round was completed.  The observer is called when its round is
///          complete.
///
///          The step observer `on_step(along, step, norm)` receives each half step after its
///          normalization, for y, then for x, both before the observer of the round.  `step` is a
///          `step_result<R, Storage> const&`: the normalized coarse tensor, the isometry, for x with
///          the axes exchanged (step_x), and what the cut kept.  `norm` is the Frobenius norm the
///          coarse tensor was divided by.  The isometry is released when `on_step` returns, so those
///          of the two half steps of a round are never alive together; without a step observer it is
///          released before the coarse tensor is normalized.  The numbers of the flow do not depend on
///          whether there is a step observer.  The seconds of a round include the time spent in
///          `on_step` and not the time spent in `observe`.
/// \throws std::invalid_argument If `rounds` is negative, `log_prefactor` is not finite or has another
///         precision than the tensor, a key of `schedule.rule.sector_counts` or of an entry of
///         `schedule.moves` is not a charge of the tensor's symmetry, a tensor has no positive finite
///         norm, or a cut keeps no state.
/// \param log_prefactor Logarithmic factor removed from one original site, the log_prefactor of its scaled_vertex.
template <uni20::Real R, class Storage, class Observer = std::nullptr_t, class StepObserver = std::nullptr_t>
  requires cut_scalar<R>
[[nodiscard]] flow_record<R> flow(site_tensor<R, Storage>& t, R const& log_prefactor, cut_schedule const& schedule,
                                  int rounds, Observer observe = nullptr, StepObserver on_step = nullptr)
{
  using uni20::math::log;
  detail::require(rounds >= 0, "flow: a nonnegative number of rounds is required");
  detail::require_prefactor_of(t, log_prefactor);
  detail::require_charges_of(t.symmetry(), schedule.rule.sector_counts);
  for (auto const& move : schedule.moves)
    detail::require_charges_of(t.symmetry(), move);
  flow_record<R> record;
  record.initial_log_scale = log_prefactor + log(detail::normalize(t));
  record.unit_lnz = record.initial_log_scale + log(torus_trace(t));
  R sum = record.initial_log_scale, weight = R(1);
  for (int round = 0; round < rounds; ++round)
  {
    auto const start = std::chrono::steady_clock::now();
    auto const move = 2 * static_cast<std::size_t>(round);
    auto along_y = detail::half_step(t, axis::y, schedule.at(move), on_step);
    auto along_x = detail::half_step(along_y.tensor, axis::x, schedule.at(move + 1), on_step);
    t = std::move(along_x.tensor);

    record.log2_width.push_back(round + 1);
    record.log_norm_y.push_back(along_y.log_norm);
    record.log_norm_x.push_back(along_x.log_norm);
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
// With a twist the bond carries a sign per charge where it closes (`charge_sign`).  The sign (-1)^q of
// a U(1) charge, or (-1)^k of a Z(N) charge at even N, is the rotation by pi: the pi-twisted boundary
// condition.
// Each sector is diagonalized whole, so every level comes with its multiplicity.  This is the
// least accurate of the rings: a sector holds only the D_q states of the bond, a level is
// exp(-2 pi X), so that levels near X = 1 and above need a large bond, and a circumference is
// reached with one more round than on two tensors.  `block_ring_levels` reads exp(-2 pi X / m).
/// \brief The levels of the ring of one tensor.
/// \details The table is keyed by the charge of the sector and iterates in the library's order of charges.
template <uni20::Real R> struct ring_result
{
    std::map<QNum, std::vector<R>> eigenvalues = {}; ///< Real parts per charge, descending.
    R imaginary = R(0);                              ///< Largest |Im| over the largest |Re|.
};

namespace detail
{

/// \brief Refuse a ring charge that is not a charge of the given symmetry.
/// \details The order and the sum of QNum have charges of one symmetry as their precondition, so a charge a
///          caller passes is checked here before it is compared, looked up, added or shown to a sign.
/// \throws std::invalid_argument With "ring: the charge belongs to another symmetry" if the charge is not
///         initialized or belongs to another symmetry.
inline void require_ring_charge(uni20::symmetry::Symmetry const& symmetry, QNum const& charge)
{
  require(charge.valid() && charge.symmetry() == symmetry, "ring: the charge belongs to another symmetry");
}

/// \brief For every sector of a space, in the space's own order, whether a sign flips its charge.
/// \pre `flips` is not empty.
[[nodiscard]] inline std::vector<bool> flipped_sectors(uni20::BlockSpace const& space, charge_sign const& flips)
{
  std::vector<bool> flipped;
  flipped.reserve(space.size());
  for (auto const& sector : space.sectors())
    flipped.push_back(flips(sector.q));
  return flipped;
}

/// \brief Rules 1 and 2 of a twist: the sign is a symmetry of the tensor T : (l, d) <- (u, r).
/// \details Rule 1: the neutral charge is not flipped.  Rule 2: on every stored block the signs obey
///          s(l) s(d) = s(u) s(r).  A sign that multiplies as the charges add obeys both.
/// \pre `flips` is not empty.
/// \throws std::invalid_argument With `what` if the sign breaks a rule.
template <class Site> void require_sign_symmetry(Site const& t, charge_sign const& flips, char const* what)
{
  require(!flips(QNum::identity(t.symmetry())), what);
  auto const left = flipped_sectors(t.codomain().template space<0>(), flips);
  auto const down = flipped_sectors(t.codomain().template space<1>(), flips);
  auto const up = flipped_sectors(t.domain().template space<0>(), flips);
  auto const right = flipped_sectors(t.domain().template space<1>(), flips);
  for (auto const& key : t.stored_keys())
    require((left[key.coordinate(0)] != down[key.coordinate(1)]) == (up[key.coordinate(2)] != right[key.coordinate(3)]),
            what);
}

/// \brief Rule 3 of a twist: on a ring of `blocks` tensors read in the sector of `charge`, every choice of
///        `blocks` vertical charges that add up to `charge` has the product of signs s(charge).
/// \details This is the statement that the translation S of the ring (ring_translate) has S^m = s(charge) on
///          the whole sector, which the zero-momentum projector uses.  A sector that no choice reaches is
///          empty, and passes.
/// \pre `flips` is not empty, and `charge` is a charge of the symmetry of `vertical` (require_ring_charge).
/// \throws std::invalid_argument With `what` if two choices differ in sign, or their sign is not s(charge).
inline void require_sector_sign(uni20::BlockSpace const& vertical, int blocks, QNum const& charge,
                                charge_sign const& flips, char const* what)
{
  // For every charge reachable as a sum of `blocks` vertical charges: bit 0 if some choice has sign +1,
  // bit 1 if some choice has sign -1.
  std::map<QNum, unsigned> reached{{QNum::identity(vertical.symmetry()), 1u}};
  for (int k = 0; k < blocks; ++k)
  {
    std::map<QNum, unsigned> next;
    for (auto const& [sum, signs] : reached)
      for (auto const& sector : vertical.sectors())
        next[sum + sector.q] |= flips(sector.q) ? ((signs & 1u) << 1) | ((signs & 2u) >> 1) : signs;
    reached = std::move(next);
  }
  auto const found = reached.find(charge);
  require(found == reached.end() || found->second == (flips(charge) ? 2u : 1u), what);
}

/// \brief A copy of the tensor with a sign on its left face: -1 on every block whose left charge the sign flips.
/// \pre `flips` is not empty.  Nothing is checked here; the callers check that it is a symmetry of the tensor.
template <uni20::Real R, class Storage>
[[nodiscard]] site_tensor<R, Storage> with_sign_on_left(site_tensor<R, Storage> const& t, charge_sign const& flips)
{
  auto out = owned(t, precision_of(t));
  auto const flipped = flipped_sectors(out.codomain().template space<0>(), flips);
  R const minus_one = real<R>(-1, precision_of(t));
  for (auto const& key : out.stored_keys())
  {
    if (!flipped[key.coordinate(0)]) continue;
    auto block = out.block(key);
    uni20::transform_inplace(block, uni20::linalg::scale{minus_one});
  }
  return out;
}

} // namespace detail

/// \brief The tensor with a sign on its left face: -1 on every block whose left charge `flips` is true at.
/// \details A ring closed through this face carries the sign on the closing bond.  With the sign (-1)^q of a
///          U(1) charge, or (-1)^k of a Z(N) charge at even N, that is the rotation by pi: the pi-twisted
///          boundary condition.  An empty sign flips nothing, and the result is a copy of the tensor.  Any
///          other sign must be a symmetry of the tensor T : (l, d) <- (u, r): it does not flip the neutral
///          charge (rule 1), and on every stored block it obeys s(l) s(d) = s(u) s(r) (rule 2).  A sign that
///          multiplies as the charges add obeys both.
/// \throws std::invalid_argument With "twisted: the sign must multiply as the charges add", if the sign
///         breaks rule 1 or rule 2.
template <uni20::Real R, class Storage>
[[nodiscard]] site_tensor<R, Storage> twisted(site_tensor<R, Storage> const& t, charge_sign const& flips)
{
  if (!flips) return owned(t, detail::precision_of(t));
  detail::require_sign_symmetry(t, flips, "twisted: the sign must multiply as the charges add");
  return detail::with_sign_on_left(t, flips);
}

/// \brief Trace the horizontal legs and transfer only the reduced strip for host LAPACK.
/// \details With a twist the closing bond carries the sign: the ring of `twisted(t, twist)`.  The sign obeys
///          the two rules of `twisted`; on one tensor they are all a twist needs.  An empty sign is the
///          periodic ring.
/// \throws std::invalid_argument If the two vertical or the two horizontal faces differ, or, with
///         "ring_levels: the sign must multiply as the charges add", if the twist breaks rule 1 or rule 2 of
///         `twisted`.
template <uni20::Real R, class Storage>
[[nodiscard]] ring_result<R> ring_levels(site_tensor<R, Storage> const& t, charge_sign const& twist = {})
{
  hotrg_profile::scope const timer(hotrg_profile::phase::ring_one);
  using uni20::math::abs;
  auto const& vertical = t.domain().template space<0>();
  detail::require(vertical == t.codomain().template space<1>(), "ring_levels: the two vertical faces differ");
  detail::require(t.domain().template space<1>() == t.codomain().template space<0>(),
                  "ring_levels: the two horizontal faces differ");
  if (twist) detail::require_sign_symmetry(t, twist, "ring_levels: the sign must multiply as the charges add");
  auto const strip =
      detail::observe_trace(twist ? detail::strip(detail::with_sign_on_left(t, twist)) : detail::strip(t));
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
    auto& levels = result.eigenvalues[vertical[sector].q];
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
/// \throws std::invalid_argument With "ring: the charge belongs to another symmetry" if `charge` is not a
///         charge of the tensor's symmetry.
template <class State, class Site>
[[nodiscard]] State make_state(Site const& t, typename State::domain_type domain, QNum const& charge)
{
  auto const& symmetry = t.symmetry();
  require_ring_charge(symmetry, charge);
  uni20::QNumSpace const sector(charge, "ring charge");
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

/// \brief The ring of two tensors applied to a state, the second tensor closing the ring.
/// \details out[u1, u2] = sum T[b,d1 ; u1,a] Tc[a,d2 ; u2,b] v[d1, d2], with T = `t` and Tc = `closing`.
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

/// \brief The ring of three tensors applied to a state, the third tensor closing the ring.
/// \details out[u1, u2, u3] = sum T[b,d1 ; u1,a] T[e,d2 ; u2,b] Tc[a,d3 ; u3,e] v[d1, d2, d3], with T = `t` and
///          Tc = `closing`.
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
/// \details s is 1, and with a twist the sign of the charge of x1: the leg that moves across the closing
///          bond takes the bond's sign.  S commutes with the ring applied by ring_apply, and S^m is 1, or
///          with a twist the sign of the total charge of the state.  `out` and `v` must be different states.
///          An empty sign is the periodic ring.
/// \pre The twist is empty, or it obeys the three rules of `block_ring_levels` for the tensor of the ring
///      and the total charge of the state.  Nothing is checked here: a state does not carry its tensor.
template <class State> void ring_translate(State& out, State const& v, charge_sign const& twist)
{
  if constexpr (State::domain_type::size() == 2)
    uni20::copy(out, uni20::permute<0, 2, 1>(v));
  else
    uni20::copy(out, uni20::permute<0, 3, 1, 2>(v));
  if (!twist) return;
  using R = typename State::value_type;
  auto const flipped = detail::flipped_sectors(out.domain().template space<0>(), twist);
  R const minus_one = detail::real<R>(-1, detail::precision_of(out));
  for (auto const& key : out.stored_keys())
  {
    if (!flipped[key.coordinate(0)]) continue;
    auto block = out.block(key);
    uni20::transform_inplace(block, uni20::linalg::scale{minus_one});
  }
}

/// \brief The part of a ring state with zero ring momentum: P_0 v = (1/m) sum_j S^j v.
/// \details A projector where S^m = 1: in every periodic sector, and with a twist in the sectors whose
///          charge the sign does not flip.  `out` and `v` must be different states.
/// \pre As `ring_translate`, and the sign does not flip the total charge of the state.  Nothing is checked
///      here.
template <class State> void ring_project(State& out, State const& v, charge_sign const& twist)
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
  uni20::scale(out, detail::real<R>(1, p) / detail::real<R>(m, p));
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
///          S^m is 1, or with a twist the sign of the sector's charge, and every level whose S
///          eigenvalue is not real is an exactly degenerate pair: on a ring of two every level of a
///          sector whose charge the twist flips (for the twist by pi, the sectors of odd charge), and on a
///          ring of three every level of nonzero ring momentum.  The solver starts from one vector and
///          returns such a pair once or twice, as rounding decides, so with ring_momentum::any only
///          the leading level of a sector is reliable.  With ring_momentum::zero the iteration stays
///          in the sector S = 1, where the levels the level spectroscopy reads are, and returns each
///          of its levels once.  That sector exists where S^m = 1: not where the twist flips the
///          charge of the sector.
template <uni20::Real R> struct ring_spectrum
{
    std::vector<R> eigenvalues = {}; ///< Real parts, in descending order of modulus.
    /// \brief Ritz bounds divided by the largest modulus, in eigenvalue order.
    ///        Empty entries indicate dense levels or a nonzero bound with zero scale.
    std::vector<std::optional<R>> residuals = {};
    std::vector<bool> converged = {}; ///< Solver decision for each level. Dense levels always pass.
    R imaginary = R(0);               ///< Largest |Im| among them over the largest modulus.
    idx dimension = 0;                ///< Dimension of the charge sector.
    idx applications = 0;             ///< Ring applications spent.

    /// \brief Whether the sector returned at least one level and every returned level passed.
    [[nodiscard]] bool all_converged() const
    {
      return !converged.empty() && std::ranges::all_of(converged, [](bool passed) { return passed; });
    }

    /// \brief Largest relative bound, optionally including a maximum from earlier sectors.
    ///        An unavailable bound in any sector leaves the maximum empty.
    [[nodiscard]] std::optional<R> max_residual(std::optional<R> largest = R(0)) const
    {
      for (auto const& residual : residuals)
      {
        if (!largest || !residual) return std::nullopt;
        *largest = std::max(*largest, *residual);
      }
      return largest;
    }
};

namespace detail
{
template <uni20::Real R> std::optional<R> relative_ring_residual(R bound, R largest_modulus)
{
  if (bound == R(0)) return R(0);
  if (largest_modulus == R(0)) return std::nullopt;
  return bound / largest_modulus;
}
} // namespace detail

/// \brief The leading eigenvalues of the ring of two or three tensors in one charge sector.
/// \details The transfer matrix of a periodic strip `blocks` coarse tensors wide, applied to a
///          block-tensor state through block contractions and diagonalized by Uni20's restarted
///          real Arnoldi solver from a fixed starting vector.  `charge` names the sector: the total
///          charge of the vertical legs.  With a twist the ring closes with the sign on its last bond,
///          and an empty sign is the periodic ring.  A twist obeys three rules, the first two as for
///          `twisted`: it does not flip the neutral charge (rule 1); on every stored block of
///          T : (l, d) <- (u, r) it obeys s(l) s(d) = s(u) s(r) (rule 2); and every choice of `blocks`
///          vertical charges that add up to `charge` has the product of signs s(charge) (rule 3), so
///          that the translation S of the ring has S^m = s(charge) on the whole sector.
///          `options.momentum` selects every level or the levels of zero ring momentum; a sector without
///          such levels returns none.
/// \throws std::invalid_argument If `blocks` is not 2 or 3, opposite faces differ, or
///         `options.max_applications` is not positive; with "ring: the charge belongs to another
///         symmetry" if `charge` is not a charge of the tensor's symmetry; with
///         "block_ring_levels: the sign must multiply as the charges add" if the twist breaks one of the
///         three rules; or if zero ring momentum is asked in a sector whose charge the twist flips.
template <uni20::Real R, class Storage>
  requires uni20::LapackReal<R>
[[nodiscard]] ring_spectrum<R> block_ring_levels(site_tensor<R, Storage> const& t, int blocks, QNum const& charge,
                                                 charge_sign const& twist = {}, ring_options const& options = {})
{
  using uni20::math::abs;
  using uni20::math::sqrt;
  hotrg_profile::scope const timer(hotrg_profile::phase::ring_setup);
  detail::require(blocks == 2 || blocks == 3, "block_ring_levels: rings of two or three tensors only");
  detail::require(t.domain().template space<0>() == t.codomain().template space<1>() &&
                      t.domain().template space<1>() == t.codomain().template space<0>(),
                  "block_ring_levels: opposite faces differ");
  detail::require(options.max_applications > 0, "block_ring_levels: a positive number of applications is required");
  detail::require_ring_charge(t.symmetry(), charge);
  auto const& vertical = t.codomain().template space<1>();
  bool const project = options.momentum == ring_momentum::zero;
  if (twist)
  {
    char const* const not_a_symmetry = "block_ring_levels: the sign must multiply as the charges add";
    detail::require_sign_symmetry(t, twist, not_a_symmetry);
    detail::require_sector_sign(vertical, blocks, charge, twist, not_a_symmetry);
    detail::require(!project || !twist(charge),
                    "block_ring_levels: a sector whose charge the twist flips has no zero-momentum levels");
  }
  auto const p = detail::precision_of(t);
  auto const closing = twist ? detail::with_sign_on_left(t, twist) : owned(t, p);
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
    R const half = detail::real<R>(1, p) / 2;
    uni20::random::Uniform<R> const distribution{.low = half, .high = 3 * half, .converter = converter};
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
    params.tolerance = options.tolerance > 0.0 ? detail::real<R>(uni20::assume_exact(options.tolerance), p)
                                               : sqrt(unit) * sqrt(sqrt(unit));
    params.spectrum = uni20::krylov::SpectrumPart::LargestMagnitude;
    params.compute_eigenvectors = false;
    auto const result = hotrg_profile::timed(hotrg_profile::phase::arnoldi, [&] {
      return uni20::krylov::real_nonsymmetric_arnoldi_restarted_standard<R>(ops, start, params);
    });

    std::vector<std::size_t> order(result.eigenvalues.size());
    for (std::size_t i = 0; i < order.size(); ++i)
      order[i] = i;
    std::sort(order.begin(), order.end(),
              [&](std::size_t a, std::size_t b) { return abs(result.eigenvalues[a]) > abs(result.eigenvalues[b]); });
    out.applications = static_cast<idx>(result.matvec_count);
    if (order.empty()) return out;
    R const top = abs(result.eigenvalues[order.front()]);
    for (std::size_t i : order)
    {
      out.eigenvalues.push_back(result.eigenvalues[i].real());
      out.residuals.push_back(detail::relative_ring_residual(result.residual_bounds[i], top));
      out.converged.push_back(result.converged[i]);
      if (top > R(0)) out.imaginary = std::max(out.imaginary, abs(result.eigenvalues[i].imag()) / top);
    }
    return out;
  };
  if (blocks == 2)
    return run(detail::make_state<ring_state2<R, Storage>>(t, uni20::Domain{vertical, vertical}, charge));
  return run(detail::make_state<ring_state3<R, Storage>>(t, uni20::Domain{vertical, vertical, vertical}, charge));
}

} // namespace uni20::examples::abelian_hotrg
