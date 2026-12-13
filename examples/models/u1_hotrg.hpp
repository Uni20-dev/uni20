// u1_hotrg.hpp -- a 2D HOTRG on U(1) block tensors, for xy_hotrg_example.cpp.
//
// The dense engine of dense_hotrg.hpp with the site tensor replaced by a charge-conserving
// BlockTensor and the cut made per charge sector.  Every contraction, bend and permutation is a
// block-tensor operation, and the cut is uni20::block_svd of the Gram of a fused pair of legs,
// with the states of the new bond chosen by a rule (`cut_rule`): a global bond dimension, the
// same with +q and -q kept together, a largest charge, or explicit D_q per charge.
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
// MPO).  The two vertical faces share one BlockSpace and the two horizontal faces another, so
// stacked copies contract without any change of space.
//
// The engine is the mirror image of dense_hotrg.hpp's: the step along y takes its isometry from
// the Gram of the fused right pair, whose legs are inputs, and closes the left pair with the
// adjoint.  The XY vertex is symmetric under the mirror, so the two engines agree.
//
// `ring_levels` and `block_ring_levels` read transfer-matrix spectra of the coarse tensor per
// charge sector, periodic or with the U(1) rotation by pi on the closing bond.  The rings of two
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
#include <uni20/symmetry/block_tensor_adjoint.hpp>
#include <uni20/symmetry/block_tensor_contract.hpp>
#include <uni20/symmetry/block_tensor_linear.hpp>
#include <uni20/symmetry/block_tensor_permute.hpp>
#include <uni20/symmetry/block_tensor_repartition.hpp>
#include <uni20/symmetry/block_tensor_svd.hpp>
#include <uni20/symmetry/u1.hpp>

#include <algorithm>
#include <array>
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
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace uni20::examples::u1_hotrg
{

using idx = std::size_t;

/// \brief Name of the single U(1) factor of the symmetry.
inline constexpr char const* charge_name = "N";

/// \brief The site tensor T : (l, d) <- (u, r).
template <uni20::Real R, class Leaf = uni20::HostStorage>
using site_tensor = uni20::BlockTensor<R, uni20::Codomain<uni20::BlockSpace, uni20::BlockSpace>,
                                       uni20::Domain<uni20::BlockSpace, uni20::BlockSpace>, uni20::PackedSparseBlockStorage<Leaf>>;

/// \brief Integer charge of one sector label.
[[nodiscard]] inline int charge_of(uni20::symmetry::QNum const& q)
{
  return static_cast<int>(uni20::symmetry::u1_component(q, charge_name).value().to_int());
}

/// \brief Charges of the sectors of a space, in the space's own sector order.
[[nodiscard]] inline std::vector<int> charges_of(uni20::BlockSpace const& space)
{
  std::vector<int> out;
  for (auto const& sector : space.sectors())
    out.push_back(charge_of(sector.q));
  return out;
}

namespace detail
{

inline void require(bool ok, char const* what)
{
  if (!ok) throw std::invalid_argument(what);
}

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

/// \brief Visit every index tuple below the given extents, last index fastest.
template <std::size_t N, class Function>
void for_each_index(std::array<uni20::index_type, N> const& extent, Function&& function)
{
  std::array<uni20::index_type, N> index{};
  for (auto e : extent)
    if (e == 0) return;
  while (true)
  {
    function(index);
    std::size_t axis = N;
    while (axis > 0)
    {
      --axis;
      if (++index[axis] < extent[axis]) break;
      index[axis] = 0;
      if (axis == 0) return;
    }
    if (N == 0) return;
  }
}

template <class Block, std::size_t N> [[nodiscard]] auto extents_of(Block const& block)
{
  std::array<uni20::index_type, N> extent{};
  for (std::size_t axis = 0; axis < N; ++axis)
    extent[axis] = static_cast<uni20::index_type>(block.extent(axis));
  return extent;
}

template <class Block, std::size_t N>
[[nodiscard]] decltype(auto) element(Block&& block, std::array<uni20::index_type, N> const& index)
{
  return std::apply([&](auto... i) -> decltype(auto) { return block[i...]; }, index);
}

template <class Key, std::size_t N> [[nodiscard]] auto coordinates_of(Key const& key)
{
  std::array<std::size_t, N> out{};
  for (std::size_t axis = 0; axis < N; ++axis)
    out[axis] = key.coordinate(axis);
  return out;
}

} // namespace detail

namespace detail
{
template <class View> [[nodiscard]] auto copy_to_owner(View const& view, uni20::Precision p, hotrg_profile::phase phase)
{
  hotrg_profile::scope const timer(phase);
  using R = typename View::value_type;
  using Leaf = typename View::storage_policy::leaf_storage_policy;
  using Out = uni20::BlockTensor<R, typename View::codomain_type, typename View::domain_type, uni20::PackedSparseBlockStorage<Leaf>>;
  using Key = typename Out::key_type;
  std::vector<Key> keys(view.stored_keys().begin(), view.stored_keys().end());
  auto out = [&] {
    if constexpr (std::same_as<Leaf, uni20::HostStorage>)
      return Out(view.symmetry(), view.codomain(), view.domain(), std::move(keys), p);
    else
      return Out(uni20::uninitialized, view.symmetry(), view.codomain(), view.domain(), std::move(keys),
                 view.allocation_context());
  }();
  uni20::copy(out, view);
  hotrg_profile::add_bytes(phase, out.storage().buffer().size() * sizeof(R));
  return out;
}
} // namespace detail

/// \brief Copy a tensor or a borrowed view into an owning tensor with the same boundary and stored keys.
template <class View> [[nodiscard]] auto owned(View const& view, uni20::Precision p)
{
  return detail::copy_to_owner(view, p, hotrg_profile::phase::result_copy);
}

#ifndef UNI20_XY_HOTRG_VIEW_OPERANDS
#define UNI20_XY_HOTRG_VIEW_OPERANDS 0
#endif

/// \brief Whether `contraction_operand` passes views to the contractions instead of copying them.
/// \details Configure with `-DUNI20_XY_HOTRG_VIEW_OPERANDS=ON` to measure the views (#339).
inline constexpr bool view_operands = UNI20_XY_HOTRG_VIEW_OPERANDS != 0;

/// \brief Prepare a permuted, bent or adjoint view as the operand of a contraction.
/// \details contract and contract_adjacent take such a view as it is and give the same result,
///          but not yet at the same speed: the dense backend packs a strided block again for
///          each pair of blocks it takes part in.  Eight operands go through this function,
///          which copies them once unless `view_operands` is set: the bent vertex of the Gram,
///          the three adjoints, and four operands of the multi-tensor rings.  With views in their
///          place a flow at bond 48 takes about a tenth longer, and the rings of two and three at
///          bond 24 about twice as long.  The other operands are left as views.  The copies go
///          when the backend has kernels for these layouts (#339).
template <class View> [[nodiscard]] auto contraction_operand(View&& view, uni20::Precision p)
{
  using Borrowed = std::remove_cvref_t<View>;
  static_assert(uni20::BorrowedBlockTensorView<Borrowed>, "operand takes a borrowed view, not an owning tensor");
  if constexpr (view_operands)
    return Borrowed(std::forward<View>(view));
  else
    return detail::copy_to_owner(view, p, hotrg_profile::phase::operand_copy);
}

// ---------------------------------------------------------------------------------------------
// the XY vertex
// ---------------------------------------------------------------------------------------------

/// \brief A site tensor and the logarithmic factor removed from each vertex.
template <uni20::Real R> struct scaled_vertex
{
    site_tensor<R> tensor;
    R log_prefactor;
};

/// \brief The XY vertex with Fourier charges -M .. M and finite inverse temperature beta >= 0.
/// \details Each face contributes sqrt(exp(-beta) I_n(beta)); conservation requires
///          q_u + q_r = q_l + q_d. The physical vertex is exp(log_prefactor) times the tensor.
template <uni20::Real R> [[nodiscard]] scaled_vertex<R> xy_vertex(R const& beta, int M)
{
  detail::require(M >= 0, "xy_vertex: the Fourier window must be non-negative");
  R const log_prefactor = R(2) * beta;
  detail::require(beta >= R(0) && uni20::isfinite(log_prefactor),
                  "xy_vertex: beta must be non-negative with a finite vertex log prefactor");
  uni20::symmetry::Symmetry const symmetry{std::string(charge_name) + ":U(1)"};
  std::vector<uni20::BlockSector> sectors;
  for (int n = -M; n <= M; ++n)
    sectors.push_back({uni20::symmetry::make_qnum(symmetry, {{charge_name, n}}), 1});
  uni20::BlockSpace const vertical(symmetry, sectors, "y");
  uni20::BlockSpace const horizontal(symmetry, sectors, "x");

  using Tensor = site_tensor<R>;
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

/// \brief Sum of T[x,y ; y,x], with l = r and d = u: the partition function of one tensor on a 1 x 1 torus.
template <uni20::Real R> [[nodiscard]] R torus_trace(site_tensor<R> const& t)
{
  R sum = R(0);
  for (auto const& key : t.stored_keys())
  {
    if (key.coordinate(2) != key.coordinate(1) || key.coordinate(3) != key.coordinate(0)) continue;
    auto const block = t.block(key);
    for (uni20::index_type i = 0; i < static_cast<uni20::index_type>(block.extent(2)); ++i)
      for (uni20::index_type j = 0; j < static_cast<uni20::index_type>(block.extent(3)); ++j)
        sum += block[j, i, i, j];
  }
  return sum;
}

/// \brief Exchange the two lattice axes: T'[d,l ; r,u] = T[l,d ; u,r].
/// \details The reflection across the diagonal from bottom left to top right; it keeps the inputs
///          on the top and right.
template <uni20::Real R, class Leaf> [[nodiscard]] site_tensor<R, Leaf> exchange_axes(site_tensor<R, Leaf> const& t)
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
template <uni20::Real R, class Leaf> [[nodiscard]] site_tensor<R, Leaf> gram_y(site_tensor<R, Leaf> const& t)
{
  hotrg_profile::scope const timer(hotrg_profile::phase::gram);
  using uni20::BoundaryEnd;
  using uni20::MorphismSide;
  using uni20::repartition;
  auto const p = detail::precision_of(t);

  auto const d_bent = repartition<MorphismSide::Codomain, BoundaryEnd::Right>(t);        // (l) <- (u, r, d̄)
  auto const x =
      contraction_operand(repartition<MorphismSide::Domain, BoundaryEnd::Left>(d_bent), p); // (ū, l) <- (r, d̄)
  auto const x_adjoint = contraction_operand(uni20::adjoint(x), p);                         // (r, d̄) <- (ū, l)
  auto const upper = uni20::contract(x_adjoint, x);                                      // (r1', s̄') <- (r1, s̄)
  auto const t_adjoint = contraction_operand(uni20::adjoint(t), p);                      // (u, r) <- (l, d)
  auto const lower = uni20::contract(t_adjoint, t);                                      // (s', r2') <- (s, r2)

  auto const upper_open = repartition<MorphismSide::Domain, BoundaryEnd::Right>(upper);  // (r1', s̄', s) <- (r1)
  auto const lower_open = repartition<MorphismSide::Codomain, BoundaryEnd::Left>(lower); // (r2') <- (s̄', s, r2)
  // theta : (r1', r2') <- (r1, r2)
  return uni20::contract_adjacent<2, BoundaryEnd::Left>(lower_open, upper_open);
}

/// \brief How a cut chooses the states of the new bond.
enum class cut_kind
{
  global,          ///< The leading `total` Gram eigenvalues, whatever their charge (the dense rule).
  conjugate_pairs, ///< The same, with the k-th states of +q and -q taken or dropped together.
};

/// \brief How many states to keep, and in which charge sectors.
/// \details `sector_counts`, when not empty, is the whole rule: the leading D_q states of each
///          listed sector and nothing else.  Otherwise `kind` chooses among the sectors with
///          |q| <= `max_charge`, keeping at most `total` states.
///
///          `conjugate_pairs` is the rule of cytnx_rg's XY driver.  A unit is one charge-0
///          eigenvalue (cost 1) or the k-th eigenvalues of +q and -q together (cost 2, ranked
///          by the smaller of the two).  Units are ranked in descending order, ties by (q, k);
///          consecutive units within `tie` of each other in relative size form a cluster; whole
///          clusters are taken while they fit in `total`, and the first one that does not fit
///          ends the cut.  The kept bond may therefore hold fewer than `total` states.
struct cut_rule
{
    cut_kind kind = cut_kind::global;
    idx total = 0;                         ///< Largest bond dimension; 0 leaves it unbounded.
    std::optional<int> max_charge = {};    ///< Drop every sector with |q| above this bound.
    std::map<int, idx> sector_counts = {}; ///< Explicit D_q.
    double tie = 1e-9;                     ///< Relative width of a cluster of equal units.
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
    std::map<int, std::vector<R>> spectrum = {}; ///< Gram eigenvalues per charge, descending.
    std::map<int, idx> kept = {};                ///< D_q of the new bond.
    R trace = R(0);                              ///< Sum of all Gram eigenvalues.
    R discarded = R(0);                          ///< Dropped eigenvalue sum over the trace.
    R conjugate_asymmetry = R(0);                ///< Largest relative mismatch of kept +q, -q partners.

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
[[nodiscard]] std::map<int, idx> counts_for(std::map<int, std::vector<R>> const& spectrum, cut_rule const& rule)
{
  R largest = R(0);
  for (auto const& [q, values] : spectrum)
    if (!values.empty()) largest = std::max(largest, values.front());
  if (!(largest > R(0))) return {};
  auto const p = uni20::precision_of(largest);
  R const floor = largest * real<R>(rule.relative_cutoff, p);
  auto usable = [&](int q) {
    if (rule.max_charge && (q > *rule.max_charge || q < -*rule.max_charge)) return idx{0};
    auto const found = spectrum.find(q);
    if (found == spectrum.end()) return idx{0};
    idx count = 0;
    for (auto const& value : found->second)
      if (value > floor) ++count;
    return count;
  };

  std::map<int, idx> counts;
  if (!rule.sector_counts.empty())
  {
    for (auto const& [q, wanted] : rule.sector_counts)
      if (auto const count = std::min(wanted, usable(q)); count > 0) counts[q] = count;
    return counts;
  }

  // One unit is a set of states taken together: one state, or the k-th states of +q and -q.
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
    if (rule.kind == cut_kind::conjugate_pairs && q < 0) continue;
    bool const paired = rule.kind == cut_kind::conjugate_pairs && q > 0;
    idx const limit = paired ? std::min(usable(q), usable(-q)) : usable(q);
    for (idx k = 0; k < limit; ++k)
    {
      R const key = paired ? std::min(values[k], spectrum.at(-q)[k]) : values[k];
      units.push_back({key, q, k, paired ? idx{2} : idx{1}});
    }
  }
  std::sort(units.begin(), units.end(), [](unit const& a, unit const& b) {
    if (a.key != b.key) return a.key > b.key;
    if (a.q != b.q) return a.q < b.q;
    return a.k < b.k;
  });

  // A tie narrower than the rounding of the element type cannot be told from one.
  R const tie = std::max(real<R>(rule.tie, p), R(8) * uni20::numeric_limits<R>::epsilon(p));
  idx total = 0;
  std::size_t first = 0;
  while (first < units.size())
  {
    std::size_t last = first + 1;
    if (rule.kind == cut_kind::conjugate_pairs)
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
      if (units[i].cost == 2) ++counts[-units[i].q];
    }
    first = last;
  }
  return counts;
}

/// \brief From the spectrum and trace of a record: the D_q, the discarded weight, the +q / -q mismatch.
template <uni20::Real R> void tally(cut_record<R>& record, cut_rule const& rule)
{
  record.kept = counts_for(record.spectrum, rule);
  require(!record.kept.empty(), "cut: the rule keeps no state");
  R discarded_sum = R(0);
  for (auto const& [q, values] : record.spectrum)
  {
    auto const kept = record.kept.find(q);
    idx const first_discarded = kept == record.kept.end() ? 0 : kept->second;
    for (idx k = first_discarded; k < values.size(); ++k)
      discarded_sum += values[k];
  }
  record.discarded = discarded_sum / record.trace;
  for (auto const& [q, count] : record.kept)
  {
    auto const partner = record.spectrum.find(-q);
    if (q <= 0 || partner == record.spectrum.end()) continue;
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
template <uni20::Real R>
[[nodiscard]] std::vector<uni20::BlockSvdStateId> choose(std::span<uni20::BlockSvdState<R> const> spectrum,
                                                         cut_rule const& rule, cut_record<R>& record)
{
  for (auto const& state : spectrum)
  {
    record.spectrum[charge_of(state.id.sector)].push_back(state.singular_value);
    record.trace += state.singular_value;
  }
  tally(record, rule);
  std::vector<uni20::BlockSvdStateId> ids;
  std::map<int, idx> seen;
  for (auto const& state : spectrum)
  {
    int const q = charge_of(state.id.sector);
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
template <uni20::Real R, class Leaf, class Isometry>
[[nodiscard]] site_tensor<R, Leaf> apply_isometry(site_tensor<R, Leaf> const& upper, site_tensor<R, Leaf> const& lower, Isometry const& w)
{
  hotrg_profile::scope const timer(hotrg_profile::phase::update);
  auto const p = detail::precision_of(upper);
  auto const w_adjoint = contraction_operand(uni20::adjoint(w), p);
  // upper consumes r1 from W: (l1,s,r2) <- (u,k1).
  auto const upper_projected = uni20::contract_adjacent<1>(upper, w);
  // lower consumes l2 from the adjoint: (k2,d) <- (l1,s,r2).
  auto const lower_projected = uni20::contract_adjacent<1>(w_adjoint, lower);
  return uni20::contract(lower_projected, upper_projected); // (k2,d) <- (u,k1)
}

/// \brief One coarse-graining step along y and what its cut kept.
template <uni20::Real R, class Leaf = uni20::HostStorage> struct step_result
{
    site_tensor<R, Leaf> tensor;
    cut_record<R> cut;
};

/// \brief Contract two copies of T along y and truncate the doubled horizontal bond.
/// \details The Gram of the fused right pair is decomposed by uni20::block_svd, one matrix per
///          charge of the pair; the rule chooses among its states, and the leading left singular
///          vectors of each kept charge are the blocks of the isometry.
template <uni20::Real R, class Leaf>
  requires uni20::LapackScalar<R>
[[nodiscard]] step_result<R, Leaf> step_y(site_tensor<R, Leaf> const& t, cut_rule const& rule)
{
  auto const theta = gram_y(t);
  cut_record<R> record;
  using hotrg_profile::phase;
  using hotrg_profile::timed;
  auto const decomposition = timed(phase::cut_svd, [&] { return uni20::block_svd(theta); });
  auto const spectrum = decomposition.spectrum();
  auto const states = std::span<uni20::BlockSvdState<R> const>(spectrum.data(), spectrum.size());
  auto const selection = timed(phase::cut_selection, [&] {
    auto const ids = detail::choose<R>(states, rule, record);
    return uni20::make_svd_selection(states, std::span<uni20::BlockSvdStateId const>(ids));
  });
  auto const factors = timed(phase::cut_materialization,
                             [&] { return uni20::materialize_svd(decomposition, selection, {.bond_label = "x"}); });
  return {apply_isometry(t, t, factors.left_singular_vectors), std::move(record)};
}

/// \brief The step along x: the step along y of the tensor with its axes exchanged.
template <uni20::Real R, class Leaf>
  requires uni20::LapackScalar<R>
[[nodiscard]] step_result<R, Leaf> step_x(site_tensor<R, Leaf> const& t, cut_rule const& rule)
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
template <uni20::Real R, class Leaf> [[nodiscard]] R normalize(site_tensor<R, Leaf>& t)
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
template <uni20::Real R, class Leaf, class Observer = std::nullptr_t>
  requires uni20::LapackScalar<R>
[[nodiscard]] flow_record<R> flow(site_tensor<R, Leaf>& t, R const& log_prefactor, cut_schedule const& schedule, int rounds,
                                  Observer observe = nullptr)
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
// With `twist` the bond carries (-1)^q where it closes: the pi-twisted boundary condition.
// Each sector is diagonalized whole, so every level comes with its multiplicity.  This is the
// least accurate of the rings: a sector holds only the D_q states of the bond, a level is
// exp(-2 pi X), so that levels near X = 1 and above need a large bond, and a circumference is
// reached with one more round than on two tensors.  `block_ring_levels` reads exp(-2 pi X / m).
template <uni20::Real R> struct ring_result
{
    std::map<int, std::vector<R>> eigenvalues = {}; ///< Real parts per charge, descending.
    R imaginary = R(0);                             ///< Largest |Im| over the largest |Re|.
};

template <uni20::Real R, class Leaf> [[nodiscard]] ring_result<R> ring_levels(site_tensor<R, Leaf> const& t, bool twist = false)
{
  hotrg_profile::scope const timer(hotrg_profile::phase::ring_one);
  using uni20::math::abs;
  auto const& vertical = t.domain().template space<0>();
  detail::require(vertical == t.codomain().template space<1>(), "ring_levels: the two vertical faces differ");
  detail::require(t.domain().template space<1>() == t.codomain().template space<0>(),
                  "ring_levels: the two horizontal faces differ");
  auto const bond_charges = charges_of(t.domain().template space<1>());
  auto const p = detail::precision_of(t);
  ring_result<R> result;
  R largest = R(0), worst = R(0);
  for (std::size_t sector = 0; sector < vertical.size(); ++sector)
  {
    auto const n = static_cast<uni20::index_type>(vertical[sector].dim);
    uni20::Tensor<R, 2> ring(n, n, p); // zero-initialized
    for (auto const& key : t.stored_keys())
    {
      if (key.coordinate(2) != sector || key.coordinate(1) != sector || key.coordinate(3) != key.coordinate(0))
        continue;
      auto const block = t.block(key);
      R const sign = twist && bond_charges[key.coordinate(3)] % 2 != 0 ? R(-1) : R(1);
      for (uni20::index_type i = 0; i < n; ++i)
        for (uni20::index_type k = 0; k < n; ++k)
          for (uni20::index_type j = 0; j < static_cast<uni20::index_type>(block.extent(3)); ++j)
            ring[i, k] += sign * block[j, k, i, j];
    }
    using complex = uni20::complex<R>;
    std::vector<complex> values(static_cast<std::size_t>(n), complex(detail::real<R>(0, p)));
    uni20::Tensor<complex, 2> unused(1, 1, p);
    uni20::linalg::nonsymmetric_eigen(ring, std::span<complex>(values), unused, false, p);
    auto& levels = result.eigenvalues[charge_of(vertical[sector].q)];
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

/// \brief The tensor with (-1)^q on its left face.
/// \details A ring closed through this face carries the U(1) rotation by pi on the closing
///          bond: the pi-twisted boundary condition.
template <uni20::Real R, class Leaf> [[nodiscard]] site_tensor<R, Leaf> twisted(site_tensor<R, Leaf> const& t)
{
  auto out = owned(t, detail::precision_of(t));
  auto const charges = charges_of(out.codomain().template space<0>());
  R const minus_one = R(-1);
  for (auto const& key : out.stored_keys())
  {
    if (charges[key.coordinate(0)] % 2 == 0) continue;
    auto block = out.block(key);
    detail::for_each_index<4>(detail::extents_of<decltype(block), 4>(block),
                              [&](auto const& index) { detail::element(block, index) *= minus_one; });
  }
  return out;
}

/// \brief A state on the vertical legs of a ring with a fixed total charge: (charge) <- (d1, ..., dm).
template <uni20::Real R, class Leaf = uni20::HostStorage>
using ring_state2 = uni20::BlockTensor<R, uni20::Codomain<uni20::QNumSpace>,
                                       uni20::Domain<uni20::BlockSpace, uni20::BlockSpace>, uni20::PackedSparseBlockStorage<Leaf>>;
template <uni20::Real R, class Leaf = uni20::HostStorage>
using ring_state3 = uni20::BlockTensor<R, uni20::Codomain<uni20::QNumSpace>,
                                       uni20::Domain<uni20::BlockSpace, uni20::BlockSpace, uni20::BlockSpace>, uni20::PackedSparseBlockStorage<Leaf>>;

namespace detail
{

/// \brief A zero state holding every block its total charge allows.
template <class State, class Site>
[[nodiscard]] State make_state(Site const& t, typename State::domain_type domain, int charge)
{
  auto const& symmetry = t.symmetry();
  uni20::QNumSpace const sector(uni20::symmetry::make_qnum(symmetry, {{charge_name, charge}}), "ring charge");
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

/// \brief Overwrite a state with the blocks of a view of the same boundary.
/// \details Blocks the view does not hold are set to zero.
template <class State, class View> void assign_blocks(State& out, View const& view)
{
  constexpr std::size_t n = State::dense_block_order();
  using R = typename State::value_type;
  using Key = typename State::key_type;
  R const zero = real<R>(0, precision_of(out));
  for (auto const& key : out.stored_keys())
  {
    auto block = out.block(key);
    for_each_index<n>(extents_of<decltype(block), n>(block), [&](auto const& index) { element(block, index) = zero; });
  }
  for (auto const& key : view.stored_keys())
  {
    auto const source = view.block(key);
    auto target = out.block(Key{coordinates_of<decltype(key), n>(key)});
    for_each_index<n>(extents_of<decltype(source), n>(source),
                      [&](auto const& index) { element(target, index) = element(source, index); });
  }
}

} // namespace detail

// The ring of two tensors applied to a state, the second tensor closing the ring:
//
//   out[u1, u2] = sum T[b,d1 ; u1,a] Tc[a,d2 ; u2,b] v[d1, d2]
template <uni20::Real R, class Leaf>
void ring_apply(ring_state2<R, Leaf>& out, site_tensor<R, Leaf> const& t, site_tensor<R, Leaf> const& closing, ring_state2<R, Leaf> const& v)
{
  using uni20::BoundaryEnd;
  using uni20::MorphismSide;
  using uni20::repartition;
  auto const p = detail::precision_of(v);
  auto const x_product = uni20::contract_adjacent<1>(uni20::permute<0, 2, 1>(v), uni20::permute<1, 0, 2, 3>(t));
  auto const x = uni20::permute<1, 0, 3, 4, 2>(x_product);                                    // (b, c) <- (u1, a, d2)
  auto const x_bent = repartition<MorphismSide::Codomain, BoundaryEnd::Left>(x);              // (c) <- (b̄, u1, a, d2)
  auto const x_ready = uni20::permute<0, 2, 3, 4, 1>(x_bent);                                 // (c) <- (u1,a,d2,b̄)
  auto const last =
      contraction_operand(repartition<MorphismSide::Domain, BoundaryEnd::Right>(closing), p); // (a, d2, b̄) <- (u2)
  auto const result = uni20::contract_adjacent<3>(x_ready, last);
  detail::assign_blocks(out, result);
}

// The ring of three tensors applied to a state, the third tensor closing the ring:
//
//   out[u1, u2, u3] = sum T[b,d1 ; u1,a] T[e,d2 ; u2,b] Tc[a,d3 ; u3,e] v[d1, d2, d3]
//
// Three operands are copied into owning tensors before they are contracted, although contract
// takes the views and gives the same result.  At bond 32 the middle contraction is about forty
// times slower when either of its operands is a view, and the closing one 2.6 times.  The
// operand of the last contraction is left as a view, which is the faster way there.
template <uni20::Real R, class Leaf>
void ring_apply(ring_state3<R, Leaf>& out, site_tensor<R, Leaf> const& t, site_tensor<R, Leaf> const& closing, ring_state3<R, Leaf> const& v)
{
  using uni20::BoundaryEnd;
  using uni20::MorphismSide;
  using uni20::repartition;
  auto const p = detail::precision_of(v);
  auto const x_product = uni20::contract_adjacent<1>(uni20::permute<0, 2, 3, 1>(v), uni20::permute<1, 0, 2, 3>(t));
  auto const x = uni20::permute<1, 0, 4, 5, 2, 3>(x_product);                    // (b, c) <- (u1, a, d2, d3)
  auto const x_bent = repartition<MorphismSide::Codomain, BoundaryEnd::Left>(x); // (c) <- (b̄, u1, a, d2, d3)
  auto const x_ready = contraction_operand(uni20::permute<0, 2, 3, 5, 4, 1>(x_bent), p); // (c) <- (u1,a,d3,d2,b̄)
  auto const middle =
      contraction_operand(uni20::permute<1, 2, 0, 3>(repartition<MorphismSide::Domain, BoundaryEnd::Right>(t)),
                          p); // (d2,b̄,e) <- (u2)
  auto const y_product = uni20::contract_adjacent<2>(x_ready, middle);
  auto const y = uni20::permute<1, 0, 5, 2, 3, 4>(y_product);                    // (e, c) <- (u2, u1, a, d3)
  auto const y_bent = repartition<MorphismSide::Codomain, BoundaryEnd::Left>(y); // (c) <- (ē, u2, u1, a, d3)
  auto const y_ready = uni20::permute<0, 2, 3, 4, 5, 1>(y_bent);                 // (c) <- (u2,u1,a,d3,ē)
  auto const last =
      contraction_operand(repartition<MorphismSide::Domain, BoundaryEnd::Right>(closing), p); // (a, d3, ē) <- (u3)
  auto const result = uni20::contract_adjacent<3>(y_ready, last);
  detail::assign_blocks(out, uni20::permute<0, 2, 1, 3>(result));
}

/// \brief The translation of a ring by one tensor: (S v)[x1, ..., xm] = s(x1) v[x2, ..., xm, x1].
/// \details s is 1, and with the twist (-1)^q of x1: the leg that moves across the closing bond
///          takes the bond's sign.  S commutes with the ring applied by ring_apply, and S^m is 1,
///          or (-1)^charge with the twist.  `out` and `v` must be different states.
template <class State> void ring_translate(State& out, State const& v, bool twist)
{
  constexpr std::size_t n = State::dense_block_order();
  if constexpr (State::domain_type::size() == 2)
    detail::assign_blocks(out, uni20::permute<0, 2, 1>(v));
  else
    detail::assign_blocks(out, uni20::permute<0, 3, 1, 2>(v));
  if (!twist) return;
  using R = typename State::value_type;
  auto const charges = charges_of(out.domain().template space<0>());
  R const minus_one = detail::real<R>(-1, detail::precision_of(out));
  for (auto const& key : out.stored_keys())
  {
    if (charges[key.coordinate(0)] % 2 == 0) continue;
    auto block = out.block(key);
    detail::for_each_index<n>(detail::extents_of<decltype(block), n>(block),
                              [&](auto const& index) { detail::element(block, index) *= minus_one; });
  }
}

/// \brief The part of a ring state with zero ring momentum: P_0 v = (1/m) sum_j S^j v.
/// \details A projector where S^m = 1: in every periodic sector, and with the twist in the
///          sectors of even charge.  `out` and `v` must be different states.
template <class State> void ring_project(State& out, State const& v, bool twist)
{
  constexpr std::size_t m = State::domain_type::size();
  constexpr std::size_t n = State::dense_block_order();
  using R = typename State::value_type;
  auto const p = detail::precision_of(v);
  auto add = [&](State const& term) {
    for (auto const& key : out.stored_keys())
    {
      auto target = out.block(key);
      auto const source = term.block(key);
      detail::for_each_index<n>(detail::extents_of<decltype(target), n>(target), [&](auto const& index) {
        detail::element(target, index) += detail::element(source, index);
      });
    }
  };
  detail::assign_blocks(out, v);
  auto once = owned(v, p);
  ring_translate(once, v, twist);
  add(once);
  if constexpr (m == 3)
  {
    auto twice = owned(v, p);
    ring_translate(twice, once, twist);
    add(twice);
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
///          (-1)^q on its last bond.  `options.momentum` selects every level or the levels of
///          zero ring momentum; a sector without such levels returns none.
template <uni20::Real R, class Leaf>
  requires uni20::LapackReal<R>
[[nodiscard]] ring_spectrum<R> block_ring_levels(site_tensor<R, Leaf> const& t, int blocks, int charge, bool twist = false,
                                                 ring_options const& options = {})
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
  detail::require(!project || !twist || charge % 2 == 0,
                  "block_ring_levels: with the twist a sector of odd charge has no zero-momentum levels");
  auto const p = detail::precision_of(t);
  auto const closing = twist ? twisted(t) : owned(t, p);
  auto const& vertical = t.codomain().template space<1>();
  auto run = [&](auto start) {
    using State = decltype(start);
    constexpr std::size_t n = State::dense_block_order();
    ring_spectrum<R> out;
    // A fixed starting vector of pseudo-random numbers in (1/2, 3/2).
    std::uint64_t seed = 0x9E3779B97F4A7C15ull;
    for (auto const& key : start.stored_keys())
    {
      auto block = start.block(key);
      detail::for_each_index<n>(detail::extents_of<decltype(block), n>(block), [&](auto const& index) {
        seed = seed * 6364136223846793005ull + 1442695040888963407ull;
        detail::element(block, index) = detail::real<R>(0.5 + static_cast<double>(seed >> 11) * 0x1.0p-53, p);
        ++out.dimension;
      });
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
    return run(detail::make_state<ring_state2<R, Leaf>>(t, uni20::Domain{vertical, vertical}, charge));
  return run(detail::make_state<ring_state3<R, Leaf>>(t, uni20::Domain{vertical, vertical, vertical}, charge));
}

} // namespace uni20::examples::u1_hotrg
