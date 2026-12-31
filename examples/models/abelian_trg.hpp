// abelian_trg.hpp -- a 2D TRG on the block tensors of abelian_hotrg.hpp.
//
// Scope: that of abelian_hotrg.hpp, a bosonic Abelian symmetry, none included.  The site tensor is its
// `site_tensor` T : (l, d) <- (u, r), and its `cut_rule` chooses the states of a new bond, here from the
// singular values of the site tensor.  A step takes the element types of the HOTRG's (`cut_scalar`), fp80 and
// mpreal among them in a build that has their MPLAPACK kernels.
//
// One step on the two sublattices A and B of a checkerboard (plain TRG has A = B = T).  A bar marks a dual
// space:
//
//   main cut of A   X : (ū, l) <- (r, d̄)   =  S1 S2    S1 : (ū, l) <- (n)    S2 : (n) <- (r, d̄)
//   anti cut of B   T : (l, d) <- (u, r)   =  S4 S3    S4 : (l, d) <- (m)    S3 : (m) <- (u, r)
//
//        l'                 u'
//          \               /         S2 is the piece of the A at the north west,
//           S2 ---- a ---- S4        S4 of the B at the north east,
//           |               |        S3 of the B at the south west,
//           b               c        S1 of the A at the south east
//           |               |
//           S3 ---- e ---- S1        a = A.r - B.l     b = A.d - B.u
//          /               \         c = B.d - A.u     e = B.r - A.l
//        d'                 r'
//
// X is T with d bent up and u bent down.  The new charges are n = q_l - q_u = q_r - q_d and
// m = q_l + q_d = q_u + q_r.  The coarse tensor T' : (l', d') <- (u', r') is a site tensor again, l' and r'
// on the space of n, u' and d' on that of m, and its frame is turned by 45 degrees clockwise.
//
// The step back is the mirror image of the step, with the axes exchanged before and after it.  It turns the frame by
// 45 degrees counterclockwise, so a step and a step back, one round, leave the frame as it was.
//
// `flow` repeats rounds on a uniform lattice: the tensor stays upright and stands for 4^r sites after r rounds.
#pragma once

#include "abelian_hotrg.hpp"

#include <uni20/symmetry/block_tensor_transfer.hpp>

#include <chrono>
#include <concepts>
#include <cstddef>
#include <map>
#include <utility>
#include <vector>

namespace uni20::examples::abelian_trg
{

using abelian_hotrg::cut_rule;
using abelian_hotrg::cut_scalar;
using abelian_hotrg::cut_schedule;
using abelian_hotrg::idx;
using abelian_hotrg::QNum;
using abelian_hotrg::site_tensor;

/// \brief What one cut of a site tensor kept and dropped.
/// \details The tables are keyed by charge and iterate in the library's order of charges.
template <uni20::Real R> struct cut_record
{
    std::map<QNum, std::vector<R>> spectrum = {}; ///< Singular values per charge, descending.
    std::map<QNum, idx> kept = {};                ///< D_q of the new bond.
    R squared_norm = R(0);                        ///< Sum of the squares of all singular values.
    R discarded = R(0);                           ///< Dropped fraction of squared_norm.
    /// \brief (smallest kept - largest dropped) / smallest kept; 1 if nothing is dropped, 0 if the smallest kept
    ///        value is zero.
    /// \details Negative if a dropped value is larger than a kept one: the counts are then not those of the leading
    ///          states.  Explicit counts and `allowed` can give this, and `conjugate_pairs` where the values of a
    ///          charge and its dual differ.
    R gap = R(0);
    R conjugate_asymmetry = R(0); ///< As abelian_hotrg::cut_record.

    /// \brief The dimension of the new bond, the sum of D_q.
    [[nodiscard]] idx bond() const
    {
      idx total = 0;
      for (auto const& [q, count] : kept)
        total += count;
      return total;
    }
};

/// \brief The two pieces of a cut, the singular values it kept and its record.
/// \details `out` : (two legs) <- (bond) and `in` : (bond) <- (two legs) each carry the square roots of the
///          kept singular values: S1 and S2 of the main cut, S4 and S3 of the anti cut.  `singular_values` is
///          the diagonal (bond) <- (bond) of the kept values themselves, on the host for every storage.
template <class Out, class In, class Values, uni20::Real R> struct split_result
{
    Out out;
    In in;
    Values singular_values;
    cut_record<R> cut;
};

namespace detail
{

/// \brief The square roots of the singular values of a cut, in the storage of `piece`, a factor of that cut.
/// \details `materialize_svd` gives the singular values on the host for every storage.  For a device the roots are
///          uploaded into the allocation context of `piece`.
template <class Values, class Piece> [[nodiscard]] auto square_roots(Values values, Piece const& piece)
{
  for (auto const& key : values.stored_keys())
    for (auto& value : values.diagonal_values(key))
      value = uni20::math::sqrt(value);
  if constexpr (std::same_as<typename Piece::storage_policy::leaf_storage_policy, uni20::HostStorage>)
    return values;
  else
    return to_device(values, piece.allocation_context());
}

/// \brief Cut t = out . in by one block SVD, with one selection over all charges.
/// \pre The method of `rule` is svd and its sector counts are keyed by charges of the symmetry of `t`.
/// \throws std::invalid_argument If the rule keeps no state.
template <uni20::Real R, class Storage, class View>
[[nodiscard]] auto split(View const& t, cut_rule const& rule, char const* label)
{
  auto const decomposition = uni20::block_svd(t);
  auto const states = decomposition.spectrum();
  // The HOTRG's selection, on singular values.  Its trace and discarded weight sum the values, not their
  // squares, so the weights come from the library's selection instead.
  abelian_hotrg::cut_record<R> chosen;
  auto const ids = abelian_hotrg::detail::choose(states, rule, chosen, &uni20::BlockSvdState<R>::singular_value);
  auto const selection = uni20::make_svd_selection(states, ids);
  auto factors = uni20::materialize_svd(decomposition, selection, {.bond_label = label});

  auto const& info = selection.truncation();
  auto const p = uni20::precision_of(info.original_squared_norm);
  cut_record<R> cut{.spectrum = std::move(chosen.spectrum),
                    .kept = std::move(chosen.kept),
                    .squared_norm = info.original_squared_norm,
                    .discarded = info.discarded_weight,
                    .gap = abelian_hotrg::detail::real<R>(1, p),
                    .conjugate_asymmetry = chosen.conjugate_asymmetry};
  if (info.smallest_retained_singular_value && info.largest_discarded_singular_value)
  {
    R const& smallest = *info.smallest_retained_singular_value;
    cut.gap = smallest > abelian_hotrg::detail::real<R>(0, p)
                  ? R((smallest - *info.largest_discarded_singular_value) / smallest)
                  : abelian_hotrg::detail::real<R>(0, p);
  }

  auto const roots = square_roots(factors.singular_values, factors.left_singular_vectors);
  auto out = uni20::contract<Storage>(factors.left_singular_vectors, roots);
  auto in = uni20::contract<Storage>(roots, factors.right_singular_vectors_adjoint);
  return split_result<decltype(out), decltype(in), decltype(factors.singular_values), R>{
      std::move(out), std::move(in), std::move(factors.singular_values), std::move(cut)};
}

/// \brief The main cut of A: split X : (ū, l) <- (r, d̄).
/// \details On a device the SVD reads column-major blocks, which the regrouped view does not have, so the cut
///          takes an owning copy of it there.
template <uni20::Real R, class Storage>
[[nodiscard]] auto split_main(site_tensor<R, Storage> const& a, cut_rule const& rule)
{
  using uni20::BoundaryEnd;
  using uni20::MorphismSide;
  using uni20::repartition;

  auto const d_bent = repartition<MorphismSide::Codomain, BoundaryEnd::Right>(a); // (l) <- (u, r, d̄)
  uni20::BorrowedBlockTensorView auto const x =
      repartition<MorphismSide::Domain, BoundaryEnd::Left>(d_bent); // (ū, l) <- (r, d̄)
  if constexpr (std::same_as<typename Storage::leaf_storage_policy, uni20::HostStorage>)
    return split<R, Storage>(x, rule, "main");
  else
    return split<R, Storage>(abelian_hotrg::owned(x, abelian_hotrg::detail::precision_of(a)), rule, "main");
}

/// \brief The anti cut of B: split T : (l, d) <- (u, r) itself.
template <uni20::Real R, class Storage>
[[nodiscard]] auto split_anti(site_tensor<R, Storage> const& b, cut_rule const& rule)
{
  return split<R, Storage>(b, rule, "anti");
}

} // namespace detail

/// \brief The main cut: `out` is S1 : (ū, l) <- (n) and `in` is S2 : (n) <- (r, d̄).
/// \details The split_result of that cut, for the storage policy of the site tensor.
template <uni20::Real R, class Storage = uni20::PackedSparseBlockStorage<>>
  requires cut_scalar<R>
using main_split =
    decltype(detail::split_main(std::declval<site_tensor<R, Storage> const&>(), std::declval<cut_rule const&>()));

/// \brief The anti cut: `out` is S4 : (l, d) <- (m) and `in` is S3 : (m) <- (u, r).
/// \details The split_result of that cut, for the storage policy of the site tensor.
template <uni20::Real R, class Storage = uni20::PackedSparseBlockStorage<>>
  requires cut_scalar<R>
using anti_split =
    decltype(detail::split_anti(std::declval<site_tensor<R, Storage> const&>(), std::declval<cut_rule const&>()));

/// \brief The coarse tensor T' : (l', d') <- (u', r') of the four pieces around a plaquette.
/// \details Three contractions, with no leg crossing another: S2 and S4 joined over a, S3 and S1 joined
///          over e, and the two halves over b and c.  The pieces are in the order of `dense_trg::glue` and need
///          not come from a cut.  Each has a type of its own, so a wrong order does not compile; the constraint
///          refuses S3 and S4 exchanged, whose legs would fit.  The bonds n of S1 and S2 may differ, and so may the
///          bonds m of S3 and S4; opposite faces of T' then differ.
/// \param s1 S1 : (ū, l) <- (n), of the A at the south east; `out` of a main cut.
/// \param s2 S2 : (n) <- (r, d̄), of the A at the north west; `in` of a main cut.
/// \param s3 S3 : (m) <- (u, r), of the B at the south west; `in` of an anti cut.
/// \param s4 S4 : (l, d) <- (m), of the B at the north east; `out` of an anti cut.
/// \throws std::invalid_argument If the spaces of two pieces that are joined differ.
template <class S1, class S2, class S3, class S4>
  requires(S3::codomain_type::size() == 1 && S4::codomain_type::size() == 2)
[[nodiscard]] auto glue(S1 const& s1, S2 const& s2, S3 const& s3, S4 const& s4)
    -> site_tensor<typename S1::value_type, typename S1::storage_policy>
{
  using uni20::BoundaryEnd;
  using uni20::MorphismSide;
  using uni20::repartition;
  using Storage = typename S1::storage_policy;

  auto const s2_open = repartition<MorphismSide::Domain, BoundaryEnd::Right>(s2);  // (l', b) <- (a)
  auto const top = uni20::contract_adjacent<1, Storage>(s2_open, s4);              // (l', b, c) <- (u')
  auto const s1_open = repartition<MorphismSide::Codomain, BoundaryEnd::Left>(s1); // (e) <- (c, r')
  auto const bottom = uni20::contract_adjacent<1, Storage>(s3, s1_open);           // (d') <- (b, c, r')
  return uni20::contract_adjacent<2, BoundaryEnd::Left, Storage>(bottom, top);     // (l', d') <- (u', r')
}

/// \brief The coarse tensor of a step and its two cuts.
/// \details The tensor is not normalized.  Of `step`, its horizontal bond comes from `main` and its vertical one from
///          `anti`; of `step_back`, the other way round.
template <uni20::Real R, class Storage = uni20::PackedSparseBlockStorage<>>
  requires cut_scalar<R>
struct step_result
{
    site_tensor<R, Storage> tensor;
    main_split<R, Storage> main; ///< S1 and S2, the cut of A.
    anti_split<R, Storage> anti; ///< S4 and S3, the cut of B.
};

/// \brief One TRG step on the two sublattices `a` and `b` of a checkerboard.
/// \details The frame turns by 45 degrees clockwise.  The new bonds are labelled "main", the horizontal one,
///          and "anti".  Each cut is one block SVD with one selection over all charges, and both pieces carry
///          the square roots of the kept singular values.  A rule's `relative_cutoff` is a fraction of the
///          largest singular value.  A step does not normalize.
/// \throws std::invalid_argument If A.r and B.l, A.d and B.u, B.d and A.u, or B.r and A.l differ as spaces,
///         if the two tensors differ in precision, if a rule's method is not svd, if a key of its
///         `sector_counts` is not a charge of the tensors' symmetry, or if a rule keeps no state.  Only the last
///         is found after a factorization.
template <cut_scalar R, class Storage>
[[nodiscard]] step_result<R, Storage> step(site_tensor<R, Storage> const& a, site_tensor<R, Storage> const& b,
                                           cut_rule const& main_rule, cut_rule const& anti_rule)
{
  using abelian_hotrg::detail::require;
  require(main_rule.method == abelian_hotrg::gram_cut::svd && anti_rule.method == abelian_hotrg::gram_cut::svd,
          "step: a TRG cut is an SVD of the site tensor, so `method` must be svd");
  require(a.domain().template space<1>() == b.codomain().template space<0>(), "step: A.r and B.l differ");
  require(a.codomain().template space<1>() == b.domain().template space<0>(), "step: A.d and B.u differ");
  require(b.codomain().template space<1>() == a.domain().template space<0>(), "step: B.d and A.u differ");
  require(b.domain().template space<1>() == a.codomain().template space<0>(), "step: B.r and A.l differ");
  require(abelian_hotrg::detail::precision_of(a) == abelian_hotrg::detail::precision_of(b),
          "step: the two tensors differ in precision");
  abelian_hotrg::detail::require_charges_of(a.symmetry(), main_rule.sector_counts);
  abelian_hotrg::detail::require_charges_of(a.symmetry(), anti_rule.sector_counts);

  auto main = detail::split_main(a, main_rule);
  auto anti = detail::split_anti(b, anti_rule);
  auto coarse = glue(main.out, main.in, anti.in, anti.out);
  return {std::move(coarse), std::move(main), std::move(anti)};
}

/// \brief One TRG step of a uniform lattice: `step(t, t, main_rule, anti_rule)`.
/// \throws std::invalid_argument As the form for two tensors.
template <cut_scalar R, class Storage>
[[nodiscard]] step_result<R, Storage> step(site_tensor<R, Storage> const& t, cut_rule const& main_rule,
                                           cut_rule const& anti_rule)
{
  return step(t, t, main_rule, anti_rule);
}

/// \brief One TRG step that turns the frame back: the mirror image of `step`, for a uniform lattice.
/// \details `tensor` is `exchange_axes(step(exchange_axes(t), main_rule, anti_rule).tensor)`, with the frame turned
///          by 45 degrees counterclockwise.  `main` and `anti` are the cuts and pieces of the exchanged tensor
///          `exchange_axes(t)`, not of `t`: `main_rule` chooses the states of the vertical bond of `tensor`, labelled
///          "main", and `anti_rule` those of its horizontal bond, labelled "anti".  A step back does not normalize.
/// \throws std::invalid_argument As `step(exchange_axes(t), main_rule, anti_rule)`, whose messages name the legs of
///         the exchanged tensor.
template <cut_scalar R, class Storage>
[[nodiscard]] step_result<R, Storage> step_back(site_tensor<R, Storage> const& t, cut_rule const& main_rule,
                                                cut_rule const& anti_rule)
{
  auto result = step(abelian_hotrg::exchange_axes(t), main_rule, anti_rule);
  result.tensor = abelian_hotrg::exchange_axes(result.tensor);
  return result;
}

// ---------------------------------------------------------------------------------------------
// the flow
// ---------------------------------------------------------------------------------------------

/// \brief Which step of a round: `first` is `step`, `second` is `step_back`.
enum class half
{
  first,
  second
};

/// \brief The two cuts of one step.
/// \details Of the second step they are the cuts of the tensor with its axes exchanged (step_back).
template <uni20::Real R> struct step_cuts
{
    cut_record<R> main; ///< The cut of A.
    cut_record<R> anti; ///< The cut of B.
};

/// \brief One entry per round; the represented square has width 2^log2_width.
template <uni20::Real R> struct flow_record
{
    std::vector<int> log2_width = {};
    std::vector<R> log_norm_first = {}, log_norm_second = {};
    std::vector<step_cuts<R>> cut_first = {}, cut_second = {};
    std::vector<R> lnz = {}; ///< log Z per original lattice site; NaN where the periodic trace is negative, minus
                             ///< infinity where it is zero.
    std::vector<double> seconds = {};
    R initial_log_scale = R(0); ///< Vertex log prefactor plus the log norm of the input tensor.
    R unit_lnz = R(0);          ///< log Z per site of the input tensor alone, from its trace as `lnz`.
};

namespace detail
{

/// \brief What a flow keeps of a step.
template <uni20::Real R, class Storage> struct flow_step_result
{
    site_tensor<R, Storage> tensor; ///< The coarse tensor, normalized.
    R log_norm;                     ///< The logarithm of the norm it was divided by.
    step_cuts<R> cuts;
};

/// \brief One step of a flow: step, normalize, and call the step observer if there is one.
/// \details The pieces are released when `on_step` has returned.  Without a step observer they are released as
///          soon as the coarse tensor is glued, before it is exchanged back or normalized.
/// \throws std::invalid_argument As step, or if the coarse tensor has no positive finite norm.
template <cut_scalar R, class Storage, class StepObserver>
[[nodiscard]] flow_step_result<R, Storage> flow_step(site_tensor<R, Storage> const& t, half which,
                                                     cut_rule const& main_rule, cut_rule const& anti_rule,
                                                     StepObserver& on_step)
{
  using abelian_hotrg::detail::normalize;
  using uni20::math::log;
  if constexpr (!std::same_as<StepObserver, std::nullptr_t>)
  {
    auto result = which == half::first ? step(t, main_rule, anti_rule) : step_back(t, main_rule, anti_rule);
    R const norm = normalize(result.tensor);
    on_step(which, std::as_const(result), norm);
    return {std::move(result.tensor), log(norm), {std::move(result.main.cut), std::move(result.anti.cut)}};
  }
  else
  {
    // step_back would hold the pieces while it exchanges the coarse tensor back.
    auto without_pieces = [&](site_tensor<R, Storage> const& input) {
      auto result = step(input, main_rule, anti_rule);
      return flow_step_result<R, Storage>{
          std::move(result.tensor), R(0), {std::move(result.main.cut), std::move(result.anti.cut)}};
    };
    auto result = which == half::first ? without_pieces(t) : without_pieces(abelian_hotrg::exchange_axes(t));
    if (which == half::second) result.tensor = abelian_hotrg::exchange_axes(result.tensor);
    result.log_norm = log(normalize(result.tensor));
    return result;
  }
}

} // namespace detail

/// \brief Coarse-grain the tensor in place by rounds of `step` and `step_back` and report physical log Z per
///        original site.
/// \details Normalize by the Frobenius norm initially and after each step.  After r rounds the tensor is upright,
///          its frame that of the input, and stands for 4^r sites.  With the rounds counted from r = 0, entry
///          4 r + k of `schedule.moves` is, for k = 0 to 3, the first main, first anti, second main and second
///          anti cut of round r; a cut without an entry is made by `schedule.rule`.
///
///          The observer `observe(record, t)` receives the record and the normalized coarse tensor after every
///          round.  The arguments and the norm of the input tensor are checked before the tensor is touched: a
///          call refused for them leaves it as it was.  A throw from a round, its step observer included, leaves
///          the tensor normalized, as it stood after the last completed round, or as the normalized input if no
///          round was completed.  The observer is called when its round is complete.
///
///          The step observer `on_step(which, step, norm)` receives each step after its normalization, with
///          `half::first`, then `half::second`, both before the observer of the round.  `step` is a
///          `step_result<R, Storage> const&`: the normalized coarse tensor and the two cuts with their pieces,
///          for the second step those of the tensor with its axes exchanged (step_back).  `norm` is the
///          Frobenius norm the coarse tensor was divided by.  The pieces are released when `on_step` returns, so
///          those of the two steps of a round are never alive together; without a step observer they are released
///          before the coarse tensor is normalized.  The numbers of the flow do not depend on whether there is a
///          step observer.  The seconds of a round include the time spent in `on_step` and not the time spent in
///          `observe`.
///
///          The periodic trace of the coarse tensor is the partition function of the block it stands for, up to
///          truncation and a positive factor.  It can be negative when weights are.  The `lnz` of that round is
///          then NaN, or minus infinity for a trace of exactly zero, and the flow goes on: the norms, the cuts
///          and the `lnz` of later rounds do not depend on it.  The same holds for `unit_lnz` and the trace of
///          the input tensor.
/// \throws std::invalid_argument If `rounds` is negative, `log_prefactor` is not finite or has another precision
///         than the tensor, the method of `schedule.rule` is not svd, opposite faces of the tensor differ as spaces,
///         a key of `schedule.rule.sector_counts` or of an entry of `schedule.moves` is not a charge of the tensor's
///         symmetry, a tensor has no positive finite norm, or a cut keeps no state.
/// \param log_prefactor Logarithmic factor removed from one original site, the log_prefactor of its scaled_vertex.
template <cut_scalar R, class Storage, class Observer = std::nullptr_t, class StepObserver = std::nullptr_t>
[[nodiscard]] flow_record<R> flow(site_tensor<R, Storage>& t, R const& log_prefactor, cut_schedule const& schedule,
                                  int rounds, Observer observe = nullptr, StepObserver on_step = nullptr)
{
  using abelian_hotrg::detail::require;
  using uni20::math::log;
  require(rounds >= 0, "flow: a nonnegative number of rounds is required");
  require(uni20::isfinite(log_prefactor), "flow: a finite vertex log prefactor is required");
  auto const p = abelian_hotrg::detail::precision_of(t);
  auto const prefactor_precision = uni20::precision_of(log_prefactor);
  require(prefactor_precision.is_exact() || prefactor_precision == p,
          "flow: the vertex log prefactor and the tensor differ in precision");
  require(schedule.rule.method == abelian_hotrg::gram_cut::svd,
          "flow: a TRG cut is an SVD of the site tensor, so `method` must be svd");
  require(t.codomain().template space<0>() == t.domain().template space<1>(), "flow: the two horizontal faces differ");
  require(t.codomain().template space<1>() == t.domain().template space<0>(), "flow: the two vertical faces differ");
  abelian_hotrg::detail::require_charges_of(t.symmetry(), schedule.rule.sector_counts);
  for (auto const& move : schedule.moves)
    abelian_hotrg::detail::require_charges_of(t.symmetry(), move);

  flow_record<R> record;
  record.initial_log_scale = log_prefactor + log(abelian_hotrg::detail::normalize(t));
  record.unit_lnz = record.initial_log_scale + log(abelian_hotrg::torus_trace(t));
  R sum = record.initial_log_scale, weight = abelian_hotrg::detail::real<R>(1, p);
  for (int round = 0; round < rounds; ++round)
  {
    auto const start = std::chrono::steady_clock::now();
    auto const move = 4 * static_cast<std::size_t>(round);
    auto first = detail::flow_step(t, half::first, schedule.at(move), schedule.at(move + 1), on_step);
    auto second = detail::flow_step(first.tensor, half::second, schedule.at(move + 2), schedule.at(move + 3), on_step);
    t = std::move(second.tensor);

    record.log2_width.push_back(round + 1);
    record.log_norm_first.push_back(first.log_norm);
    record.log_norm_second.push_back(second.log_norm);
    weight /= abelian_hotrg::detail::real<R>(4, p);
    sum +=
        weight * (abelian_hotrg::detail::real<R>(2, p) * record.log_norm_first.back() + record.log_norm_second.back());
    record.lnz.push_back(sum + weight * log(abelian_hotrg::torus_trace(t)));
    record.cut_first.push_back(std::move(first.cuts));
    record.cut_second.push_back(std::move(second.cuts));
    record.seconds.push_back(std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
    if constexpr (!std::same_as<Observer, std::nullptr_t>) observe(record, t);
  }
  return record;
}

} // namespace uni20::examples::abelian_trg
