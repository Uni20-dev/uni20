// dense_trg.hpp -- a dense 2D TRG on the dense Tensor API, for ising_trg_example.cpp.
//
// TRG (Levin and Nave, Phys. Rev. Lett. 99, 120601 (2007)) coarse-grains a square-lattice tensor
// network by cutting every site tensor in two along a diagonal and contracting the four pieces
// that meet around a plaquette into one new site tensor.  The sites are coloured like a
// chessboard: A sites are cut along one diagonal, B sites along the other.  Each cut is a
// truncated SVD with a single global cut -- no symmetry, no per-sector allocation -- and the
// square root of the singular values on each piece.
//
// One step halves the number of sites: the lattice spacing grows by sqrt(2) and the lattice turns
// by 45 degrees.  Two steps double the spacing and turn the lattice by 90 degrees, so after an
// even number of steps a coarse tensor stands for an upright square block of the original lattice.
//
// A site tensor is stored as in dense_tensors.hpp, T[ym, xm, xp, yp], written [u, l, r, d] below.
// On the turned lattice the four legs of the new tensor are read CLOCKWISE from the north-west:
// l' = NW, u' = NE, r' = SE, d' = SW.
//
// `contract` never packs an operand, so every contraction below is written as a matrix product
// -- the surviving group leading or trailing, the summed group adjacent on both operands --
// which is what reaches GEMM.  Every regrouping in between is a `permute<>` view materialized
// as a column-major tensor (`dense_tensors::detail::permuted`).
//
// The step is written once for the two places of dense_tensors.hpp: host tensors of any real scalar
// type with an SVD provider, and, in a build with the CUDA, cuBLAS and cuSOLVER backends, CUDA
// tensors of float or double (`host_place`, `device_place`).  A step runs where its tensor lives:
// the regroupings, the exact or randomized SVD of a cut, the square roots taken
// into its two factors (`linalg::scale_columns`) and the contractions all dispatch on the
// tensor's storage.  What differs on a device:
//
//   * the singular values needed for a cut are read on the host, for the record and for
//     their square roots, which go back as one vector; the two factors never leave the device;
//   * the largest modulus is the square root of the largest entry of the squared tensor;
//   * the divide-and-conquer driver is LAPACK's and takes host tensors only;
//   * entry access (by design): the model tensor is built on the host and transferred, and the
//     flow's observer receives a host copy of the coarse tensor, whose transfer matrix it reads.
//
// The places, the timing counters, the transfer matrix of a coarse tensor and Onsager's free
// energy are those of dense_tensors.hpp.  dense_trg_reference.hpp holds the definitions the step is
// checked against, written as plain loops.
#pragma once

#include "dense_tensors.hpp"

#include <uni20/core/assume_exact.hpp>
#include <uni20/linalg/ops/contract.hpp>
#include <uni20/linalg/ops/nonsymmetric_eigen.hpp>
#include <uni20/linalg/ops/randomized_svd.hpp>
#include <uni20/linalg/ops/scale_columns.hpp>
#include <uni20/linalg/ops/svd.hpp>
#include <uni20/linalg/ops/truncated_svd.hpp>
#include <uni20/random/identity.hpp>
#include <uni20/tensor/copy.hpp>
#include <uni20/tensor/reductions.hpp>
#include <uni20/tensor/reshape.hpp>

#if UNI20_EXAMPLE_DENSE_HOTRG_DEVICE
#include <uni20/backend/cublas/execution.hpp>
#include <uni20/backend/cusolver/execution.hpp>
#include <uni20/linalg/elementwise_functions.hpp>
#include <uni20/tensor/transform.hpp>
#endif

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace uni20::examples::dense_trg
{

namespace tensors = uni20::examples::dense_tensors;

using tensors::axis_pair;
using tensors::host_place;
using tensors::idx;
using tensors::onsager_lnz;
using tensors::place_of;
using tensors::place_type;
using tensors::scaled_tensor;
using tensors::scaling_dimensions;
using tensors::seconds_spent;
using tensors::spent;
using tensors::tensor3;
using tensors::tensor4;
using tensors::torus_trace;
using tensors::wait_for;
#if UNI20_EXAMPLE_DENSE_HOTRG_DEVICE
using tensors::device_place;
#endif

/// \brief Which driver takes the SVD of a cut.
enum class split_method
{
  automatic, ///< Divide and conquer on supported host types, otherwise svd.
  svd,       ///< `linalg::truncated_svd`, default driver: LAPACK gesvd on the host, cuSOLVER gesvd on a device.
  dc_svd,    ///< Host LAPACK divide and conquer (gesdd) with the same truncation policy.
  rsvd       ///< Gaussian range finder, with the boundary cluster selected from the projected spectrum.
};

/// \brief Settings shared by the two diagonal cuts of a TRG step.
struct cut_options
{
    split_method method = split_method::automatic;
    double relative_cutoff = 0.0;
    std::uint64_t seed = 1;
    idx oversampling = 8;
    idx power_iterations = 3;
};

/// \brief A bond dimension no cut reaches.
/// \details With it only the relative cutoff decides what a cut keeps, which is how an untruncated
///          step is asked for.
inline constexpr std::size_t no_truncation = std::size_t{1} << 20;

/// \brief The relative cutoff of an untruncated flow at a working precision: 512 epsilon.
/// \details The cut of a block has a null space -- a bond of the coarse lattice carries no more
///          than the block's boundary does -- which the SVD returns as singular values of the
///          order of epsilon times the largest.  Carrying them would square the bond at every
///          step.  The cutoff is a fraction of the root of the sum of the squared singular values
///          (see `split`).
template <uni20::Real R> [[nodiscard]] double null_space_cutoff(uni20::Precision p)
{
  return 512.0 * static_cast<double>(uni20::numeric_limits<R>::epsilon(p));
}

/// \brief The diagonal a site tensor is cut along.
enum class diagonal
{
  main, ///< North-west to south-east: the pairs (u, l) | (r, d), the cut of an A site.
  anti  ///< North-east to south-west: the pairs (u, r) | (l, d), the cut of a B site.
};

namespace detail
{

inline void require(bool ok, char const* what)
{
  if (!ok) throw std::invalid_argument(std::string("dense_trg: ") + what);
}

} // namespace detail

// ---------------------------------------------------------------------------------------------
// the cut
// ---------------------------------------------------------------------------------------------

/// \brief The two pieces of a site tensor, with what the cut keeps and discards.
/// \details `gap` is (smallest kept - largest discarded) / smallest kept: 1 if nothing was
///          discarded, 0 if the smallest kept value is zero. It describes the adjusted cut.
template <uni20::Real R, class Place = host_place> struct split_result
{
    typename Place::template tensor<R, 3> upper; ///< The piece holding u: S1[u, l, m] (main), S3[u, r, m] (anti).
    typename Place::template tensor<R, 3> lower; ///< The piece holding d: S2[m, r, d] (main), S4[m, l, d] (anti).
    std::vector<R> S = {};                       ///< The kept singular values, descending.
    R discarded = R{0};                          ///< The discarded fraction of the sum of squared singular values.
    R gap = R{0};                                ///< The relative gap at the cut.
};

// One site tensor cut along a diagonal, T = upper . lower, targeting D singular values:
//
//   main cut, the pairs (u, l) | (r, d)                 anti cut, the pairs (u, r) | (l, d)
//
//          u                 u                                 u                    u
//          │                 │                                 │                    │
//      ┌───┴───┐         ┌───┴───┐                         ┌───┴───┐            ┌───┴───┐
//   l ─┤   T   ├─ r = l ─┤  S1   │                      l ─┤   T   ├─ r =       │  S3   ├─ r
//      └───┬───┘         └───┬───┘                         └───┬───┘            └───┬───┘
//          │                 │ m                               │                    │ m
//          d             ┌───┴───┐                             d                ┌───┴───┐
//                        │  S2   ├─ r                                        l ─┤  S4   │
//                        └───┬───┘                                              └───┬───┘
//                            │                                                      │
//                            d                                                      d
//
//   T[(u, l) ; (r, d)] = U S V^T,                       T[(u, r) ; (l, d)] = U S V^T,
//   S1 = U sqrt(S),  S2 = sqrt(S) V^T                   S3 = U sqrt(S),  S4 = sqrt(S) V^T
//
// A positive `relative_cutoff` sets the initial threshold as a fraction of the Frobenius
// norm. An untruncated flow uses this to leave out the numerical null space.
namespace detail
{

/// \brief Target D states and include a whole cluster crossing the cut.
template <uni20::Real R>
[[nodiscard]] uni20::linalg::SvdTruncationPolicy<R> cut_policy(std::size_t D, double relative_cutoff,
                                                               uni20::Precision p, R const* norm = nullptr)
{
  require(D > 0, "a positive bond dimension is required");
  require(relative_cutoff >= 0.0 && relative_cutoff < 1.0, "the relative cutoff lies in [0, 1)");
  uni20::linalg::SvdTruncationPolicy<R> policy{.minimum_retained_extent = 1, .maximum_retained_extent = D};
  if (relative_cutoff > 0.0)
  {
    R const fraction = uni20::scalar_at_precision<R>(uni20::assume_exact(relative_cutoff), p);
    // The projected spectrum does not include the full norm of the input.
    if (norm)
      policy.singular_value_cutoff = fraction * *norm;
    else
      policy.normalized_squared_singular_value_cutoff = fraction * fraction;
  }
  return policy;
}

/// \brief The entries of a rank-one tensor, read on the host.
template <uni20::Real R, class Values> [[nodiscard]] std::vector<R> on_host(Values const& values)
{
  std::vector<R> read;
  auto const append = [&read](auto const& host) {
    for (idx i = 0; i < host.extent(0); ++i)
      read.push_back(R(host[i]));
  };
#if UNI20_EXAMPLE_DENSE_HOTRG_DEVICE
  if constexpr (std::same_as<place_type<Values>, device_place>)
    append(uni20::to_host(values));
  else
#endif
    append(values);
  return read;
}

/// \brief The two pieces from the grouped factors U[a, b, k] and V^T[k, c, d] of a cut.
/// \details The square roots of the kept singular values go onto the columns of U and onto the
///          rows of V^T through matrix views in the same memory domain.
template <uni20::Real R, class Left, class Right, class Info>
[[nodiscard]] auto pieces(Left u, Right vh, std::vector<R> kept, Info const& info, uni20::Precision p)
{
  using Place = place_type<Left>;
  require(!kept.empty() && kept.front() > 0, "the tensor to cut is zero");
  idx const k = static_cast<idx>(kept.size());
  uni20::Tensor<R, 1> roots(uni20::uninitialized, k, p);
  for (idx m = 0; m < k; ++m)
    roots[m] = uni20::math::sqrt(kept[static_cast<std::size_t>(m)]);
  auto const absorb = [&](auto const& placed) {
    auto left = uni20::reshape_view(u, u.extent(0) * u.extent(1), k);
    auto right = uni20::reshape_view(vh, k, vh.extent(1) * vh.extent(2));
    uni20::linalg::scale_columns(left, placed);
    uni20::linalg::scale_columns(uni20::permute<1, 0>(right), placed);
    wait_for(u);
    wait_for(vh); // on a device the uploaded roots are alive until both scalings have finished
  };
#if UNI20_EXAMPLE_DENSE_HOTRG_DEVICE
  if constexpr (std::same_as<Place, device_place>)
    absorb(place_of(u).upload(roots));
  else
#endif
    absorb(roots);

  split_result<R, Place> result{.upper = std::move(u), .lower = std::move(vh)};
  result.S = std::move(kept);
  result.discarded = info.discarded_weight;
  if (!info.smallest_retained_singular_value || !info.largest_discarded_singular_value)
    result.gap = uni20::scalar_at_precision<R>(1, p); // nothing was discarded
  else if (*info.smallest_retained_singular_value > 0)
    result.gap = (*info.smallest_retained_singular_value - *info.largest_discarded_singular_value) /
                 *info.smallest_retained_singular_value;
  else
    result.gap = uni20::scalar_at_precision<R>(0, p); // the cut falls inside the null space
  return result;
}

// Return the whole projected spectrum, including a guard value for the gap
// and all extra Gaussian columns. Only the selected factors enter the step.
template <class Tensor4>
auto randomized_split(Tensor4 const& t, diagonal along, std::size_t D, cut_options const& cut, std::uint64_t round)
{
  using R = typename Tensor4::value_type;
  auto const p = uni20::precision_of(t);
  auto const grouped = along == diagonal::main ? tensors::detail::permuted<0, 1, 2, 3>(t, p)
                                               : tensors::detail::permuted<0, 2, 1, 3>(t, p);
  idx const a = grouped.extent(0), b = grouped.extent(1), c = grouped.extent(2), d = grouped.extent(3);
  auto const matrix = uni20::reshape_view(grouped, a * b, c * d);
  idx const limit = std::min(a * b, c * d);
  require(limit > 0, "a randomized cut needs a nonempty tensor");
  tensors::detail::lap const timer(spent().cut);
  R const norm = uni20::norm_host(matrix);
  require(uni20::isfinite(norm) && norm > 0, "a randomized cut needs a finite, nonzero Frobenius norm");
  auto const policy = cut_policy<R>(D, cut.relative_cutoff, p, &norm);
  idx const target = static_cast<idx>(std::min(D, static_cast<std::size_t>(limit)));
  auto const width = uni20::linalg::detail::randomized::sketch_width(a * b, c * d,
                                                                     {.rank = target < limit ? target + 1 : target,
                                                                      .oversampling = cut.oversampling,
                                                                      .power_iterations = cut.power_iterations});
  auto const identity = random::child(random::child(random::root(cut.seed), round), static_cast<std::uint64_t>(along));
  auto result = uni20::linalg::randomized_truncated_svd(
      matrix, {.rank = width, .oversampling = 0, .power_iterations = cut.power_iterations}, identity);
  auto values = on_host<R>(result.singular_values);
  auto info = uni20::linalg::select_svd_truncation<R>(values, policy);
  idx const k = static_cast<idx>(info.retained_rank);
  require(k < width || width == limit,
          "the boundary cluster reaches the end of the sketch. Increase --oversampling or use --svd=svd");
  values.resize(info.retained_rank);
  // Scale before squaring. Subtraction loses relative accuracy for a tiny discarded weight.
  uni20::linalg::detail::CompensatedNonnegativeSum<R> retained;
  for (auto const& value : values)
  {
    R const ratio = value / norm;
    retained.add(ratio * ratio);
  }
  auto const zero = uni20::scalar_at_precision<R>(0, p);
  info.discarded_weight = k == limit ? zero : std::max(zero, R(1 - retained.value()));

  // The leading columns of U are contiguous. V^T needs a strided prefix copy.
  auto& u = result.left_singular_vectors;
  using U = std::remove_cvref_t<decltype(u)>;
  static_assert(std::same_as<typename U::layout_type, uni20::ColumnMajor>);
  u.replace_mapping(typename U::mapping_type{typename U::extents_type{a * b, k}});
  auto vh = place_of(t).template make<R>(p, k, c * d);
  uni20::linalg::detail::copy_prefix(vh, result.right_singular_vectors_adjoint);
  wait_for(u);
  wait_for(vh);
  return pieces(uni20::reshape(std::move(u), a, b, k), uni20::reshape(std::move(vh), k, c, d), std::move(values), info,
                p);
}

} // namespace detail

/// \brief Cut a site tensor in two along a diagonal, keeping the boundary cluster at rank D.
/// \details The tensor may be on the host or, in a CUDA build, on a device; the pieces are in the
///          same place. A positive `relative_cutoff` sets the initial threshold as a fraction
///          of the Frobenius norm before resolving ties.
/// \throws std::invalid_argument for D = 0, a cutoff outside [0, 1), a zero tensor, and the
///         dc-svd driver on a device or in a scalar type without it. A randomized cut also
///         refuses an unresolved cluster at the edge of a partial sketch.
template <class Tensor4>
[[nodiscard]] inline auto
split(Tensor4 const& t, diagonal along, std::size_t D, cut_options cut = {},
      std::uint64_t round = 0) -> split_result<typename Tensor4::value_type, place_type<Tensor4>>
{
  using R = typename Tensor4::value_type;
  using Place = place_type<Tensor4>;
  auto const p = uni20::precision_of(t);
  if (cut.method == split_method::rsvd) return detail::randomized_split(t, along, D, cut, round);

  auto const policy = detail::cut_policy<R>(D, cut.relative_cutoff, p);

  uni20::linalg::SvdOptions options;
  constexpr bool supports_dc = std::same_as<Place, host_place> && tensors::divide_and_conquer_supported<R>;
  if (cut.method == split_method::dc_svd || (cut.method == split_method::automatic && supports_dc))
  {
    if constexpr (supports_dc)
      options.driver = uni20::linalg::SvdDriver::DivideAndConquer;
    else
      throw std::invalid_argument(std::same_as<Place, host_place>
                                      ? "dense_trg: the dc-svd cut needs a LAPACK scalar; use svd"
                                      : "dense_trg: the dc-svd cut runs only on host tensors");
  }
  tensors::detail::lap const timer(spent().cut);
  bool const main = along == diagonal::main;
  auto decomposition =
      uni20::linalg::truncated_svd(t, std::array{0, main ? 1 : 2}, std::array{main ? 2 : 1, 3}, policy, options);
  wait_for(decomposition.left_singular_vectors);
  wait_for(decomposition.right_singular_vectors_adjoint);
  return detail::pieces(std::move(decomposition.left_singular_vectors),
                        std::move(decomposition.right_singular_vectors_adjoint),
                        detail::on_host<R>(decomposition.singular_values), decomposition.truncation, p);
}

// ---------------------------------------------------------------------------------------------
// the plaquette
// ---------------------------------------------------------------------------------------------

// On the lattice every A site is cut along its main diagonal and every B site along its anti
// diagonal.  A plaquette whose top-left corner is an A site receives one piece from each of its
// four corners and becomes a new site; the other plaquettes receive none and become the
// plaquettes of the new lattice.
//
//            l'                               u'
//              ╲                             ╱
//               ╲ m                       m ╱
//             ┌───┴───┐       a       ┌───┴───┐
//      A site │  S2   ├───────────────┤  S4   │ B site         a = S2.r ─ S4.l
//             └───┬───┘               └───┬───┘                b = S2.d ─ S3.u
//                 │ b                     │ c                  c = S4.d ─ S1.u
//             ┌───┴───┐       e       ┌───┴───┐                e = S3.r ─ S1.l
//      B site │  S3   ├───────────────┤  S1   │ A site
//             └───┬───┘               └───┬───┘
//               ╱ m                       m ╲
//              ╱                             ╲
//            d'                               r'
//
//   T'[u', l', r', d'] = sum_{a, b, c, e} S2[l', a, b] S4[u', a, c] S1[c, e, r'] S3[b, e, d']
//
// S1, S2 are the pieces of one main cut and S3, S4 of one anti cut.  The two cuts may be those of
// different tensors, an A site and a B site, and then a, b, c, e may all differ in dimension.
//
// Every summed index joins a right leg to a left leg or a down leg to an up leg, as the bonds of
// a square lattice do.  The four open legs are the SVD bonds, and each piece keeps the one
// neighbour it had: r' and l' belong to the two pieces of one A site, d' and u' to the two pieces
// of one B site.
//
// The order is (S2 S4) (S3 S1): two chi^5 products and one chi^6 product in time, chi^4 in memory.
/// \brief Contract the four pieces around a plaquette into the coarse site tensor T'[u', l', r', d'].
/// \details `u'` and `d'` have the rank of the anti cut, `l'` and `r'` that of the main cut.
/// \throws std::invalid_argument if the two pieces of a cut differ in rank or two legs of a bond
///         differ in dimension.
template <class Tensor3>
[[nodiscard]] inline auto glue(Tensor3 const& s1, Tensor3 const& s2, Tensor3 const& s3, Tensor3 const& s4)
{
  using R = typename Tensor3::value_type;
  auto const p = uni20::precision_of(s1);
  auto const place = place_of(s1);
  idx const a = s2.extent(1), b = s2.extent(2), c = s1.extent(0), e = s1.extent(1);
  idx const ka = s1.extent(2), kb = s3.extent(2);
  detail::require(s2.extent(0) == ka, "glue: the two pieces of the main cut differ in rank");
  detail::require(s4.extent(0) == kb, "glue: the two pieces of the anti cut differ in rank");
  detail::require(s4.extent(1) == a, "glue: S2.r and S4.l differ in dimension");
  detail::require(s3.extent(0) == b, "glue: S2.d and S3.u differ in dimension");
  detail::require(s4.extent(2) == c, "glue: S4.d and S1.u differ in dimension");
  detail::require(s3.extent(1) == e, "glue: S3.r and S1.l differ in dimension");
  using std::array;

  // Each contraction output is written by a beta = 0 contraction before it is read.
  // top[l', b, u', c] = sum_a S2[l', b, a] S4[a, u', c]
  auto const top = [&] {
    auto const s2_dr = tensors::detail::permuted<0, 2, 1>(s2, p); // [l', b, a]
    auto const s4_lm = tensors::detail::permuted<1, 0, 2>(s4, p); // [a, u', c]
    auto joined = place.template make<R>(p, ka, b, kb, c);
    {
      tensors::detail::lap const timer(spent().contract);
      uni20::linalg::contract(joined, uni20::scalar_at_precision<R>(1, p), s2_dr, s4_lm, array<axis_pair, 1>{{{2, 0}}},
                              uni20::scalar_at_precision<R>(0, p), p);
      wait_for(joined);
    }
    return tensors::detail::permuted<2, 0, 1, 3>(joined, p); // [u', l', b, c]
  }();
  // bottom[b, d', c, r'] = sum_e S3[b, d', e] S1[e, c, r']
  auto const bottom = [&] {
    auto const s3_mr = tensors::detail::permuted<0, 2, 1>(s3, p); // [b, d', e]
    auto const s1_lu = tensors::detail::permuted<1, 0, 2>(s1, p); // [e, c, r']
    auto joined = place.template make<R>(p, b, kb, c, ka);
    {
      tensors::detail::lap const timer(spent().contract);
      uni20::linalg::contract(joined, uni20::scalar_at_precision<R>(1, p), s3_mr, s1_lu, array<axis_pair, 1>{{{2, 0}}},
                              uni20::scalar_at_precision<R>(0, p), p);
      wait_for(joined);
    }
    return tensors::detail::permuted<0, 2, 3, 1>(joined, p); // [b, c, r', d']
  }();

  // T'[u', l', r', d'] = sum_{b, c} top bottom
  auto coarse = place.template make<R>(p, kb, ka, ka, kb);
  {
    tensors::detail::lap const timer(spent().contract);
    uni20::linalg::contract(coarse, uni20::scalar_at_precision<R>(1, p), top, bottom,
                            array<axis_pair, 2>{{{2, 0}, {3, 1}}}, uni20::scalar_at_precision<R>(0, p), p);
    wait_for(coarse);
  }
  return coarse;
}

// ---------------------------------------------------------------------------------------------
// the step
// ---------------------------------------------------------------------------------------------

/// \brief One coarse tensor and the two cuts it was made of.
template <uni20::Real R, class Place = host_place> struct step_result
{
    typename Place::template tensor<R, 4> T; ///< [ym, xm, xp, yp] on the turned lattice, divided by `norm`.
    split_result<R, Place> main; ///< The cut of the A tensor: S1[u, l, m], S2[m, r, d], its singular values.
    split_result<R, Place> anti; ///< The cut of the B tensor: S3[u, r, m], S4[m, l, d], its singular values.
    R norm = R{0};               ///< The largest modulus the coarse tensor was divided by.
    R discarded = R{0};          ///< The larger of the two cuts' discarded fractions.
    R gap = R{0};                ///< The smaller of the two cuts' gaps.
};

/// \brief The largest modulus of an entry.
/// \details A coarse tensor is not positive: the SVD's signs are its own.
template <uni20::Real R> [[nodiscard]] inline R largest_modulus(tensor4<R> const& t)
{
  auto const p = uni20::precision_of(t);
  R largest = uni20::scalar_at_precision<R>(0, p);
  for (auto const& value : t.storage())
    largest = std::max(largest, uni20::math::abs(R(value)));
  return largest;
}

#if UNI20_EXAMPLE_DENSE_HOTRG_DEVICE
/// \brief The same for a CUDA tensor, which has no element access and no reduction over moduli.
/// \details The square root of the largest entry of the squared tensor, read as one host scalar.
template <uni20::Real R> [[nodiscard]] inline R largest_modulus(uni20::CudaTensor<R, 4> const& t)
{
  auto squared =
      place_of(t).template make<R>(uni20::precision_of(t), t.extent(0), t.extent(1), t.extent(2), t.extent(3));
  uni20::assign_transform(squared, uni20::linalg::square{}, t);
  return std::sqrt(uni20::maximum_host(squared));
}
#endif

/// \brief One TRG step of a chessboard of two site tensors with a global rank target D.
/// \details The A sites carry `a`, cut along the main diagonal; the B sites carry `b`, cut along
///          the anti diagonal.  Then the plaquette and a division by the largest modulus.  The
///          result lives on the lattice turned by 45 degrees, its legs read clockwise from the
///          north-west.  Both tensors may be on the host or, in a CUDA build, on a device; the
///          result is in the same place.
/// \throws std::invalid_argument if two legs of one of the four bonds A.r - B.l, A.d - B.u,
///         B.d - A.u, B.r - A.l differ in dimension, if the two tensors differ in precision, if
///         the coarse tensor is zero, and for whatever `split` refuses.
template <class Tensor4>
[[nodiscard]] inline auto
step(Tensor4 const& a, Tensor4 const& b, std::size_t D, cut_options cut = {},
     std::uint64_t round = 0) -> step_result<typename Tensor4::value_type, place_type<Tensor4>>
{
  using R = typename Tensor4::value_type;
  detail::require(a.extent(2) == b.extent(1), "step: A.r and B.l differ in dimension");
  detail::require(a.extent(3) == b.extent(0), "step: A.d and B.u differ in dimension");
  detail::require(b.extent(3) == a.extent(0), "step: B.d and A.u differ in dimension");
  detail::require(b.extent(2) == a.extent(1), "step: B.r and A.l differ in dimension");
  detail::require(uni20::precision_of(a) == uni20::precision_of(b), "step: the two tensors differ in precision");
  auto main = split(a, diagonal::main, D, cut, round);
  auto anti = split(b, diagonal::anti, D, cut, round);
  auto coarse = glue(main.upper, main.lower, anti.upper, anti.lower);
  R const discarded = std::max(main.discarded, anti.discarded), gap = std::min(main.gap, anti.gap);
  step_result<R, place_type<Tensor4>> result{
      .T = std::move(coarse), .main = std::move(main), .anti = std::move(anti), .discarded = discarded, .gap = gap};
  result.norm = largest_modulus(result.T);
  detail::require(result.norm > 0, "step: the coarse tensor is zero");
  tensors::scale(result.T, R(1 / result.norm));
  return result;
}

/// \brief One TRG step of a uniform lattice: `step(t, t, D, cut, round)`.
/// \throws std::invalid_argument if the opposite faces of `t` differ in dimension (`t` needs equal
///         opposite faces), and as the step of two tensors does.
template <class Tensor4>
[[nodiscard]] inline auto step(Tensor4 const& t, std::size_t D, cut_options cut = {}, std::uint64_t round = 0)
{
  detail::require(t.extent(0) == t.extent(3) && t.extent(1) == t.extent(2), "step: opposite faces differ in dimension");
  return step(t, t, D, cut, round);
}

/// \brief The tensor after two steps with its legs relabelled so that it is upright: T[u, l, r, d] = t[r, u, d, l].
/// \details Two steps turn the frame by a quarter turn. New u is old l, new l is old d, new r is old u,
///          new d is old r. A copy in the same place; no number changes.
template <class Tensor4> [[nodiscard]] inline auto rotate_back(Tensor4 const& t)
{
  return tensors::detail::permuted<1, 3, 0, 2>(t, uni20::precision_of(t));
}

// ---------------------------------------------------------------------------------------------
// the ladder
// ---------------------------------------------------------------------------------------------

/// \brief One record per step; after step k a coarse tensor stands for 2^k sites.
template <uni20::Real R> struct flow_record
{
    std::vector<int> log2_sites = {};
    std::vector<idx> bond_y = {}, bond_x = {};
    std::vector<R> log_norm = {}, discarded = {}, gap = {};
    std::vector<R> lnz = {}; // log Z per original lattice site
    std::vector<double> seconds = {}, seconds_contract = {}, seconds_regroup = {}, seconds_cut = {};
    R initial_log_scale;
    R unit_lnz;
    tensor4<R> T0;
};

/// \brief Coarse-grain normalized tensors, retaining removed scales as logarithms.
/// \details One step doubles the sites a tensor stands for. No lattice extent or normalization
///          product is formed. The finite input tensor is normalized before its first cut.
///          After step k, log Z per site is that of the torus of 2^k sites a single coarse tensor
///          closes into: the upright 2^(k/2) x 2^(k/2) torus for even k, a torus turned by 45
///          degrees for odd k. Its periodic trace must be positive for the logarithm.
///          The observer receives the current record and its normalized coarse tensor.
///          `Place` is where the coarse tensors live (host_place, or device_place in a CUDA build).
///          The model tensor is normalized on the host and placed once; the record's `T0`,
///          and the tensor given to the observer, are on the host.
template <class Place = host_place, uni20::Real R, class Observer = std::nullptr_t>
[[nodiscard]] flow_record<R> flow(scaled_tensor<R> unit, std::size_t D, int steps, Observer observe = nullptr,
                                  cut_options cut = {})
{
  detail::require(steps >= 0 && D > 0, "nonnegative steps and positive bond dimension required");
  auto const p = uni20::precision_of(unit.tensor);
  detail::require(!p.is_exact(), "finite working precision required");
  R norm = uni20::scalar_at_precision<R>(0, p);
  for (auto const& value : unit.tensor.storage())
  {
    detail::require(uni20::isfinite(value), "the input tensor must be finite");
    norm = std::max(norm, uni20::math::abs(value));
  }
  detail::require(norm > 0 && uni20::isfinite(unit.log_scale), "nonzero tensor and finite log scale required");
  // Divide directly: the reciprocal of a tiny finite norm could overflow.
  for (auto& value : unit.tensor.storage())
    value /= norm;
  R const initial = unit.log_scale + uni20::math::log(norm);
  R const unit_lnz = initial + uni20::math::log(torus_trace(unit.tensor));
  flow_record<R> record{.initial_log_scale = initial, .unit_lnz = unit_lnz, .T0 = std::move(unit.tensor)};
  R sum = initial, weight = uni20::scalar_at_precision<R>(1, p);
  [[maybe_unused]] Place const place{}; // where a host input is placed
  auto ladder = [&](auto& T) {
    for (int count = 0; count < steps; ++count)
    {
      auto const start = std::chrono::steady_clock::now();
      seconds_spent const before = spent();
      auto next = step(T, D, cut, static_cast<std::uint64_t>(count));
      T = std::move(next.T);
      record.log2_sites.push_back(count + 1);
      record.bond_y.push_back(T.extent(0));
      record.bond_x.push_back(T.extent(1));
      record.log_norm.push_back(uni20::math::log(next.norm));
      weight /= 2;
      sum += weight * record.log_norm.back();
      R const trace = torus_trace(T);
      detail::require(trace > 0, "flow: the periodic trace of the coarse tensor is not positive");
      record.lnz.push_back(sum + weight * uni20::math::log(trace));
      record.discarded.push_back(next.discarded);
      record.gap.push_back(next.gap);
      wait_for(T);
      record.seconds.push_back(std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
      record.seconds_contract.push_back(spent().contract - before.contract);
      record.seconds_regroup.push_back(spent().regroup - before.regroup);
      record.seconds_cut.push_back(spent().cut - before.cut);
      if constexpr (!std::same_as<Observer, std::nullptr_t>)
      {
        if constexpr (std::same_as<Place, host_place>)
          observe(record, T);
#if UNI20_EXAMPLE_DENSE_HOTRG_DEVICE
        else
        {
          // The record's T0 is the latest tensor in both places when the observer runs.
          record.T0 = uni20::to_host(T);
          observe(record, record.T0);
        }
#endif
      }
    }
  };
  if constexpr (std::same_as<Place, host_place>) ladder(record.T0);
#if UNI20_EXAMPLE_DENSE_HOTRG_DEVICE
  else
  {
    auto T = place.upload(record.T0);
    ladder(T);
    // With an observer, every step has already downloaded T into T0.
    if constexpr (std::same_as<Observer, std::nullptr_t>) record.T0 = uni20::to_host(T);
  }
#endif
  return record;
}

// ---------------------------------------------------------------------------------------------
// the transfer matrix of a coarse tensor
// ---------------------------------------------------------------------------------------------

/// \brief The spectrum of the transfer matrix of a coarse tensor.
template <uni20::Real R> struct ring_result
{
    std::vector<R> eigenvalues; ///< Real parts, descending.
    R imaginary = R{0};         ///< max |Im lambda| / max |Re lambda|; zero when the spectrum is real.
};

/// \brief The spectrum of `dense_tensors::ring_matrix`, M[ym, yp] = sum over x of T[ym, x, x, yp].
/// \details The two legs of one bond of a coarse tensor are the two pieces of one cut, U sqrt(S)
///          on one side and sqrt(S) V^T on the other, so M is the transfer matrix of the block in
///          a basis that is not orthogonal: it is similar to a symmetric matrix but is not
///          symmetric itself.  Its eigenvalues are therefore taken by the nonsymmetric solver,
///          and `imaginary` reports how far from real they came out: read it before the
///          eigenvalues.
template <uni20::Real R> [[nodiscard]] inline ring_result<R> ring_levels(tensor4<R> const& t)
{
  auto const p = uni20::precision_of(t);
  uni20::Tensor<R, 2> ring = tensors::ring_matrix(t);
  idx const dim = ring.extent(0);
  detail::require(dim == ring.extent(1), "ring_levels: the ym and yp legs differ in dimension");

  using complex = uni20::complex<R>;
  std::vector<complex> values(static_cast<std::size_t>(dim), complex(uni20::scalar_at_precision<R>(0, p)));
  uni20::Tensor<complex, 2> unused(1, 1, p);
  uni20::linalg::nonsymmetric_eigen(ring, std::span<complex>(values), unused, false, p);

  ring_result<R> result;
  result.eigenvalues.reserve(values.size());
  R largest = uni20::scalar_at_precision<R>(0, p), worst = largest;
  for (complex const& value : values)
  {
    result.eigenvalues.push_back(R(value.real()));
    largest = std::max(largest, uni20::math::abs(R(value.real())));
    worst = std::max(worst, uni20::math::abs(R(value.imag())));
  }
  std::sort(result.eigenvalues.begin(), result.eigenvalues.end(), [](R const& x, R const& y) { return x > y; });
  result.imaginary = largest > 0 ? worst / largest : uni20::scalar_at_precision<R>(0, p);
  return result;
}

} // namespace uni20::examples::dense_trg
