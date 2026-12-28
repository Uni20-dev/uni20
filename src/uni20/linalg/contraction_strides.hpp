#pragma once

/**
 * \file contraction_strides.hpp
 * \ingroup linalg
 * \brief Stride grouping and direct-GEMM projections for tensor contraction.
 */

#include <uni20/common/static_vector.hpp>
#include <uni20/common/trace.hpp>
#include <uni20/core/types.hpp>
#include <uni20/linalg/contraction_axes.hpp>
#include <uni20/linalg/operation_tags.hpp>
#include <uni20/mdspan/concepts.hpp>
#include <uni20/mdspan/mdspan.hpp>
#include <uni20/mdspan/mdspec.hpp>
#include <uni20/mdspan/strides.hpp>
#include <uni20/tensor/output.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <optional>
#include <span>
#include <type_traits>
#include <utility>

namespace uni20::linalg
{

/// \brief M, N, and K stride groups for a normalized pairwise contraction.
/// \details M dimensions pair left-input and output strides, N dimensions
///          pair right-input and output strides, and K dimensions pair the
///          two input strides. Dimensions merge only when both participating
///          mappings admit the same linearization.
template <std::size_t LhsRank, std::size_t RhsRank, std::size_t ContractedRank> struct ContractionStrideGroups
{
    using axes_type = ContractionAxes<LhsRank, RhsRank, ContractedRank>;

    static_vector<extent_strides<2>, axes_type::lhs_surviving_rank> m;
    static_vector<extent_strides<2>, axes_type::rhs_surviving_rank> n;
    static_vector<extent_strides<2>, axes_type::contracted_rank> k;
};

/// \brief Build jointly merged M, N, and K stride groups without acquiring data handles.
template <
    std::size_t LhsRank, std::size_t RhsRank, std::size_t ContractedRank,
    uni20::MutableRankedStridedMdspecLike<ContractionAxes<LhsRank, RhsRank, ContractedRank>::output_rank> OutputMdspec,
    uni20::RankedStridedMdspecLike<LhsRank> LhsMdspec, uni20::RankedStridedMdspecLike<RhsRank> RhsMdspec>
[[nodiscard]] auto make_contraction_stride_groups(OutputMdspec const& output, LhsMdspec const& lhs,
                                                  RhsMdspec const& rhs,
                                                  ContractionAxes<LhsRank, RhsRank, ContractedRank> const& axes)
    -> ContractionStrideGroups<LhsRank, RhsRank, ContractedRank>
{
  DEBUG_PRECONDITION(uni20::tensor_extents_equal(output.extents(), contraction_output_extents(lhs, rhs, axes)),
                     "contraction output extents do not match the surviving input axes");

  using axes_type = ContractionAxes<LhsRank, RhsRank, ContractedRank>;
  ContractionStrideGroups<LhsRank, RhsRank, ContractedRank> result;
  if constexpr (axes_type::lhs_surviving_rank > 0)
  {
    for (std::size_t index = 0; index < axes.lhs_surviving.size(); ++index)
    {
      auto const lhs_axis = axes.lhs_surviving[index];
      result.m.emplace_back(lhs.extent(lhs_axis), lhs.stride(lhs_axis), output.stride(index));
    }
  }
  if constexpr (axes_type::rhs_surviving_rank > 0)
  {
    for (std::size_t index = 0; index < axes.rhs_surviving.size(); ++index)
    {
      auto const rhs_axis = axes.rhs_surviving[index];
      auto const output_axis = axes.lhs_surviving.size() + index;
      result.n.emplace_back(rhs.extent(rhs_axis), rhs.stride(rhs_axis), output.stride(output_axis));
    }
  }
  if constexpr (ContractedRank > 0)
  {
    for (std::size_t index = 0; index < ContractedRank; ++index)
    {
      auto const lhs_axis = axes.lhs_contracted[index];
      auto const rhs_axis = axes.rhs_contracted[index];
      result.k.emplace_back(lhs.extent(lhs_axis), lhs.stride(lhs_axis), rhs.stride(rhs_axis));
    }
  }

  merge_strides_right(result.m);
  merge_strides_right(result.n);
  merge_strides_right(result.k);
  return result;
}

/// \brief Extents and strides for one rank-two projection of a contraction operand.
struct ContractionMatrixProjection
{
    std::array<uni20::index_type, 2> extents{};
    std::array<uni20::index_type, 2> strides{};
};

/// \brief Handle-independent projection of a contraction to one GEMM.
struct DirectContractionGemmPlan
{
    ContractionMatrixProjection output;
    ContractionMatrixProjection lhs;
    ContractionMatrixProjection rhs;
};

namespace detail::contraction_strides
{
inline auto offsets_for(std::span<extent_strides<3> const> axes, std::size_t ordinal) -> std::array<index_type, 3>
{
  std::array<index_type, 3> offsets{};
  for (auto const& axis : axes)
  {
    auto const index = static_cast<index_type>(ordinal % axis.extent);
    ordinal /= axis.extent;
    for (std::size_t operand = 0; operand < offsets.size(); ++operand)
      offsets[operand] += index * axis.strides[operand];
  }
  return offsets;
}
} // namespace detail::contraction_strides

/// \brief A regular GEMM batch and any remaining free dimensions that enumerate disjoint batches.
template <std::size_t Rank> struct LoopedContractionGemmPlan
{
    DirectContractionGemmPlan gemm{};
    gemm_batch_op batch{};
    // Strides are in elements, in output, lhs, rhs order.
    static_vector<extent_strides<3>, Rank> outer;
    std::size_t batch_count = 0;

    [[nodiscard]] auto outer_offsets(std::size_t ordinal) const -> std::array<index_type, 3>
    {
      return detail::contraction_strides::offsets_for({outer.data(), outer.size()}, ordinal);
    }
};

namespace detail::contraction_strides
{

struct GroupedDimension
{
    uni20::index_type extent = 1;
    std::array<uni20::index_type, 2> strides{1, 1};
};

template <std::size_t Capacity>
[[nodiscard]] auto grouped_dimension(static_vector<extent_strides<2>, Capacity> const& group,
                                     std::size_t index = 0) -> GroupedDimension
{
  if constexpr (Capacity > 0)
  {
    if (!group.empty())
    {
      auto const& dimension = group[index];
      return {.extent = dimension.extent,
              .strides = dimension.extent <= 1 ? std::array<index_type, 2>{1, 1} : dimension.strides};
    }
  }
  return {};
}

[[nodiscard]] inline bool projection_is_directly_strided(ContractionMatrixProjection const& projection) noexcept
{
  // Current no-copy GEMM projections require strictly positive strides.
  // BLAS matrix operands use forward storage. A zero stride normally represents a
  // broadcast dimension. A zero-sized layout_right operand can also report a
  // zero surviving-axis stride: K == 0 is mathematically valid, but this
  // planner deliberately declines that representation. The current host
  // backend list then falls through to CPU reference, which applies C = beta*C
  // without reading either input.
  for (std::size_t axis = 0; axis < 2; ++axis)
  {
    if (projection.extents[axis] < 0 || projection.strides[axis] <= 0) return false;
  }
  // Unit-stride requirements belong to the selected GEMM provider.
  return true;
}

[[nodiscard]] inline auto try_make_direct_gemm_plan(GroupedDimension const& m, GroupedDimension const& n,
                                                    GroupedDimension const& k)
    -> std::optional<DirectContractionGemmPlan>
{
  DirectContractionGemmPlan plan{.output = {.extents = {m.extent, n.extent}, .strides = {m.strides[1], n.strides[1]}},
                                 .lhs = {.extents = {m.extent, k.extent}, .strides = {m.strides[0], k.strides[0]}},
                                 .rhs = {.extents = {k.extent, n.extent}, .strides = {k.strides[1], n.strides[0]}}};
  if (!projection_is_directly_strided(plan.output) || !projection_is_directly_strided(plan.lhs) ||
      !projection_is_directly_strided(plan.rhs))
    return std::nullopt;
  return plan;
}

template <class Mdspec> consteval bool can_offset_contraction_mdspec()
{
  using span_type = std::remove_cvref_t<Mdspec>;
  if constexpr (uni20::MdspanLike<span_type>)
  {
    using accessor_type = typename span_type::accessor_type;
    using offset_accessor_type = typename accessor_type::offset_policy;
    return uni20::detail::MappingAccessor<offset_accessor_type,
                                          layout_stride::mapping<dextents<typename span_type::index_type, 2>>>&&
      requires(span_type & span, uni20::index_type displacement)
    {
      requires std::same_as<typename offset_accessor_type::element_type, typename span_type::element_type>;
      requires std::constructible_from<offset_accessor_type, accessor_type const&>;
      {span.accessor().offset(span.data_handle(), static_cast<typename span_type::offset_type>(displacement))}
          ->std::convertible_to<typename offset_accessor_type::data_handle_type>;
    };
  }
  else
  {
    using descriptor_type = typename span_type::data_descriptor_type;
    return requires(descriptor_type const& descriptor, std::size_t offset) {
      { descriptor.offset_by(offset) } -> std::same_as<descriptor_type>;
    };
  }
}

} // namespace detail::contraction_strides

/// \brief Try to collapse merged contraction groups to three rank-two GEMM operands.
/// \return A direct plan when every group has at most one dimension and each
///         mapping is unique and its projected matrix has positive strides.
///         The selected GEMM provider decides whether it accepts those strides.
template <
    std::size_t LhsRank, std::size_t RhsRank, std::size_t ContractedRank,
    uni20::MutableRankedStridedMdspecLike<ContractionAxes<LhsRank, RhsRank, ContractedRank>::output_rank> OutputMdspec,
    uni20::RankedStridedMdspecLike<LhsRank> LhsMdspec, uni20::RankedStridedMdspecLike<RhsRank> RhsMdspec>
[[nodiscard]] auto try_make_direct_contraction_gemm_plan(OutputMdspec const& output, LhsMdspec const& lhs,
                                                         RhsMdspec const& rhs,
                                                         ContractionAxes<LhsRank, RhsRank, ContractedRank> const& axes)
    -> std::optional<DirectContractionGemmPlan>
{
  if (!output.mapping().is_unique() || !lhs.mapping().is_unique() || !rhs.mapping().is_unique()) return std::nullopt;

  auto groups = make_contraction_stride_groups(output, lhs, rhs, axes);
  if (groups.m.size() > 1 || groups.n.size() > 1 || groups.k.size() > 1) return std::nullopt;

  auto const m = detail::contraction_strides::grouped_dimension(groups.m);
  auto const n = detail::contraction_strides::grouped_dimension(groups.n);
  auto const k = detail::contraction_strides::grouped_dimension(groups.k);

  return detail::contraction_strides::try_make_direct_gemm_plan(m, n, k);
}

/// \brief Project one M, N and K dimension to matrices and batch over the remaining free indices.
/// \details Prefer a conventional leading-dimension projection when available, then the fewest
///          matrix products and batch dispatches.
template <
    std::size_t LhsRank, std::size_t RhsRank, std::size_t ContractedRank,
    uni20::MutableRankedStridedMdspecLike<ContractionAxes<LhsRank, RhsRank, ContractedRank>::output_rank> OutputMdspec,
    uni20::RankedStridedMdspecLike<LhsRank> LhsMdspec, uni20::RankedStridedMdspecLike<RhsRank> RhsMdspec>
[[nodiscard]] auto try_make_looped_contraction_gemm_plan(OutputMdspec const& output, LhsMdspec const& lhs,
                                                         RhsMdspec const& rhs,
                                                         ContractionAxes<LhsRank, RhsRank, ContractedRank> const& axes)
    -> std::optional<LoopedContractionGemmPlan<LhsRank + RhsRank - 2 * ContractedRank>>
{
  using Plan = LoopedContractionGemmPlan<LhsRank + RhsRank - 2 * ContractedRank>;
  using namespace detail::contraction_strides;
  if (!output.mapping().is_unique() || !lhs.mapping().is_unique() || !rhs.mapping().is_unique()) return std::nullopt;

  auto const groups = make_contraction_stride_groups(output, lhs, rhs, axes);
  if (groups.k.size() > 1 || (groups.m.size() <= 1 && groups.n.size() <= 1)) return std::nullopt;
  if (output.empty()) return Plan{};

  auto const k = grouped_dimension(groups.k);
  std::optional<Plan> best;
  std::pair<bool, index_type> best_score{};
  // An empty free group contributes a singleton matrix dimension.
  for (std::size_t mi = 0; mi < std::max(std::size_t{1}, groups.m.size()); ++mi)
    for (std::size_t ni = 0; ni < std::max(std::size_t{1}, groups.n.size()); ++ni)
    {
      auto const m = grouped_dimension(groups.m, mi);
      auto const n = grouped_dimension(groups.n, ni);
      auto gemm = try_make_direct_gemm_plan(m, n, k);
      if (!gemm) continue;
      // Keep an available ordinary BLAS path when another choice of free axes
      // would require general-stride GEMM. Both kinds remain dispatchable.
      auto has_unit_axis = [](auto const& matrix) { return matrix.strides[0] == 1 || matrix.strides[1] == 1; };
      bool const conventional = has_unit_axis(gemm->output) && has_unit_axis(gemm->lhs) && has_unit_axis(gemm->rhs);
      std::pair const score{conventional, m.extent * n.extent};
      if (score < best_score) continue;

      Plan plan;
      plan.gemm = *gemm;
      for (std::size_t i = 0; i < groups.m.size(); ++i)
      {
        auto const& g = groups.m[i];
        if (i != mi) plan.outer.emplace_back(g.extent, g.strides[1], g.strides[0], 0);
      }
      for (std::size_t i = 0; i < groups.n.size(); ++i)
      {
        auto const& g = groups.n[i];
        if (i != ni) plan.outer.emplace_back(g.extent, g.strides[1], 0, g.strides[0]);
      }
      if (std::ranges::any_of(plan.outer, [](auto const& axis) {
            return std::ranges::any_of(axis.strides, [](auto stride) { return stride < 0; });
          }))
        continue;

      merge_strides_right(plan.outer);
      // A unique output lets us reorder free indices. Batch the longest regular
      // group and enumerate the other independent groups outside it.
      auto inner = std::ranges::max_element(plan.outer, {}, &extent_strides<3>::extent);
      auto const& strides = inner->strides;
      plan.batch = {.count = static_cast<std::size_t>(inner->extent),
                    .lhs_stride = static_cast<std::size_t>(strides[1]),
                    .rhs_stride = static_cast<std::size_t>(strides[2]),
                    .output_stride = static_cast<std::size_t>(strides[0])};
      *inner = plan.outer.back();
      plan.outer.pop_back();
      plan.batch_count = 1;
      for (auto const& axis : plan.outer)
        plan.batch_count *= axis.extent;
      if (!best || score > best_score || plan.batch_count < best->batch_count)
      {
        best_score = score;
        best = std::move(plan);
      }
    }
  return best;
}

/// \brief Rank-two `layout_stride` mdspan type retaining a resolved operand accessor.
template <uni20::StridedMdspanLike Mdspan>
using contraction_matrix_mdspan_t =
    uni20::mdspan<typename std::remove_cvref_t<Mdspan>::element_type,
                  uni20::dextents<typename std::remove_cvref_t<Mdspan>::index_type, 2>, uni20::layout_stride,
                  typename std::remove_cvref_t<Mdspan>::accessor_type>;

namespace detail::contraction_strides
{

template <class Mdspec, bool = uni20::MdspanLike<Mdspec>> struct ContractionMatrixMdspec;

template <class Mdspec> struct ContractionMatrixMdspec<Mdspec, true>
{
    using type = contraction_matrix_mdspan_t<Mdspec>;
};

template <class Mdspec> struct ContractionMatrixMdspec<Mdspec, false>
{
    using span_type = std::remove_cvref_t<Mdspec>;
    using type = uni20::mdspec<typename span_type::element_type, uni20::dextents<typename span_type::index_type, 2>,
                               uni20::layout_stride, typename span_type::accessor_type,
                               typename span_type::data_descriptor_type>;
};

template <class Mdspec, bool = uni20::MdspanLike<Mdspec>> struct OffsetContractionMatrixMdspec;

template <class Mdspec> struct OffsetContractionMatrixMdspec<Mdspec, true>
{
    using span_type = std::remove_cvref_t<Mdspec>;
    using accessor_type = typename span_type::accessor_type::offset_policy;
    using type = uni20::mdspan<typename accessor_type::element_type, uni20::dextents<typename span_type::index_type, 2>,
                               uni20::layout_stride, accessor_type>;
};

template <class Mdspec> struct OffsetContractionMatrixMdspec<Mdspec, false>
{
    using type = typename ContractionMatrixMdspec<Mdspec, false>::type;
};

} // namespace detail::contraction_strides

/// \brief Rank-two strided metadata type retaining an operand descriptor or immediate handle.
template <uni20::StridedMdspecLike Mdspec>
using contraction_matrix_mdspec_t =
    typename detail::contraction_strides::ContractionMatrixMdspec<std::remove_cvref_t<Mdspec>>::type;

/// \brief Rank-two strided metadata type whose storage origin may be advanced.
template <uni20::StridedMdspecLike Mdspec>
  requires(detail::contraction_strides::can_offset_contraction_mdspec<Mdspec>())
using offset_contraction_matrix_mdspec_t =
    typename detail::contraction_strides::OffsetContractionMatrixMdspec<std::remove_cvref_t<Mdspec>>::type;

/// \brief Project a resolved mdspan into one rank-two GEMM operand without changing storage.
template <uni20::StridedMdspanLike Mdspan>
[[nodiscard]] auto make_contraction_matrix_mdspan(Mdspan& span, ContractionMatrixProjection const& projection)
    -> contraction_matrix_mdspan_t<Mdspan>
{
  using result_type = contraction_matrix_mdspan_t<Mdspan>;
  using extents_type = typename result_type::extents_type;
  using mapping_type = typename result_type::mapping_type;
  auto const extents = extents_type{projection.extents[0], projection.extents[1]};
  auto const mapping = mapping_type{extents, projection.strides};
  return result_type{span.data_handle(), mapping, span.accessor()};
}

/// \brief Project an mdspec into one rank-two GEMM operand without acquiring its handle.
/// \details Immediate mdspans remain immediate. Descriptor-backed inputs retain
///          a copied data descriptor, mapping, and accessor for acquisition by
///          the selected GEMM backend.
template <uni20::StridedMdspecLike Mdspec>
[[nodiscard]] auto make_contraction_matrix_mdspec(Mdspec& span, ContractionMatrixProjection const& projection)
    -> contraction_matrix_mdspec_t<Mdspec>
{
  using result_type = contraction_matrix_mdspec_t<Mdspec>;
  using extents_type = typename result_type::extents_type;
  using mapping_type = typename result_type::mapping_type;
  auto const extents = extents_type{projection.extents[0], projection.extents[1]};
  auto const mapping = mapping_type{extents, projection.strides};
  if constexpr (uni20::MdspanLike<Mdspec>)
    return result_type{span.data_handle(), mapping, span.accessor()};
  else
    return result_type{span.data_descriptor(), mapping, span.accessor()};
}

/// \brief Project a rank-two mdspec slice at one nonnegative element offset.
/// \details Immediate storage advances its handle through the accessor and
///          uses the accessor's offset policy. Deferred storage advances the
///          copied data descriptor through `offset_by`, preserving acquisition
///          and resource identity for the selected GEMM backend.
/// \pre `element_offset` is nonnegative and identifies a valid element origin
///      within the source descriptor.
template <uni20::StridedMdspecLike Mdspec>
[[nodiscard]] auto make_offset_contraction_matrix_mdspec(Mdspec& span, ContractionMatrixProjection const& projection,
                                                         uni20::index_type element_offset)
    -> offset_contraction_matrix_mdspec_t<Mdspec>
{
  CHECK(element_offset >= 0);
  using result_type = offset_contraction_matrix_mdspec_t<Mdspec>;
  using extents_type = typename result_type::extents_type;
  using mapping_type = typename result_type::mapping_type;
  auto const extents = extents_type{projection.extents[0], projection.extents[1]};
  auto const mapping = mapping_type{extents, projection.strides};
  if constexpr (uni20::MdspanLike<Mdspec>)
  {
    using source_accessor_type = typename std::remove_cvref_t<Mdspec>::accessor_type;
    using offset_accessor_type = typename source_accessor_type::offset_policy;
    auto const offset = static_cast<typename std::remove_cvref_t<Mdspec>::offset_type>(element_offset);
    return result_type{span.accessor().offset(span.data_handle(), offset), mapping,
                       offset_accessor_type{span.accessor()}};
  }
  else
  {
    auto descriptor = span.data_descriptor().offset_by(static_cast<std::size_t>(element_offset));
    return result_type{std::move(descriptor), mapping, span.accessor()};
  }
}

} // namespace uni20::linalg
