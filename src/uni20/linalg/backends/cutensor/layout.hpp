#pragma once

#include <numeric>
#include <uni20/backend/cutensor/operations.hpp>
#include <uni20/linalg/backends/cuda/mdspec_traits.hpp>
#include <uni20/tensor/cuda_access.hpp>

namespace uni20::linalg::detail::cutensor_backend
{
template <class Spec, std::size_t Rank>
concept OperandLayout = RankedMdspecLike<Spec, Rank> && (StridedMdspecLike<Spec> || Rank == 0) &&
                        uni20::detail::StorageSpanMapping<typename Spec::mapping_type>;

template <class Spec, std::size_t Rank>
concept RawOperand = OperandLayout<Spec, Rank> && cuda_reference::is_raw_cuda_mdspec<Spec>;

template <class Spec, std::size_t Rank>
concept ContractionInput = OperandLayout<Spec, Rank> && cuda_reference::is_supported_cuda_mdspan<Spec>;

template <std::size_t Rank> struct Layout
{
    std::array<std::int64_t, Rank> extents{}, strides{};
    std::array<std::int32_t, Rank> modes{};
    std::uint32_t alignment{};

    // Return the view addressed by the native plan. Scalar mappings can start inside their storage span.
    template <class Spec, class S> bool lower(Spec const& spec, cuda::CudaBufferView<S>& native_view)
    {
      if (!spec.mapping().is_unique()) return false;
      if constexpr (Rank > 0)
        for (std::size_t i = 0; i < Rank; ++i)
        {
          if (!std::in_range<std::int64_t>(spec.extent(i)) || !std::in_range<std::int64_t>(spec.stride(i)))
            return false;
          extents[i] = spec.extent(i);
          strides[i] = extents[i] == 1 ? 1 : spec.stride(i);
          if (strides[i] <= 0) return false;
        }
      auto const& view = spec.data_descriptor();
      auto const offset = view.element_offset();
      uni20::detail::validate_cuda_mapping_range(spec.mapping().required_span_size(), offset, view.buffer().size());
      if constexpr (Rank == 0)
        native_view = view.offset_by(uni20::detail::mapping_origin(spec.mapping()));
      else
        native_view = view;
      auto const byte_offset =
          (view.buffer().allocation_offset() + native_view.element_offset()) * sizeof(typename Spec::value_type);
      alignment = std::gcd(CudaStorage::allocation_alignment, byte_offset);
      return true;
    }
    [[nodiscard]] cutensor::TensorLayout layout() const { return {extents, strides, modes, alignment}; }
};

// Some native cuTENSOR reductions and contractions issue 16-byte loads or stores
// even when the descriptor declares a smaller alignment (#425). Check the lowered
// addresses only for these plans. Direct permutations have a separate path.
template <std::size_t... Ranks> bool has_vector_alignment(Layout<Ranks> const&... operands)
{
  return ((operands.alignment >= 16) && ...);
}

template <class Spec> bool has_empty_extent(Spec const& spec)
{
  for (std::size_t i = 0; i < Spec::rank(); ++i)
    if (spec.extent(i) == 0) return true;
  return false;
}

} // namespace uni20::linalg::detail::cutensor_backend
