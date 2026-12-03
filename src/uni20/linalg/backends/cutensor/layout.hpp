#pragma once

#include <numeric>
#include <uni20/backend/cutensor/operations.hpp>
#include <uni20/linalg/backends/cuda/mdspec_traits.hpp>
#include <uni20/tensor/cuda_access.hpp>

namespace uni20::linalg::detail::cutensor_backend
{
template <class Spec, std::size_t Rank>
concept RawOperand =
    RankedMdspecLike<Spec, Rank> && cuda_reference::is_raw_cuda_mdspec<Spec> &&
    (StridedMdspecLike<Spec> || Rank == 0) && uni20::detail::StorageSpanMapping<typename Spec::mapping_type>;

template <std::size_t Rank> struct Layout
{
    std::array<std::int64_t, Rank> extents{}, strides{};
    std::array<std::int32_t, Rank> modes{};
    std::uint32_t alignment{};

    template <class Spec> bool lower(Spec const& spec)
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
      auto const byte_offset = (view.buffer().allocation_offset() + offset) * sizeof(typename Spec::value_type);
      alignment = std::gcd(CudaStorage::allocation_alignment, byte_offset);
      return true;
    }
    [[nodiscard]] cutensor::TensorLayout layout() const { return {extents, strides, modes, alignment}; }
};

// Real coefficients act on the two components independently, including at nonfinite values.
template <std::size_t N> Layout<N + 1> component_layout(Layout<N> const& source)
{
  Layout<N + 1> result{};
  result.extents[0] = 2;
  result.strides[0] = 1;
  result.modes[0] = -1;
  result.alignment = source.alignment;
  for (std::size_t i = 0; i < N; ++i)
  {
    result.extents[i + 1] = source.extents[i];
    result.strides[i + 1] = 2 * source.strides[i];
    result.modes[i + 1] = source.modes[i];
  }
  return result;
}

template <class Spec> bool has_empty_extent(Spec const& spec)
{
  for (std::size_t i = 0; i < Spec::rank(); ++i)
    if (spec.extent(i) == 0) return true;
  return false;
}

} // namespace uni20::linalg::detail::cutensor_backend
