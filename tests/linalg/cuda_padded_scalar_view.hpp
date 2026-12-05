#pragma once

#include <uni20/mdspan/layout_signed_stride.hpp>
#include <uni20/mdspan/mdspec.hpp>
#include <uni20/storage/cuda_storage.hpp>
#include <uni20/tensor/mdspec_tensor_view.hpp>

#include <cstddef>
#include <type_traits>
#include <utility>

namespace uni20::test
{
struct PaddedScalarLayout
{
    template <class Extents> struct mapping : uni20::layout_signed_stride::mapping<Extents>
    {
        static_assert(Extents::rank() == 0);
        using layout_type = PaddedScalarLayout;

        UNI20_HOST_DEVICE constexpr uni20::index_type operator()() const noexcept { return 1; }
        static constexpr std::size_t required_span_size() noexcept { return 2; }
        static constexpr bool is_always_exhaustive() noexcept { return false; }
        static constexpr bool is_exhaustive() noexcept { return false; }
    };
};

template <class Tensor> auto padded_scalar_view(Tensor& storage, std::size_t offset = 0)
{
  auto scalar = [offset](auto const& base) {
    using Base = std::remove_cvref_t<decltype(base)>;
    using Spec = mdspec<typename Base::element_type, extents<index_type>, PaddedScalarLayout,
                        typename Base::accessor_type, typename Base::data_descriptor_type>;
    return Spec{base.data_descriptor().offset_by(offset), typename Spec::mapping_type{}, base.accessor()};
  };
  auto writable = scalar(storage.mdspec());
  auto readable = scalar(std::as_const(storage).mdspec());
  return MdspecTensorView<decltype(writable), decltype(readable), CudaStorage>{writable, readable};
}
} // namespace uni20::test
