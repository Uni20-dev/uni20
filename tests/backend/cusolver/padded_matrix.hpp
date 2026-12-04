#pragma once

#include <array>
#include <cstddef>
#include <uni20/tensor/tensor.hpp>

namespace cusolver_test
{
// A 3-by-3 column-major view into a flat buffer. The caller controls whether
// storage after the last logical element includes the final column's padding.
template <class Tensor>
auto padded_square(Tensor& storage, uni20::index_type ld, std::size_t offset)
{
  auto base = storage.mdspec();
  using Base = decltype(base);
  using E = uni20::dextents<uni20::index_type, 2>;
  using Mapping = uni20::layout_stride::mapping<E>;
  using View = uni20::mdspec<typename Base::element_type, E, uni20::layout_stride, typename Base::accessor_type,
                             typename Base::data_descriptor_type>;
  return View{base.data_descriptor().offset_by(offset), Mapping{E{3, 3}, std::array<uni20::index_type, 2>{1, ld}},
              base.accessor()};
}
} // namespace cusolver_test
