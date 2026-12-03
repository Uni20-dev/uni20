#pragma once

#include <array>
#include <uni20/mdspan/mdspec.hpp>
#include <uni20/tensor/copy_into.hpp>

namespace uni20::linalg::detail
{
// Apply a unary operation to the upper-left prefix, preserving the internal factor's actual strides.
template <class Operation, class Output, class Source>
void apply_prefix(Operation op, Output& out, Source const& source)
{
  auto input = mdspec_of(source);
  auto dest = mdspec_of(out);
  using S = decltype(input);
  using E = typename decltype(dest)::extents_type;
  std::array<index_type, S::rank()> strides{};
  for (unsigned d = 0; d < S::rank(); ++d)
    strides[d] = input.stride(d);
  layout_stride::mapping<E> map(dest.extents(), strides);
  using T = typename S::element_type;
  using A = typename S::accessor_type;
  auto cropped = [&] {
    if constexpr (MdspanLike<S>)
      return mdspan<T, E, layout_stride, A>{input.data_handle(), map, input.accessor()};
    else
      return mdspec<T, E, layout_stride, A, typename S::data_descriptor_type>{input.data_descriptor(), map,
                                                                              input.accessor()};
  }();
  dispatch_kernel(select_backend(op, out, source), op, dest, cropped);
}

template <class Output, class Source> void copy_prefix(Output& out, Source const& source)
{
  apply_prefix(copy_op{}, out, source);
}
} // namespace uni20::linalg::detail
