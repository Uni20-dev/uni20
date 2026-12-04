#pragma once

#include <uni20/tensor/output.hpp>

#include <functional>

namespace uni20::linalg::detail
{
template <class Output, class Extents, class Matrix>
void prepare_factor_output(Output& output, Extents shape, Matrix const& matrix_work)
{
  if constexpr (requires(decltype(mdspec_of(matrix_work).data_descriptor()) desc) {
                  prepare_output(output, shape, std::ref(desc.buffer().resources()));
                })
  {
    auto desc = mdspec_of(matrix_work).data_descriptor();
    if (desc)
    {
      prepare_output(output, shape, std::ref(desc.buffer().resources()));
      return;
    }
  }
  prepare_output(output, shape);
}
} // namespace uni20::linalg::detail
