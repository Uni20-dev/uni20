#pragma once

#include <uni20/tensor/output.hpp>

namespace uni20::linalg::detail
{
template <class Output, class Extents, class Matrix>
void prepare_factor_output(Output& output, Extents shape, Matrix const& matrix_work)
{
  if constexpr (requires { prepare_output(output, shape, mdspec_of(matrix_work).data_descriptor().buffer().device()); })
  {
    auto desc = mdspec_of(matrix_work).data_descriptor();
    if (desc)
    {
      prepare_output(output, shape, desc.buffer().device());
      return;
    }
  }
  prepare_output(output, shape);
}
} // namespace uni20::linalg::detail
