// Explicit comparison with the dense engine. No result goes back into a U(1) flow.
#pragma once

#include "abelian_hotrg_reference.hpp"
#include "dense_hotrg.hpp"

#include <uni20/tensor/copy.hpp>

namespace uni20::examples::xy_hotrg
{
/// \brief Expand the mirrored vertex before the dense engine starts timing rounds.
template <Real R> dense_hotrg::scaled_tensor<R> dense_vertex(abelian_hotrg::scaled_vertex<R> const& vertex)
{
  auto const d = abelian_hotrg::reference::to_dense_reference(vertex.tensor);
  auto const& [u, l, r, down] = d.n;
  mdspan<R const, dextents<index_type, 4>, RowMajor> const view(d.data.data(), u, l, r, down);
  return {make_tensor<ColumnMajor>(HostStorage::backend_selector(), view), vertex.log_prefactor};
}
} // namespace uni20::examples::xy_hotrg
