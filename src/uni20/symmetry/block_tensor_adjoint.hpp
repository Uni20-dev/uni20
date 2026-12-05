/**
 * \file block_tensor_adjoint.hpp
 * \ingroup symmetry
 * \brief Lazy numerical conjugation and bosonic adjoint of block tensors.
 */
#pragma once

#include <uni20/symmetry/block_tensor_mapped_view.hpp>

#include <algorithm>
#include <type_traits>
#include <utility>

namespace uni20
{

namespace detail
{
template <class Tensor>
concept BorrowableBlockTensor =
    BlockTensorView<Tensor> && (std::is_lvalue_reference_v<Tensor> || BorrowedBlockTensorView<Tensor>);

template <class Tensor> consteval auto adjoint_factor_permutation()
{
  auto permutation = make_identity_axis_permutation<Tensor::order()>();
  std::rotate(permutation.begin(), permutation.begin() + Tensor::domain_type::size(), permutation.end());
  return permutation;
}
} // namespace detail

/// \brief Exchange ordered domain and codomain and conjugate complex block values.
/// \details Bosonic adjoint preserves the order and duality of factors within each side.
///          Keys and dense-block descriptors refer directly to the original payload.
///          Complex blocks are read-only. The ultimate payload owner must outlive the view.
template <class Tensor>
  requires detail::BorrowableBlockTensor<Tensor&&>
[[nodiscard]] auto adjoint(Tensor&& tensor)
{
  using Source = std::remove_reference_t<Tensor>;
  constexpr auto axes = detail::adjoint_factor_permutation<Source>();
  auto domain = detail::domain_from_tuple(tensor.codomain().spaces());
  auto codomain = detail::codomain_from_tuple(tensor.domain().spaces());
  using View = detail::BlockTensorMappedView<
      Source, decltype(domain), decltype(codomain), detail::make_filtered_axis_permutation<Source, axes, false>(),
      detail::make_filtered_axis_permutation<Source, axes, true>(), detail::BlockViewOperation::Adjoint>;
  return View(tensor, std::move(domain), std::move(codomain));
}

/// \brief Present conjugated values on the original block-tensor boundary.
/// \details The read-only view borrows numerical payload and retains its key order, placement,
///          and precision. The ultimate payload owner must outlive the view.
template <class Tensor>
  requires detail::BorrowableBlockTensor<Tensor&&>
[[nodiscard]] auto conj(Tensor&& tensor)
{
  using Source = std::remove_reference_t<Tensor>;
  using View = detail::BlockTensorMappedView<Source, typename Source::domain_type, typename Source::codomain_type,
                                             detail::make_identity_axis_permutation<Source::key_coordinate_count()>(),
                                             detail::make_identity_axis_permutation<Source::dense_block_order()>(),
                                             detail::BlockViewOperation::Conjugate>;
  return View(tensor, tensor.domain(), tensor.codomain());
}
} // namespace uni20
