/**
 * \file site_types.hpp
 * \ingroup tensor_network
 * \brief Defines canonical BlockTensor types for matrix-product networks.
 */

#pragma once

#include <uni20/symmetry/block_tensor.hpp>
#include <uni20/symmetry/dual_space.hpp>

#include <utility>

namespace uni20::tensor_network
{

/// \brief One MPS site with left bond and physical space as outputs.
template <typename Scalar, class LeftBond, class Physical, class RightBond,
          BlockTensorStorage Storage = SeparateSparseBlockStorage<>, class CategoryType = symmetry::BosonicAbelian>
using MpsSite = BlockTensor<Scalar, Codomain<LeftBond, Physical>, Domain<RightBond>, Storage, CategoryType>;

/// \brief One MPO site with (left auxiliary, physical output) <- (physical input, right auxiliary).
template <typename Scalar, class LeftAuxiliary, class OutputPhysical, class InputPhysical, class RightAuxiliary,
          BlockTensorStorage Storage = SeparateSparseBlockStorage<>, class CategoryType = symmetry::BosonicAbelian>
using MpoSite = BlockTensor<Scalar, Codomain<LeftAuxiliary, OutputPhysical>, Domain<InputPhysical, RightAuxiliary>,
                            Storage, CategoryType>;

/// \brief Left or right MPO environment with `(bra bond, auxiliary, ket bond)` key order.
template <typename Scalar, class BraBond, class Auxiliary, class KetBond,
          BlockTensorStorage Storage = SeparateSparseBlockStorage<>, class CategoryType = symmetry::BosonicAbelian>
using MpoEnvironment = BlockTensor<Scalar, Codomain<BraBond, Auxiliary>, Domain<KetBond>, Storage, CategoryType>;

namespace detail
{

// Each environment stores the dual of the MPO auxiliary in the same basis order.
template <Space Auxiliary> using environment_auxiliary_t = decltype(dual(std::declval<Auxiliary const&>()));

template <Space Auxiliary>
bool matches_mpo_auxiliary(environment_auxiliary_t<Auxiliary> const& stored, Auxiliary const& mpo)
{
  if constexpr (DualSpace<Auxiliary>)
    return stored == mpo.base();
  else
    return stored.base() == mpo;
}

} // namespace detail

/// \brief Two adjacent MPS sites combined into one optimization center.
template <typename Scalar, class LeftBond, class LeftPhysical, class RightPhysical, class RightBond,
          BlockTensorStorage Storage = SeparateSparseBlockStorage<>, class CategoryType = symmetry::BosonicAbelian>
using TwoSiteCenter =
    BlockTensor<Scalar, Codomain<LeftBond, LeftPhysical, RightPhysical>, Domain<RightBond>, Storage, CategoryType>;

/// \brief Charge-preserving operator acting on two adjacent physical spaces.
template <typename Scalar, class LeftPhysical, class RightPhysical,
          BlockTensorStorage Storage = PackedSparseBlockStorage<>, class CategoryType = symmetry::BosonicAbelian>
using TwoSiteLocalOperator = BlockTensor<Scalar, Codomain<LeftPhysical, RightPhysical>,
                                         Domain<LeftPhysical, RightPhysical>, Storage, CategoryType>;

/// \brief Rank-zero BlockTensor used for a scalar boundary environment.
template <typename Scalar, BlockTensorStorage Storage = SeparateSparseBlockStorage<>,
          class CategoryType = symmetry::BosonicAbelian>
using ScalarEnvironment = BlockTensor<Scalar, Codomain<>, Domain<>, Storage, CategoryType>;

} // namespace uni20::tensor_network
