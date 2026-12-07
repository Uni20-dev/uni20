/**
 * \file site_types.hpp
 * \ingroup tensor_network
 * \brief Defines canonical BlockTensor types for matrix-product networks.
 */

#pragma once

#include <uni20/symmetry/block_tensor.hpp>

namespace uni20::tensor_network
{

/// \brief One MPS site with left bond and physical space as outputs.
template <typename Scalar, class LeftBond, class Physical, class RightBond,
          BlockTensorStorage Storage = SeparateSparseBlockStorage<>>
using MpsSite = BlockTensor<Scalar, Codomain<LeftBond, Physical>, Domain<RightBond>, Storage>;

/// \brief One MPO site with input physical and left auxiliary domain factors.
template <typename Scalar, class LeftAuxiliary, class InputPhysical, class RightAuxiliary, class OutputPhysical,
          BlockTensorStorage Storage = SeparateSparseBlockStorage<>>
using MpoSite =
    BlockTensor<Scalar, Codomain<RightAuxiliary, OutputPhysical>, Domain<LeftAuxiliary, InputPhysical>, Storage>;

/// \brief Left or right MPO environment with `(bra bond, auxiliary, ket bond)` key order.
template <typename Scalar, class BraBond, class Auxiliary, class KetBond,
          BlockTensorStorage Storage = SeparateSparseBlockStorage<>>
using MpoEnvironment = BlockTensor<Scalar, Codomain<BraBond, Auxiliary>, Domain<KetBond>, Storage>;

/// \brief Two adjacent MPS sites combined into one optimization center.
template <typename Scalar, class LeftBond, class LeftPhysical, class RightPhysical, class RightBond,
          BlockTensorStorage Storage = SeparateSparseBlockStorage<>>
using TwoSiteCenter = BlockTensor<Scalar, Codomain<LeftBond, LeftPhysical, RightPhysical>, Domain<RightBond>, Storage>;

/// \brief Charge-preserving operator acting on two adjacent physical spaces.
template <typename Scalar, class LeftPhysical, class RightPhysical,
          BlockTensorStorage Storage = PackedSparseBlockStorage<>>
using TwoSiteLocalOperator =
    BlockTensor<Scalar, Codomain<LeftPhysical, RightPhysical>, Domain<LeftPhysical, RightPhysical>, Storage>;

/// \brief Rank-zero BlockTensor used for a scalar boundary environment.
template <typename Scalar, BlockTensorStorage Storage = SeparateSparseBlockStorage<>>
using ScalarEnvironment = BlockTensor<Scalar, Codomain<>, Domain<>, Storage>;

} // namespace uni20::tensor_network
