/**
 * \file block_tensor_transfer.hpp
 * \ingroup symmetry
 * \brief Explicit transfers of packed BlockTensor values between host and CUDA storage.
 */
#pragma once

#include <uni20/config.hpp>
#include <uni20/symmetry/block_tensor.hpp>
#include <uni20/tensor/copy.hpp>

#if UNI20_BACKEND_CUDA
#include <uni20/storage/cuda_storage.hpp>

#include <concepts>
#include <cstddef>
#include <type_traits>
#include <vector>

namespace uni20
{
namespace detail
{
template <template <class, std::size_t> class Policy>
concept TransferableBlockPolicy = std::same_as<Policy<HostStorage, 1>, PackedSparseBlockStorage<>> ||
                                  std::same_as<Policy<HostStorage, 1>, PackedCompleteBlockStorage<>> ||
                                  std::same_as<Policy<HostStorage, 1>, ParallelPackedSparseBlockStorage<>> ||
                                  std::same_as<Policy<HostStorage, 1>, ParallelPackedCompleteBlockStorage<>>;

template <class Result, class Source, class... Context>
auto transfer_packed_blocks(Source const& source, Context&... context) -> Result
{
  auto result = [&] {
    if constexpr (CompleteBlockStorage<typename Result::storage_policy>)
      return Result(uninitialized, source.symmetry(), source.codomain(), source.domain(), context...);
    else
    {
      auto const keys = source.stored_keys();
      return Result(uninitialized, source.symmetry(), source.codomain(), source.domain(),
                    std::vector<typename Result::key_type>(keys.begin(), keys.end()), context...);
    }
  }();
  // Both owners enumerate the same canonical keys. Copy only logical blocks so
  // each CUDA partition retains its own dependency tracking and padding stays local.
  for (std::size_t i = 0; i < source.stored_block_count(); ++i)
  {
    auto target = result.block_by_ordinal(i);
    uni20::copy(target, source.block_by_ordinal(i));
  }
  return result;
}
} // namespace detail

/// \brief Copy a packed host BlockTensor into the given CUDA resource domain.
/// \details The owning result preserves ordered spaces, stored keys, completeness
///          and block execution policy. Its blocks are packed without padding.
template <class T, class C, class D, template <class, std::size_t> class Policy, std::size_t Alignment, class Category>
  requires detail::TransferableBlockPolicy<Policy> && std::is_trivially_copyable_v<T> &&
           BosonicAbelianBlockTensor<BlockTensor<T, C, D, Policy<HostStorage, Alignment>, Category>>
[[nodiscard]] auto to_device(BlockTensor<T, C, D, Policy<HostStorage, Alignment>, Category> const& input,
                             cuda::DeviceResources& resources)
{
  return detail::transfer_packed_blocks<BlockTensor<T, C, D, Policy<CudaStorage, 1>, Category>>(input, resources);
}

/// \brief Copy a packed CUDA BlockTensor to an owning, unpadded host tensor.
/// \details Each block waits for prior device writes and is readable on return.
///          Missing sparse blocks remain absent, including in an empty tensor.
template <class T, class C, class D, template <class, std::size_t> class Policy, std::size_t Alignment, class Category>
  requires detail::TransferableBlockPolicy<Policy> && std::is_trivially_copyable_v<T> &&
           BosonicAbelianBlockTensor<BlockTensor<T, C, D, Policy<CudaStorage, Alignment>, Category>>
[[nodiscard]] auto to_host(BlockTensor<T, C, D, Policy<CudaStorage, Alignment>, Category> const& input)
{
  return detail::transfer_packed_blocks<BlockTensor<T, C, D, Policy<HostStorage, 1>, Category>>(input);
}
} // namespace uni20
#endif
