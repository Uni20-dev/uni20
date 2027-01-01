/**
 * \file block_tensor_contract.hpp
 * \ingroup symmetry
 * \brief Defines local pairwise BlockTensor contraction.
 */

#pragma once

#include <uni20/async/debug_scheduler.hpp>
#include <uni20/common/trace.hpp>
#include <uni20/linalg/async.hpp>
#include <uni20/linalg/backends/packed_gemm/layout_repair.hpp>
#include <uni20/linalg/elementwise_functions.hpp>
#include <uni20/linalg/ops/contract.hpp>
#include <uni20/symmetry/block_tensor_concepts.hpp>
#include <uni20/symmetry/block_tensor_mapped_view.hpp>
#include <uni20/symmetry/block_tensor_precision.hpp>
#include <uni20/symmetry/block_tensor_repartition.hpp>
#include <uni20/tensor/transform.hpp>

#if UNI20_BACKEND_CUBLAS
#include <uni20/symmetry/cuda_block_contraction.hpp>
#endif

#include <algorithm>
#include <array>
#include <compare>
#include <concepts>
#include <cstddef>
#include <functional>
#include <memory>
#include <ranges>
#include <span>
#include <stdexcept>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace uni20
{
namespace detail
{

template <class LeftTensor, class RightTensor>
using pairwise_contraction_value_t = block_binary_result_t<std::multiplies<>, LeftTensor, RightTensor>;

template <class LeftTensor, class RightTensor>
concept PairwiseContractionSources =
    PlanarBlockTensor<LeftTensor, RightTensor> && Scalar<pairwise_contraction_value_t<LeftTensor, RightTensor>>;

struct DefaultPairwiseContractionStorage
{};

template <class RequestedStorage, class DefaultStorage>
using selected_pairwise_storage_t =
    std::conditional_t<std::same_as<RequestedStorage, DefaultPairwiseContractionStorage>, DefaultStorage,
                       RequestedStorage>;

template <class Tensor>
using default_pairwise_storage_t =
    PackedSparseBlockStorage<typename block_tensor_type_t<Tensor>::storage_policy::leaf_storage_policy>;

template <class Tensor> using pairwise_const_block_t = block_tensor_const_block_t<Tensor>;

template <class Tensor> using pairwise_mutable_block_t = block_tensor_mutable_block_t<Tensor>;

template <class Tensor>
concept LocalContractionSource =
    BlockTensorView<Tensor> && !AsyncBlockTensorView<Tensor> &&
    LocalBlockStorageFor<
        typename std::remove_cvref_t<Tensor>::storage_policy, typename std::remove_cvref_t<Tensor>::value_type,
        std::remove_cvref_t<Tensor>::key_coordinate_count(), std::remove_cvref_t<Tensor>::dense_block_order()>;

template <std::size_t ContractedCount = 1, class LeftTensor, class RightTensor>
  requires PairwiseContractionSources<LeftTensor, RightTensor>
auto make_pairwise_contraction_codomain(LeftTensor const& left, RightTensor const& right)
{
  using right_type = std::remove_cvref_t<RightTensor>;
  constexpr std::size_t right_codomain_size = right_type::codomain_type::size();
  return codomain_from_tuple(
      std::tuple_cat(left.codomain().spaces(),
                     tuple_slice<ContractedCount, right_codomain_size - ContractedCount>(right.codomain().spaces())));
}

template <std::size_t ContractedCount = 1, class LeftTensor, class RightTensor>
  requires PairwiseContractionSources<LeftTensor, RightTensor>
auto make_pairwise_contraction_domain(LeftTensor const& left, RightTensor const& right)
{
  using left_type = std::remove_cvref_t<LeftTensor>;
  constexpr std::size_t left_domain_size = left_type::domain_type::size();
  return domain_from_tuple(std::tuple_cat(tuple_slice<0, left_domain_size - ContractedCount>(left.domain().spaces()),
                                          right.domain().spaces()));
}

template <class Boundary, std::size_t First, std::size_t... Axis>
consteval auto boundary_key_coordinate_count(std::index_sequence<Axis...>) -> std::size_t
{
  return (
      std::size_t{0} + ... +
      (BlockTensorSpaceTraits<typename Boundary::template space_type<First + Axis>>::has_block_coordinate ? 1U : 0U));
}

template <class Boundary, std::size_t First, std::size_t... Axis>
consteval auto boundary_dense_axis_count(std::index_sequence<Axis...>) -> std::size_t
{
  return (std::size_t{0} + ... +
          (BlockTensorSpaceTraits<typename Boundary::template space_type<First + Axis>>::has_dense_axis ? 1U : 0U));
}

template <class LeftBoundary, class RightBoundary, std::size_t LeftFirst, std::size_t... Axis>
consteval auto pairwise_contracted_space_types_match(std::index_sequence<Axis...>) -> bool
{
  return (std::same_as<typename LeftBoundary::template space_type<LeftFirst + Axis>,
                       typename RightBoundary::template space_type<Axis>> &&
          ...);
}

template <class Left, class Right, std::size_t Count = 1>
concept AdjacentContractionSources =
    PairwiseContractionSources<Left, Right> && Count <= block_tensor_domain_t<Left>::size() &&
    Count <= block_tensor_codomain_t<Right>::size() &&
    pairwise_contracted_space_types_match<block_tensor_domain_t<Left>, block_tensor_codomain_t<Right>,
                                          block_tensor_domain_t<Left>::size() - Count>(
        std::make_index_sequence<Count>{});

template <class LeftTensor, class RightTensor, std::size_t ContractedCount = 1>
  requires AdjacentContractionSources<LeftTensor, RightTensor, ContractedCount>
struct PairwiseContractionTraits
{
    using left_type = std::remove_cvref_t<LeftTensor>;
    using right_type = std::remove_cvref_t<RightTensor>;
    static constexpr std::size_t contracted_count = ContractedCount;
    static constexpr std::size_t left_domain_size = left_type::domain_type::size();
    static constexpr std::size_t right_codomain_size = right_type::codomain_type::size();
    static constexpr std::size_t contracted_key_count =
        boundary_key_coordinate_count<typename left_type::domain_type, left_domain_size - contracted_count>(
            std::make_index_sequence<contracted_count>{});
    static constexpr std::size_t contracted_dense_count =
        boundary_dense_axis_count<typename left_type::domain_type, left_domain_size - contracted_count>(
            std::make_index_sequence<contracted_count>{});
    static constexpr bool contracted_has_key = contracted_key_count != 0;
    static constexpr bool contracted_has_dense_axis = contracted_dense_count != 0;
    static constexpr std::size_t left_codomain_key_count =
        BoundaryBlockShape<typename left_type::codomain_type>::key_coordinate_count;
    static constexpr std::size_t left_domain_key_count =
        BoundaryBlockShape<typename left_type::domain_type>::key_coordinate_count;
    static constexpr std::size_t right_codomain_key_count =
        BoundaryBlockShape<typename right_type::codomain_type>::key_coordinate_count;
    static constexpr std::size_t right_domain_key_count =
        BoundaryBlockShape<typename right_type::domain_type>::key_coordinate_count;
    static constexpr std::size_t result_key_count =
        left_type::key_coordinate_count() + right_type::key_coordinate_count() - 2 * contracted_key_count;
    using result_key_type = BlockKey<result_key_count>;
    using codomain_type = decltype(make_pairwise_contraction_codomain<contracted_count>(
        std::declval<left_type const&>(), std::declval<right_type const&>()));
    using domain_type = decltype(make_pairwise_contraction_domain<contracted_count>(std::declval<left_type const&>(),
                                                                                    std::declval<right_type const&>()));

    static_assert(BoundaryBlockShape<codomain_type>::key_coordinate_count +
                      BoundaryBlockShape<domain_type>::key_coordinate_count ==
                  result_key_count);
};

template <class OutputStorage, class LeftTensor, class RightTensor, std::size_t ContractedCount = 1>
  requires PairwiseContractionSources<LeftTensor, RightTensor>
struct PairwiseContractionOutputTraits
{
    using contraction_traits = PairwiseContractionTraits<LeftTensor, RightTensor, ContractedCount>;
    using value_type = pairwise_contraction_value_t<LeftTensor, RightTensor>;
    static constexpr std::size_t key_count = contraction_traits::result_key_count;
    static constexpr std::size_t dense_order =
        BoundaryBlockShape<typename contraction_traits::codomain_type>::dense_block_order +
        BoundaryBlockShape<typename contraction_traits::domain_type>::dense_block_order;
    using storage_type = typename OutputStorage::template storage_t<value_type, key_count, dense_order>;
    using block_type = typename storage_type::mutable_block_type;
};

// CUDA providers consume one scalar type. Convert a mixed input once,
// before the worklist visits its blocks, keeping all workspace on its device.
template <class S, class Input> decltype(auto) pairwise_operand(Input const& input)
{
#if UNI20_BACKEND_CUDA
  if constexpr (CudaBlockPrecisionConversion<S, Input>)
  {
    if constexpr (!std::same_as<S, block_tensor_value_t<Input>>)
      return at_precision<S>(input);
    else
      return unmarked_block_source(input);
  }
  else
#endif
    return (input);
}

template <class S, class Input>
using pairwise_operand_block_t =
    block_tensor_const_block_t<decltype(pairwise_operand<S>(std::declval<Input const&>()))>;

template <class OutputBlock, class Left, class Right, std::size_t Count>
concept SupportedBlockContraction =
    use_assume_exact_or_at_precision<tensor_element_t<OutputBlock>, pairwise_const_block_t<Left>> &&
    use_assume_exact_or_at_precision<tensor_element_t<OutputBlock>, pairwise_const_block_t<Right>> &&
    requires(OutputBlock& out, pairwise_operand_block_t<tensor_element_t<OutputBlock>, Left> const& left,
             pairwise_operand_block_t<tensor_element_t<OutputBlock>, Right> const& right,
             tensor_element_t<OutputBlock> scale) {
      linalg::contract(out, scale, left, right,
                       std::array<std::pair<std::size_t, std::size_t>,
                                  PairwiseContractionTraits<Left, Right, Count>::contracted_dense_count>{},
                       scale);
    };

template <class OutputStorage, class LeftTensor, class RightTensor, std::size_t ContractedCount = 1>
concept LocalContractionOutput =
    PairwiseContractionSources<LeftTensor, RightTensor> && BlockTensorStorage<OutputStorage> &&
    LocalBlockStorageFor<
        OutputStorage,
        typename PairwiseContractionOutputTraits<OutputStorage, LeftTensor, RightTensor, ContractedCount>::value_type,
        PairwiseContractionOutputTraits<OutputStorage, LeftTensor, RightTensor, ContractedCount>::key_count,
        PairwiseContractionOutputTraits<OutputStorage, LeftTensor, RightTensor, ContractedCount>::dense_order> &&
    !AsyncLocalBlockStorageFor<
        OutputStorage,
        typename PairwiseContractionOutputTraits<OutputStorage, LeftTensor, RightTensor, ContractedCount>::value_type,
        PairwiseContractionOutputTraits<OutputStorage, LeftTensor, RightTensor, ContractedCount>::key_count,
        PairwiseContractionOutputTraits<OutputStorage, LeftTensor, RightTensor, ContractedCount>::dense_order> &&
    MutableTensorView<typename PairwiseContractionOutputTraits<OutputStorage, LeftTensor, RightTensor,
                                                               ContractedCount>::block_type> &&
    SupportedBlockContraction<
        typename PairwiseContractionOutputTraits<OutputStorage, LeftTensor, RightTensor, ContractedCount>::block_type,
        LeftTensor, RightTensor, ContractedCount>;

template <class Traits, class LeftKey, class RightKey>
auto make_pairwise_result_key(LeftKey const& left_key, RightKey const& right_key) -> typename Traits::result_key_type
{
  std::array<std::size_t, Traits::result_key_count> coordinates{};
  std::size_t output = 0;
  auto append = [&](auto const& key, std::size_t first, std::size_t last) {
    for (std::size_t axis = first; axis < last; ++axis)
      coordinates[output++] = key.coordinate(axis);
  };
  append(left_key, 0, Traits::left_codomain_key_count);
  append(right_key, Traits::contracted_key_count, Traits::right_codomain_key_count);
  append(left_key, Traits::left_codomain_key_count,
         Traits::left_type::key_coordinate_count() - Traits::contracted_key_count);
  append(right_key, Traits::right_codomain_key_count, Traits::right_type::key_coordinate_count());
  return typename Traits::result_key_type{coordinates};
}

template <class Traits> struct PairwiseContractionWorkItem
{
    typename Traits::left_type::key_type left_key;
    typename Traits::right_type::key_type right_key;
    typename Traits::result_key_type result_key;
    std::size_t left_ordinal;
    std::size_t right_ordinal;
    std::size_t result_ordinal = 0;
    bool initializes_result = false;
};

template <class Traits, class LeftTensor, class RightTensor>
auto make_pairwise_contraction_worklist(LeftTensor const& left,
                                        RightTensor const& right) -> std::vector<PairwiseContractionWorkItem<Traits>>
{
  auto const left_keys = left.stored_keys();
  auto const right_keys = right.stored_keys();
  if (right_keys.empty()) return {};

  // The contracted suffix of a left key is a prefix of each matching right
  // key. Lexicographic storage puts all matches in one contiguous range.
  auto compare_prefix = [](auto const& right_key, auto const& left_key) {
    constexpr auto offset = Traits::left_type::key_coordinate_count() - Traits::contracted_key_count;
    for (std::size_t i = 0; i < Traits::contracted_key_count; ++i)
      if (auto const order = right_key.coordinate(i) <=> left_key.coordinate(offset + i); order != 0) return order;
    return std::strong_ordering::equal;
  };

  // A single pair needs just one comparison and no search.
  if (left_keys.size() == 1 && right_keys.size() == 1)
  {
    auto const& a = left_keys.front();
    auto const& b = right_keys.front();
    if (compare_prefix(b, a) != 0) return {};
    return {{a, b, make_pairwise_result_key<Traits>(a, b), 0, 0}};
  }

  std::vector<PairwiseContractionWorkItem<Traits>> worklist;
  for (std::size_t i = 0; i < left_keys.size(); ++i)
  {
    auto const& left_key = left_keys[i];
    auto first = right_keys.begin();
    if constexpr (Traits::contracted_has_key)
      first =
          std::ranges::partition_point(right_keys, [&](auto const& key) { return compare_prefix(key, left_key) < 0; });
    for (; first != right_keys.end() && compare_prefix(*first, left_key) == 0; ++first)
      worklist.push_back({left_key, *first, make_pairwise_result_key<Traits>(left_key, *first), i,
                          static_cast<std::size_t>(first - right_keys.begin())});
  }
  return worklist;
}

template <class Traits>
auto group_pairwise_contraction_worklist(std::vector<PairwiseContractionWorkItem<Traits>>& worklist)
    -> std::vector<typename Traits::result_key_type>
{
  // Keep the original left-major, right-minor accumulation order within each result.
  if (worklist.size() > 1) std::ranges::stable_sort(worklist, {}, &PairwiseContractionWorkItem<Traits>::result_key);
  std::vector<typename Traits::result_key_type> result_keys;
  result_keys.reserve(worklist.size());
  for (auto& item : worklist)
  {
    item.initializes_result = result_keys.empty() || result_keys.back() != item.result_key;
    if (item.initializes_result) result_keys.push_back(item.result_key);
    item.result_ordinal = result_keys.size() - 1;
  }
  return result_keys;
}

template <class Result, class Prototype, class CodomainType, class DomainType, class Key>
auto make_pairwise_contraction_result(Prototype const& prototype, symmetry::Symmetry symmetry, CodomainType codomain,
                                      DomainType domain, std::vector<Key> result_keys) -> Result
{
  if constexpr (CompleteBlockStorage<typename Result::storage_policy>)
  {
    if constexpr (requires { Result(uninitialized, symmetry, codomain, domain, prototype.allocation_context()); })
      return Result(uninitialized, symmetry, std::move(codomain), std::move(domain), prototype.allocation_context());
    else
      return Result(uninitialized, symmetry, std::move(codomain), std::move(domain));
  }
  else
  {
    if constexpr (requires {
                    Result(uninitialized, symmetry, codomain, domain, result_keys, prototype.allocation_context());
                  })
      return block_tensor_access::allocate_from_canonical_keys<Result>(symmetry, std::move(codomain), std::move(domain),
                                                                       result_keys, prototype.allocation_context());
    else
      return block_tensor_access::allocate_from_canonical_keys<Result>(symmetry, std::move(codomain), std::move(domain),
                                                                       result_keys);
  }
}

template <class Function> void execute_block_batch(SerialBlockExecution, std::size_t size, Function&& function)
{
  // Serial storage deliberately executes inline without requiring an active scheduler.
  for (std::size_t index = 0; index < size; ++index)
    function(index);
}

template <class Function> void execute_block_batch(SchedulerBatchBlockExecution, std::size_t size, Function&& function)
{
  async::execute_batch(size, std::forward<Function>(function), async::BatchIsolation::isolated);
}

template <class Key> auto stored_key_ordinal(std::span<Key const> keys, Key const& key) -> std::size_t
{
  auto const found = std::ranges::lower_bound(keys, key);
  DEBUG_CHECK(found != keys.end() && *found == key, "BlockTensor work item has no stored block binding");
  return static_cast<std::size_t>(found - keys.begin());
}

template <class Traits> consteval auto make_pairwise_output_dense_permutation()
{
  constexpr std::size_t left_codomain_count =
      BoundaryBlockShape<typename Traits::left_type::codomain_type>::dense_block_order;
  constexpr std::size_t left_domain_count =
      BoundaryBlockShape<typename Traits::left_type::domain_type>::dense_block_order;
  constexpr std::size_t right_codomain_count =
      BoundaryBlockShape<typename Traits::right_type::codomain_type>::dense_block_order;
  constexpr std::size_t right_domain_count =
      BoundaryBlockShape<typename Traits::right_type::domain_type>::dense_block_order;
  constexpr std::size_t left_domain_external = left_domain_count - Traits::contracted_dense_count;
  constexpr std::size_t right_codomain_external = right_codomain_count - Traits::contracted_dense_count;
  constexpr std::size_t result_count =
      left_codomain_count + right_codomain_external + left_domain_external + right_domain_count;

  std::array<std::size_t, result_count> permutation{};
  std::size_t output = 0;
  auto append = [&](std::size_t first, std::size_t last) {
    for (std::size_t axis = first; axis < last; ++axis)
      permutation[output++] = axis;
  };
  append(0, left_codomain_count);
  append(left_codomain_count + right_codomain_external,
         left_codomain_count + right_codomain_external + left_domain_external);
  append(left_codomain_count, left_codomain_count + right_codomain_external);
  append(left_codomain_count + right_codomain_external + left_domain_external, result_count);
  if (output != result_count) throw "invalid pairwise contraction output permutation";
  return permutation;
}

template <class Traits> consteval auto is_async_matrix_product_geometry() -> bool
{
  if constexpr (!Traits::contracted_has_dense_axis || Traits::left_type::dense_block_order() != 2 ||
                Traits::right_type::dense_block_order() != 2 ||
                BoundaryBlockShape<typename Traits::codomain_type>::dense_block_order +
                        BoundaryBlockShape<typename Traits::domain_type>::dense_block_order !=
                    2)
  {
    return false;
  }
  else
  {
    constexpr auto permutation = make_pairwise_output_dense_permutation<Traits>();
    return permutation == make_identity_axis_permutation<2>();
  }
}

template <class Tensor>
concept AsyncMatrixContractionSource =
    AsyncBlockTensorView<Tensor> &&
    AsyncLocalBlockStorageFor<typename std::remove_cvref_t<Tensor>::storage_policy, block_tensor_value_t<Tensor>,
                              std::remove_cvref_t<Tensor>::key_coordinate_count(),
                              std::remove_cvref_t<Tensor>::dense_block_order()>;

template <class OutputStorage, class LeftTensor, class RightTensor>
concept AsyncMatrixContractionOutput =
    PairwiseContractionSources<LeftTensor, RightTensor> && SparseBlockStorage<OutputStorage> &&
    BlockInputFor<pairwise_contraction_value_t<LeftTensor, RightTensor>, LeftTensor> &&
    BlockInputFor<pairwise_contraction_value_t<LeftTensor, RightTensor>, RightTensor> &&
    AsyncLocalBlockStorageFor<
        OutputStorage, typename PairwiseContractionOutputTraits<OutputStorage, LeftTensor, RightTensor>::value_type,
        PairwiseContractionOutputTraits<OutputStorage, LeftTensor, RightTensor>::key_count,
        PairwiseContractionOutputTraits<OutputStorage, LeftTensor, RightTensor>::dense_order>;

template <class OutputTensor, class LeftTensor, class RightTensor, std::size_t ContractedCount = 1>
concept CompatibleFixedPairwiseContractionOutput =
    PairwiseContractionSources<LeftTensor, RightTensor> && PlanarBlockTensor<OutputTensor, LeftTensor> &&
    MutableBlockTensorView<OutputTensor> &&
    (std::same_as<block_tensor_value_t<OutputTensor>, pairwise_contraction_value_t<LeftTensor, RightTensor>> ||
     (((MutableImmediateBlockTensorView<OutputTensor> && ImmediateBlockTensorView<LeftTensor> &&
        ImmediateBlockTensorView<RightTensor>) ||
       (MutableAsyncBlockTensorView<OutputTensor> && AsyncBlockTensorView<LeftTensor> &&
        AsyncBlockTensorView<RightTensor>) ||
       (CudaBlockPrecisionConversion<block_tensor_value_t<OutputTensor>, OutputTensor> &&
        CudaBlockPrecisionConversion<block_tensor_value_t<OutputTensor>, LeftTensor> &&
        CudaBlockPrecisionConversion<block_tensor_value_t<OutputTensor>, RightTensor>)) &&
      FixedFloating<block_tensor_value_t<OutputTensor>> && FixedFloating<block_tensor_value_t<LeftTensor>> &&
      FixedFloating<block_tensor_value_t<RightTensor>>)) &&
    std::same_as<typename std::remove_cvref_t<OutputTensor>::key_type,
                 typename PairwiseContractionTraits<LeftTensor, RightTensor, ContractedCount>::result_key_type> &&
    std::same_as<typename std::remove_cvref_t<OutputTensor>::codomain_type,
                 typename PairwiseContractionTraits<LeftTensor, RightTensor, ContractedCount>::codomain_type> &&
    std::same_as<typename std::remove_cvref_t<OutputTensor>::domain_type,
                 typename PairwiseContractionTraits<LeftTensor, RightTensor, ContractedCount>::domain_type>;

template <class OutputTensor, class LeftTensor, class RightTensor, std::size_t ContractedCount = 1>
concept LocalFixedPairwiseContractionOutput =
    CompatibleFixedPairwiseContractionOutput<OutputTensor, LeftTensor, RightTensor, ContractedCount> &&
    LocalBlockStorageFor<typename std::remove_cvref_t<OutputTensor>::storage_policy,
                         typename std::remove_cvref_t<OutputTensor>::value_type,
                         std::remove_cvref_t<OutputTensor>::key_coordinate_count(),
                         std::remove_cvref_t<OutputTensor>::dense_block_order()> &&
    !MutableAsyncBlockTensorView<OutputTensor> &&
    SupportedBlockContraction<pairwise_mutable_block_t<OutputTensor>, LeftTensor, RightTensor, ContractedCount>;

template <class OutputTensor, class LeftTensor, class RightTensor>
concept AsyncMatrixFixedPairwiseContractionOutput =
    CompatibleFixedPairwiseContractionOutput<OutputTensor, LeftTensor, RightTensor> &&
    BlockInputFor<block_tensor_value_t<OutputTensor>, LeftTensor> &&
    BlockInputFor<block_tensor_value_t<OutputTensor>, RightTensor> && MutableAsyncBlockTensorView<OutputTensor>;

template <class Traits, class LeftTensor, class RightTensor, std::size_t... Axis>
auto pairwise_contracted_spaces_equal(LeftTensor const& left, RightTensor const& right,
                                      std::index_sequence<Axis...>) -> bool
{
  return ((left.domain().template space<Traits::left_domain_size - Traits::contracted_count + Axis>() ==
           right.codomain().template space<Axis>()) &&
          ...);
}

template <class Traits, class LeftTensor, class RightTensor>
void validate_pairwise_contraction(LeftTensor const& left, RightTensor const& right)
{
  using left_type = typename Traits::left_type;
  using right_type = typename Traits::right_type;
  static_assert(Scalar<pairwise_contraction_value_t<left_type, right_type>>,
                "BlockTensor contraction requires a scalar multiplication result");
  static_assert(left_type::order() + right_type::order() >= 2 * Traits::contracted_count);

  if (left.symmetry() != right.symmetry())
  {
    throw std::invalid_argument("BlockTensor contraction requires matching symmetries");
  }
  if (!pairwise_contracted_spaces_equal<Traits>(left, right, std::make_index_sequence<Traits::contracted_count>{}))
  {
    throw std::invalid_argument("BlockTensor contraction requires exactly equal contracted spaces");
  }
}

template <class Traits, class OutputTensor, class LeftTensor, class RightTensor>
void validate_fixed_pairwise_contraction_output(OutputTensor const& output, LeftTensor const& left,
                                                RightTensor const& right,
                                                std::span<typename Traits::result_key_type const> result_keys)
{
  if (same_block_tensor_object(output, left) || same_block_tensor_object(output, right))
  {
    throw std::invalid_argument("fixed BlockTensor contraction output must not be an input tensor");
  }
  if (output.symmetry() != left.symmetry() ||
      output.codomain() != make_pairwise_contraction_codomain<Traits::contracted_count>(left, right) ||
      output.domain() != make_pairwise_contraction_domain<Traits::contracted_count>(left, right))
  {
    throw std::invalid_argument("fixed BlockTensor contraction output has incompatible symmetry or boundaries");
  }
  if (!std::ranges::includes(output.stored_keys(), result_keys))
  {
    throw std::invalid_argument("fixed BlockTensor contraction output omits a required result block");
  }
}

template <class Traits, class OutputTensor, class LeftTensor, class RightTensor>
void execute_local_pairwise_contraction(OutputTensor& output, LeftTensor const& left_input,
                                        RightTensor const& right_input,
                                        std::vector<PairwiseContractionWorkItem<Traits>> const& bindings, Precision p)
{
  using left_type = typename Traits::left_type;
  using value_type = typename std::remove_cvref_t<OutputTensor>::value_type;
  if (bindings.empty()) return;
  auto const& left = pairwise_operand<value_type>(left_input);
  auto const& right = pairwise_operand<value_type>(right_input);
  std::vector<std::size_t> group_offsets;
  group_offsets.reserve(output.stored_block_count() + 1);
  group_offsets.push_back(0);
  for (std::size_t index = 1; index < bindings.size(); ++index)
  {
    if (bindings[index].initializes_result) group_offsets.push_back(index);
  }
  if (!bindings.empty()) group_offsets.push_back(bindings.size());
  constexpr auto output_permutation = make_pairwise_output_dense_permutation<Traits>();

  auto const axes = [] {
    constexpr auto count = Traits::contracted_dense_count;
    std::array<std::pair<std::size_t, std::size_t>, count> pairs{};
    for (std::size_t axis = 0; axis < count; ++axis)
      pairs[axis] = {left_type::dense_block_order() - count + axis, axis};
    return linalg::make_contraction_axes<left_type::dense_block_order(), Traits::right_type::dense_block_order()>(
        pairs);
  }();

  auto execute_group = [&](std::size_t group) {
    std::size_t const first = group_offsets[group];
    std::size_t const last = group_offsets[group + 1];
    auto output_block = permute_block<output_permutation>(output.block_by_ordinal(bindings[first].result_ordinal));

    for (std::size_t index = first; index < last; ++index)
    {
      auto const& binding = bindings[index];
      auto const left_block = std::as_const(left).block_by_ordinal(binding.left_ordinal);
      auto const right_block = std::as_const(right).block_by_ordinal(binding.right_ordinal);
      value_type const beta = index == first ? value_type{0} : value_type{1};
      linalg::contract(output_block, value_type{1}, left_block, right_block, axes, beta, p);
    }
  };

#if UNI20_BACKEND_CUBLAS
  {
    using Left = block_tensor_const_block_t<decltype(left)>;
    using Right = block_tensor_const_block_t<decltype(right)>;
    using Output = block_tensor_mutable_block_t<OutputTensor>;
    using Operation = linalg::contract_op<left_type::dense_block_order(), Traits::right_type::dense_block_order(),
                                          Traits::contracted_dense_count>;
    using Override = linalg::backend_selector_override<Operation, CudaStorage>;
    if constexpr (Traits::contracted_has_key && StridedTensorView<Left> && StridedTensorView<Right> &&
                  MutableStridedTensorView<Output> && std::same_as<tensor_storage_policy_t<Left>, CudaStorage> &&
                  std::same_as<tensor_storage_policy_t<Right>, CudaStorage> &&
                  std::same_as<tensor_storage_policy_t<Output>, CudaStorage> &&
                  !requires(Operation const& op) { Override::select(op); } &&
                  cuda_block_contraction::Supported<value_type, mutable_tensor_mdspec_t<Output>, tensor_mdspec_t<Left>,
                                                    tensor_mdspec_t<Right>>)
    {
      if (auto remaining =
              cuda_block_contraction::try_contract<Traits, output_permutation>(output, left, right, bindings))
      {
        if (!remaining->empty())
          execute_block_batch(typename std::remove_cvref_t<OutputTensor>::storage_policy::block_execution_policy{},
                              remaining->size(), [&](std::size_t i) { execute_group((*remaining)[i]); });
        return;
      }
    }
  }
#endif

#if UNI20_BACKEND_BLAS
  constexpr auto k = Traits::contracted_dense_count;
  using Left = block_tensor_const_block_t<decltype(left)>;
  using Right = block_tensor_const_block_t<decltype(right)>;
  using Output = block_tensor_mutable_block_t<OutputTensor>;
  using Operation = linalg::contract_op<left_type::dense_block_order(), Traits::right_type::dense_block_order(), k>;
  using Override = linalg::backend_selector_override<Operation, HostStorage>;
  if constexpr (k > 1 && StridedTensorView<Left> && StridedTensorView<Right> && MutableStridedTensorView<Output> &&
                std::same_as<tensor_storage_policy_t<Left>, HostStorage> &&
                std::same_as<tensor_storage_policy_t<Right>, HostStorage> &&
                std::same_as<tensor_storage_policy_t<Output>, HostStorage> &&
                !requires(Operation const& op) { Override::select(op); } &&
                linalg::detail::packed_contraction::eligible<linalg::BlasBackend, mutable_tensor_mdspec_t<Output>,
                                                             value_type, tensor_mdspec_t<Left>,
                                                             tensor_mdspec_t<Right>>())
  {
    using Policy = typename std::remove_cvref_t<OutputTensor>::storage_policy::block_execution_policy;
    auto read = [](auto const& block) { return mdspec_of(block); };
    auto get_left = [&](std::size_t i) { return read(left.block_by_ordinal(i)); };
    auto get_right = [&](std::size_t i) { return read(right.block_by_ordinal(i)); };
    auto get_output = [&](std::size_t i) {
      auto block = permute_block<output_permutation>(output.block_by_ordinal(i));
      return mdspec_of(block);
    };
    auto batch = [](std::size_t n, auto work) { execute_block_batch(Policy{}, n, work); };
    if (linalg::detail::packed_contraction::try_grouped<k, std::same_as<Policy, SchedulerBatchBlockExecution>>(
            {linalg::BlasBackend{}}, bindings, group_offsets, left.stored_block_count(), get_left,
            right.stored_block_count(), get_right, get_output, batch))
      return;
  }
#endif

  execute_block_batch(typename std::remove_cvref_t<OutputTensor>::storage_policy::block_execution_policy{},
                      group_offsets.size() - 1, execute_group);
}

template <MutableTensorView Block>
async::AsyncTask co_zero_pairwise_block(async::WriteBuffer<Block> output, Precision p)
{
  auto output_storage = output.storage();
  auto awaited = co_await async::all(output_storage);
  auto& storage = std::get<0>(awaited);
  if (!storage.constructed()) throw async::buffer_write_uninitialized{};
  declare_output_precision(*storage, p, OutputValues::Overwritten);
  uni20::fill(*storage, scalar_at_precision<tensor_element_t<Block>>(0, p));
  co_return;
}

// Complete and fixed outputs can have gaps between contributing groups.
// The required keys are a sorted subset of the stored keys.
template <class OutputTensor, class Bindings>
void bind_stored_pairwise_output(OutputTensor const& output, Bindings& bindings)
{
  auto const keys = output.stored_keys();
  if (bindings.empty() || bindings.back().result_ordinal + 1 == keys.size()) return;
  std::size_t ordinal = 0;
  for (auto& item : bindings)
  {
    if (item.initializes_result)
    {
      while (ordinal < keys.size() && keys[ordinal] != item.result_key)
        ++ordinal;
      DEBUG_CHECK(ordinal < keys.size(), "BlockTensor work item has no stored block binding");
    }
    item.result_ordinal = ordinal;
  }
}

template <class OutputTensor, class Bindings>
void zero_unbound_pairwise_output_blocks(OutputTensor& output, Bindings const& bindings, Precision p)
{
  std::vector<bool> bound(output.stored_block_count(), false);
  for (auto const& binding : bindings)
    bound[binding.result_ordinal] = true;

  std::vector<std::size_t> unbound_ordinals;
  unbound_ordinals.reserve(output.stored_block_count());
  for (std::size_t ordinal = 0; ordinal < bound.size(); ++ordinal)
  {
    if (!bound[ordinal]) unbound_ordinals.push_back(ordinal);
  }
  if (unbound_ordinals.empty()) return;

  if constexpr (!MutableAsyncBlockTensorView<OutputTensor>)
  {
    execute_block_batch(typename std::remove_cvref_t<OutputTensor>::storage_policy::block_execution_policy{},
                        unbound_ordinals.size(), [&](std::size_t index) {
                          auto block = output.block_by_ordinal(unbound_ordinals[index]);
                          using value_type = typename std::remove_cvref_t<OutputTensor>::value_type;
                          uni20::fill(block, scalar_at_precision<value_type>(0, p));
                        });
  }
  else
  {
    using value_type = typename std::remove_cvref_t<OutputTensor>::value_type;
    for (auto const ordinal : unbound_ordinals)
    {
      if constexpr (has_runtime_precision_v<value_type>)
        async::schedule(co_zero_pairwise_block(output.async_block_by_ordinal(ordinal).write(), p));
      else
        uni20::fill(output.async_block_by_ordinal(ordinal), value_type{});
    }
  }
}

} // namespace detail

/// \brief Contract an adjacent group of BlockTensor boundary factors.
/// \details Contracts the last `ContractedCount` domain factors of \p left
///          with the first `ContractedCount` codomain factors of \p right in
///          planar order. Every paired space must be exactly equal. Sparse
///          worklist generation matches all contracted block coordinates. The host
///          BLAS path can share packed inputs across products. Other cases dispatch
///          each pair through the ordinary tensor contraction interface.
/// \tparam ContractedCount Number of adjacent factor pairs to contract.
/// \tparam OutputStorage Local storage for the owning result. A
///                       complete policy also stores legal zero result blocks.
/// \tparam LeftTensor Left BlockTensor-like operand.
/// \tparam RightTensor Right BlockTensor-like operand.
/// \param left Operand contributing the contracted domain suffix.
/// \param right Operand contributing the contracted codomain prefix.
/// \param requested Optional operation precision; otherwise use logical input defaults.
/// \return Tensor over all uncontracted factors.
/// \throws std::invalid_argument If symmetries or any paired space values differ.
template <std::size_t ContractedCount, class OutputStorage = detail::DefaultPairwiseContractionStorage,
          class LeftTensor, class RightTensor>
  requires detail::AdjacentContractionSources<LeftTensor, RightTensor, ContractedCount> &&
           detail::LocalContractionSource<LeftTensor> && detail::LocalContractionSource<RightTensor> &&
           detail::LocalContractionOutput<
               detail::selected_pairwise_storage_t<OutputStorage, detail::default_pairwise_storage_t<LeftTensor>>,
               LeftTensor, RightTensor, ContractedCount>
auto contract_adjacent(LeftTensor const& left, RightTensor const& right, std::optional<Precision> requested = {})
{
  using selected_output_storage =
      detail::selected_pairwise_storage_t<OutputStorage, detail::default_pairwise_storage_t<LeftTensor>>;
  using traits = detail::PairwiseContractionTraits<LeftTensor, RightTensor, ContractedCount>;
  using value_type = detail::pairwise_contraction_value_t<LeftTensor, RightTensor>;
  detail::validate_pairwise_contraction<traits>(left, right);
  auto const p = detail::block_operation_precision<detail::pairwise_contraction_value_t<LeftTensor, RightTensor>>(
      requested, left, right);

  auto bindings = detail::make_pairwise_contraction_worklist<traits>(left, right);
  auto result_keys = detail::group_pairwise_contraction_worklist(bindings);
  auto result_codomain = detail::make_pairwise_contraction_codomain<ContractedCount>(left, right);
  auto result_domain = detail::make_pairwise_contraction_domain<ContractedCount>(left, right);
  using result_type = BlockTensor<value_type, typename traits::codomain_type, typename traits::domain_type,
                                  selected_output_storage, block_tensor_category_t<LeftTensor>>;
  auto result = detail::make_pairwise_contraction_result<result_type>(left, left.symmetry(), std::move(result_codomain),
                                                                      std::move(result_domain), std::move(result_keys));
  detail::declare_block_output_precision(result, p);
  if constexpr (CompleteBlockStorage<selected_output_storage>)
  {
    detail::bind_stored_pairwise_output(result, bindings);
    detail::zero_unbound_pairwise_output_blocks(result, bindings, p);
  }
  detail::execute_local_pairwise_contraction<traits>(result, left, right, bindings, p);
  return result;
}

/// \brief Overwrite a fixed BlockTensor with an adjacent group contraction.
/// \details The output must have the exact result boundary and contain every
///          worklist-produced key. Additional stored blocks become zero.
/// \tparam ContractedCount Number of adjacent factor pairs to contract.
/// \param output Existing fixed-structure result tensor.
/// \param left Operand contributing the contracted domain suffix.
/// \param right Operand contributing the contracted codomain prefix.
/// \param requested Optional operation precision; otherwise use logical input defaults.
/// \pre Output numerical storage does not overlap either input.
/// \throws std::invalid_argument If inputs or fixed output are incompatible.
template <std::size_t ContractedCount, class OutputTensor, class LeftTensor, class RightTensor>
  requires detail::AdjacentContractionSources<LeftTensor, RightTensor, ContractedCount> &&
           detail::LocalContractionSource<LeftTensor> && detail::LocalContractionSource<RightTensor> &&
           detail::LocalFixedPairwiseContractionOutput<OutputTensor, LeftTensor, RightTensor, ContractedCount>
void contract_adjacent(OutputTensor& output, LeftTensor const& left, RightTensor const& right,
                       std::optional<Precision> requested = {})
{
  using traits = detail::PairwiseContractionTraits<LeftTensor, RightTensor, ContractedCount>;
  detail::validate_pairwise_contraction<traits>(left, right);
  auto const p = detail::block_operation_precision<block_tensor_value_t<OutputTensor>>(requested, left, right);
  auto bindings = detail::make_pairwise_contraction_worklist<traits>(left, right);
  auto const result_keys = detail::group_pairwise_contraction_worklist(bindings);
  detail::validate_fixed_pairwise_contraction_output<traits>(output, left, right, result_keys);
  detail::declare_block_output_precision(output, p);

  detail::bind_stored_pairwise_output(output, bindings);
  detail::zero_unbound_pairwise_output_blocks(output, bindings, p);
  detail::execute_local_pairwise_contraction<traits>(output, left, right, bindings, p);
}

/// \brief Contract one adjacent BlockTensor factor pair into an owning result.
/// \details This first host path contracts the rightmost domain factor of
///          \p left with the leftmost codomain factor of \p right. The explicit
///          axis positions must name those factors. Contracted spaces must be
///          exactly equal, including labels and explicit duality. Only stored
///          block pairs with the same contracted basis occurrence contribute;
///          no dense symmetry-erasing materialization is permitted.
/// \tparam LeftAxis Flattened codomain-then-domain axis of \p left.
/// \tparam RightAxis Flattened codomain-then-domain axis of \p right.
/// \tparam OutputStorage Local storage policy for the owning result.
/// \tparam LeftTensor Left BlockTensor-like operand.
/// \tparam RightTensor Right BlockTensor-like operand.
/// \param left Left operand, whose contracted factor must be its rightmost domain factor.
/// \param right Right operand, whose contracted factor must be its leftmost codomain factor.
/// \param requested Optional operation precision, forwarded to every dense contribution.
/// \return Tensor over the uncontracted boundary factors.
/// \throws std::invalid_argument If symmetries or contracted space values differ.
template <std::size_t LeftAxis, std::size_t RightAxis, class OutputStorage = detail::DefaultPairwiseContractionStorage,
          class LeftTensor, class RightTensor>
  requires detail::AdjacentContractionSources<LeftTensor, RightTensor> && detail::LocalContractionSource<LeftTensor> &&
           detail::LocalContractionSource<RightTensor> &&
           detail::LocalContractionOutput<
               detail::selected_pairwise_storage_t<OutputStorage, detail::default_pairwise_storage_t<LeftTensor>>,
               LeftTensor, RightTensor> &&
           (LeftAxis == std::remove_cvref_t<LeftTensor>::order() - 1) && (RightAxis == 0)
auto contract(LeftTensor const& left, RightTensor const& right, std::optional<Precision> requested = {})
{
  return contract_adjacent<1, OutputStorage>(left, right, requested);
}

/// \brief Overwrite a fixed BlockTensor with one adjacent pairwise contraction.
/// \details The output structure is immutable: it must have the exact result
///          symmetry and boundaries and store every block produced by the
///          sparse worklist. Additional stored output blocks are set to zero.
///          Immediate storage completes before return.
/// \tparam LeftAxis Flattened codomain-then-domain axis of \p left.
/// \tparam RightAxis Flattened codomain-then-domain axis of \p right.
/// \param output Existing output whose numerical value is replaced.
/// \param left Left operand, whose contracted factor must be its rightmost domain factor.
/// \param right Right operand, whose contracted factor must be its leftmost codomain factor.
/// \param requested Optional operation precision, forwarded to every dense contribution.
/// \pre Output numerical storage does not overlap either input.
/// \throws std::invalid_argument If input spaces are incompatible, the output
///         is an input object, or its fixed structure cannot represent the result.
template <std::size_t LeftAxis, std::size_t RightAxis, class OutputTensor, class LeftTensor, class RightTensor>
  requires detail::AdjacentContractionSources<LeftTensor, RightTensor> && detail::LocalContractionSource<LeftTensor> &&
           detail::LocalContractionSource<RightTensor> &&
           detail::LocalFixedPairwiseContractionOutput<OutputTensor, LeftTensor, RightTensor> &&
           (LeftAxis == std::remove_cvref_t<LeftTensor>::order() - 1) && (RightAxis == 0)
void contract(OutputTensor& output, LeftTensor const& left, RightTensor const& right,
              std::optional<Precision> requested = {})
{
  contract_adjacent<1>(output, left, right, requested);
}

/// \brief Schedule independent dense-block matrix products for an adjacent contraction.
/// \details Structure and the sparse logical worklist are constructed
///          synchronously. Each result block has its own `Async<Tensor>`
///          timeline, so distinct blocks may execute concurrently while
///          contributions to one output block are causally serialized. Logical
///          precision defaults are resolved at submission, independently of
///          numerical leaf epochs. The
///          returned BlockTensor is immediate; only its numerical blocks may
///          still be pending. This first lowering supports rank-two dense
///          blocks with the natural matrix-product output axis order.
/// \tparam LeftAxis Flattened codomain-then-domain axis of \p left.
/// \tparam RightAxis Flattened codomain-then-domain axis of \p right.
/// \tparam OutputStorage Async sparse output policy, or the storage-selected default.
/// \tparam LeftTensor Left async-block BlockTensor operand.
/// \tparam RightTensor Right async-block BlockTensor operand.
/// \param left Left operand, whose contracted factor must be its rightmost domain factor.
/// \param right Right operand, whose contracted factor must be its leftmost codomain factor.
/// \param requested Optional operation precision, forwarded to every dense contribution.
/// \return Sparse tensor with scheduled per-block numerical values.
/// \pre An async scheduler is active on the submitting application thread.
/// \throws std::invalid_argument If symmetries or contracted space values differ.
template <std::size_t LeftAxis, std::size_t RightAxis, class OutputStorage = detail::DefaultPairwiseContractionStorage,
          class LeftTensor, class RightTensor>
  requires detail::AdjacentContractionSources<LeftTensor, RightTensor> &&
           detail::AsyncMatrixContractionSource<LeftTensor> && detail::AsyncMatrixContractionSource<RightTensor> &&
           detail::AsyncMatrixContractionOutput<
               detail::selected_pairwise_storage_t<OutputStorage,
                                                   typename std::remove_cvref_t<LeftTensor>::storage_policy>,
               LeftTensor, RightTensor> &&
           (detail::is_async_matrix_product_geometry<detail::PairwiseContractionTraits<LeftTensor, RightTensor>>()) &&
           (LeftAxis == std::remove_cvref_t<LeftTensor>::order() - 1) && (RightAxis == 0)
auto contract(LeftTensor const& left, RightTensor const& right, std::optional<Precision> requested = {})
{
  using selected_output_storage =
      detail::selected_pairwise_storage_t<OutputStorage, typename std::remove_cvref_t<LeftTensor>::storage_policy>;
  using traits = detail::PairwiseContractionTraits<LeftTensor, RightTensor>;
  using value_type = detail::pairwise_contraction_value_t<LeftTensor, RightTensor>;
  detail::validate_pairwise_contraction<traits>(left, right);
  auto const p = detail::block_operation_precision<detail::pairwise_contraction_value_t<LeftTensor, RightTensor>>(
      requested, left, right);

  auto bindings = detail::make_pairwise_contraction_worklist<traits>(left, right);
  auto result_keys = detail::group_pairwise_contraction_worklist(bindings);

  auto result_codomain = detail::make_pairwise_contraction_codomain(left, right);
  auto result_domain = detail::make_pairwise_contraction_domain(left, right);
  using result_type = BlockTensor<value_type, typename traits::codomain_type, typename traits::domain_type,
                                  selected_output_storage, block_tensor_category_t<LeftTensor>>;
  auto result = detail::block_tensor_access::allocate_from_canonical_keys<result_type>(
      left.symmetry(), std::move(result_codomain), std::move(result_domain), result_keys);
  detail::declare_block_output_precision(result, p);

  for (auto const& binding : bindings)
  {
    auto& output_block = result.async_block_by_ordinal(binding.result_ordinal);
    auto const& left_block = left.async_block_by_ordinal(binding.left_ordinal);
    auto const& right_block = right.async_block_by_ordinal(binding.right_ordinal);
    if (binding.initializes_result)
    {
      linalg::assign_product(selected_output_storage::backend_selector(), output_block, left_block, right_block, p);
    }
    else
    {
      linalg::add_product(selected_output_storage::backend_selector(), output_block, left_block, right_block, p);
    }
  }
  return result;
}

/// \brief Schedule an adjacent pairwise contraction into fixed async BlockTensor storage.
/// \details Validation completes synchronously before output epochs are
///          modified. Output-only blocks are scheduled to become zero;
///          contributing blocks are initialized by their first product and
///          subsequent products accumulate in that block's epoch order.
/// \pre An async scheduler is active on the submitting application thread.
/// \pre Output numerical storage does not overlap either input.
/// \throws std::invalid_argument If input spaces are incompatible, the output
///         is an input object, or its fixed structure cannot represent the result.
template <std::size_t LeftAxis, std::size_t RightAxis, class OutputTensor, class LeftTensor, class RightTensor>
  requires detail::AdjacentContractionSources<LeftTensor, RightTensor> &&
           detail::AsyncMatrixContractionSource<LeftTensor> && detail::AsyncMatrixContractionSource<RightTensor> &&
           detail::AsyncMatrixFixedPairwiseContractionOutput<OutputTensor, LeftTensor, RightTensor> &&
           (detail::is_async_matrix_product_geometry<detail::PairwiseContractionTraits<LeftTensor, RightTensor>>()) &&
           (LeftAxis == std::remove_cvref_t<LeftTensor>::order() - 1) && (RightAxis == 0)
void contract(OutputTensor& output, LeftTensor const& left, RightTensor const& right,
              std::optional<Precision> requested = {})
{
  using traits = detail::PairwiseContractionTraits<LeftTensor, RightTensor>;
  detail::validate_pairwise_contraction<traits>(left, right);
  auto const p = detail::block_operation_precision<block_tensor_value_t<OutputTensor>>(requested, left, right);
  auto bindings = detail::make_pairwise_contraction_worklist<traits>(left, right);
  auto const result_keys = detail::group_pairwise_contraction_worklist(bindings);
  detail::validate_fixed_pairwise_contraction_output<traits>(output, left, right, result_keys);
  detail::declare_block_output_precision(output, p);

  detail::bind_stored_pairwise_output(output, bindings);
  detail::zero_unbound_pairwise_output_blocks(output, bindings, p);
  using storage_policy = typename std::remove_cvref_t<OutputTensor>::storage_policy;
  for (auto const& binding : bindings)
  {
    auto& output_block = output.async_block_by_ordinal(binding.result_ordinal);
    auto const& left_block = left.async_block_by_ordinal(binding.left_ordinal);
    auto const& right_block = right.async_block_by_ordinal(binding.right_ordinal);
    if (binding.initializes_result)
    {
      linalg::assign_product(storage_policy::backend_selector(), output_block, left_block, right_block, p);
    }
    else
    {
      linalg::add_product(storage_policy::backend_selector(), output_block, left_block, right_block, p);
    }
  }
}

// Keep the remedies on the declaration line printed by C++23 compilers.
template <class OutputStorage = detail::DefaultPairwiseContractionStorage, ImmediateBlockTensorView L,
          ImmediateBlockTensorView R>
  requires detail::PairwiseContractionSources<L, R> &&
               (block_tensor_domain_t<L>::size() == block_tensor_codomain_t<R>::size()) &&
               (!detail::use_assume_exact_or_at_precision<detail::pairwise_contraction_value_t<L, R>,
                                                          block_tensor_const_block_t<L>> ||
                !detail::use_assume_exact_or_at_precision<detail::pairwise_contraction_value_t<L, R>,
                                                          block_tensor_const_block_t<R>>)
void contract(L const&, R const&, std::optional<Precision> = {}) = delete; // Use assume_exact(x) or at_precision<S>(x).

/// \brief Compose two maps, applying the right operand first.
/// \details Every input of the left map must match the corresponding output
///          of the right map, including its label. An empty seam yields an outer product.
template <class OutputStorage = detail::DefaultPairwiseContractionStorage, BlockTensorView Left, BlockTensorView Right>
  requires(block_tensor_domain_t<Left>::size() == block_tensor_codomain_t<Right>::size()) &&
          requires(Left const& left, Right const& right, std::optional<Precision> p) {
            contract_adjacent<block_tensor_domain_t<Left>::size(), OutputStorage>(left, right, p);
          }
auto contract(Left const& left, Right const& right, std::optional<Precision> requested = {})
{
  return contract_adjacent<block_tensor_domain_t<Left>::size(), OutputStorage>(left, right, requested);
}

/// \brief Write the composition of two maps into an existing result.
template <BlockTensorView Output, BlockTensorView Left, BlockTensorView Right>
  requires(block_tensor_domain_t<Left>::size() == block_tensor_codomain_t<Right>::size()) &&
          requires(Output& output, Left const& left, Right const& right, std::optional<Precision> p) {
            contract_adjacent<block_tensor_domain_t<Left>::size()>(output, left, right, p);
          }
void contract(Output& output, Left const& left, Right const& right, std::optional<Precision> requested = {})
{
  contract_adjacent<block_tensor_domain_t<Left>::size()>(output, left, right, requested);
}

/// \brief Compose async maps with one matched matrix factor.
template <class OutputStorage = detail::DefaultPairwiseContractionStorage, AsyncBlockTensorView Left,
          AsyncBlockTensorView Right>
  requires(block_tensor_domain_t<Left>::size() == 1 && block_tensor_codomain_t<Right>::size() == 1) &&
          requires(Left const& left, Right const& right, std::optional<Precision> p) {
            contract<Left::order() - 1, 0, OutputStorage>(left, right, p);
          }
auto contract(Left const& left, Right const& right, std::optional<Precision> requested = {})
{
  return contract<Left::order() - 1, 0, OutputStorage>(left, right, requested);
}

/// \brief Overwrite an async matrix result with the composition of two maps.
template <MutableAsyncBlockTensorView Output, AsyncBlockTensorView Left, AsyncBlockTensorView Right>
  requires(block_tensor_domain_t<Left>::size() == 1 && block_tensor_codomain_t<Right>::size() == 1) &&
          requires(Output& output, Left const& left, Right const& right, std::optional<Precision> p) {
            contract<Left::order() - 1, 0>(output, left, right, p);
          }
void contract(Output& output, Left const& left, Right const& right, std::optional<Precision> requested = {})
{
  contract<Left::order() - 1, 0>(output, left, right, requested);
}

namespace detail
{

// The other-hand pairing joins the first Count inputs of L : (V) <- (X, A) to the last Count
// outputs of R : (B, X) <- (C), giving (B, V) <- (C, A). Bending A around the right end of L and
// B around the left end of R gives L' : (V, Ā) <- (X) and R' : (X) <- (B̄, C), an ordinary
// adjacent pairing. Its result (V, Ā) <- (B̄, C) is a cut of (B, V) <- (C, A), so the contraction
// writes the result through that cut. This relies on a cut being a view, which holds for unique fusion
// with a trivial associator. Other fusion styles need pairing coefficients.
template <class LeftTensor, class RightTensor, std::size_t Count>
concept OtherHandContractionShapes =
    PlanarBlockTensor<LeftTensor, RightTensor> && (Count <= block_tensor_domain_t<LeftTensor>::size()) &&
    (Count <= block_tensor_codomain_t<RightTensor>::size());

template <std::size_t Count, class LeftTensor, class RightTensor>
auto make_other_hand_codomain(LeftTensor const& left, RightTensor const& right)
{
  constexpr std::size_t right_free_outputs = block_tensor_codomain_t<RightTensor>::size() - Count;
  return codomain_from_tuple(
      std::tuple_cat(tuple_slice<0, right_free_outputs>(right.codomain().spaces()), left.codomain().spaces()));
}

template <std::size_t Count, class LeftTensor, class RightTensor>
auto make_other_hand_domain(LeftTensor const& left, RightTensor const& right)
{
  constexpr std::size_t left_free_inputs = block_tensor_domain_t<LeftTensor>::size() - Count;
  return domain_from_tuple(
      std::tuple_cat(right.domain().spaces(), tuple_slice<Count, left_free_inputs>(left.domain().spaces())));
}

template <class LeftTensor, class RightTensor, std::size_t Count>
  requires OtherHandContractionShapes<LeftTensor, RightTensor, Count>
struct OtherHandContractionTraits
{
    using left_type = std::remove_cvref_t<LeftTensor>;
    using right_type = std::remove_cvref_t<RightTensor>;
    static constexpr std::size_t left_free_inputs = left_type::domain_type::size() - Count;
    static constexpr std::size_t right_free_outputs = right_type::codomain_type::size() - Count;
    using left_view_type =
        BlockTensorRepartitionView<left_type const, MorphismSide::Domain, BoundaryEnd::Right, left_free_inputs>;
    using right_view_type =
        BlockTensorRepartitionView<right_type const, MorphismSide::Codomain, BoundaryEnd::Left, right_free_outputs>;
    using codomain_type =
        decltype(make_other_hand_codomain<Count>(std::declval<left_type const&>(), std::declval<right_type const&>()));
    using domain_type =
        decltype(make_other_hand_domain<Count>(std::declval<left_type const&>(), std::declval<right_type const&>()));

    // The cut of the result (B, V) <- (C, A) that the adjacent pairing of the views produces:
    // its codomain (V, Ā) starts after B in the cyclic word of the result.
    static constexpr std::size_t result_cut_codomain_size = left_type::codomain_type::size() + left_free_inputs;
    static constexpr auto result_cut_start = static_cast<std::ptrdiff_t>(right_free_outputs);
};

template <class LeftTensor, class RightTensor, std::size_t Count, class OutputStorage>
concept OtherHandContractionSources =
    OtherHandContractionShapes<LeftTensor, RightTensor, Count> && LocalContractionSource<LeftTensor> &&
    LocalContractionSource<RightTensor> &&
    AdjacentContractionSources<typename OtherHandContractionTraits<LeftTensor, RightTensor, Count>::left_view_type,
                               typename OtherHandContractionTraits<LeftTensor, RightTensor, Count>::right_view_type,
                               Count> &&
    LocalContractionOutput<selected_pairwise_storage_t<OutputStorage, default_pairwise_storage_t<LeftTensor>>,
                           typename OtherHandContractionTraits<LeftTensor, RightTensor, Count>::left_view_type,
                           typename OtherHandContractionTraits<LeftTensor, RightTensor, Count>::right_view_type, Count>;

} // namespace detail

/// \brief Contract an adjacent group of factors at the right end of the left operand's domain.
/// \details `contract_adjacent<N, BoundaryEnd::Right>` is `contract_adjacent<N>`: the last `N`
///          inputs of \p left join the first `N` outputs of \p right.
template <std::size_t ContractedCount, BoundaryEnd End, class OutputStorage = detail::DefaultPairwiseContractionStorage,
          class LeftTensor, class RightTensor>
  requires(End == BoundaryEnd::Right) &&
          requires(LeftTensor const& left, RightTensor const& right, std::optional<Precision> p) {
            contract_adjacent<ContractedCount, OutputStorage>(left, right, p);
          }
auto contract_adjacent(LeftTensor const& left, RightTensor const& right, std::optional<Precision> requested = {})
{
  return contract_adjacent<ContractedCount, OutputStorage>(left, right, requested);
}

/// \brief Contract an adjacent group of factors at the left end of the left operand's domain.
/// \details The other-hand pairing. For \f$L:(V)\leftarrow(X_1,\dots,X_N,A)\f$ and
///          \f$R:(B,X_1,\dots,X_N)\leftarrow(C)\f$, where \f$A\f$, \f$B\f$, \f$C\f$ and \f$V\f$
///          are lists of legs, it joins the first `N` inputs of \p left to the last `N` outputs
///          of \p right and returns
///          \f$(\mathrm{id}_B\otimes L)\circ(R\otimes\mathrm{id}_A):(B,V)\leftarrow(C,A)\f$.
///          It is the mirror image of `contract_adjacent<N>`: with inputs drawn on top,
///          \p right sits above and to the left of \p left. On a lattice vertex \f$T:(l,d)\leftarrow(u,r)\f$ the
///          vertical bond joins the lower vertex's first input \f$u\f$ to the upper vertex's last output \f$d\f$, which
///          is this pairing with `N = 1`.
///
///          Every paired space must be exactly equal. No leg crosses another, and each
///          block contributes with coefficient one. The operands are read
///          through zero-copy cuts, and the result is written through a cut of itself, so no
///          operand or result is copied. The joined legs lie in the middle of each stored block,
///          so the dense backend may need to pack them before multiplication.
/// \tparam ContractedCount Number of adjacent factor pairs to contract.
/// \tparam OutputStorage Local storage for the owning result. A complete policy also stores
///                       legal zero result blocks.
/// \param left Operand whose first `ContractedCount` inputs are joined.
/// \param right Operand whose last `ContractedCount` outputs are joined.
/// \param requested Optional operation precision; otherwise use logical input defaults.
/// \return Tensor \f$(B,V)\leftarrow(C,A)\f$ over all uncontracted factors.
/// \throws std::invalid_argument If symmetries or any paired space values differ.
template <std::size_t ContractedCount, BoundaryEnd End, class OutputStorage = detail::DefaultPairwiseContractionStorage,
          class LeftTensor, class RightTensor>
  requires(End == BoundaryEnd::Left) &&
          detail::OtherHandContractionSources<LeftTensor, RightTensor, ContractedCount, OutputStorage>
auto contract_adjacent(LeftTensor const& left, RightTensor const& right, std::optional<Precision> requested = {})
{
  using other_hand = detail::OtherHandContractionTraits<LeftTensor, RightTensor, ContractedCount>;
  using selected_output_storage =
      detail::selected_pairwise_storage_t<OutputStorage, detail::default_pairwise_storage_t<LeftTensor>>;
  using value_type = detail::pairwise_contraction_value_t<LeftTensor, RightTensor>;
  using result_type = BlockTensor<value_type, typename other_hand::codomain_type, typename other_hand::domain_type,
                                  selected_output_storage, block_tensor_category_t<LeftTensor>>;
  using result_cut_traits =
      detail::CutViewTraits<result_type, other_hand::result_cut_codomain_size, other_hand::result_cut_start>;
  using pairing_traits = detail::PairwiseContractionTraits<typename other_hand::left_view_type,
                                                           typename other_hand::right_view_type, ContractedCount>;

  auto const left_cut = repartition<MorphismSide::Domain, BoundaryEnd::Right, other_hand::left_free_inputs>(left);
  auto const right_cut = repartition<MorphismSide::Codomain, BoundaryEnd::Left, other_hand::right_free_outputs>(right);
  detail::validate_pairwise_contraction<pairing_traits>(left_cut, right_cut);
  auto const p = detail::block_operation_precision<value_type>(requested, left, right);

  // The work items and their result keys are in the frame of the cut. A key of the result has
  // the same coordinates in the order of its own boundary.
  auto bindings = detail::make_pairwise_contraction_worklist<pairing_traits>(left_cut, right_cut);
  auto const cut_keys = detail::group_pairwise_contraction_worklist(bindings);
  std::vector<typename result_type::key_type> result_keys;
  result_keys.reserve(cut_keys.size());
  for (auto const& cut_key : cut_keys)
  {
    std::array<std::size_t, result_type::key_coordinate_count()> coordinates{};
    for (std::size_t axis = 0; axis < coordinates.size(); ++axis)
      coordinates[result_cut_traits::key_permutation[axis]] = cut_key.coordinate(axis);
    result_keys.push_back(typename result_type::key_type{coordinates});
  }
  std::ranges::sort(result_keys);

  auto result = detail::make_pairwise_contraction_result<result_type>(
      left, left.symmetry(), detail::make_other_hand_codomain<ContractedCount>(left, right),
      detail::make_other_hand_domain<ContractedCount>(left, right), std::move(result_keys));
  detail::declare_block_output_precision(result, p);
  auto result_cut = detail::make_cut_view<other_hand::result_cut_codomain_size, other_hand::result_cut_start>(result);
  if constexpr (CompleteBlockStorage<selected_output_storage>)
  {
    detail::bind_stored_pairwise_output(result_cut, bindings);
    detail::zero_unbound_pairwise_output_blocks(result_cut, bindings, p);
  }
  detail::execute_local_pairwise_contraction<pairing_traits>(result_cut, left_cut, right_cut, bindings, p);
  return result;
}

/// \brief Form the planar tensor product of two BlockTensors side by side.
/// \details For \f$L:(V)\leftarrow(W)\f$ and \f$R:(V')\leftarrow(W')\f$ the result is
///          \f$L\otimes R:(V,V')\leftarrow(W,W')\f$, with \p left to the left of \p right. It is
///          `contract_adjacent<0>(left, right)`: no leg is joined and none crosses another.
/// \param left Operand on the left.
/// \param right Operand on the right.
/// \param requested Optional operation precision; otherwise use logical input defaults.
/// \return Owning tensor product.
template <class OutputStorage = detail::DefaultPairwiseContractionStorage, BlockTensorView Left, BlockTensorView Right>
  requires requires(Left const& left, Right const& right, std::optional<Precision> p) {
    contract_adjacent<0, OutputStorage>(left, right, p);
  }
auto tensor_product(Left const& left, Right const& right, std::optional<Precision> requested = {})
{
  return contract_adjacent<0, OutputStorage>(left, right, requested);
}

/// \brief Compose two maps: `left * right` is `contract(left, right)`, applying \p right first.
template <BlockTensorView Left, BlockTensorView Right>
  requires requires(Left const& left, Right const& right) { contract(left, right); }
auto operator*(Left const& left, Right const& right)
{
  return contract(left, right);
}

} // namespace uni20
