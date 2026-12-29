/**
 * \file block_tensor_join.hpp
 * \ingroup symmetry
 * \brief Join and split two adjacent legs by copying dense block fragments.
 */
#pragma once

#include <uni20/symmetry/block_sector_matrix.hpp>
#include <uni20/symmetry/block_tensor_adjoint.hpp>
#include <uni20/symmetry/block_tensor_contract.hpp>
#include <uni20/tensor/copy_into.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <memory>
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
template <class T>
concept RegularJoinFactor = PrototypeBlockFactor<T> && !std::same_as<primal_space_t<T>, IrregularSpace>;

template <class A, class B> struct LegJoinPlan
{
    using shape = BoundaryBlockShape<Domain<A, B>>;
    using pair_key = std::array<std::size_t, shape::key_coordinate_count>;
    using joined_type = std::conditional_t<shape::key_coordinate_count == 0, QNumSpace, BlockSpace>;

    struct Piece
    {
        std::size_t sector;
        pair_key pair;
        std::size_t offset;
    };

    Domain<A, B> legs;
    // In (joined sector, pair) order for splitting and for the stored map.
    std::vector<Piece> pieces;
    std::vector<std::size_t> by_pair;
    joined_type joined;

    LegJoinPlan(A a, B b) : legs(std::move(a), std::move(b)), joined(this->make_joined_space()) {}

    auto pair_index(pair_key const& pair) const -> std::size_t
    {
      if constexpr (shape::key_coordinate_count == 2)
        return pair[0] * factor_size(legs.template space<1>()) + pair[1];
      else if constexpr (shape::key_coordinate_count == 1)
        return pair[0];
      else
        return 0;
    }

  private:
    auto make_joined_space() -> joined_type
    {
      auto const sym = legs.template space<0>().symmetry();
      if (sym != legs.template space<1>().symmetry())
        throw std::invalid_argument("join_legs requires matching symmetries");
      validate_block_tensor_category(sym, symmetry::FusionStyle::unique, symmetry::BraidingStyle::none);

      auto fragments = make_sector_fragments(sym, legs);
      pieces.reserve(fragments.size());
      by_pair.resize(fragments.size());
      auto const sectors = group_sector_fragments(std::move(fragments));
      std::vector<BlockSector> dimensions;
      dimensions.reserve(sectors.size());
      for (auto const& sector : sectors)
      {
        for (auto const& fragment : sector.fragments)
        {
          by_pair[this->pair_index(fragment.coordinates)] = pieces.size();
          pieces.push_back({dimensions.size(), fragment.coordinates, fragment.sector_offset});
        }
        dimensions.push_back({sector.charge, sector.flattened_extent});
      }
      if constexpr (std::same_as<joined_type, QNumSpace>)
        return QNumSpace(dimensions.front().q);
      else
        return BlockSpace(sym, dimensions);
    }
};
} // namespace detail

/// \brief The exact map from two ordered legs to one, or its adjoint.
/// \details Both directions share immutable sector positions. Neither owns numerical elements.
template <detail::RegularJoinFactor A, detail::RegularJoinFactor B, bool Inverse = false> class LegJoin {
    using Plan = detail::LegJoinPlan<A, B>;
    std::shared_ptr<Plan const> plan_;
    template <class X, class Y, bool I> friend auto adjoint(LegJoin<X, Y, I> const&);
    explicit LegJoin(std::shared_ptr<Plan const> plan) : plan_(std::move(plan)) {}

  public:
    LegJoin(A a, B b) : plan_(std::make_shared<Plan>(std::move(a), std::move(b))) {}

    /// \brief Return the shared leg W in either direction.
    auto joined_space() const -> typename Plan::joined_type const& { return plan_->joined; }

    /// \brief Return the original ordered pair, including any explicit duals.
    auto legs() const -> Domain<A, B> const& { return plan_->legs; }

    /// \brief Return the position of every pair in joined-sector order.
    auto pieces() const -> std::span<typename Plan::Piece const> { return plan_->pieces; }

    /// \brief Locate one pair in constant time.
    /// \pre The coordinates select a valid pair of sectors of legs().
    auto piece(typename Plan::pair_key const& pair) const -> typename Plan::Piece const&
    {
      return plan_->pieces[plan_->by_pair[plan_->pair_index(pair)]];
    }
};

/// \brief Form the map (W) ← (a, b) for unique fusion with no crossing.
/// \details Two fixed charges give a QNumSpace. Otherwise W is a BlockSpace. Within
///          each charge the pairs follow key order, with the first leg varying fastest
///          inside each pair, exactly as in the block SVD.
template <detail::RegularJoinFactor A, detail::RegularJoinFactor B> [[nodiscard]] auto join_legs(A a, B b)
{
  return LegJoin<A, B>(std::move(a), std::move(b));
}

/// \brief Reverse a leg join, exchanging joining and splitting.
template <class A, class B, bool Inverse> [[nodiscard]] auto adjoint(LegJoin<A, B, Inverse> const& map)
{
  return LegJoin<A, B, !Inverse>(map.plan_);
}

namespace detail
{
// The joined axis is the first output or the last input. Substitute the
// original dense axes, keeping the actual strides of all untouched axes.
template <bool Outputs, std::size_t PairRank, class Spec, class Shape>
auto join_piece_spec(Spec const& joined, Shape const& shape, std::size_t offset)
{
  constexpr auto axis = Outputs ? 0 : Spec::rank() - 1;
  std::array<index_type, Shape::rank()> strides{};
  for (std::size_t i = 0; i < axis; ++i)
    strides[i] = joined.stride(i);
  auto stride = joined.stride(axis);
  auto const origin = offset * stride;
  for (std::size_t i = 0; i < PairRank; ++i)
  {
    strides[axis + i] = stride;
    stride *= shape.extent(axis + i);
  }
  for (std::size_t i = axis + 1; i < Spec::rank(); ++i)
    strides[i - 1 + PairRank] = joined.stride(i);
  layout_stride::mapping<Shape> mapping(shape, strides);
  if constexpr (MdspanLike<Spec>)
  {
    using Accessor = typename Spec::accessor_type::offset_policy;
    return mdspan<typename Accessor::element_type, Shape, layout_stride, Accessor>{
        joined.accessor().offset(joined.data_handle(), origin), mapping, Accessor{joined.accessor()}};
  }
  else
  {
    return mdspec<typename Spec::element_type, Shape, layout_stride, typename Spec::accessor_type,
                  typename Spec::data_descriptor_type>{joined.data_descriptor().offset_by(origin), mapping,
                                                       joined.accessor()};
  }
}

template <bool Outputs, std::size_t PairRank, class Block, class Shape>
auto join_piece_view(Block& joined, Shape const& shape, std::size_t offset)
{
  auto spec = join_piece_spec<Outputs, PairRank>(mdspec_of(joined), shape, offset);
  auto read = join_piece_spec<Outputs, PairRank>(mdspec_of(std::as_const(joined)), shape, offset);
  using Selector = std::remove_cvref_t<decltype(joined.backend_selector())>;
  return MdspecTensorView<decltype(spec), decltype(read), tensor_storage_policy_t<Block>, Selector>{
      spec, read, durable_precision_source(joined), joined.backend_selector()};
}

template <class Tensor, class OutputStorage>
using join_storage_t = selected_pairwise_storage_t<OutputStorage, default_pairwise_storage_t<Tensor>>;

template <bool Outputs, std::size_t Count, class Tensor, class A, class B, class Storage>
consteval bool join_compatible()
{
  using Side = std::conditional_t<Outputs, block_tensor_codomain_t<Tensor>, block_tensor_domain_t<Tensor>>;
  using Single = Domain<typename LegJoinPlan<A, B>::joined_type>;
  using From = std::conditional_t<Count == 2, Domain<A, B>, Single>;
  using To = std::conditional_t<Count == 2, Single, Domain<A, B>>;
  if constexpr (Side::size() < Count)
    return false;
  else
  {
    constexpr auto start = Outputs ? 0 : Side::size() - Count;
    if constexpr (!pairwise_contracted_space_types_match<Side, From, start>(std::make_index_sequence<Count>{}))
      return false;
    else
    {
      using T = block_tensor_value_t<Tensor>;
      constexpr auto keys = Tensor::key_coordinate_count() - BoundaryBlockShape<From>::key_coordinate_count +
                            BoundaryBlockShape<To>::key_coordinate_count;
      constexpr auto rank = Tensor::dense_block_order() - BoundaryBlockShape<From>::dense_block_order +
                            BoundaryBlockShape<To>::dense_block_order;
      return LocalBlockStorageFor<Storage, T, keys, rank> && !AsyncLocalBlockStorageFor<Storage, T, keys, rank> &&
             !DiagonalBlockStorage<Storage> &&
             std::same_as<typename Storage::leaf_storage_policy, typename Tensor::storage_policy::leaf_storage_policy>;
    }
  }
}

template <class Tensor>
concept JoinOperand = PlanarBlockTensor<Tensor> && LocalContractionSource<Tensor> && !DiagonalBlockTensorView<Tensor>;

template <bool Outputs, std::size_t Removed, std::size_t N, std::size_t M>
auto replace_join_key(BlockKey<N> const& key, std::array<std::size_t, M> const& replacement)
{
  std::array<std::size_t, N - Removed + M> result{};
  for (std::size_t i = 0; i < N - Removed; ++i)
    result[Outputs ? M + i : i] = key.coordinate(Outputs ? Removed + i : i);
  std::ranges::copy(replacement, result.begin() + (Outputs ? 0 : N - Removed));
  return BlockKey<N - Removed + M>{result};
}

template <bool Outputs, class OutputStorage, class Tensor, class A, class B, bool Inverse>
auto apply_leg_join(Tensor const& tensor, LegJoin<A, B, Inverse> const& map)
{
  using Plan = LegJoinPlan<A, B>;
  using Piece = typename Plan::Piece;
  using Value = block_tensor_value_t<Tensor>;
  using Storage = join_storage_t<Tensor, OutputStorage>;
  constexpr bool joining = Outputs != Inverse;
  constexpr std::size_t count = joining ? 2 : 1;
  constexpr std::size_t pair_keys = Plan::shape::key_coordinate_count;
  constexpr std::size_t free_keys = Tensor::key_coordinate_count() - (joining ? pair_keys : (pair_keys != 0));

  auto const& pair = map.legs().spaces();
  auto const single = std::tie(map.joined_space());
  auto const& [from, to] = [&] {
    if constexpr (joining)
      return std::tie(pair, single);
    else
      return std::tie(single, pair);
  }();
  auto [codomain, domain] = [&] {
    if constexpr (Outputs)
    {
      auto const& spaces = tensor.codomain().spaces();
      constexpr auto rest = block_tensor_codomain_t<Tensor>::size() - count;
      if (tuple_slice<0, count>(spaces) != from)
        throw std::invalid_argument("leg join requires exactly matching output spaces");
      return std::pair{codomain_from_tuple(std::tuple_cat(to, tuple_slice<count, rest>(spaces))), tensor.domain()};
    }
    else
    {
      auto const& spaces = tensor.domain().spaces();
      constexpr auto rest = block_tensor_domain_t<Tensor>::size() - count;
      if (tuple_slice<rest, count>(spaces) != from)
        throw std::invalid_argument("leg join requires exactly matching input spaces");
      return std::pair{tensor.codomain(), domain_from_tuple(std::tuple_cat(tuple_slice<0, rest>(spaces), to))};
    }
  }();
  using Result = BlockTensor<Value, decltype(codomain), decltype(domain), Storage, block_tensor_category_t<Tensor>>;
  using Key = typename Result::key_type;
  struct Copy
  {
      std::size_t source;
      Key target;
      std::size_t offset;
  };
  auto const source_keys = tensor.stored_keys();
  std::vector<Copy> copies;
  copies.reserve(source_keys.size());
  for (std::size_t i = 0; i < source_keys.size(); ++i)
  {
    auto const& key = source_keys[i];
    auto add = [&](Key target, std::size_t offset) { copies.push_back({i, target, offset}); };
    if constexpr (pair_keys == 0)
      add(key, 0);
    else if constexpr (joining)
    {
      typename Plan::pair_key coordinates{};
      for (std::size_t j = 0; j < pair_keys; ++j)
        coordinates[j] = key.coordinate(Outputs ? j : free_keys + j);
      auto const& piece = map.piece(coordinates);
      add(replace_join_key<Outputs, pair_keys>(key, std::array{piece.sector}), piece.offset);
    }
    else
    {
      auto const sector = key.coordinate(Outputs ? 0 : free_keys);
      for (auto const& piece : std::ranges::equal_range(map.pieces(), sector, {}, &Piece::sector))
        add(replace_join_key<Outputs, 1>(key, piece.pair), piece.offset);
    }
  }
  // One batch item owns each target block, including all its joined fragments.
  std::ranges::sort(copies, {}, &Copy::target);
  std::vector<std::size_t> offsets{0};
  for (std::size_t i = 1; i < copies.size(); ++i)
    if (copies[i - 1].target != copies[i].target) offsets.push_back(i);
  if (!copies.empty()) offsets.push_back(copies.size());
  auto const groups = offsets.size() - 1;

  // Each sparse split block is written in full. Joins can have missing
  // fragments and complete storage can include whole blocks with no source.
  auto allocate = [&]<class... Args>(Args&&... args) {
    if constexpr (!joining && SparseBlockStorage<Storage>)
      return Result(uninitialized, tensor.symmetry(), std::move(codomain), std::move(domain),
                    std::forward<Args>(args)...);
    else
      return Result(tensor.symmetry(), std::move(codomain), std::move(domain), std::forward<Args>(args)...);
  };
  auto make_result = [&](auto... stored) {
    if constexpr (has_runtime_precision_v<Value>)
      return allocate(std::move(stored)..., precision_of(tensor));
    else if constexpr (requires { tensor.allocation_context(); })
      return allocate(std::move(stored)..., tensor.allocation_context());
    else
      return allocate(std::move(stored)...);
  };
  auto result = [&] {
    if constexpr (CompleteBlockStorage<Storage>)
      return make_result();
    else
    {
      std::vector<Key> keys;
      keys.reserve(groups);
      for (std::size_t i = 0; i < groups; ++i)
        keys.push_back(copies[offsets[i]].target);
      return make_result(std::move(keys));
    }
  }();

  execute_block_batch(typename Storage::block_execution_policy{}, groups, [&](std::size_t group) {
    auto const first = offsets[group];
    auto target = result.block(copies[first].target);
    for (auto i = first; i < offsets[group + 1]; ++i)
    {
      auto const& copy = copies[i];
      auto const source = tensor.block_by_ordinal(copy.source);
      if constexpr (pair_keys == 0)
        uni20::copy(target, source);
      else
      {
        constexpr std::size_t pair_rank = Plan::shape::dense_block_order;
        if constexpr (joining)
          uni20::copy(join_piece_view<Outputs, pair_rank>(target, source.extents(), copy.offset), source);
        else
          uni20::copy(target, join_piece_view<Outputs, pair_rank>(source, target.extents(), copy.offset));
      }
    }
  });
  return result;
}
} // namespace detail

/// \brief Join the last two inputs with the adjoint map or split the last input with the forward map.
template <std::size_t N, class OutputStorage = detail::DefaultPairwiseContractionStorage, class Tensor, class A,
          class B, bool Inverse>
  requires(N == (Inverse ? 2 : 1)) && detail::JoinOperand<Tensor> &&
          (detail::join_compatible<false, N, Tensor, A, B, detail::join_storage_t<Tensor, OutputStorage>>())
auto contract_adjacent(Tensor const& tensor, LegJoin<A, B, Inverse> const& map)
{
  return detail::apply_leg_join<false, OutputStorage>(tensor, map);
}

/// \brief Join the first two outputs with the forward map or split the first output with its adjoint.
template <std::size_t N, class OutputStorage = detail::DefaultPairwiseContractionStorage, class A, class B,
          bool Inverse, class Tensor>
  requires(N == (Inverse ? 1 : 2)) && detail::JoinOperand<Tensor> &&
          (detail::join_compatible<true, N, Tensor, A, B, detail::join_storage_t<Tensor, OutputStorage>>())
auto contract_adjacent(LegJoin<A, B, Inverse> const& map, Tensor const& tensor)
{
  return detail::apply_leg_join<true, OutputStorage>(tensor, map);
}

/// \brief Apply a leg map to the entire input boundary by exact copies.
template <class OutputStorage = detail::DefaultPairwiseContractionStorage, BlockTensorView Tensor, class A, class B,
          bool Inverse>
  requires requires(Tensor const& t, LegJoin<A, B, Inverse> const& u) {
    contract_adjacent<block_tensor_domain_t<Tensor>::size(), OutputStorage>(t, u);
  }
auto contract(Tensor const& tensor, LegJoin<A, B, Inverse> const& map)
{
  return contract_adjacent<block_tensor_domain_t<Tensor>::size(), OutputStorage>(tensor, map);
}

/// \brief Apply a leg map to the entire output boundary by exact copies.
template <class OutputStorage = detail::DefaultPairwiseContractionStorage, class A, class B, bool Inverse,
          BlockTensorView Tensor>
  requires requires(Tensor const& t, LegJoin<A, B, Inverse> const& u) {
    contract_adjacent<block_tensor_codomain_t<Tensor>::size(), OutputStorage>(u, t);
  }
auto contract(LegJoin<A, B, Inverse> const& map, Tensor const& tensor)
{
  return contract_adjacent<block_tensor_codomain_t<Tensor>::size(), OutputStorage>(map, tensor);
}

/// \brief Store the forward map explicitly as a host BlockTensor of zeros and ones.
/// \details This may take much more storage than the map. Supply p for a runtime-precision scalar.
/// \tparam CategoryType Category of the stored tensor. A leg map itself has no category.
template <Scalar T, symmetry::UniqueFusionCategory CategoryType = symmetry::BosonicAbelian, class A, class B>
[[nodiscard]] auto materialize_join(LegJoin<A, B> const& map, Precision p = native_precision<T>())
{
  using Plan = detail::LegJoinPlan<A, B>;
  using Result =
      BlockTensor<T, Codomain<typename Plan::joined_type>, Domain<A, B>, PackedSparseBlockStorage<>, CategoryType>;
  using Key = typename Result::key_type;
  std::vector<Key> keys;
  keys.reserve(map.pieces().size());
  for (auto const& piece : map.pieces())
  {
    if constexpr (std::same_as<typename Plan::joined_type, QNumSpace>)
      keys.emplace_back();
    else
      keys.emplace_back(detail::concatenate_coordinates(std::array{piece.sector}, piece.pair));
  }
  Result result(map.joined_space().symmetry(), Codomain{map.joined_space()}, map.legs(), std::move(keys), p);
  auto const one = scalar_at_precision<T>(1, p);
  for (std::size_t i = 0; i < map.pieces().size(); ++i)
  {
    auto block = result.block_by_ordinal(i);
    if constexpr (Result::dense_block_order() == 0)
      block[] = one;
    else
    {
      auto const rows = static_cast<std::size_t>(block.extent(0));
      auto const columns = block.mdspan().size() / rows;
      auto matrix = detail::sector_matrix_view(block, rows, columns);
      for (std::size_t j = 0; j < columns; ++j)
        matrix[map.pieces()[i].offset + j, j] = one;
    }
  }
  return result;
}
} // namespace uni20
