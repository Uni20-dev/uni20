/**
 * \file block_tensor_join.hpp
 * \ingroup symmetry
 * \brief Join or regularize legs by copying dense block fragments.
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
concept IrregularLeg = std::same_as<primal_space_t<T>, IrregularSpace>;

template <class... Legs> struct LegMapPlan
{
    using shape = BoundaryBlockShape<Domain<Legs...>>;
    using key_type = std::array<std::size_t, shape::key_coordinate_count>;
    static constexpr bool irregular_join = sizeof...(Legs) == 2 && (IrregularLeg<Legs> || ...);
    using regular_type =
        std::conditional_t<sizeof...(Legs) == 1 && (DualSpace<Legs> && ...), Dual<BlockSpace>, BlockSpace>;
    using joined_type = std::conditional_t<shape::key_coordinate_count == 0, QNumSpace,
                                           std::conditional_t<irregular_join, IrregularSpace, regular_type>>;

    struct Piece
    {
        std::size_t sector;
        key_type pair;
        std::size_t offset;
    };

    Domain<Legs...> legs;
    // In (destination sector, original key) order for splitting and for the stored map.
    std::vector<Piece> pieces;
    std::vector<std::size_t> by_key;
    joined_type joined;

    explicit LegMapPlan(Legs... spaces) : legs(std::move(spaces)...), joined(this->make_joined_space()) {}

    auto key_index(key_type const& key) const -> std::size_t
    {
      if constexpr (shape::key_coordinate_count == 0)
        return 0;
      else
      {
        auto index = key[0];
        if constexpr (shape::key_coordinate_count == 2) index = index * factor_size(legs.template space<1>()) + key[1];
        return index;
      }
    }

  private:
    auto pack_blocks(IrregularSpace const& leg) -> BlockSpace
    {
      auto plan = regularize(leg);
      pieces.reserve(plan.block_mapping.size());
      for (auto const& block : plan.block_mapping)
        pieces.push_back({block.block_index, {pieces.size()}, block.first});
      std::ranges::stable_sort(pieces, {}, &Piece::sector);
      by_key.resize(pieces.size());
      for (std::size_t i = 0; i < pieces.size(); ++i)
        by_key[pieces[i].pair[0]] = i;
      return std::move(plan.regular);
    }

    auto make_joined_space() -> joined_type
    {
      auto const& first = legs.template space<0>();
      auto const sym = first.symmetry();
      validate_block_tensor_category(sym, symmetry::FusionStyle::unique, symmetry::BraidingStyle::none);
      if constexpr (sizeof...(Legs) == 2)
        return this->join_pair(sym);
      else if constexpr (DualSpace<joined_type>)
        // Dualization keeps the order and offsets of the primal basis.
        return dual(this->pack_blocks(first.base()));
      else
        return this->pack_blocks(first);
    }

    auto join_pair(symmetry::Symmetry sym) -> joined_type
    {
      if (sym != legs.template space<1>().symmetry())
        throw std::invalid_argument("join_legs requires matching symmetries");
      auto fragments = make_sector_fragments(sym, legs);
      pieces.reserve(fragments.size());
      std::vector<BlockSector> dimensions;
      if constexpr (irregular_join)
      {
        // Enumeration already follows key order. Each piece owns its entire destination block.
        dimensions.reserve(fragments.size());
        for (auto const& fragment : fragments)
        {
          pieces.push_back({dimensions.size(), fragment.coordinates, 0});
          dimensions.push_back({fragment.charge, fragment.flattened_extent});
        }
        return IrregularSpace(sym, dimensions);
      }
      else
      {
        by_key.resize(fragments.size());
        auto const sectors = group_sector_fragments(std::move(fragments));
        dimensions.reserve(sectors.size());
        for (auto const& sector : sectors)
        {
          for (auto const& fragment : sector.fragments)
          {
            by_key[this->key_index(fragment.coordinates)] = pieces.size();
            pieces.push_back({dimensions.size(), fragment.coordinates, fragment.sector_offset});
          }
          dimensions.push_back({sector.charge, sector.flattened_extent});
        }
        if constexpr (std::same_as<joined_type, QNumSpace>)
          return QNumSpace(dimensions.front().q);
        else
          return BlockSpace(sym, dimensions);
      }
    }
};
} // namespace detail

/// \brief Exact map from one or two ordered legs to one, or its adjoint.
/// \details Both directions share immutable block positions. Neither owns numerical elements.
template <bool Inverse, detail::PrototypeBlockFactor... Legs>
  requires(sizeof...(Legs) == 2 || (sizeof...(Legs) == 1 && (detail::IrregularLeg<Legs> && ...)))
class LegMap {
    using Plan = detail::LegMapPlan<Legs...>;
    std::shared_ptr<Plan const> plan_;
    template <bool I, class... S> friend auto adjoint(LegMap<I, S...> const&);
    explicit LegMap(std::shared_ptr<Plan const> plan) : plan_(std::move(plan)) {}

  public:
    explicit LegMap(Legs... legs) : plan_(std::make_shared<Plan>(std::move(legs)...)) {}

    /// \brief Return the joined or regularized space in either direction.
    auto joined_space() const -> typename Plan::joined_type const& { return plan_->joined; }

    /// \brief Return the original ordered legs, including any explicit duals.
    auto legs() const -> Domain<Legs...> const& { return plan_->legs; }

    /// \brief Return the position of every source block in destination-sector order.
    auto pieces() const -> std::span<typename Plan::Piece const> { return plan_->pieces; }

    /// \brief Locate one original key in constant time.
    /// \pre The coordinates select a valid key of legs().
    auto piece(typename Plan::key_type const& key) const -> typename Plan::Piece const&
    {
      if constexpr (Plan::irregular_join)
        return plan_->pieces[plan_->key_index(key)];
      else
        return plan_->pieces[plan_->by_key[plan_->key_index(key)]];
    }
};

/// \brief Map from two ordered legs to their product space.
template <class A, class B, bool Inverse = false> using LegJoin = LegMap<Inverse, A, B>;

/// \brief Form the map (W) ← (a, b) for unique fusion with no crossing.
/// \details Two fixed charges give a QNumSpace. An irregular leg gives an IrregularSpace
///          with one block per pair in key order. Otherwise W is a BlockSpace and pairs
///          follow key order within each charge. The first leg varies fastest within a pair.
template <detail::PrototypeBlockFactor A, detail::PrototypeBlockFactor B> [[nodiscard]] auto join_legs(A a, B b)
{
  return LegJoin<A, B>(std::move(a), std::move(b));
}

/// \brief Form the map from an irregular leg to its regular basis, preserving the label.
/// \details Applying the map copies each block to its range in regularize(space).
///          The adjoint restores the original segmentation. A dual leg gives the
///          dual of the regularized primal space, with the same block positions.
template <detail::IrregularLeg S> [[nodiscard]] auto regularize_leg(S space)
{
  return LegMap<false, S>(std::move(space));
}

/// \brief Reverse a leg map, exchanging packing and splitting.
template <bool Inverse, class... Legs> [[nodiscard]] auto adjoint(LegMap<Inverse, Legs...> const& map)
{
  return LegMap<!Inverse, Legs...>(map.plan_);
}

namespace detail
{
// The joined axis is the first output or the last input. Substitute the
// original dense axes, keeping the actual strides of all untouched axes.
template <bool Outputs, std::size_t SourceRank, class Spec, class Shape>
auto join_piece_spec(Spec const& joined, Shape const& shape, std::size_t offset)
{
  constexpr auto axis = Outputs ? 0 : Spec::rank() - 1;
  std::array<index_type, Shape::rank()> strides{};
  for (std::size_t i = 0; i < axis; ++i)
    strides[i] = joined.stride(i);
  auto stride = joined.stride(axis);
  auto const origin = offset * stride;
  for (std::size_t i = 0; i < SourceRank; ++i)
  {
    strides[axis + i] = stride;
    stride *= shape.extent(axis + i);
  }
  for (std::size_t i = axis + 1; i < Spec::rank(); ++i)
    strides[i - 1 + SourceRank] = joined.stride(i);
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

template <bool Outputs, std::size_t SourceRank, class Block, class Shape>
auto join_piece_view(Block& joined, Shape const& shape, std::size_t offset)
{
  auto spec = join_piece_spec<Outputs, SourceRank>(mdspec_of(joined), shape, offset);
  auto read = join_piece_spec<Outputs, SourceRank>(mdspec_of(std::as_const(joined)), shape, offset);
  using Selector = std::remove_cvref_t<decltype(joined.backend_selector())>;
  return MdspecTensorView<decltype(spec), decltype(read), tensor_storage_policy_t<Block>, Selector>{
      spec, read, durable_precision_source(joined), joined.backend_selector()};
}

template <class Tensor, class OutputStorage>
using join_storage_t = selected_pairwise_storage_t<OutputStorage, default_pairwise_storage_t<Tensor>>;

template <bool Outputs, bool Inverse, class Tensor, class Storage, class... Legs> consteval bool join_compatible()
{
  using Side = std::conditional_t<Outputs, block_tensor_codomain_t<Tensor>, block_tensor_domain_t<Tensor>>;
  constexpr bool joining = Outputs != Inverse;
  constexpr auto count = joining ? sizeof...(Legs) : 1;
  using Single = Domain<typename LegMapPlan<Legs...>::joined_type>;
  using From = std::conditional_t<joining, Domain<Legs...>, Single>;
  using To = std::conditional_t<joining, Single, Domain<Legs...>>;
  if constexpr (Side::size() < count)
    return false;
  else
  {
    constexpr auto start = Outputs ? 0 : Side::size() - count;
    if constexpr (!pairwise_contracted_space_types_match<Side, From, start>(std::make_index_sequence<count>{}))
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
  // A loop: GCC 13.4 reports an overflow in std::ranges::copy of one element here.
  for (std::size_t i = 0; i < M; ++i)
    result[(Outputs ? 0 : N - Removed) + i] = replacement[i];
  return BlockKey<N - Removed + M>{result};
}

template <bool Outputs, class OutputStorage, class Tensor, bool Inverse, class... Legs>
auto apply_leg_join(Tensor const& tensor, LegMap<Inverse, Legs...> const& map)
{
  using Plan = LegMapPlan<Legs...>;
  using Piece = typename Plan::Piece;
  using Value = block_tensor_value_t<Tensor>;
  using Storage = join_storage_t<Tensor, OutputStorage>;
  constexpr bool joining = Outputs != Inverse;
  constexpr std::size_t count = joining ? sizeof...(Legs) : 1;
  constexpr std::size_t source_axes = Plan::shape::key_coordinate_count;
  constexpr std::size_t free_keys = Tensor::key_coordinate_count() - (joining ? source_axes : (source_axes != 0));

  auto const& original = map.legs().spaces();
  auto const single = std::tie(map.joined_space());
  auto const& [from, to] = [&] {
    if constexpr (joining)
      return std::tie(original, single);
    else
      return std::tie(single, original);
  }();
  auto [codomain, domain] = [&] {
    if constexpr (Outputs)
    {
      auto const& spaces = tensor.codomain().spaces();
      constexpr auto rest = block_tensor_codomain_t<Tensor>::size() - count;
      if (tuple_slice<0, count>(spaces) != from)
        throw std::invalid_argument("leg map requires exactly matching output spaces");
      return std::pair{codomain_from_tuple(std::tuple_cat(to, tuple_slice<count, rest>(spaces))), tensor.domain()};
    }
    else
    {
      auto const& spaces = tensor.domain().spaces();
      constexpr auto rest = block_tensor_domain_t<Tensor>::size() - count;
      if (tuple_slice<rest, count>(spaces) != from)
        throw std::invalid_argument("leg map requires exactly matching input spaces");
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
    if constexpr (source_axes == 0)
      add(key, 0);
    else if constexpr (joining)
    {
      typename Plan::key_type coordinates{};
      for (std::size_t j = 0; j < source_axes; ++j)
        coordinates[j] = key.coordinate(Outputs ? j : free_keys + j);
      auto const& piece = map.piece(coordinates);
      add(replace_join_key<Outputs, source_axes>(key, std::array{piece.sector}), piece.offset);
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

  // Each split block and each irregular product block is written in full.
  // Packing by charge can leave holes. Complete storage can add entire zero blocks.
  auto allocate = [&]<class... Args>(Args&&... args) {
    if constexpr ((!joining || Plan::irregular_join) && SparseBlockStorage<Storage>)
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
      if constexpr (source_axes == 0)
        uni20::copy(target, source);
      else
      {
        constexpr std::size_t source_rank = Plan::shape::dense_block_order;
        if constexpr (joining)
          uni20::copy(join_piece_view<Outputs, source_rank>(target, source.extents(), copy.offset), source);
        else
          uni20::copy(target, join_piece_view<Outputs, source_rank>(source, target.extents(), copy.offset));
      }
    }
  });
  return result;
}
} // namespace detail

/// \brief Apply a leg map to the last inputs. The adjoint packs them and the forward map splits them.
template <std::size_t N, class OutputStorage = detail::DefaultPairwiseContractionStorage, class Tensor, bool Inverse,
          class... Legs>
  requires(N == (Inverse ? sizeof...(Legs) : 1)) && detail::JoinOperand<Tensor> &&
          (detail::join_compatible<false, Inverse, Tensor, detail::join_storage_t<Tensor, OutputStorage>, Legs...>())
auto contract_adjacent(Tensor const& tensor, LegMap<Inverse, Legs...> const& map)
{
  return detail::apply_leg_join<false, OutputStorage>(tensor, map);
}

/// \brief Apply a leg map to the first outputs. The forward map packs them and the adjoint splits them.
template <std::size_t N, class OutputStorage = detail::DefaultPairwiseContractionStorage, bool Inverse, class... Legs,
          class Tensor>
  requires(N == (Inverse ? 1 : sizeof...(Legs))) && detail::JoinOperand<Tensor> &&
          (detail::join_compatible<true, Inverse, Tensor, detail::join_storage_t<Tensor, OutputStorage>, Legs...>())
auto contract_adjacent(LegMap<Inverse, Legs...> const& map, Tensor const& tensor)
{
  return detail::apply_leg_join<true, OutputStorage>(tensor, map);
}

/// \brief Apply a leg map to the entire input boundary by exact copies.
template <class OutputStorage = detail::DefaultPairwiseContractionStorage, BlockTensorView Tensor, bool Inverse,
          class... Legs>
  requires requires(Tensor const& t, LegMap<Inverse, Legs...> const& u) {
    contract_adjacent<block_tensor_domain_t<Tensor>::size(), OutputStorage>(t, u);
  }
auto contract(Tensor const& tensor, LegMap<Inverse, Legs...> const& map)
{
  return contract_adjacent<block_tensor_domain_t<Tensor>::size(), OutputStorage>(tensor, map);
}

/// \brief Apply a leg map to the entire output boundary by exact copies.
template <class OutputStorage = detail::DefaultPairwiseContractionStorage, bool Inverse, class... Legs,
          BlockTensorView Tensor>
  requires requires(Tensor const& t, LegMap<Inverse, Legs...> const& u) {
    contract_adjacent<block_tensor_codomain_t<Tensor>::size(), OutputStorage>(u, t);
  }
auto contract(LegMap<Inverse, Legs...> const& map, Tensor const& tensor)
{
  return contract_adjacent<block_tensor_codomain_t<Tensor>::size(), OutputStorage>(map, tensor);
}

/// \brief Store the forward map explicitly as a host BlockTensor of zeros and ones.
/// \details This may take much more storage than the map. Supply p for a runtime-precision scalar.
/// \tparam CategoryType Category of the stored tensor. A leg map itself has no category.
template <Scalar T, symmetry::UniqueFusionCategory CategoryType = symmetry::BosonicAbelian, class... Legs>
[[nodiscard]] auto materialize_join(LegMap<false, Legs...> const& map, Precision p = native_precision<T>())
{
  using Plan = detail::LegMapPlan<Legs...>;
  using Result =
      BlockTensor<T, Codomain<typename Plan::joined_type>, Domain<Legs...>, PackedSparseBlockStorage<>, CategoryType>;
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
