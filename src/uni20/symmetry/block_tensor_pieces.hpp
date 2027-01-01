/**
 * \file block_tensor_pieces.hpp
 * \ingroup symmetry
 * \brief Contract a block tensor in pieces of its last input leg.
 */
#pragma once

#include <uni20/symmetry/block_tensor_join.hpp>

#include <algorithm>
#include <array>
#include <concepts>
#include <cstddef>
#include <map>
#include <stdexcept>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace uni20
{
namespace detail
{
template <class Domain, class Space>
concept EndsWithSpace =
    (Domain::size() > 0) && std::same_as<typename Domain::template space_type<Domain::size() - 1>, Space>;

template <class Domain, class Space> auto replace_last_input(Domain const& domain, Space const& last)
{
  return domain_from_tuple(std::tuple_cat(tuple_slice<0, Domain::size() - 1>(domain.spaces()), std::tie(last)));
}

inline auto cut_input_leg(BlockSpace const& leg, std::size_t width)
{
  std::vector<BlockSector> pieces;
  for (auto [q, remaining] : leg)
    while (remaining)
    {
      auto const n = std::min(width, remaining);
      pieces.emplace_back(q, n);
      remaining -= n;
    }
  return regularize_leg(IrregularSpace(leg.symmetry(), std::move(pieces), leg.label()));
}

template <class Result, class Source, class Domain>
auto allocate_piece(Source const& source, Domain domain, std::vector<typename Result::key_type> keys)
{
  auto make = [&](auto&&... context) {
    return Result(uninitialized, source.symmetry(), source.codomain(), std::move(domain), std::move(keys), context...);
  };
  if constexpr (has_runtime_precision_v<block_tensor_value_t<Source>>)
    return make(precision_of(source));
  else if constexpr (requires { source.allocation_context(); })
    return make(source.allocation_context());
  else
    return make();
}

template <JoinOperand Tensor>
auto input_piece(Tensor const& input, IrregularSpace const& split, std::size_t position, std::size_t offset,
                 std::vector<std::size_t> const& ordinals)
{
  auto domain = replace_last_input(input.domain(), split);
  using Piece = BlockTensor<block_tensor_value_t<Tensor>, block_tensor_codomain_t<Tensor>, decltype(domain),
                            default_pairwise_storage_t<Tensor>, block_tensor_category_t<Tensor>>;
  std::vector<typename Piece::key_type> keys;
  keys.reserve(ordinals.size());
  for (auto i : ordinals)
    keys.push_back(replace_join_key<false, 1>(input.stored_keys()[i], std::array{position}));

  auto piece = allocate_piece<Piece>(input, std::move(domain), std::move(keys));
  for (auto i : ordinals)
  {
    auto const source = input.block_by_ordinal(i);
    auto target = piece.block(replace_join_key<false, 1>(input.stored_keys()[i], std::array{position}));
    uni20::copy(target, join_piece_view<false, 1>(source, target.extents(), offset));
  }
  return piece;
}

template <JoinOperand Partial>
auto join_output_pieces(std::vector<Partial>& parts, LegMap<false, IrregularSpace> const& map)
{
  static_assert(EndsWithSpace<block_tensor_domain_t<Partial>, IrregularSpace>);
  static_assert(SparseBlockStorage<typename Partial::storage_policy> && !BorrowedBlockTensorView<Partial>);
  auto const& first = parts.front();
  auto domain = replace_last_input(first.domain(), map.joined_space());
  using Result = BlockTensor<block_tensor_value_t<Partial>, block_tensor_codomain_t<Partial>, decltype(domain),
                             typename Partial::storage_policy, block_tensor_category_t<Partial>>;
  using Key = typename Result::key_type;
  constexpr auto last = Partial::key_coordinate_count() - 1;
  if (first.domain().template space<Partial::domain_type::size() - 1>() != map.legs().template space<0>())
    throw std::invalid_argument("contract_in_pieces: the last input must survive unchanged");

  // Accumulate sizes before allocating the packed result. Every output
  // block must receive all fragments of its sector, including a short tail.
  std::map<Key, std::size_t> covered;
  for (auto const& part : parts)
  {
    if (part.codomain() != first.codomain() || part.domain() != first.domain() ||
        precision_of(part) != precision_of(first))
      throw std::invalid_argument("contract_in_pieces: inconsistent result spaces or precision");
    for (auto const& key : part.stored_keys())
    {
      auto const position = key.coordinate(last);
      auto const sector = map.piece({position}).sector;
      covered[replace_join_key<false, 1>(key, std::array{sector})] += map.legs().template space<0>()[position].dim;
    }
  }
  std::vector<Key> keys;
  keys.reserve(covered.size());
  for (auto const& [key, count] : covered)
  {
    if (count != map.joined_space()[key.coordinate(last)].dim)
      throw std::invalid_argument("contract_in_pieces: incomplete output block");
    keys.push_back(key);
  }

  auto result = allocate_piece<Result>(first, std::move(domain), std::move(keys));
  while (!parts.empty())
  {
    auto const& part = parts.back();
    for (auto const& key : part.stored_keys())
    {
      auto const& piece = map.piece({key.coordinate(last)});
      auto target = result.block(replace_join_key<false, 1>(key, std::array{piece.sector}));
      auto const source = part.block(key);
      uni20::copy(join_piece_view<false, 1>(target, source.extents(), piece.offset), source);
    }
    parts.pop_back();
  }
  return result;
}
} // namespace detail

/// \brief Apply a contraction to at most `width` states at a time on the last input leg.
/// \details Each call receives an owning sparse tensor with the same irregular input space and only
///          the stored blocks of the current piece. Return a sparse owning tensor that retains this
///          last input unchanged. Its other spaces, precision and block support within each charge
///          must be independent of the piece. An empty input calls the function once with no blocks.
///          The returned tensor has the original regular last leg.
/// \throws std::invalid_argument If the width is not positive or the returned pieces disagree.
template <detail::JoinOperand Tensor, class Function>
  requires detail::EndsWithSpace<block_tensor_domain_t<Tensor>, BlockSpace>
[[nodiscard]] auto contract_in_pieces(Tensor const& input, index_type width, Function&& contraction)
{
  if (width <= 0) throw std::invalid_argument("contract_in_pieces requires a positive piece size");
  auto const& leg = input.domain().template space<Tensor::domain_type::size() - 1>();
  auto const map = detail::cut_input_leg(leg, static_cast<std::size_t>(width));
  auto const& split = map.legs().template space<0>();
  std::vector<std::vector<std::size_t>> by_sector(leg.size());
  for (std::size_t i = 0; i < input.stored_keys().size(); ++i)
    by_sector[input.stored_keys()[i].coordinate(Tensor::key_coordinate_count() - 1)].push_back(i);

  auto evaluate = [&](std::size_t position, std::size_t offset, std::vector<std::size_t> const& ordinals) {
    auto const piece = detail::input_piece(input, split, position, offset, ordinals);
    auto part = contraction(piece);
    for (auto const& key : part.stored_keys())
      if (ordinals.empty() || key.coordinate(decltype(part)::key_coordinate_count() - 1) != position)
        throw std::invalid_argument("contract_in_pieces: a result block is outside the current piece");
    return part;
  };
  std::vector<decltype(evaluate(0, 0, {}))> parts;
  for (auto const& piece : map.pieces())
  {
    auto const& ordinals = by_sector[piece.sector];
    if (ordinals.empty()) continue;
    parts.push_back(evaluate(piece.pair[0], piece.offset, ordinals));
  }
  if (parts.empty()) parts.push_back(evaluate(0, 0, {}));
  return detail::join_output_pieces(parts, map);
}

} // namespace uni20
