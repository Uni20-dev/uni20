/**
 * \file block_tensor_repartition.hpp
 * \ingroup symmetry
 * \brief Defines zero-copy bosonic views that move the cut between a tensor's codomain and domain.
 */

#pragma once

#include <uni20/symmetry/block_tensor_concepts.hpp>
#include <uni20/symmetry/block_tensor_mapped_view.hpp>

#include <array>
#include <concepts>
#include <cstddef>
#include <tuple>
#include <type_traits>
#include <utility>

namespace uni20
{

/// \brief Morphism side from which `repartition` bends legs.
enum class MorphismSide
{
  Codomain,
  Domain
};

/// \brief Planar boundary end at which `repartition` bends legs.
enum class BoundaryEnd
{
  Left,
  Right
};

namespace detail
{

// Every planar move of the cut is one view. The cyclic word of a map
// (V_1, ..., V_m) <- (W_1, ..., W_n) lists its outputs and then its inputs in reverse, dualized:
// (V_1, ..., V_m, W̄_n, ..., W̄_1). A cut takes NewCodomainSize consecutive letters of the word,
// from position Start, as the new codomain; the rest of the word, reversed and dualized, is the
// new domain. Letter p of the word is source factor p for p < m, and the domain factor
// m + (m + n - 1 - p) otherwise.
template <std::size_t CodomainSize, std::size_t Order> consteval auto cyclic_word_factor(std::size_t position)
{
  return position < CodomainSize ? position : CodomainSize + (Order - 1 - position);
}

template <std::size_t Order, std::ptrdiff_t Start> consteval auto cyclic_word_start() -> std::size_t
{
  constexpr auto order = static_cast<std::ptrdiff_t>(Order);
  return static_cast<std::size_t>(((Start % order) + order) % order);
}

// Entry f names the source factor of new factor f, in codomain-then-domain order.
template <std::size_t CodomainSize, std::size_t Order, std::size_t NewCodomainSize, std::ptrdiff_t Start>
consteval auto make_cut_factor_permutation() -> std::array<std::size_t, Order>
{
  std::array<std::size_t, Order> permutation{};
  if constexpr (Order > 0)
  {
    constexpr std::size_t start = cyclic_word_start<Order, Start>();
    for (std::size_t i = 0; i < NewCodomainSize; ++i)
      permutation[i] = cyclic_word_factor<CodomainSize, Order>((start + i) % Order);
    for (std::size_t j = 0; j < Order - NewCodomainSize; ++j)
      permutation[NewCodomainSize + j] = cyclic_word_factor<CodomainSize, Order>((start + Order - 1 - j) % Order);
  }
  return permutation;
}

template <std::size_t Factor, class Tensor> auto const& source_factor_space(Tensor const& tensor)
{
  constexpr std::size_t codomain_size = block_tensor_codomain_t<Tensor>::size();
  if constexpr (Factor < codomain_size)
    return tensor.codomain().template space<Factor>();
  else
    return tensor.domain().template space<Factor - codomain_size>();
}

// A factor that crosses the cut, from the codomain to the domain or back, becomes its dual.
template <bool CrossesCut, class SpaceType> auto cut_space(SpaceType const& space)
{
  if constexpr (CrossesCut)
    return dual(space);
  else
    return SpaceType(space);
}

template <auto Permutation, class Tensor, std::size_t... I>
auto make_cut_codomain(Tensor const& tensor, std::index_sequence<I...>)
{
  // Unused when the new codomain is empty.
  [[maybe_unused]] constexpr std::size_t codomain_size = block_tensor_codomain_t<Tensor>::size();
  return Codomain{cut_space<(Permutation[I] >= codomain_size)>(source_factor_space<Permutation[I]>(tensor))...};
}

template <auto Permutation, std::size_t NewCodomainSize, class Tensor, std::size_t... I>
auto make_cut_domain(Tensor const& tensor, std::index_sequence<I...>)
{
  // Unused when the new domain is empty.
  [[maybe_unused]] constexpr std::size_t codomain_size = block_tensor_codomain_t<Tensor>::size();
  return Domain{cut_space<(Permutation[NewCodomainSize + I] < codomain_size)>(
      source_factor_space<Permutation[NewCodomainSize + I]>(tensor))...};
}

template <class Tensor, std::size_t NewCodomainSize>
concept CutSource = BosonicAbelianBlockTensor<Tensor> && (NewCodomainSize <= block_tensor_type_t<Tensor>::order());

template <class SourceTensor, std::size_t NewCodomainSize, std::ptrdiff_t Start>
  requires CutSource<SourceTensor, NewCodomainSize>
struct CutViewTraits
{
    using source_tensor_type = std::remove_const_t<SourceTensor>;
    static constexpr std::size_t order = source_tensor_type::order();
    static constexpr auto factor_permutation =
        make_cut_factor_permutation<source_tensor_type::codomain_type::size(), order, NewCodomainSize, Start>();
    using codomain_type = decltype(make_cut_codomain<factor_permutation>(std::declval<source_tensor_type const&>(),
                                                                         std::make_index_sequence<NewCodomainSize>{}));
    using domain_type = decltype(make_cut_domain<factor_permutation, NewCodomainSize>(
        std::declval<source_tensor_type const&>(), std::make_index_sequence<order - NewCodomainSize>{}));
    static constexpr auto key_permutation =
        make_filtered_axis_permutation<source_tensor_type, factor_permutation, false>();
    static constexpr auto dense_permutation =
        make_filtered_axis_permutation<source_tensor_type, factor_permutation, true>();
    using type = BlockTensorMappedView<SourceTensor, codomain_type, domain_type, key_permutation, dense_permutation,
                                       BlockViewOperation::Repartition>;
};

// The view retains block descriptors of the ultimate payload owner, so the source may be a
// temporary borrowed view.
template <std::size_t NewCodomainSize, std::ptrdiff_t Start, class Tensor>
  requires CutSource<Tensor, NewCodomainSize>
auto make_cut_view(Tensor& tensor) -> typename CutViewTraits<Tensor, NewCodomainSize, Start>::type
{
  using traits = CutViewTraits<Tensor, NewCodomainSize, Start>;
  using view_type = typename traits::type;
  return view_type(tensor,
                   make_cut_codomain<traits::factor_permutation>(tensor, std::make_index_sequence<NewCodomainSize>{}),
                   make_cut_domain<traits::factor_permutation, NewCodomainSize>(
                       tensor, std::make_index_sequence<traits::order - NewCodomainSize>{}));
}

template <class Tensor, MorphismSide Side, std::size_t Count>
concept RepartitionSourceHasLegs =
    BosonicAbelianBlockTensor<Tensor> &&
    ((Side == MorphismSide::Codomain && Count <= block_tensor_codomain_t<Tensor>::size()) ||
     (Side == MorphismSide::Domain && Count <= block_tensor_domain_t<Tensor>::size()));

// Bending Count legs from Side around End, one after another, is one cut. Legs that leave the
// codomain around the left end advance the start of the codomain along the cyclic word, and legs
// that enter it there move the start back.
template <class Tensor, MorphismSide Side, BoundaryEnd End, std::size_t Count>
  requires RepartitionSourceHasLegs<Tensor, Side, Count>
struct BendCut
{
    static constexpr std::size_t source_codomain_size = block_tensor_codomain_t<Tensor>::size();
    static constexpr std::size_t codomain_size =
        Side == MorphismSide::Codomain ? source_codomain_size - Count : source_codomain_size + Count;
    static constexpr std::ptrdiff_t start =
        End == BoundaryEnd::Right ? std::ptrdiff_t{0}
                                  : (Side == MorphismSide::Codomain ? static_cast<std::ptrdiff_t>(Count)
                                                                    : -static_cast<std::ptrdiff_t>(Count));
};

} // namespace detail

/// \brief Zero-copy view of bosonic legs bent across a morphism boundary.
/// \details The view owns transformed boundary and logical-key metadata while
///          retaining a reference to the source tensor's numerical storage.
///          Dense axes are exposed through strided mdspans in transformed order.
///          Replacing or structurally modifying the source invalidates the view;
///          writes to existing payload elements do not.
/// \tparam SourceTensor Source BlockTensor-like value, optionally const.
/// \tparam Side Morphism side from which the legs move.
/// \tparam End Planar boundary end around which the legs bend.
/// \tparam Count Number of legs that move.
template <class SourceTensor, MorphismSide Side, BoundaryEnd End, std::size_t Count = 1>
  requires detail::RepartitionSourceHasLegs<SourceTensor, Side, Count>
using BlockTensorRepartitionView =
    typename detail::CutViewTraits<SourceTensor, detail::BendCut<SourceTensor, Side, End, Count>::codomain_size,
                                   detail::BendCut<SourceTensor, Side, End, Count>::start>::type;

/// \brief Bend planar edge legs across a bosonic BlockTensor morphism boundary.
/// \details Moves the `Count` legs of \p Side nearest to \p End around that end, one after
///          another, so they arrive on the other side in reverse order and dualized. For
///          \f$t:(a,b,c)\leftarrow(d,e)\f$:
///
///          - `repartition<MorphismSide::Codomain, BoundaryEnd::Right, 2>(t)` is
///            \f$(a)\leftarrow(d,e,\bar c,\bar b)\f$;
///          - `repartition<MorphismSide::Codomain, BoundaryEnd::Left, 2>(t)` is
///            \f$(c)\leftarrow(\bar b,\bar a,d,e)\f$;
///          - `repartition<MorphismSide::Domain, BoundaryEnd::Left, 1>(t)` is
///            \f$(\bar d,a,b,c)\leftarrow(e)\f$.
///
///          The dual of a dual leg is its underlying space. No leg crosses another, and for the
///          bosonic Abelian symmetries the coefficient of every block is one: the result is one
///          view, whatever `Count` is, that permutes logical keys and dense axes.
///
///          The returned lvalue view owns only transformed metadata; numerical
///          payload remains in \p tensor. A temporary borrowed view may be
///          transformed because the result retains direct descriptors for the
///          same payload. Owning rvalues are rejected because destroying the
///          owner would invalidate the payload. Payload element writes remain
///          valid, but replacing or structurally modifying the ultimate source
///          owner invalidates the view.
/// \tparam Side Source morphism side.
/// \tparam End Planar edge around which the legs bend.
/// \tparam Count Number of legs to bend.
/// \tparam Tensor BlockTensor-like source value.
/// \param tensor Source tensor whose lifetime must cover the returned view.
/// \return Zero-copy transformed BlockTensor view.
template <MorphismSide Side, BoundaryEnd End, std::size_t Count = 1, class Tensor>
  requires detail::RepartitionSourceHasLegs<Tensor, Side, Count>
auto repartition(Tensor& tensor) -> BlockTensorRepartitionView<Tensor, Side, End, Count>
{
  using cut = detail::BendCut<Tensor, Side, End, Count>;
  return detail::make_cut_view<cut::codomain_size, cut::start>(tensor);
}

/// \brief Repartition a temporary borrowed BlockTensor view without retaining the intermediate view.
template <MorphismSide Side, BoundaryEnd End, std::size_t Count = 1, BorrowedBlockTensorView Tensor>
  requires(!std::is_lvalue_reference_v<Tensor &&> && detail::RepartitionSourceHasLegs<Tensor, Side, Count>)
auto repartition(Tensor&& tensor)
{
  using cut = detail::BendCut<Tensor, Side, End, Count>;
  return detail::make_cut_view<cut::codomain_size, cut::start>(tensor);
}

template <MorphismSide Side, BoundaryEnd End, std::size_t Count = 1, class Tensor>
  requires(!std::is_lvalue_reference_v<Tensor &&> && detail::RepartitionSourceHasLegs<Tensor, Side, Count> &&
           !BorrowedBlockTensorView<Tensor>)
auto repartition(Tensor&&) = delete;

/// \brief Bend legs around the right end until the codomain has a given number of legs.
/// \details The legs keep their order: the codomain of the view is the first `CodomainSize`
///          letters of the cyclic word \f$(V_1,\dots,V_m,\bar W_n,\dots,\bar W_1)\f$ of
///          \f$t:(V_1,\dots,V_m)\leftarrow(W_1,\dots,W_n)\f$, as for TensorKit's
///          `repartition(t, N)`. For \f$t:(a,b,c)\leftarrow(d,e)\f$, `repartition<2>(t)` is
///          \f$(a,b)\leftarrow(d,e,\bar c)\f$ and `repartition<4>(t)` is
///          \f$(a,b,c,\bar e)\leftarrow(d)\f$. It is the bend at the right end of
///          `repartition<Side, End, Count>` with the side and count worked out from the target;
///          the lifetime rules are the same.
/// \tparam CodomainSize Number of legs in the codomain of the view.
/// \tparam Tensor BlockTensor-like source value.
/// \param tensor Source tensor whose lifetime must cover the returned view.
/// \return Zero-copy transformed BlockTensor view.
template <std::size_t CodomainSize, class Tensor>
  requires detail::CutSource<Tensor, CodomainSize>
auto repartition(Tensor& tensor)
{
  return detail::make_cut_view<CodomainSize, 0>(tensor);
}

/// \brief Repartition a temporary borrowed BlockTensor view to a given codomain size.
template <std::size_t CodomainSize, BorrowedBlockTensorView Tensor>
  requires(!std::is_lvalue_reference_v<Tensor &&> && detail::CutSource<Tensor, CodomainSize>)
auto repartition(Tensor&& tensor)
{
  return detail::make_cut_view<CodomainSize, 0>(tensor);
}

template <std::size_t CodomainSize, class Tensor>
  requires(!std::is_lvalue_reference_v<Tensor &&> && detail::CutSource<Tensor, CodomainSize> &&
           !BorrowedBlockTensorView<Tensor>)
auto repartition(Tensor&&) = delete;

/// \brief Turn a bosonic BlockTensor diagram by half a turn in one zero-copy view.
/// \details For \f$t:(V_1,\dots,V_m)\leftarrow(W_1,\dots,W_n)\f$ the result is
///          \f$(\bar W_n,\dots,\bar W_1)\leftarrow(\bar V_m,\dots,\bar V_1)\f$. It moves the cut
///          until every leg has crossed it: the inputs bend around one end and the outputs
///          around the other, and the two directions of turning give the same tensor. This is
///          the planar transpose of the map, not TensorKit's `transpose` with explicit index
///          lists, which is a general move of the cut. The lifetime rules follow `repartition`.
/// \param tensor Source tensor whose lifetime must cover the returned view.
/// \return Zero-copy transposed BlockTensor view.
template <BosonicAbelianBlockTensor Tensor> auto transpose(Tensor& tensor)
{
  return detail::make_cut_view<block_tensor_domain_t<Tensor>::size(),
                               static_cast<std::ptrdiff_t>(block_tensor_codomain_t<Tensor>::size())>(tensor);
}

/// \brief Transpose a temporary borrowed BlockTensor view.
template <BorrowedBlockTensorView Tensor>
  requires BosonicAbelianBlockTensor<Tensor> && (!std::is_lvalue_reference_v<Tensor &&>)
auto transpose(Tensor&& tensor)
{
  return detail::make_cut_view<block_tensor_domain_t<Tensor>::size(),
                               static_cast<std::ptrdiff_t>(block_tensor_codomain_t<Tensor>::size())>(tensor);
}

template <BosonicAbelianBlockTensor Tensor>
  requires(!std::is_lvalue_reference_v<Tensor &&> && !BorrowedBlockTensorView<Tensor>)
auto transpose(Tensor&&) = delete;

} // namespace uni20
