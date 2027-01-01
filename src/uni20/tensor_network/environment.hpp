/**
 * \file environment.hpp
 * \ingroup tensor_network
 * \brief Constructs and updates symmetry-preserving MPO environments.
 */

#pragma once

#include <uni20/async/debug_scheduler.hpp>
#include <uni20/core/scalar_concepts.hpp>
#include <uni20/linalg/elementwise_functions.hpp>
#include <uni20/linalg/ops/contract.hpp>
#include <uni20/symmetry/block_tensor_concepts.hpp>
#include <uni20/symmetry/block_tensor_mapped_view.hpp>
#include <uni20/symmetry/block_tensor_precision.hpp>
#include <uni20/symmetry/block_tensor_space_traits.hpp>
#include <uni20/tensor/conjugate.hpp>
#include <uni20/tensor/copy.hpp>
#include <uni20/tensor/tensor.hpp>
#include <uni20/tensor/transform.hpp>
#include <uni20/tensor_network/rabc_contraction.hpp>
#include <uni20/tensor_network/site_types.hpp>

#include <algorithm>
#include <array>
#include <concepts>
#include <cstddef>
#include <optional>
#include <ranges>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace uni20::tensor_network
{
namespace detail
{

template <class Tensor, std::size_t Index>
using environment_domain_space_t = typename block_tensor_domain_t<Tensor>::template space_type<Index>;

template <class Tensor, std::size_t Index>
using environment_codomain_space_t = typename block_tensor_codomain_t<Tensor>::template space_type<Index>;

template <class Space>
concept EnvironmentBondSpace =
    BlockTensorSpace<Space> && BlockTensorSpaceTraits<std::remove_cvref_t<Space>>::has_block_coordinate &&
    BlockTensorSpaceTraits<std::remove_cvref_t<Space>>::has_dense_axis;

template <class Space>
concept EnvironmentDiscreteSpace =
    BlockTensorSpace<Space> && BlockTensorSpaceTraits<std::remove_cvref_t<Space>>::has_block_coordinate &&
    !BlockTensorSpaceTraits<std::remove_cvref_t<Space>>::has_dense_axis;

template <class Tensor>
concept ImmediateHostBlockTensorView =
    BosonicAbelianBlockTensor<Tensor> && ImmediateBlockTensorView<Tensor> &&
    HostAccessibleMdspan<immediate_tensor_mdspan_t<block_tensor_const_block_t<Tensor>>>;

template <class Storage, class Value>
using environment_storage_block_t = typename Storage::template storage_t<Value, 3, 2>::mutable_block_type;

template <class Storage, class Value>
concept EnvironmentStorageFor =
    SparseBlockStorage<Storage> && !DiagonalBlockStorage<Storage> && LocalBlockStorageFor<Storage, Value, 3, 2> &&
    !AsyncLocalBlockStorageFor<Storage, Value, 3, 2>;

template <class Result>
auto make_identity_environment_keys(BlockSpace const& bond,
                                    std::size_t auxiliary_index) -> std::vector<typename Result::key_type>
{
  std::vector<typename Result::key_type> keys;
  keys.reserve(bond.size());
  for (std::size_t sector = 0; sector < bond.size(); ++sector)
    keys.push_back(typename Result::key_type{{sector, auxiliary_index, sector}});
  return keys;
}

template <class Result> void initialize_identity_environment(Result& result)
{
  using value_type = typename Result::value_type;
  for (std::size_t ordinal = 0; ordinal < result.stored_block_count(); ++ordinal)
  {
    auto block = result.block_by_ordinal(ordinal);
    ColumnMajorTensor<value_type, 2> identity(uninitialized, block.extent(0), block.extent(1), precision_of(result));
    auto identity_span = identity.mdspan();
    for (index_type column = 0; column < identity.extent(1); ++column)
    {
      for (index_type row = 0; row < identity.extent(0); ++row)
        identity_span[row, column] = row == column ? value_type{1} : value_type{};
    }
    uni20::copy(block, identity);
  }
}

template <class Tensor>
concept EnvironmentMatrixView =
    BosonicAbelianBlockTensor<Tensor> && (block_tensor_codomain_t<Tensor>::size() == 2) &&
    (block_tensor_domain_t<Tensor>::size() == 1) && (block_tensor_type_t<Tensor>::key_coordinate_count() == 3) &&
    (block_tensor_type_t<Tensor>::dense_block_order() == 2) &&
    EnvironmentBondSpace<environment_codomain_space_t<Tensor, 0>> &&
    EnvironmentDiscreteSpace<environment_codomain_space_t<Tensor, 1>> &&
    EnvironmentBondSpace<environment_domain_space_t<Tensor, 0>>;

template <class Tensor>
concept EnvironmentMpoView =
    ImmediateHostBlockTensorView<Tensor> && (block_tensor_domain_t<Tensor>::size() == 2) &&
    (block_tensor_codomain_t<Tensor>::size() == 2) && (block_tensor_type_t<Tensor>::key_coordinate_count() == 4) &&
    (block_tensor_type_t<Tensor>::dense_block_order() == 0) &&
    EnvironmentDiscreteSpace<environment_domain_space_t<Tensor, 0>> &&
    EnvironmentDiscreteSpace<environment_domain_space_t<Tensor, 1>> &&
    EnvironmentDiscreteSpace<environment_codomain_space_t<Tensor, 0>> &&
    EnvironmentDiscreteSpace<environment_codomain_space_t<Tensor, 1>>;

template <class Environment, class BraSite, class Mpo, class KetSite>
concept CompatibleEnvironmentUpdateScalars =
    std::same_as<block_tensor_value_t<Environment>, block_tensor_value_t<BraSite>> &&
    std::same_as<block_tensor_value_t<Environment>, block_tensor_value_t<Mpo>> &&
    std::same_as<block_tensor_value_t<Environment>, block_tensor_value_t<KetSite>>;

template <class Environment, class BraSite, class Mpo, class KetSite>
concept CompatibleLeftEnvironmentUpdateSpaces =
    std::same_as<environment_codomain_space_t<Environment, 0>, environment_codomain_space_t<BraSite, 0>> &&
    std::same_as<environment_codomain_space_t<Environment, 1>,
                 environment_auxiliary_t<environment_codomain_space_t<Mpo, 0>>> &&
    std::same_as<environment_domain_space_t<Environment, 0>, environment_codomain_space_t<KetSite, 0>> &&
    std::same_as<environment_codomain_space_t<BraSite, 1>, environment_codomain_space_t<Mpo, 1>> &&
    std::same_as<environment_codomain_space_t<KetSite, 1>, environment_domain_space_t<Mpo, 0>>;

template <class Environment, class BraSite, class Mpo, class KetSite>
concept CompatibleRightEnvironmentUpdateSpaces =
    std::same_as<environment_codomain_space_t<Environment, 0>, environment_domain_space_t<BraSite, 0>> &&
    std::same_as<environment_codomain_space_t<Environment, 1>,
                 environment_auxiliary_t<environment_domain_space_t<Mpo, 1>>> &&
    std::same_as<environment_domain_space_t<Environment, 0>, environment_domain_space_t<KetSite, 0>> &&
    std::same_as<environment_codomain_space_t<BraSite, 1>, environment_codomain_space_t<Mpo, 1>> &&
    std::same_as<environment_codomain_space_t<KetSite, 1>, environment_domain_space_t<Mpo, 0>>;

enum class EnvironmentUpdateDirection
{
  left,
  right,
};

struct EnvironmentUpdateTerm
{
    BlockKey<3> output_key;
    std::size_t environment_ordinal;
    std::size_t bra_site_ordinal;
    std::size_t mpo_ordinal;
    std::size_t ket_site_ordinal;
    std::size_t bra_product;
    std::size_t ket_product;
};

template <class Scalar> struct EnvironmentUpdatePlan
{
    std::vector<BlockKey<3>> output_keys;
    std::vector<BoundRabcTerm<Scalar>> terms;
    bool bra_first = false;
    std::size_t product_count = 0;
};

template <EnvironmentUpdateDirection Direction, class OutputStorage, EnvironmentMatrixView Environment,
          EnvironmentMatrixView BraSite, EnvironmentMpoView Mpo, EnvironmentMatrixView KetSite>
auto make_environment_update_plan(Environment const& environment, BraSite const& bra_site, Mpo const& mpo,
                                  KetSite const& ket_site)
{
  using scalar_type = block_tensor_value_t<Environment>;
  constexpr bool left = Direction == EnvironmentUpdateDirection::left;
  constexpr bool sum = rabc_sums_intermediates<typename OutputStorage::leaf_storage_policy>;
  // Incoming site dimensions equal the corresponding dimensions of E
  // for every joined term. Read each site's extents once for both costs.
  struct SiteBlock
  {
      index_type incoming;
      index_type outgoing;
      std::size_t group = 0;
      std::size_t product = 0;
  };
  auto const describe = [](auto const& site) {
    std::vector<SiteBlock> blocks;
    blocks.reserve(site.stored_block_count());
    for (std::size_t i = 0; i < site.stored_block_count(); ++i)
    {
      auto const block = site.block_by_ordinal(i);
      blocks.push_back(
          {static_cast<index_type>(block.extent(left ? 0 : 1)), static_cast<index_type>(block.extent(left ? 1 : 0))});
    }
    return blocks;
  };
  auto bra = describe(bra_site);
  auto ket = describe(ket_site);
  std::vector<EnvironmentUpdateTerm> joined;
  joined.reserve(environment.stored_block_count());
  long double bra_first = 0, ket_first = 0;
  std::size_t bra_count = 0, ket_count = 0;
  for (std::size_t environment_ordinal = 0; environment_ordinal < environment.stored_block_count();
       ++environment_ordinal)
  {
    auto const& environment_key = environment.stored_keys()[environment_ordinal];
    for (std::size_t mpo_ordinal = 0; mpo_ordinal < mpo.stored_block_count(); ++mpo_ordinal)
    {
      auto const& mpo_key = mpo.stored_keys()[mpo_ordinal];
      constexpr std::size_t mpo_auxiliary = left ? 0 : 3;
      if (environment_key.coordinate(1) != mpo_key.coordinate(mpo_auxiliary)) continue;

      for (std::size_t bra_ordinal = 0; bra_ordinal < bra_site.stored_block_count(); ++bra_ordinal)
      {
        auto const& bra_key = bra_site.stored_keys()[bra_ordinal];
        constexpr std::size_t site_bond = left ? 0 : 2;
        if (environment_key.coordinate(0) != bra_key.coordinate(site_bond) ||
            mpo_key.coordinate(1) != bra_key.coordinate(1))
          continue;

        for (std::size_t ket_ordinal = 0; ket_ordinal < ket_site.stored_block_count(); ++ket_ordinal)
        {
          auto const& ket_key = ket_site.stored_keys()[ket_ordinal];
          if (environment_key.coordinate(2) != ket_key.coordinate(site_bond) ||
              mpo_key.coordinate(2) != ket_key.coordinate(1))
            continue;

          BlockKey<3> const output_key =
              left ? BlockKey<3>{{bra_key.coordinate(2), mpo_key.coordinate(3), ket_key.coordinate(2)}}
                   : BlockKey<3>{{bra_key.coordinate(0), mpo_key.coordinate(0), ket_key.coordinate(0)}};
          // Number each distinct pair during the join, while all terms
          // for one environment block are still adjacent.
          auto& x = bra[bra_ordinal];
          auto& k = ket[ket_ordinal];
          auto const size = static_cast<long double>(x.incoming) * k.incoming;
          auto const group = environment_ordinal + 1;
          if (std::exchange(x.group, group) != group)
          {
            bra_first += size * x.outgoing;
            x.product = bra_count++;
          }
          if (std::exchange(k.group, group) != group)
          {
            ket_first += size * k.outgoing;
            k.product = ket_count++;
          }
          joined.push_back({.output_key = output_key,
                            .environment_ordinal = environment_ordinal,
                            .bra_site_ordinal = bra_ordinal,
                            .mpo_ordinal = mpo_ordinal,
                            .ket_site_ordinal = ket_ordinal,
                            .bra_product = x.product,
                            .ket_product = k.product});
        }
      }
    }
  }

  // Output keys now determine the groups for the second products. The
  // host schedule adds intermediates first, CUDA issues a product per term.
  std::ranges::sort(joined, {}, &EnvironmentUpdateTerm::output_key);
  EnvironmentUpdatePlan<scalar_type> result;
  result.terms.reserve(joined.size());
  for (auto const& t : joined)
  {
    if (result.output_keys.empty() || result.output_keys.back() != t.output_key)
      result.output_keys.push_back(t.output_key);
    auto const group = environment.stored_block_count() + result.output_keys.size();
    auto& x = bra[t.bra_site_ordinal];
    auto& k = ket[t.ket_site_ordinal];
    auto const size = static_cast<long double>(x.outgoing) * k.outgoing;
    if (!sum || std::exchange(x.group, group) != group) ket_first += size * x.incoming;
    if (!sum || std::exchange(k.group, group) != group) bra_first += size * k.incoming;
    result.terms.push_back({.r_ordinal = result.output_keys.size() - 1,
                            .a_ordinal = t.bra_site_ordinal,
                            .b_ordinal = t.environment_ordinal,
                            .c_ordinal = t.ket_site_ordinal,
                            .coefficient = mpo.block_by_ordinal(t.mpo_ordinal)[]});
  }
  result.bra_first = bra_first < ket_first || (bra_first == ket_first && !left);
  result.product_count = result.bra_first ? bra_count : ket_count;
  for (std::size_t i = 0; i < joined.size(); ++i)
    result.terms[i].first_product = result.bra_first ? joined[i].bra_product : joined[i].ket_product;
  return result;
}

// Preserve the accessor and descriptor when selecting a matrix orientation.
// Both directions use the same strided type, including for CUDA descriptors.
template <uni20::detail::PermutableMdspec Spec> auto environment_matrix_spec(Spec spec, bool transpose)
{
  using index = typename Spec::index_type;
  using shape = dextents<index, 2>;
  using element = typename Spec::element_type;
  using accessor = typename Spec::accessor_type;
  if (!spec.mapping().is_unique()) throw std::invalid_argument("environment matrix requires a unique mapping");
  auto const m = spec.extent(0), n = spec.extent(1);
  auto const row = spec.stride(0), column = spec.stride(1);
  layout_stride::mapping<shape> const mapping(transpose ? shape(n, m) : shape(m, n),
                                              std::array<index, 2>{transpose ? column : row, transpose ? row : column});
  if constexpr (MdspanLike<Spec>)
    return mdspan<element, shape, layout_stride, accessor>{spec.data_handle(), mapping, spec.accessor()};
  else
    return mdspec<element, shape, layout_stride, accessor, typename Spec::data_descriptor_type>{
        std::move(spec.data_descriptor()), mapping, spec.accessor()};
}

template <TensorView Block> auto environment_matrix_view(Block block, bool transpose)
{
  if constexpr (uni20::detail::PermutableMdspec<tensor_mdspec_t<Block>>)
  {
    auto view = environment_matrix_spec(mdspec_of(block), transpose);
    auto read = [&] {
      if constexpr (std::same_as<decltype(mdspec_of(block)), decltype(mdspec_of(std::as_const(block)))>)
        return view;
      else
        return environment_matrix_spec(mdspec_of(std::as_const(block)), transpose);
    }();
    using selector = std::remove_cvref_t<decltype(block.backend_selector())>;
    return MdspecTensorView<decltype(view), decltype(read), tensor_storage_policy_t<Block>, selector>{
        std::move(view), std::move(read), uni20::detail::durable_precision_source(block), block.backend_selector()};
  }
  else
  {
    // A generalized diagonal keeps its component mapping.
    constexpr std::array<std::size_t, 2> axes{1, 0};
    auto swapped = uni20::detail::permute_block<axes>(block);
    return transpose ? swapped : uni20::detail::permute_block<axes>(swapped);
  }
}

// Change only the dense descriptors. The joined block keys and their
// ordinals stay with the original tensors, including for a transposed R.
// Use one strided view type for both orientations so the dense contraction
// templates are shared across update directions and product orders. Only
// a complex bra needs a distinct conjugating accessor.
template <bool Conjugate, class Blocks> struct EnvironmentMatrices
{
    using storage_policy = typename Blocks::storage_policy;
    Blocks& blocks;
    bool transpose;

    std::size_t stored_block_count() const { return blocks.stored_block_count(); }
    auto block_by_ordinal(std::size_t i) const
    {
      auto block = environment_matrix_view(blocks.block_by_ordinal(i), transpose);
      if constexpr (Conjugate)
        return uni20::detail::conjugate_block_values(block);
      else
        return block;
    }
};

// Each site block participates in several products. Keep the oriented
// descriptors for this update, alongside the original block ordinals.
template <bool Conjugate, class Site> struct EnvironmentSiteMatrices
{
    using view_type = decltype(std::declval<EnvironmentMatrices<Conjugate, Site const>>().block_by_ordinal(0));
    std::vector<view_type> views;

    EnvironmentSiteMatrices(Site const& site, bool transpose)
    {
      EnvironmentMatrices<Conjugate, Site const> matrices{site, transpose};
      views.reserve(site.stored_block_count());
      for (std::size_t i = 0; i < site.stored_block_count(); ++i)
        views.push_back(matrices.block_by_ordinal(i));
    }

    std::size_t stored_block_count() const { return views.size(); }
    auto const& block_by_ordinal(std::size_t i) const { return views[i]; }
};

// The output layout of a right update is fixed. For ket-first products
// cache conj(X) on the source device once per participating bra block.
template <class Bra> struct ConjugatedBraBlocks
{
    using matrix = decltype(make_tensor(std::declval<Bra const&>().block_by_ordinal(0)));
    std::vector<std::optional<matrix>> blocks;

    matrix const& block_by_ordinal(std::size_t i) const { return *blocks[i]; }
};

template <EnvironmentUpdateDirection Direction, MutableBlockTensorView Output, EnvironmentMatrixView Environment,
          EnvironmentMatrixView BraSite, EnvironmentMatrixView KetSite>
void execute_environment_update(Output& output, EnvironmentUpdatePlan<block_tensor_value_t<Output>> plan,
                                Environment const& environment, BraSite const& bra_site, KetSite const& ket_site)
{
  constexpr bool left = Direction == EnvironmentUpdateDirection::left;
  constexpr bool conjugate = Complex<block_tensor_value_t<BraSite>>;
  EnvironmentSiteMatrices<conjugate, BraSite> bra{bra_site, left};
  EnvironmentSiteMatrices<false, KetSite> ket{ket_site, left};
  // R = A E C^T. Transposing the entire problem gives R^T = C E^T A^T,
  // so the same schedule can form the bra product first. Only A is conjugated.
  EnvironmentMatrices<false, Output> r{output, plan.bra_first};
  EnvironmentMatrices<false, Environment const> e{environment, plan.bra_first};
  auto run = [&](auto const& a, auto const& c, auto products) {
    RightFirstRabcSchedule schedule(linalg::select_backend(rabc_contract_op{}, output), r, std::move(plan.terms), a, e,
                                    c, products);
    schedule(r, a, e, c);
  };
  if (plan.bra_first)
  {
    for (auto& t : plan.terms)
      std::swap(t.a_ordinal, t.c_ordinal);
    // On the left form X^H E directly. Storing E^T conj(X) instead
    // would need conjugation without transposition.
    run(ket, bra, JoinedRabcProducts<left>{plan.product_count});
  }
  else if constexpr (conjugate && !left)
  {
    ConjugatedBraBlocks<decltype(bra)> copies;
    copies.blocks.resize(bra.stored_block_count());
    for (auto const& t : plan.terms)
    {
      auto& block = copies.blocks[t.a_ordinal];
      if (!block) block.emplace(make_tensor(bra.block_by_ordinal(t.a_ordinal)));
    }
    run(copies, ket, JoinedRabcProducts<false>{plan.product_count});
  }
  else
    run(bra, ket, JoinedRabcProducts<false>{plan.product_count});
}

template <EnvironmentUpdateDirection Direction, EnvironmentMatrixView Environment, EnvironmentMatrixView BraSite,
          EnvironmentMpoView Mpo, EnvironmentMatrixView KetSite>
void validate_environment_update(Environment const& environment, BraSite const& bra_site, Mpo const& mpo,
                                 KetSite const& ket_site)
{
  if (environment.symmetry() != bra_site.symmetry() || environment.symmetry() != mpo.symmetry() ||
      environment.symmetry() != ket_site.symmetry())
    throw std::invalid_argument("MPO environment update operands require one symmetry");

  bool compatible = false;
  if constexpr (Direction == EnvironmentUpdateDirection::left)
  {
    compatible =
        environment.codomain().template space<0>() == bra_site.codomain().template space<0>() &&
        matches_mpo_auxiliary(environment.codomain().template space<1>(), mpo.codomain().template space<0>()) &&
        environment.domain().template space<0>() == ket_site.codomain().template space<0>() &&
        bra_site.codomain().template space<1>() == mpo.codomain().template space<1>() &&
        ket_site.codomain().template space<1>() == mpo.domain().template space<0>();
  }
  else
  {
    compatible = environment.codomain().template space<0>() == bra_site.domain().template space<0>() &&
                 matches_mpo_auxiliary(environment.codomain().template space<1>(), mpo.domain().template space<1>()) &&
                 environment.domain().template space<0>() == ket_site.domain().template space<0>() &&
                 bra_site.codomain().template space<1>() == mpo.codomain().template space<1>() &&
                 ket_site.codomain().template space<1>() == mpo.domain().template space<0>();
  }
  if (!compatible)
    throw std::invalid_argument("MPO environment update has incompatible environment, site, or MPO spaces");
}

} // namespace detail

/// \brief Construct an identity MPO environment at one scalar auxiliary state.
/// \details One identity matrix block is stored for every bond sector. The
///          environment key order is `(bra bond, auxiliary, ket bond)`.
/// \throws std::invalid_argument If symmetries differ, the index is invalid,
///         or the selected auxiliary state is not the identity charge.
/// \tparam Value Scalar element type.
/// \tparam Storage Sparse local storage selected for the result.
/// \param bond Exact bra and ket bond space.
/// \param auxiliary MPO boundary auxiliary space.
/// \param auxiliary_index Identity-charge auxiliary state to activate.
/// \param p Working precision of the boundary entries, required for runtime scalars.
template <typename Value, SparseBlockStorage Storage = SeparateSparseBlockStorage<>>
  requires Scalar<Value> && detail::EnvironmentStorageFor<Storage, Value>
[[nodiscard]] auto make_identity_mpo_environment(BlockSpace const& bond, LocalSpace const& auxiliary,
                                                 std::size_t auxiliary_index, Precision p = native_precision<Value>())
    -> MpoEnvironment<Value, BlockSpace, Dual<LocalSpace>, BlockSpace, Storage>
{
  if (bond.symmetry() != auxiliary.symmetry())
    throw std::invalid_argument("identity MPO environment spaces require one symmetry");
  if (auxiliary_index >= auxiliary.size())
    throw std::invalid_argument("identity MPO environment auxiliary index is out of range");
  if (!is_identity(auxiliary[auxiliary_index]))
    throw std::invalid_argument("identity MPO environment requires an identity-charge auxiliary state");

  using result_type = MpoEnvironment<Value, BlockSpace, Dual<LocalSpace>, BlockSpace, Storage>;
  auto keys = detail::make_identity_environment_keys<result_type>(bond, auxiliary_index);
  require_precision<Value>(p);
  auto result = [&] {
    if constexpr (has_runtime_precision_v<Value>)
      return result_type(uninitialized, bond.symmetry(), Codomain{bond, dual(auxiliary)}, Domain{bond}, std::move(keys),
                         p);
    else
      return result_type(uninitialized, bond.symmetry(), Codomain{bond, dual(auxiliary)}, Domain{bond},
                         std::move(keys));
  }();
  detail::initialize_identity_environment(result);
  return result;
}

/// \brief Construct an identity MPO environment in an explicit leaf allocation context.
/// \throws std::invalid_argument If symmetries differ, the index is invalid,
///         or the selected auxiliary state is not the identity charge.
/// \tparam Context Leaf allocation context accepted by the selected storage.
/// \param bond Exact bra and ket bond space.
/// \param auxiliary MPO boundary auxiliary space.
/// \param auxiliary_index Identity-charge auxiliary state to activate.
/// \param context Allocation context retained by the result storage.
/// \return Identity environment allocated through \p context.
template <typename Value, SparseBlockStorage Storage = SeparateSparseBlockStorage<>, class Context>
  requires Scalar<Value> && detail::EnvironmentStorageFor<Storage, Value> &&
           (!std::same_as<std::remove_cvref_t<Context>, Precision>) &&
           requires(
               BlockSpace const& bond, LocalSpace const& auxiliary,
               std::vector<typename MpoEnvironment<Value, BlockSpace, Dual<LocalSpace>, BlockSpace, Storage>::key_type>
                   keys,
               Context& context) {
             MpoEnvironment<Value, BlockSpace, Dual<LocalSpace>, BlockSpace, Storage>(
                 uninitialized, bond.symmetry(), Codomain{bond, dual(auxiliary)}, Domain{bond}, std::move(keys),
                 context);
           }
[[nodiscard]] auto make_identity_mpo_environment(BlockSpace const& bond, LocalSpace const& auxiliary,
                                                 std::size_t auxiliary_index, Context& context)
    -> MpoEnvironment<Value, BlockSpace, Dual<LocalSpace>, BlockSpace, Storage>
{
  if (bond.symmetry() != auxiliary.symmetry())
    throw std::invalid_argument("identity MPO environment spaces require one symmetry");
  if (auxiliary_index >= auxiliary.size())
    throw std::invalid_argument("identity MPO environment auxiliary index is out of range");
  if (!is_identity(auxiliary[auxiliary_index]))
    throw std::invalid_argument("identity MPO environment requires an identity-charge auxiliary state");

  using result_type = MpoEnvironment<Value, BlockSpace, Dual<LocalSpace>, BlockSpace, Storage>;
  auto keys = detail::make_identity_environment_keys<result_type>(bond, auxiliary_index);
  result_type result(uninitialized, bond.symmetry(), Codomain{bond, dual(auxiliary)}, Domain{bond}, std::move(keys),
                     context);
  detail::initialize_identity_environment(result);
  return result;
}

/// \brief Extend a left MPO environment across distinct bra and ket MPS sites.
/// \details Computes each reachable output block as a sparse sum of
///          `coefficient * conj(bra)^T * environment * ket` contributions.
/// \tparam OutputStorage Sparse local storage selected for the result.
/// \param environment Environment immediately to the left of the site.
/// \param bra_site Bra MPS site whose left bond meets the environment.
/// \param mpo MPO site whose left auxiliary meets the environment.
/// \param ket_site Ket MPS site whose left bond meets the environment.
template <SparseBlockStorage OutputStorage = SeparateSparseBlockStorage<>, detail::EnvironmentMatrixView Environment,
          detail::EnvironmentMatrixView BraSite, detail::EnvironmentMpoView Mpo, detail::EnvironmentMatrixView KetSite>
  requires detail::CompatibleEnvironmentUpdateScalars<Environment, BraSite, Mpo, KetSite> &&
           detail::CompatibleLeftEnvironmentUpdateSpaces<Environment, BraSite, Mpo, KetSite> &&
           detail::EnvironmentStorageFor<OutputStorage, block_tensor_value_t<Environment>>
[[nodiscard]] auto extend_left_environment(Environment const& environment, BraSite const& bra_site, Mpo const& mpo,
                                           KetSite const& ket_site)
{
  using bra_bond_type = typename block_tensor_domain_t<BraSite>::template space_type<0>;
  using auxiliary_type = typename block_tensor_domain_t<Mpo>::template space_type<1>;
  using ket_bond_type = typename block_tensor_domain_t<KetSite>::template space_type<0>;
  using scalar_type = block_tensor_value_t<Environment>;
  using result_type = MpoEnvironment<scalar_type, bra_bond_type, detail::environment_auxiliary_t<auxiliary_type>,
                                     ket_bond_type, OutputStorage, block_tensor_category_t<Environment>>;

  detail::validate_environment_update<detail::EnvironmentUpdateDirection::left>(environment, bra_site, mpo, ket_site);
  auto plan = detail::make_environment_update_plan<detail::EnvironmentUpdateDirection::left, OutputStorage>(
      environment, bra_site, mpo, ket_site);
  auto result = [&] {
    auto codomain = Codomain{bra_site.domain().template space<0>(), dual(mpo.domain().template space<1>())};
    auto domain = Domain{ket_site.domain().template space<0>()};
    if constexpr (has_runtime_precision_v<scalar_type>)
      return result_type(
          environment.symmetry(), std::move(codomain), std::move(domain), std::move(plan.output_keys),
          uni20::detail::block_operation_precision<scalar_type>(std::nullopt, environment, bra_site, ket_site));
    else if constexpr (requires {
                         result_type(environment.symmetry(), codomain, domain, plan.output_keys,
                                     environment.allocation_context());
                       })
      return result_type(environment.symmetry(), std::move(codomain), std::move(domain), std::move(plan.output_keys),
                         environment.allocation_context());
    else
      return result_type(environment.symmetry(), std::move(codomain), std::move(domain), std::move(plan.output_keys));
  }();
  detail::execute_environment_update<detail::EnvironmentUpdateDirection::left>(result, std::move(plan), environment,
                                                                               bra_site, ket_site);
  return result;
}

/// \brief Extend a left MPO environment using one site as both bra and ket.
/// \param environment Environment immediately to the left of the site.
/// \param site MPS site used as both bra and ket.
/// \param mpo MPO site whose left auxiliary meets the environment.
template <SparseBlockStorage OutputStorage = SeparateSparseBlockStorage<>, detail::EnvironmentMatrixView Environment,
          detail::EnvironmentMatrixView Site, detail::EnvironmentMpoView Mpo>
[[nodiscard]] auto extend_left_environment(Environment const& environment, Site const& site, Mpo const& mpo)
{
  return extend_left_environment<OutputStorage>(environment, site, mpo, site);
}

/// \brief Extend a right MPO environment across distinct bra and ket MPS sites.
/// \details Computes each reachable output block as a sparse sum of
///          `coefficient * conj(bra) * environment * ket^T` contributions.
/// \tparam OutputStorage Sparse local storage selected for the result.
/// \param environment Environment immediately to the right of the site.
/// \param bra_site Bra MPS site whose right bond meets the environment.
/// \param mpo MPO site whose right auxiliary meets the environment.
/// \param ket_site Ket MPS site whose right bond meets the environment.
template <SparseBlockStorage OutputStorage = SeparateSparseBlockStorage<>, detail::EnvironmentMatrixView Environment,
          detail::EnvironmentMatrixView BraSite, detail::EnvironmentMpoView Mpo, detail::EnvironmentMatrixView KetSite>
  requires detail::CompatibleEnvironmentUpdateScalars<Environment, BraSite, Mpo, KetSite> &&
           detail::CompatibleRightEnvironmentUpdateSpaces<Environment, BraSite, Mpo, KetSite> &&
           detail::EnvironmentStorageFor<OutputStorage, block_tensor_value_t<Environment>>
[[nodiscard]] auto extend_right_environment(Environment const& environment, BraSite const& bra_site, Mpo const& mpo,
                                            KetSite const& ket_site)
{
  using bra_bond_type = typename block_tensor_codomain_t<BraSite>::template space_type<0>;
  using auxiliary_type = typename block_tensor_codomain_t<Mpo>::template space_type<0>;
  using ket_bond_type = typename block_tensor_codomain_t<KetSite>::template space_type<0>;
  using scalar_type = block_tensor_value_t<Environment>;
  using result_type = MpoEnvironment<scalar_type, bra_bond_type, detail::environment_auxiliary_t<auxiliary_type>,
                                     ket_bond_type, OutputStorage, block_tensor_category_t<Environment>>;

  detail::validate_environment_update<detail::EnvironmentUpdateDirection::right>(environment, bra_site, mpo, ket_site);
  auto plan = detail::make_environment_update_plan<detail::EnvironmentUpdateDirection::right, OutputStorage>(
      environment, bra_site, mpo, ket_site);
  auto result = [&] {
    auto codomain = Codomain{bra_site.codomain().template space<0>(), dual(mpo.codomain().template space<0>())};
    auto domain = Domain{ket_site.codomain().template space<0>()};
    if constexpr (has_runtime_precision_v<scalar_type>)
      return result_type(
          environment.symmetry(), std::move(codomain), std::move(domain), std::move(plan.output_keys),
          uni20::detail::block_operation_precision<scalar_type>(std::nullopt, environment, bra_site, ket_site));
    else if constexpr (requires {
                         result_type(environment.symmetry(), codomain, domain, plan.output_keys,
                                     environment.allocation_context());
                       })
      return result_type(environment.symmetry(), std::move(codomain), std::move(domain), std::move(plan.output_keys),
                         environment.allocation_context());
    else
      return result_type(environment.symmetry(), std::move(codomain), std::move(domain), std::move(plan.output_keys));
  }();
  detail::execute_environment_update<detail::EnvironmentUpdateDirection::right>(result, std::move(plan), environment,
                                                                                bra_site, ket_site);
  return result;
}

/// \brief Extend a right MPO environment using one site as both bra and ket.
/// \param environment Environment immediately to the right of the site.
/// \param site MPS site used as both bra and ket.
/// \param mpo MPO site whose right auxiliary meets the environment.
template <SparseBlockStorage OutputStorage = SeparateSparseBlockStorage<>, detail::EnvironmentMatrixView Environment,
          detail::EnvironmentMatrixView Site, detail::EnvironmentMpoView Mpo>
[[nodiscard]] auto extend_right_environment(Environment const& environment, Site const& site, Mpo const& mpo)
{
  return extend_right_environment<OutputStorage>(environment, site, mpo, site);
}

} // namespace uni20::tensor_network
