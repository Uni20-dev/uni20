/**
 * \file block_tensor.hpp
 * \ingroup symmetry
 * \brief Fixed-order BlockTensor storage and symmetry admission.
 */

#pragma once

#include <uni20/symmetry/block_space.hpp>
#include <uni20/symmetry/block_tensor_precision.hpp>
#include <uni20/symmetry/block_tensor_space_traits.hpp>
#include <uni20/symmetry/block_tensor_storage.hpp>
#include <uni20/symmetry/dual_space.hpp>
#include <uni20/symmetry/irregular_space.hpp>
#include <uni20/symmetry/local_space.hpp>
#include <uni20/symmetry/morphism_boundary.hpp>
#include <uni20/symmetry/qnum_space.hpp>

#include <algorithm>
#include <array>
#include <concepts>
#include <cstddef>
#include <initializer_list>
#include <optional>
#include <ranges>
#include <span>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace uni20
{
namespace detail
{

template <class T> struct IsCodomain : std::false_type
{};

template <class... Spaces> struct IsCodomain<Codomain<Spaces...>> : std::true_type
{};

template <class T> struct IsDomain : std::false_type
{};

template <class... Spaces> struct IsDomain<Domain<Spaces...>> : std::true_type
{};

template <class T>
concept DimensionedBlockFactor = std::same_as<T, BlockSpace> || std::same_as<T, IrregularSpace>;

template <class T>
concept PrototypeBlockFactor =
    DimensionedBlockFactor<primal_space_t<T>> || std::same_as<primal_space_t<T>, LocalSpace> ||
    std::same_as<primal_space_t<T>, QNumSpace>;

template <class Boundary> struct PrototypeBoundary;

template <template <class...> class Boundary, class... Spaces>
struct PrototypeBoundary<Boundary<Spaces...>> : std::bool_constant<(PrototypeBlockFactor<Spaces> && ...)>
{};

template <class Boundary> struct BoundaryBlockShape;

template <template <class...> class Boundary, class... Spaces> struct BoundaryBlockShape<Boundary<Spaces...>>
{
    static constexpr std::size_t key_coordinate_count =
        (std::size_t{0} + ... + (BlockTensorSpaceTraits<std::remove_cvref_t<Spaces>>::has_block_coordinate ? 1U : 0U));
    static constexpr std::size_t dense_block_order =
        (std::size_t{0} + ... + (BlockTensorSpaceTraits<std::remove_cvref_t<Spaces>>::has_dense_axis ? 1U : 0U));
};

template <DimensionedBlockFactor S> auto factor_size(S const& space) -> std::size_t { return space.size(); }
inline auto factor_size(LocalSpace const& space) -> std::size_t { return space.size(); }

template <Space SpaceType> auto factor_size(Dual<SpaceType> const& space) -> std::size_t
{
  return factor_size(space.base());
}

template <DimensionedBlockFactor S> auto factor_qnum(S const& space, std::size_t coordinate) -> symmetry::QNum
{
  return space.qnums()[coordinate];
}

inline auto factor_qnum(LocalSpace const& space, std::size_t coordinate) -> symmetry::QNum { return space[coordinate]; }

inline auto factor_qnum(QNumSpace const& space, std::size_t) -> symmetry::QNum const& { return space.qnum(); }

template <Space SpaceType> auto factor_qnum(Dual<SpaceType> const& space, std::size_t coordinate) -> symmetry::QNum
{
  return dual(factor_qnum(space.base(), coordinate));
}

template <DimensionedBlockFactor S> auto factor_extent(S const& space, std::size_t coordinate) -> std::size_t
{
  return space.dims()[coordinate];
}

template <Space SpaceType> auto factor_extent(Dual<SpaceType> const& space, std::size_t coordinate) -> std::size_t
{
  return factor_extent(space.base(), coordinate);
}

template <class Boundary, class Function> void for_each_boundary_space(Boundary const& boundary, Function&& function)
{
  std::apply([&](auto const&... spaces) { (function(spaces), ...); }, boundary.spaces());
}

template <std::size_t KeyCoordinateCount, class CodomainType, class DomainType>
auto boundary_factor_sizes(CodomainType const& codomain,
                           DomainType const& domain) -> std::array<std::size_t, KeyCoordinateCount>
{
  std::array<std::size_t, KeyCoordinateCount> sizes{};
  std::size_t key_axis = 0;
  auto append_size = [&](auto const& space) {
    using space_type = std::remove_cvref_t<decltype(space)>;
    if constexpr (BlockTensorSpaceTraits<space_type>::has_block_coordinate)
    {
      sizes[key_axis++] = factor_size(space);
    }
  };
  for_each_boundary_space(codomain, append_size);
  for_each_boundary_space(domain, append_size);
  return sizes;
}

template <std::size_t KeyCoordinateCount, class CodomainType, class DomainType>
auto is_legal_block_key(symmetry::Symmetry const& symmetry, CodomainType const& codomain, DomainType const& domain,
                        BlockKey<KeyCoordinateCount> const& key) -> bool
{
  auto const sizes = boundary_factor_sizes<KeyCoordinateCount>(codomain, domain);
  for (std::size_t axis = 0; axis < KeyCoordinateCount; ++axis)
  {
    if (key.coordinate(axis) >= sizes[axis]) return false;
  }

  symmetry::QNum codomain_charge = symmetry::QNum::identity(symmetry);
  symmetry::QNum domain_charge = symmetry::QNum::identity(symmetry);
  std::size_t key_axis = 0;
  auto add_charge = [&](auto const& space, symmetry::QNum& charge) {
    using space_type = std::remove_cvref_t<decltype(space)>;
    std::size_t coordinate = 0;
    if constexpr (BlockTensorSpaceTraits<space_type>::has_block_coordinate)
    {
      coordinate = key.coordinate(key_axis++);
    }
    charge = charge + factor_qnum(space, coordinate);
  };
  for_each_boundary_space(codomain, [&](auto const& space) { add_charge(space, codomain_charge); });
  for_each_boundary_space(domain, [&](auto const& space) { add_charge(space, domain_charge); });
  return codomain_charge == domain_charge;
}

// Check once for the owner. A view inherits the category and symmetry of its source.
inline void validate_block_tensor_category(symmetry::Symmetry sym, symmetry::FusionStyle fusion,
                                           symmetry::BraidingStyle braiding)
{
  using symmetry::BraidingStyle;
  using symmetry::FusionStyle;
  if (!symmetry::admits(fusion, sym.fusion_style()))
  {
    auto const supplied = sym.fusion_style() == FusionStyle::generic ? "generic" : "multiplicity-free";
    auto const admitted = fusion == FusionStyle::unique ? "unique" : "unique or multiplicity-free";
    throw std::invalid_argument("symmetry '" + sym.to_string() + "' has " + supplied +
                                " fusion; this BlockTensor admits " + admitted + " fusion only");
  }
  if (!symmetry::admits(braiding, sym.braiding_style()))
  {
    auto const supplied = sym.braiding_style() == BraidingStyle::none        ? "no"
                          : sym.braiding_style() == BraidingStyle::fermionic ? "fermionic"
                                                                             : "general";
    auto const admitted = braiding == BraidingStyle::bosonic     ? "bosonic"
                          : braiding == BraidingStyle::fermionic ? "bosonic or fermionic"
                                                                 : "bosonic, fermionic or general";
    throw std::invalid_argument("symmetry '" + sym.to_string() + "' has " + supplied +
                                " braiding; this BlockTensor admits " + admitted + " braiding only");
  }
  if (!sym.has_trivial_associator())
    throw std::invalid_argument("symmetry '" + sym.to_string() +
                                "' has a non-trivial associator; this BlockTensor requires a trivial associator");
}

struct block_tensor_precision_access;

struct block_tensor_access
{
    /// \brief Allocate uninitialized blocks from an operation's canonical keys.
    /// \details `context` is empty, an allocation context, or the precision of a runtime-precision result.
    /// \pre The boundaries already agree with the symmetry and category. Keys are
    ///      legal, strictly ordered and, for complete storage, exhaustive.
    template <class Result, class... Context>
    static auto allocate_from_canonical_keys(symmetry::Symmetry symmetry, typename Result::codomain_type codomain,
                                             typename Result::domain_type domain,
                                             std::span<typename Result::key_type const> keys,
                                             Context&... context) -> Result
    {
      return Result(block_tensor_access{}, symmetry, std::move(codomain), std::move(domain), keys, context...);
    }
};

} // namespace detail

/// \brief Fixed-order tensor with a compile-time category and runtime symmetry.
/// \details Tensor order is determined by the codomain and domain with no
///          container-level cap. Boundaries contain `BlockSpace`, `IrregularSpace`,
///          `LocalSpace`, `QNumSpace`, and their explicit `Dual<S>` adaptors.
///          An irregular coordinate identifies a block by position, even when
///          other blocks have the same charge. Numerical operations retain their
///          storage and backend capability requirements.
/// \tparam T Numerical block element type.
/// \tparam CodomainType Ordered codomain value type.
/// \tparam DomainType Ordered domain value type.
/// \tparam Storage Block storage policy. Sparse policies accept an explicit
///                 key set; complete policies derive every legal key.
/// \tparam CategoryType Admitted fusion and braiding styles. Construction also requires a trivial associator.
template <typename T, class CodomainType, class DomainType, BlockTensorStorage Storage,
          class CategoryType = symmetry::BosonicAbelian>
  requires(detail::IsCodomain<CodomainType>::value && detail::IsDomain<DomainType>::value &&
           detail::PrototypeBoundary<CodomainType>::value && detail::PrototypeBoundary<DomainType>::value)
class BlockTensor {
  public:
    using element_type = T;
    using value_type = std::remove_cv_t<T>;
    using codomain_type = CodomainType;
    using domain_type = DomainType;
    using storage_policy = Storage;
    using category_type = CategoryType;
    static constexpr std::size_t static_order = codomain_type::size() + domain_type::size();
    static constexpr std::size_t static_key_coordinate_count =
        detail::BoundaryBlockShape<codomain_type>::key_coordinate_count +
        detail::BoundaryBlockShape<domain_type>::key_coordinate_count;
    static constexpr std::size_t static_dense_block_order =
        detail::BoundaryBlockShape<codomain_type>::dense_block_order +
        detail::BoundaryBlockShape<domain_type>::dense_block_order;
    static_assert(
        BlockTensorStorageFor<storage_policy, element_type, static_key_coordinate_count, static_dense_block_order>,
        "BlockTensor storage does not provide the required block bindings");

    using key_type = BlockKey<static_key_coordinate_count>;
    using storage_type = typename storage_policy::template storage_t<element_type, static_key_coordinate_count,
                                                                     static_dense_block_order>;
    using mutable_block_type = typename storage_type::mutable_block_type;
    using const_block_type = typename storage_type::const_block_type;
    using backend_selector_type = typename storage_policy::backend_selector_type;

    /// \brief Construct zero-initialized sparse blocks from an explicit stored-key list.
    /// \param symmetry Explicit tensor symmetry context.
    /// \param codomain Ordered codomain spaces.
    /// \param domain Ordered domain spaces.
    /// \param stored_keys Legal keys to allocate; order is canonicalized.
    BlockTensor(symmetry::Symmetry symmetry, codomain_type codomain, domain_type domain,
                std::vector<key_type> stored_keys)
      requires SparseBlockStorage<storage_policy>
        : symmetry_(symmetry), codomain_(std::move(codomain)), domain_(std::move(domain)),
          storage_(this->make_storage(std::move(stored_keys)))
    {}

    /// \brief Construct a sparse tensor in an explicit leaf allocation context.
    template <class Context>
    BlockTensor(symmetry::Symmetry symmetry, codomain_type codomain, domain_type domain,
                std::vector<key_type> stored_keys, Context& context)
      requires SparseBlockStorage<storage_policy> &&
                   std::constructible_from<
                       storage_type,
                       std::vector<detail::BlockSpec<static_key_coordinate_count, static_dense_block_order>> const&,
                       Context&, StorageInitialization>
        : symmetry_(symmetry), codomain_(std::move(codomain)), domain_(std::move(domain)),
          storage_(this->make_storage(std::move(stored_keys), context))
    {}

    /// \brief Construct a sparse tensor from an initializer list of stored keys.
    /// \param symmetry Explicit tensor symmetry context.
    /// \param codomain Ordered codomain spaces.
    /// \param domain Ordered domain spaces.
    /// \param stored_keys Legal keys to allocate; order is canonicalized.
    BlockTensor(symmetry::Symmetry symmetry, codomain_type codomain, domain_type domain,
                std::initializer_list<key_type> stored_keys)
      requires SparseBlockStorage<storage_policy>
        : BlockTensor(symmetry, std::move(codomain), std::move(domain), std::vector<key_type>(stored_keys))
    {}

    /// \brief Construct zero-initialized blocks for every symmetry-legal key.
    /// \param symmetry Explicit tensor symmetry context.
    /// \param codomain Ordered codomain spaces.
    /// \param domain Ordered domain spaces.
    BlockTensor(symmetry::Symmetry symmetry, codomain_type codomain, domain_type domain)
      requires CompleteBlockStorage<storage_policy>
        : symmetry_(symmetry), codomain_(std::move(codomain)), domain_(std::move(domain)),
          storage_(this->make_complete_storage())
    {}

    /// \brief Construct a complete tensor in an explicit leaf allocation context.
    template <class Context>
    BlockTensor(symmetry::Symmetry symmetry, codomain_type codomain, domain_type domain, Context& context)
      requires CompleteBlockStorage<storage_policy> &&
                   std::constructible_from<
                       storage_type,
                       std::vector<detail::BlockSpec<static_key_coordinate_count, static_dense_block_order>> const&,
                       Context&, StorageInitialization>
        : symmetry_(symmetry), codomain_(std::move(codomain)), domain_(std::move(domain)),
          storage_(this->make_complete_storage(context))
    {}

    /// \brief Allocate uninitialized sparse blocks from an explicit stored-key list.
    /// \param symmetry Explicit tensor symmetry context.
    /// \param codomain Ordered codomain spaces.
    /// \param domain Ordered domain spaces.
    /// \param stored_keys Legal keys to allocate; order is canonicalized.
    BlockTensor(uninitialized_t, symmetry::Symmetry symmetry, codomain_type codomain, domain_type domain,
                std::vector<key_type> stored_keys)
      requires SparseBlockStorage<storage_policy>
        : symmetry_(symmetry), codomain_(std::move(codomain)), domain_(std::move(domain)),
          storage_(this->make_storage(std::move(stored_keys), StorageInitialization::Uninitialized))
    {}

    /// \brief Allocate uninitialized sparse blocks in an explicit leaf allocation context.
    template <class Context>
    BlockTensor(uninitialized_t, symmetry::Symmetry symmetry, codomain_type codomain, domain_type domain,
                std::vector<key_type> stored_keys, Context& context)
      requires SparseBlockStorage<storage_policy> &&
                   std::constructible_from<
                       storage_type,
                       std::vector<detail::BlockSpec<static_key_coordinate_count, static_dense_block_order>> const&,
                       Context&, StorageInitialization>
        : symmetry_(symmetry), codomain_(std::move(codomain)), domain_(std::move(domain)),
          storage_(this->make_storage(std::move(stored_keys), context, StorageInitialization::Uninitialized))
    {}

    /// \brief Allocate uninitialized sparse blocks from an initializer list of stored keys.
    /// \param symmetry Explicit tensor symmetry context.
    /// \param codomain Ordered codomain spaces.
    /// \param domain Ordered domain spaces.
    /// \param stored_keys Legal keys to allocate; order is canonicalized.
    BlockTensor(uninitialized_t, symmetry::Symmetry symmetry, codomain_type codomain, domain_type domain,
                std::initializer_list<key_type> stored_keys)
      requires SparseBlockStorage<storage_policy>
        : BlockTensor(uninitialized, symmetry, std::move(codomain), std::move(domain),
                      std::vector<key_type>(stored_keys))
    {}

    /// \brief Allocate every symmetry-legal block without numerical initialization.
    /// \param symmetry Explicit tensor symmetry context.
    /// \param codomain Ordered codomain spaces.
    /// \param domain Ordered domain spaces.
    BlockTensor(uninitialized_t, symmetry::Symmetry symmetry, codomain_type codomain, domain_type domain)
      requires CompleteBlockStorage<storage_policy>
        : symmetry_(symmetry), codomain_(std::move(codomain)), domain_(std::move(domain)),
          storage_(this->make_complete_storage(StorageInitialization::Uninitialized))
    {}

    /// \brief Allocate uninitialized complete blocks in an explicit leaf allocation context.
    template <class Context>
    BlockTensor(uninitialized_t, symmetry::Symmetry symmetry, codomain_type codomain, domain_type domain,
                Context& context)
      requires CompleteBlockStorage<storage_policy> &&
                   std::constructible_from<
                       storage_type,
                       std::vector<detail::BlockSpec<static_key_coordinate_count, static_dense_block_order>> const&,
                       Context&, StorageInitialization>
        : symmetry_(symmetry), codomain_(std::move(codomain)), domain_(std::move(domain)),
          storage_(this->make_complete_storage(context, StorageInitialization::Uninitialized))
    {}

    /// \brief Construct zero blocks at an explicit working precision.
    /// \details Fixed scalars require native precision. Every element of runtime scalars keeps this precision.
    BlockTensor(symmetry::Symmetry symmetry, codomain_type codomain, domain_type domain,
                std::vector<key_type> stored_keys, Precision p)
      requires SparseBlockStorage<storage_policy> &&
                   std::same_as<typename storage_policy::leaf_storage_policy, HostStorage>
        : symmetry_(symmetry), codomain_(std::move(codomain)), domain_(std::move(domain)),
          storage_(this->make_storage(std::move(stored_keys), StorageInitialization::Zero, p))
    {
      if constexpr (has_runtime_precision_v<value_type>) precision_.default_precision(p);
    }

    BlockTensor(symmetry::Symmetry symmetry, codomain_type codomain, domain_type domain,
                std::initializer_list<key_type> stored_keys, Precision p)
      requires SparseBlockStorage<storage_policy> &&
               std::same_as<typename storage_policy::leaf_storage_policy, HostStorage>
        : BlockTensor(symmetry, std::move(codomain), std::move(domain), std::vector<key_type>(stored_keys), p)
    {}

    /// \brief Construct zero blocks at an explicit working precision.
    /// \details Fixed scalars require native precision. Every element of runtime scalars keeps this precision.
    BlockTensor(symmetry::Symmetry symmetry, codomain_type codomain, domain_type domain, Precision p)
      requires CompleteBlockStorage<storage_policy> &&
                   std::same_as<typename storage_policy::leaf_storage_policy, HostStorage>
        : symmetry_(symmetry), codomain_(std::move(codomain)), domain_(std::move(domain)),
          storage_(this->make_complete_storage(StorageInitialization::Zero, p))
    {
      if constexpr (has_runtime_precision_v<value_type>) precision_.default_precision(p);
    }

    /// \brief Allocate unset blocks at an explicit working precision.
    /// \details Fixed scalars require native precision. Every element of runtime scalars keeps this precision.
    BlockTensor(uninitialized_t, symmetry::Symmetry symmetry, codomain_type codomain, domain_type domain,
                std::vector<key_type> stored_keys, Precision p)
      requires SparseBlockStorage<storage_policy> &&
                   std::same_as<typename storage_policy::leaf_storage_policy, HostStorage>
        : symmetry_(symmetry), codomain_(std::move(codomain)), domain_(std::move(domain)),
          storage_(this->make_storage(std::move(stored_keys), StorageInitialization::Uninitialized, p))
    {
      if constexpr (has_runtime_precision_v<value_type>) precision_.default_precision(p);
    }

    BlockTensor(uninitialized_t, symmetry::Symmetry symmetry, codomain_type codomain, domain_type domain,
                std::initializer_list<key_type> stored_keys, Precision p)
      requires SparseBlockStorage<storage_policy> &&
               std::same_as<typename storage_policy::leaf_storage_policy, HostStorage>
        : BlockTensor(uninitialized, symmetry, std::move(codomain), std::move(domain),
                      std::vector<key_type>(stored_keys), p)
    {}

    /// \brief Allocate unset blocks at an explicit working precision.
    /// \details Fixed scalars require native precision. Every element of runtime scalars keeps this precision.
    BlockTensor(uninitialized_t, symmetry::Symmetry symmetry, codomain_type codomain, domain_type domain, Precision p)
      requires CompleteBlockStorage<storage_policy> &&
                   std::same_as<typename storage_policy::leaf_storage_policy, HostStorage>
        : symmetry_(symmetry), codomain_(std::move(codomain)), domain_(std::move(domain)),
          storage_(this->make_complete_storage(StorageInitialization::Uninitialized, p))
    {
      if constexpr (has_runtime_precision_v<value_type>) precision_.default_precision(p);
    }

    /// \brief Precision of every stored element, and the default of block operations.
    /// \details There is no setter: an operation gives its result the operation precision, and
    ///          a tensor is converted by building another one.
    [[nodiscard]] Precision default_precision() const
      requires has_runtime_precision_v<value_type>
    {
      return precision_.default_precision();
    }

    [[nodiscard]] std::optional<Precision> default_precision_if_set() const noexcept
      requires has_runtime_precision_v<value_type>
    {
      return precision_.default_precision_if_set();
    }

    /// \brief Bind descriptor views to this owner's live default.
    [[nodiscard]] auto precision_source() const noexcept -> detail::precision_source<value_type>
    {
      if constexpr (has_runtime_precision_v<value_type>)
        return detail::precision_source<value_type>{precision_};
      else
        return {};
    }

    /// \brief Return the explicit symmetry context.
    auto symmetry() const -> symmetry::Symmetry { return symmetry_; }

    /// \brief Return the ordered codomain value.
    auto codomain() const -> codomain_type const& { return codomain_; }

    /// \brief Return the ordered domain value.
    auto domain() const -> domain_type const& { return domain_; }

    /// \brief Return the compile-time tensor order.
    static constexpr auto order() noexcept -> std::size_t { return static_order; }

    /// \brief Return the number of coordinates stored in each block key.
    static constexpr auto key_coordinate_count() noexcept -> std::size_t { return static_key_coordinate_count; }

    /// \brief Return the dense mdspan order of each numerical block.
    static constexpr auto dense_block_order() noexcept -> std::size_t { return static_dense_block_order; }

    /// \brief Return the number of stored blocks.
    auto stored_block_count() const noexcept -> std::size_t { return storage_.size(); }

    /// \brief Return the number of symmetry-legal blocks.
    auto legal_block_count() const -> std::size_t
    {
      std::size_t count = 0;
      this->for_each_possible_key([&](key_type const& key) {
        if (this->is_legal(key)) ++count;
      });
      return count;
    }

    /// \brief Enumerate every symmetry-legal block key in canonical order.
    /// \details This scans the full Cartesian product of key-bearing boundary
    ///          factors and filters it through the selection rule. It is
    ///          intended for structural planning and explicit sparse
    ///          materialization, not repeated hot-path queries.
    auto legal_block_keys() const -> std::vector<key_type>
    {
      std::vector<key_type> result;
      this->for_each_possible_key([&](key_type const& key) {
        if (this->is_legal(key)) result.push_back(key);
      });
      return result;
    }

    /// \brief Return whether this value currently stores every legal block.
    /// \note This observation does not change the storage policy's compile-time
    ///       completeness guarantee.
    auto has_all_legal_blocks() const -> bool { return this->stored_block_count() == this->legal_block_count(); }

    /// \brief Return whether a key is in range and satisfies charge conservation.
    auto is_legal(key_type const& key) const -> bool
    {
      return detail::is_legal_block_key(symmetry_, codomain_, domain_, key);
    }

    /// \brief Return whether a key has an allocated numerical block.
    auto contains(key_type const& key) const -> bool { return this->ordinal(key).has_value(); }

    /// \brief Find a writable block without changing tensor structure.
    auto find_block(key_type const& key) -> std::optional<mutable_block_type>
    {
      auto const found = this->ordinal(key);
      if (!found) return std::nullopt;
      return this->block_by_ordinal(*found);
    }

    /// \brief Find a read-only block without changing tensor structure.
    auto find_block(key_type const& key) const -> std::optional<const_block_type>
    {
      auto const found = this->ordinal(key);
      if (!found) return std::nullopt;
      return this->block_by_ordinal(*found);
    }

    /// \brief Return a writable stored block.
    /// \throws std::out_of_range If the key is not stored.
    auto block(key_type const& key) -> mutable_block_type
    {
      auto const found = this->find_block(key);
      if (!found) throw std::out_of_range("BlockTensor block key is not stored");
      return *found;
    }

    /// \brief Return a read-only stored block.
    /// \throws std::out_of_range If the key is not stored.
    auto block(key_type const& key) const -> const_block_type
    {
      auto const found = this->find_block(key);
      if (!found) throw std::out_of_range("BlockTensor block key is not stored");
      return *found;
    }

    /// \brief Return a writable block TensorView by stable canonical ordinal.
    /// \param ordinal Position in `stored_keys()`.
    /// \return TensorView whose mdspec is selected by storage.
    /// \throws std::out_of_range If \p ordinal is not a stored-block position.
    auto block_by_ordinal(std::size_t ordinal) -> mutable_block_type
    {
      if (ordinal >= storage_.size()) throw std::out_of_range("BlockTensor block ordinal is out of range");
      auto const& key = storage_.keys()[ordinal];
      return this->bind_block_precision(storage_.block(ordinal, this->block_extents(key)));
    }

    /// \brief Return a read-only block TensorView by stable canonical ordinal.
    /// \param ordinal Position in `stored_keys()`.
    /// \return TensorView whose mdspec is selected by storage.
    /// \throws std::out_of_range If \p ordinal is not a stored-block position.
    auto block_by_ordinal(std::size_t ordinal) const -> const_block_type
    {
      if (ordinal >= storage_.size()) throw std::out_of_range("BlockTensor block ordinal is out of range");
      auto const& key = storage_.keys()[ordinal];
      return this->bind_block_precision(storage_.block(ordinal, this->block_extents(key)));
    }

    /// \brief Return the compressed writable diagonal values for one stored key.
    /// \details Packed diagonal storage returns a span on the host and a deferred
    ///          rank-one tensor view on CUDA. Both borrow the stored block.
    /// \throws std::out_of_range If the key is not stored.
    decltype(auto) diagonal_values(key_type const& key)
      requires requires(storage_type& storage) { storage.diagonal_values(std::size_t{}); }
    {
      auto const found = this->ordinal(key);
      if (!found) throw std::out_of_range("BlockTensor block key is not stored");
      return storage_.diagonal_values(*found);
    }

    /// \brief Return the compressed read-only diagonal values for one stored key.
    /// \details Packed diagonal storage returns a span on the host and a deferred
    ///          rank-one tensor view on CUDA. Both borrow the stored block.
    /// \throws std::out_of_range If the key is not stored.
    decltype(auto) diagonal_values(key_type const& key) const
      requires requires(storage_type const& storage) { storage.diagonal_values(std::size_t{}); }
    {
      auto const found = this->ordinal(key);
      if (!found) throw std::out_of_range("BlockTensor block key is not stored");
      return storage_.diagonal_values(*found);
    }

    /// \brief Return compressed writable diagonal values by stable block ordinal.
    /// \throws std::out_of_range If \p ordinal is not a stored-block position.
    decltype(auto) diagonal_values_by_ordinal(std::size_t ordinal)
      requires requires(storage_type& storage) { storage.diagonal_values(std::size_t{}); }
    {
      if (ordinal >= storage_.size()) throw std::out_of_range("BlockTensor block ordinal is out of range");
      return storage_.diagonal_values(ordinal);
    }

    /// \brief Return compressed read-only diagonal values by stable block ordinal.
    /// \throws std::out_of_range If \p ordinal is not a stored-block position.
    decltype(auto) diagonal_values_by_ordinal(std::size_t ordinal) const
      requires requires(storage_type const& storage) { storage.diagonal_values(std::size_t{}); }
    {
      if (ordinal >= storage_.size()) throw std::out_of_range("BlockTensor block ordinal is out of range");
      return storage_.diagonal_values(ordinal);
    }

    /// \brief Return the independently scheduled value for one stored key.
    /// \details The returned `Async<Tensor>` owns the block's dependency
    ///          timeline. Submitted work must retain a read or write buffer.
    /// \param key Stored logical block key.
    /// \return Mutable async dense-block value.
    /// \throws std::out_of_range If the key is not stored.
    decltype(auto) async_block(key_type const& key)
      requires AsyncLocalBlockStorageFor<storage_policy, element_type, static_key_coordinate_count,
                                         static_dense_block_order>
    {
      auto const found = this->ordinal(key);
      if (!found) throw std::out_of_range("BlockTensor block key is not stored");
      return storage_.async_block(*found);
    }

    /// \brief Return the independently scheduled value for one stored key.
    /// \param key Stored logical block key.
    /// \return Read-only async dense-block value.
    /// \throws std::out_of_range If the key is not stored.
    decltype(auto) async_block(key_type const& key) const
      requires AsyncLocalBlockStorageFor<storage_policy, element_type, static_key_coordinate_count,
                                         static_dense_block_order>
    {
      auto const found = this->ordinal(key);
      if (!found) throw std::out_of_range("BlockTensor block key is not stored");
      return storage_.async_block(*found);
    }

    /// \brief Return one independently scheduled value by stable canonical ordinal.
    /// \param ordinal Position in `stored_keys()`.
    /// \return Mutable async dense-block value.
    /// \throws std::out_of_range If \p ordinal is not a stored-block position.
    decltype(auto) async_block_by_ordinal(std::size_t ordinal)
      requires AsyncLocalBlockStorageFor<storage_policy, element_type, static_key_coordinate_count,
                                         static_dense_block_order>
    {
      if (ordinal >= storage_.size()) throw std::out_of_range("BlockTensor block ordinal is out of range");
      return storage_.async_block(ordinal);
    }

    /// \brief Return one independently scheduled value by stable canonical ordinal.
    /// \param ordinal Position in `stored_keys()`.
    /// \return Read-only async dense-block value.
    /// \throws std::out_of_range If \p ordinal is not a stored-block position.
    decltype(auto) async_block_by_ordinal(std::size_t ordinal) const
      requires AsyncLocalBlockStorageFor<storage_policy, element_type, static_key_coordinate_count,
                                         static_dense_block_order>
    {
      if (ordinal >= storage_.size()) throw std::out_of_range("BlockTensor block ordinal is out of range");
      return storage_.async_block(ordinal);
    }

    /// \brief Return stored keys in canonical lexicographic order.
    auto stored_keys() const noexcept -> std::span<key_type const> { return storage_.keys(); }

    /// \brief Return the default dense-leaf backend selector for this storage.
    static constexpr auto backend_selector() noexcept -> backend_selector_type
    {
      return storage_policy::backend_selector();
    }

    /// \brief Return the concrete storage value.
    auto storage() noexcept -> storage_type& { return storage_; }

    /// \brief Return the concrete storage value.
    auto storage() const noexcept -> storage_type const& { return storage_; }

    /// \brief Return the leaf context used for compatible result allocations.
    decltype(auto) allocation_context() const noexcept
      requires requires(storage_type const& storage) { storage.allocation_context(); }
    {
      return storage_.allocation_context();
    }

    /// \brief Allocate a tensor with identical validated structure.
    /// \details This operation is available when the storage implementation can
    ///          reproduce its block placement without rebuilding it from the
    ///          tensor boundaries. Stored numerical values are initialized to zero.
    /// \return Independent tensor with the same symmetry, boundaries, keys, and placement.
    [[nodiscard]] auto allocate_like() const -> BlockTensor
      requires requires(storage_type const& storage) {
        { storage.allocate_like(StorageInitialization::Zero) } -> std::same_as<storage_type>;
      }
    {
      return BlockTensor(symmetry_, codomain_, domain_, this->allocate_storage_like(StorageInitialization::Zero),
                         precision_, ValidatedStorageTag{});
    }

    /// \brief Allocate uninitialized blocks with identical validated structure.
    /// \details Each numerical element must be written before it is read. Alignment
    ///          padding remains zero, and the source tensor is unchanged.
    [[nodiscard]] auto allocate_like(uninitialized_t) const -> BlockTensor
      requires requires(storage_type const& storage) {
        { storage.allocate_like(StorageInitialization::Uninitialized) } -> std::same_as<storage_type>;
      }
    {
      return BlockTensor(symmetry_, codomain_, domain_,
                         this->allocate_storage_like(StorageInitialization::Uninitialized), precision_,
                         ValidatedStorageTag{});
    }

  private:
    friend struct detail::block_tensor_access;

    template <class... Context>
    BlockTensor(detail::block_tensor_access, symmetry::Symmetry symmetry, codomain_type codomain, domain_type domain,
                std::span<key_type const> keys, Context&... context)
        : symmetry_(symmetry), codomain_(std::move(codomain)), domain_(std::move(domain)),
          storage_(this->make_block_specs(keys), context..., StorageInitialization::Uninitialized)
    {}

    BlockTensor(detail::block_tensor_access, symmetry::Symmetry symmetry, codomain_type codomain, domain_type domain,
                std::span<key_type const> keys, Precision p)
      requires has_runtime_precision_v<value_type>
        : symmetry_(symmetry), codomain_(std::move(codomain)), domain_(std::move(domain)),
          storage_(this->make_block_specs(keys), StorageInitialization::Uninitialized, p)
    {
      precision_.default_precision(p);
    }

    struct ValidatedStorageTag
    {};

    BlockTensor(symmetry::Symmetry symmetry, codomain_type codomain, domain_type domain, storage_type storage,
                detail::precision_default<value_type> precision, ValidatedStorageTag)
        : symmetry_(symmetry), codomain_(std::move(codomain)), domain_(std::move(domain)), precision_(precision),
          storage_(std::move(storage))
    {}

    template <class Block> auto bind_block_precision(Block block) const -> Block
    {
      if constexpr (has_runtime_precision_v<value_type>)
        return Block{mdspec_of(block), mdspec_of(std::as_const(block)), this->precision_source()};
      else
        return block;
    }

    auto allocate_storage_like(StorageInitialization initialization) const -> storage_type
    {
      if constexpr (has_runtime_precision_v<value_type>)
        if (auto p = this->default_precision_if_set()) return storage_.allocate_like(initialization, *p);
      return storage_.allocate_like(initialization);
    }

    using block_spec = detail::BlockSpec<static_key_coordinate_count, static_dense_block_order>;

    auto make_storage(std::vector<key_type> stored_keys, StorageInitialization initialization,
                      Precision p) -> storage_type
    {
      require_precision<value_type>(p);
      return storage_type(this->make_sparse_specs(std::move(stored_keys)), initialization, p);
    }

    auto make_complete_storage(StorageInitialization initialization, Precision p) -> storage_type
    {
      require_precision<value_type>(p);
      return storage_type(this->make_complete_specs(), initialization, p);
    }

    auto make_storage(std::vector<key_type> stored_keys,
                      StorageInitialization initialization = StorageInitialization::Zero) -> storage_type
    {
      return storage_type(this->make_sparse_specs(std::move(stored_keys)), initialization);
    }

    template <class Context>
    auto make_storage(std::vector<key_type> stored_keys, Context& context,
                      StorageInitialization initialization = StorageInitialization::Zero) -> storage_type
    {
      return storage_type(this->make_sparse_specs(std::move(stored_keys)), context, initialization);
    }

    auto make_complete_storage(StorageInitialization initialization = StorageInitialization::Zero) -> storage_type
    {
      return storage_type(this->make_complete_specs(), initialization);
    }

    template <class Context>
    auto make_complete_storage(Context& context,
                               StorageInitialization initialization = StorageInitialization::Zero) -> storage_type
    {
      return storage_type(this->make_complete_specs(), context, initialization);
    }

    auto make_sparse_specs(std::vector<key_type> keys) const -> std::vector<block_spec>
    {
      this->validate_boundaries();
      std::ranges::sort(keys);
      if (std::ranges::adjacent_find(keys) != keys.end())
        throw std::invalid_argument("BlockTensor stored keys must be unique");
      for (auto const& key : keys)
        if (!this->is_legal(key)) throw std::invalid_argument("BlockTensor stored key is not symmetry-legal");
      return this->make_block_specs(keys);
    }

    auto make_complete_specs() const -> std::vector<block_spec>
    {
      this->validate_boundaries();
      // Cartesian enumeration already emits each legal key once in lexicographic order.
      return this->make_block_specs(this->legal_block_keys());
    }

    auto make_block_specs(std::span<key_type const> keys) const -> std::vector<block_spec>
    {
      std::vector<block_spec> specs;
      specs.reserve(keys.size());
      for (auto const& key : keys)
      {
        auto const extents = this->block_extents(key);
        for (auto extent : extents)
          if (!std::in_range<index_type>(extent))
            throw std::length_error("BlockTensor block extent does not fit index_type");
        specs.push_back({key, extents});
      }
      return specs;
    }

    void validate_boundaries() const
    {
      if (!symmetry_.valid()) throw std::invalid_argument("BlockTensor requires a valid symmetry");
      auto validate = [&](auto const& space) {
        if (space.symmetry() != symmetry_)
        {
          throw std::invalid_argument("BlockTensor boundary space has the wrong symmetry");
        }
      };
      detail::for_each_boundary_space(codomain_, validate);
      detail::for_each_boundary_space(domain_, validate);
      detail::validate_block_tensor_category(symmetry_, category_type::fusion, category_type::braiding);
    }

    auto factor_sizes() const -> std::array<std::size_t, static_key_coordinate_count>
    {
      return detail::boundary_factor_sizes<static_key_coordinate_count>(codomain_, domain_);
    }

    auto block_extents(key_type const& key) const -> std::array<std::size_t, static_dense_block_order>
    {
      std::array<std::size_t, static_dense_block_order> extents{};
      std::size_t key_axis = 0;
      std::size_t dense_axis = 0;
      auto append_extent = [&](auto const& space) {
        using space_type = std::remove_cvref_t<decltype(space)>;
        std::size_t coordinate = 0;
        if constexpr (BlockTensorSpaceTraits<space_type>::has_block_coordinate)
        {
          coordinate = key.coordinate(key_axis++);
        }
        if constexpr (BlockTensorSpaceTraits<space_type>::has_dense_axis)
        {
          extents[dense_axis++] = detail::factor_extent(space, coordinate);
        }
      };
      detail::for_each_boundary_space(codomain_, append_extent);
      detail::for_each_boundary_space(domain_, append_extent);
      return extents;
    }

    template <class Function> void for_each_possible_key(Function&& function) const
    {
      auto const sizes = this->factor_sizes();
      if (std::ranges::find(sizes, std::size_t{0}) != sizes.end()) return;

      if constexpr (static_key_coordinate_count == 0)
      {
        function(key_type{});
      }
      else
      {
        std::array<std::size_t, static_key_coordinate_count> coordinates{};
        while (true)
        {
          function(key_type{coordinates});
          std::size_t axis = static_key_coordinate_count;
          while (axis > 0)
          {
            --axis;
            if (++coordinates[axis] < sizes[axis]) break;
            coordinates[axis] = 0;
          }
          if (axis == 0 && coordinates[0] == 0) return;
        }
      }
    }

    auto ordinal(key_type const& key) const -> std::optional<std::size_t>
    {
      auto const keys = storage_.keys();
      auto const found = std::ranges::lower_bound(keys, key);
      if (found == keys.end() || *found != key) return std::nullopt;
      return static_cast<std::size_t>(found - keys.begin());
    }

    symmetry::Symmetry symmetry_;
    codomain_type codomain_;
    domain_type domain_;
    [[no_unique_address]] detail::precision_default<value_type> precision_;
    friend struct detail::block_tensor_precision_access;
    storage_type storage_;
};

/// \brief Copy logical blocks at precision p, preserving their keys, spaces and storage policy.
/// \details The scalar type defaults to the input type. A narrower source requires `assume_exact`.
///          Asynchronous storage schedules one conversion per stored block.
///          CUDA storage keeps the allocation context and any diagonal compression.
template <class S = void, BlockTensorView Input>
  requires detail::BlockPrecisionConversion<std::conditional_t<std::is_void_v<S>, block_tensor_value_t<Input>, S>,
                                            Input>
[[nodiscard]] auto at_precision(Input const& input, Precision p)
{
  using Value = std::conditional_t<std::is_void_v<S>, block_tensor_value_t<Input>, S>;
  using Result = BlockTensor<Value, block_tensor_codomain_t<Input>, block_tensor_domain_t<Input>,
                             typename block_tensor_type_t<Input>::storage_policy, block_tensor_category_t<Input>>;
  require_precision<Value>(p);
  detail::require_block_precision(input, p);
  auto allocate = [&](auto&... context) {
    return detail::block_tensor_access::allocate_from_canonical_keys<Result>(
        input.symmetry(), input.codomain(), input.domain(), input.stored_keys(), context...);
  };
#if UNI20_BACKEND_CUDA
  if constexpr (detail::CudaBlockPrecisionConversion<Value, Input>)
  {
    auto result = allocate(input.allocation_context());
    detail::convert_cuda_blocks(result, detail::unmarked_block_source(input));
    return result;
  }
  else
#endif
  {
    auto result = [&] {
      if constexpr (has_runtime_precision_v<Value>)
        return allocate(p);
      else
        return allocate();
    }();
    for (std::size_t i = 0; i < input.stored_block_count(); ++i)
    {
      if constexpr (AsyncBlockTensorView<Input>)
      {
        auto convert = [p](auto& output, auto const& source) {
          detail::copy_at_precision<Value>(output.backend_selector(), mdspec_of(output), source, p);
        };
        auto task = detail::co_write_block(convert, p, result.async_block_by_ordinal(i).write(),
                                           input.async_block_by_ordinal(i).read());
        task.debug_name("at_precision");
        async::schedule(std::move(task));
      }
      else
      {
        auto output = result.block_by_ordinal(i);
        detail::copy_at_precision<Value>(output.backend_selector(), mdspec_of(output), input.block_by_ordinal(i), p);
      }
    }
    return result;
  }
}

/// \brief Copy a block tensor at the native precision of the result scalar.
template <detail::FixedFloating S, BlockTensorView Input>
  requires detail::BlockPrecisionConversion<S, Input>
[[nodiscard]] auto at_precision(Input const& input)
{
  return at_precision<S>(input, native_precision<S>());
}

} // namespace uni20
