/**
 * \file block_tensor_mapped_view.hpp
 * \ingroup symmetry
 * \brief Defines shared zero-copy BlockTensor axis-mapping machinery.
 */

#pragma once

#include <uni20/mdspan/conjugate_accessor.hpp>
#include <uni20/mdspan/permute.hpp>
#include <uni20/symmetry/block_tensor.hpp>

#include <algorithm>
#include <array>
#include <concepts>
#include <cstddef>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace uni20::detail
{

template <std::size_t Offset, class Tuple, std::size_t... I>
auto tuple_slice_impl(Tuple const& tuple, std::index_sequence<I...>)
{
  return std::tuple{std::get<Offset + I>(tuple)...};
}

template <std::size_t Offset, std::size_t Count, class Tuple> auto tuple_slice(Tuple const& tuple)
{
  return tuple_slice_impl<Offset>(tuple, std::make_index_sequence<Count>{});
}

template <class Tuple> auto codomain_from_tuple(Tuple&& tuple)
{
  return std::apply([](auto&&... spaces) { return Codomain{std::forward<decltype(spaces)>(spaces)...}; },
                    std::forward<Tuple>(tuple));
}

template <class Tuple> auto domain_from_tuple(Tuple&& tuple)
{
  return std::apply([](auto&&... spaces) { return Domain{std::forward<decltype(spaces)>(spaces)...}; },
                    std::forward<Tuple>(tuple));
}

template <class Tensor, std::size_t Axis,
          bool CodomainAxis = Axis<std::remove_cvref_t<Tensor>::codomain_type::size()> struct TensorAxisSpace;

template <class Tensor, std::size_t Axis> struct TensorAxisSpace<Tensor, Axis, true>
{
    using tensor_type = std::remove_cvref_t<Tensor>;
    using type = typename tensor_type::codomain_type::template space_type<Axis>;
};

template <class Tensor, std::size_t Axis> struct TensorAxisSpace<Tensor, Axis, false>
{
    using tensor_type = std::remove_cvref_t<Tensor>;
    static constexpr std::size_t domain_axis = Axis - tensor_type::codomain_type::size();
    using type = typename tensor_type::domain_type::template space_type<domain_axis>;
};

template <class Tensor, std::size_t Axis> using tensor_axis_space_t = typename TensorAxisSpace<Tensor, Axis>::type;

template <class Tensor, std::size_t... Axis> consteval auto key_axis_flags_impl(std::index_sequence<Axis...>)
{
  return std::array<bool, sizeof...(Axis)>{
      BlockTensorSpaceTraits<tensor_axis_space_t<Tensor, Axis>>::has_block_coordinate...};
}

template <class Tensor> consteval auto key_axis_flags()
{
  return key_axis_flags_impl<Tensor>(std::make_index_sequence<std::remove_cvref_t<Tensor>::order()>{});
}

template <class Tensor, std::size_t... Axis> consteval auto dense_axis_flags_impl(std::index_sequence<Axis...>)
{
  return std::array<bool, sizeof...(Axis)>{
      BlockTensorSpaceTraits<tensor_axis_space_t<Tensor, Axis>>::has_dense_axis...};
}

template <class Tensor> consteval auto dense_axis_flags()
{
  return dense_axis_flags_impl<Tensor>(std::make_index_sequence<std::remove_cvref_t<Tensor>::order()>{});
}

template <class Tensor, auto FactorPermutation, bool DenseAxes> consteval auto make_filtered_axis_permutation()
{
  using tensor_type = std::remove_cvref_t<Tensor>;
  constexpr std::size_t order = tensor_type::order();
  constexpr std::size_t filtered_count =
      DenseAxes ? tensor_type::dense_block_order() : tensor_type::key_coordinate_count();
  static_assert(std::tuple_size_v<decltype(FactorPermutation)> == order);
  static_assert(is_valid_axis_permutation(FactorPermutation));

  constexpr auto flags = [] {
    if constexpr (DenseAxes)
      return dense_axis_flags<tensor_type>();
    else
      return key_axis_flags<tensor_type>();
  }();

  std::array<std::size_t, order> source_filtered_axis{};
  std::size_t source_count = 0;
  for (std::size_t axis = 0; axis < order; ++axis)
  {
    if (flags[axis]) source_filtered_axis[axis] = source_count++;
  }

  std::array<std::size_t, filtered_count> permutation{};
  std::size_t output = 0;
  for (std::size_t factor = 0; factor < order; ++factor)
  {
    std::size_t const source_factor = FactorPermutation[factor];
    if (flags[source_factor]) permutation[output++] = source_filtered_axis[source_factor];
  }
  if (output != filtered_count) throw "invalid filtered BlockTensor axis permutation";
  return permutation;
}

template <std::size_t CoordinateCount>
auto permute_key(BlockKey<CoordinateCount> const& source, std::array<std::size_t, CoordinateCount> const& permutation)
    -> BlockKey<CoordinateCount>
{
  std::array<std::size_t, CoordinateCount> coordinates{};
  for (std::size_t axis = 0; axis < CoordinateCount; ++axis)
  {
    coordinates[axis] = source.coordinate(permutation[axis]);
  }
  return BlockKey<CoordinateCount>{coordinates};
}

template <auto Permutation, class Span> auto permute_block_spec(Span span)
{
  if constexpr (reads_stored_digits<typename Span::accessor_type>)
  {
    auto permuted = permute_block_spec<Permutation>(without_stored_digits(span));
    using A = unary_transform_accessor<stored_digits, decltype(permuted)>;
    return with_operand_accessor(permuted, A(stored_digits{}, permuted));
  }
  else if constexpr (PermutableMdspec<Span>)
    return permute_mdspec<Permutation>(std::move(span));
  else if constexpr (mdspan_needs_conjugation_v<Span>)
    return uni20::conj(permute_block_spec<Permutation>(uni20::conj(span)));
  else
  {
    // A generalized diagonal retains its component span under every axis permutation.
    auto extents = [&]<std::size_t... I>(std::index_sequence<I...>) {
      using Shape = uni20::extents<typename Span::index_type, Span::static_extent(Permutation[I])...>;
      return Shape{span.extent(Permutation[I])...};
    }(std::make_index_sequence<Span::rank()>{});
    if constexpr (MdspanLike<Span>)
      return make_diagonal_mdspan(extents, diagonal_components(span));
    else
      return make_diagonal_mdspec(extents, diagonal_components(span));
  }
}

template <auto Permutation, TensorView Block>
  requires(Permutation.size() == tensor_mdspec_t<Block>::rank())
auto permute_block(Block block)
{
  if constexpr (Permutation.size() == 0)
    return block;
  else
  {
    auto mutable_mdspec = permute_block_spec<Permutation>(mdspec_of(block));
    auto const_mdspec = permute_block_spec<Permutation>(mdspec_of(std::as_const(block)));
    using selector_type = std::remove_cvref_t<decltype(block.backend_selector())>;
    return MdspecTensorView<decltype(mutable_mdspec), decltype(const_mdspec), tensor_storage_policy_t<Block>,
                            selector_type>{std::move(mutable_mdspec), std::move(const_mdspec),
                                           durable_precision_source(block), block.backend_selector()};
  }
}

template <TensorView Block> auto make_read_only_block_view(Block const& block)
{
  auto const_mdspec = mdspec_of(block);
  using mdspec_type = std::remove_cvref_t<decltype(const_mdspec)>;
  using storage_policy = tensor_storage_policy_t<Block>;
  using selector_type = std::remove_cvref_t<decltype(block.backend_selector())>;
  return MdspecTensorView<mdspec_type, mdspec_type, storage_policy, selector_type>{
      const_mdspec, const_mdspec, durable_precision_source(block), block.backend_selector()};
}

template <class SourceTensor, class = void> class BlockTensorAllocationContextBinding {
  public:
    explicit BlockTensorAllocationContextBinding(SourceTensor&) noexcept {}
};

template <class SourceTensor>
class BlockTensorAllocationContextBinding<
    SourceTensor, std::void_t<decltype(std::declval<SourceTensor const&>().allocation_context())>> {
  public:
    using context_type = std::remove_reference_t<decltype(std::declval<SourceTensor const&>().allocation_context())>;

    explicit BlockTensorAllocationContextBinding(SourceTensor& source) noexcept
        : context_(std::addressof(source.allocation_context()))
    {}

    [[nodiscard]] auto get() const noexcept -> context_type& { return *context_; }

  private:
    context_type* context_;
};

// A marker changes the operation default, not the precision of the stored
// values. Follow it to the live owner even when there are no block descriptors.
template <class Source>
[[nodiscard]] auto block_storage_precision_source(Source const& source)
    -> precision_source<typename std::remove_cvref_t<Source>::value_type>
{
  if constexpr (requires { source.stored_source(); })
    return block_storage_precision_source(source.stored_source());
  else if constexpr (requires { source.storage_precision_source(); })
    return source.storage_precision_source();
  else if constexpr (requires { source.precision_source(); })
    return source.precision_source();
  else
    return {};
}

enum class BlockViewOperation
{
  Permute,
  Repartition,
  Adjoint,
  Conjugate
};

// Bosonic U(1) recouples each source key by permuting its dense axes with unit coefficient.
// The source boundary and key are available here for a category with per-block phases.
template <BlockViewOperation Operation, auto Permutation, class Source, TensorView Block>
  requires(Operation != BlockViewOperation::Conjugate)
auto recouple_mapped_block(Source const&, typename Source::key_type const&, Block block)
{
  if constexpr (Permutation == make_identity_axis_permutation<Permutation.size()>())
    return block;
  else
    return permute_block<Permutation>(std::move(block));
}

template <TensorView Block> auto conjugate_block_values(Block const& block)
{
  auto spec = uni20::conj(mdspec_of(block));
  using selector_type = std::remove_cvref_t<decltype(block.backend_selector())>;
  return MdspecTensorView<decltype(spec), decltype(spec), tensor_storage_policy_t<Block>, selector_type>{
      spec, spec, durable_precision_source(block), block.backend_selector()};
}

template <BlockViewOperation Operation, auto Permutation, class Source, TensorView Block>
auto transform_mapped_block(Source const& source, typename Source::key_type const& key, Block block)
{
  if constexpr (Operation == BlockViewOperation::Conjugate)
    return conjugate_block_values(block);
  else
  {
    auto mapped = recouple_mapped_block<Operation, Permutation>(source, key, std::move(block));
    if constexpr (Operation == BlockViewOperation::Adjoint && Complex<typename Source::value_type>)
      return conjugate_block_values(mapped);
    else
      return mapped;
  }
}

/// \brief Shared implementation of a zero-copy BlockTensor metadata and axis view.
/// \details The transformed boundary and permutations must describe a bijection
///          of the source factors. The view retains direct dense-block
///          descriptors and the ultimate leaf-allocation context, so a
///          temporary intermediate mapped view need not outlive it and an empty
///          view still retains placement identity. Replacing or structurally
///          modifying the ultimate payload owner invalidates every view over
///          that payload and context.
template <class SourceTensor, class CodomainType, class DomainType, auto KeyPermutation, auto DensePermutation,
          BlockViewOperation Operation = BlockViewOperation::Permute>
class BlockTensorMappedView {
  public:
    using source_type = SourceTensor;
    using source_tensor_type = std::remove_cvref_t<SourceTensor>;
    using borrowed_block_tensor_view_tag = void;
    using element_type = typename source_tensor_type::element_type;
    using value_type = typename source_tensor_type::value_type;
    using precision_source_type = detail::precision_source<value_type>;
    using category_type = block_tensor_category_t<SourceTensor>;
    using storage_policy = typename source_tensor_type::storage_policy;
    using storage_type = typename source_tensor_type::storage_type;
    using backend_selector_type = typename source_tensor_type::backend_selector_type;
    using key_type = typename source_tensor_type::key_type;
    using codomain_type = CodomainType;
    using domain_type = DomainType;
    using source_mutable_access_block_type =
        decltype(std::declval<SourceTensor&>().block_by_ordinal(std::size_t{}));
    using mutable_block_type = decltype(transform_mapped_block<Operation, DensePermutation>(
        std::declval<SourceTensor&>(), std::declval<key_type const&>(),
        std::declval<source_mutable_access_block_type>()));
    using const_block_type = decltype(make_read_only_block_view(std::declval<mutable_block_type const&>()));
    using allocation_context_binding_type = BlockTensorAllocationContextBinding<SourceTensor>;

    static constexpr std::size_t static_order = source_tensor_type::order();
    static constexpr std::size_t static_key_coordinate_count = source_tensor_type::key_coordinate_count();
    static constexpr std::size_t static_dense_block_order = source_tensor_type::dense_block_order();

  private:
    static constexpr bool blocks_writable = !std::is_const_v<typename mutable_block_type::element_type>;

    static_assert(IsCodomain<codomain_type>::value);
    static_assert(IsDomain<domain_type>::value);
    static_assert(codomain_type::size() + domain_type::size() == static_order);
    static_assert(BoundaryBlockShape<codomain_type>::key_coordinate_count +
                      BoundaryBlockShape<domain_type>::key_coordinate_count ==
                  static_key_coordinate_count);
    static_assert(BoundaryBlockShape<codomain_type>::dense_block_order +
                      BoundaryBlockShape<domain_type>::dense_block_order ==
                  static_dense_block_order);
    static_assert(std::tuple_size_v<decltype(KeyPermutation)> == static_key_coordinate_count);
    static_assert(std::tuple_size_v<decltype(DensePermutation)> == static_dense_block_order);
    static_assert(is_valid_axis_permutation(KeyPermutation));
    static_assert(is_valid_axis_permutation(DensePermutation));

  public:
    /// \brief Construct transformed metadata over an existing tensor value.
    /// \param source Tensor whose payload storage remains authoritative.
    /// \param codomain Transformed ordered codomain.
    /// \param domain Transformed ordered domain.
    explicit BlockTensorMappedView(SourceTensor& source, codomain_type codomain, domain_type domain)
        : storage_precision_(block_storage_precision_source(source)), symmetry_(source.symmetry()),
          codomain_(std::move(codomain)), domain_(std::move(domain)), allocation_context_(source)
    {
      this->build_key_index(source);
    }

    /// \brief Copy a view while retaining the same source binding.
    BlockTensorMappedView(BlockTensorMappedView const&) = default;

    /// \brief Move a view while retaining its source binding.
    BlockTensorMappedView(BlockTensorMappedView&&) = default;

    /// \brief Prevent replacing metadata observed by a dependent view.
    auto operator=(BlockTensorMappedView const&) -> BlockTensorMappedView& = delete;

    /// \brief Prevent replacing metadata observed by a dependent view.
    auto operator=(BlockTensorMappedView&&) -> BlockTensorMappedView& = delete;

    /// \brief Bind to the owner's precision independently of any assume_exact marker.
    [[nodiscard]] auto storage_precision_source() const noexcept -> precision_source_type { return storage_precision_; }

    /// \brief Keep marked inputs neutral when choosing an operation precision.
    [[nodiscard]] auto precision_source() const noexcept -> precision_source_type
    {
      if constexpr (has_runtime_precision_v<value_type> && AssumedExactTensor<const_block_type>)
        return precision_source_type{stored_precision};
      else
        return storage_precision_;
    }

    [[nodiscard]] auto default_precision_if_set() const
      requires has_runtime_precision_v<value_type>
    {
      return this->precision_source().default_precision_if_set();
    }

    [[nodiscard]] Precision default_precision() const
      requires has_runtime_precision_v<value_type>
    {
      return this->precision_source().default_precision();
    }

    /// \brief Return the explicit symmetry context.
    auto symmetry() const -> symmetry::Symmetry { return symmetry_; }

    /// \brief Return the transformed ordered codomain.
    auto codomain() const -> codomain_type const& { return codomain_; }

    /// \brief Return the transformed ordered domain.
    auto domain() const -> domain_type const& { return domain_; }

    /// \brief Return the unchanged logical tensor order.
    static constexpr auto order() noexcept -> std::size_t { return static_order; }

    /// \brief Return the unchanged key-coordinate count.
    static constexpr auto key_coordinate_count() noexcept -> std::size_t { return static_key_coordinate_count; }

    /// \brief Return the unchanged dense-block order.
    static constexpr auto dense_block_order() noexcept -> std::size_t { return static_dense_block_order; }

    /// \brief Return the number of transformed stored-key records.
    auto stored_block_count() const noexcept -> std::size_t { return keys_.size(); }

    /// \brief Return the number of symmetry-legal blocks.
    auto legal_block_count() const -> std::size_t
    {
      std::size_t count = 0;
      this->for_each_possible_key([&](key_type const& key) {
        if (this->is_legal(key)) ++count;
      });
      return count;
    }

    /// \brief Enumerate legal keys in the boundary order of this view.
    auto legal_block_keys() const -> std::vector<key_type>
    {
      std::vector<key_type> keys;
      this->for_each_possible_key([&](key_type const& key) {
        if (this->is_legal(key)) keys.push_back(key);
      });
      return keys;
    }

    /// \brief Return whether every transformed legal block is stored.
    auto has_all_legal_blocks() const -> bool { return this->stored_block_count() == this->legal_block_count(); }

    /// \brief Return whether a transformed key satisfies charge conservation.
    auto is_legal(key_type const& key) const -> bool
    {
      return is_legal_block_key(this->symmetry(), codomain_, domain_, key);
    }

    /// \brief Return whether a transformed key has a source block binding.
    auto contains(key_type const& key) const -> bool { return this->ordinal(key).has_value(); }

    /// \brief Find a writable transformed block view.
    auto find_block(key_type const& key) -> std::optional<mutable_block_type>
      requires blocks_writable
    {
      auto const found = this->ordinal(key);
      if (!found) return std::nullopt;
      return blocks_[*found];
    }

    /// \brief Find a read-only transformed block view.
    auto find_block(key_type const& key) const -> std::optional<const_block_type>
    {
      auto const found = this->ordinal(key);
      if (!found) return std::nullopt;
      return make_read_only_block_view(std::as_const(blocks_[*found]));
    }

    /// \brief Return a writable transformed block view.
    /// \throws std::out_of_range If the transformed key is not stored.
    auto block(key_type const& key) -> mutable_block_type
      requires blocks_writable
    {
      auto const found = this->find_block(key);
      if (!found) throw std::out_of_range("mapped BlockTensor block key is not stored");
      return *found;
    }

    /// \brief Return a read-only transformed block view.
    /// \throws std::out_of_range If the transformed key is not stored.
    auto block(key_type const& key) const -> const_block_type
    {
      auto const found = this->find_block(key);
      if (!found) throw std::out_of_range("mapped BlockTensor block key is not stored");
      return *found;
    }

    /// \brief Return a writable transformed block by stable canonical ordinal.
    /// \param ordinal Position in `stored_keys()`.
    /// \return Transformed block descriptor.
    /// \throws std::out_of_range If \p ordinal is not a stored-block position.
    auto block_by_ordinal(std::size_t ordinal) -> mutable_block_type
      requires blocks_writable
    {
      if (ordinal >= keys_.size()) throw std::out_of_range("mapped BlockTensor block ordinal is out of range");
      return blocks_[ordinal];
    }

    /// \brief Return a read-only transformed block by stable canonical ordinal.
    /// \param ordinal Position in `stored_keys()`.
    /// \return Transformed block descriptor.
    /// \throws std::out_of_range If \p ordinal is not a stored-block position.
    auto block_by_ordinal(std::size_t ordinal) const -> const_block_type
    {
      if (ordinal >= keys_.size()) throw std::out_of_range("mapped BlockTensor block ordinal is out of range");
      return make_read_only_block_view(std::as_const(blocks_[ordinal]));
    }

    /// \brief Return transformed keys in canonical lexicographic order.
    auto stored_keys() const noexcept -> std::span<key_type const> { return keys_; }

    /// \brief Return the source storage's backend selector.
    static constexpr auto backend_selector() noexcept -> backend_selector_type
    {
      return source_tensor_type::backend_selector();
    }

    /// \brief Return the ultimate source leaf context for compatible allocations.
    decltype(auto) allocation_context() const noexcept
      requires requires(allocation_context_binding_type const& binding) { binding.get(); }
    {
      return allocation_context_.get();
    }

  private:
    struct KeyBinding
    {
        key_type key;
        std::size_t source_ordinal;
    };

    void build_key_index(SourceTensor& source)
    {
      auto const source_keys = source.stored_keys();
      std::vector<KeyBinding> bindings;
      bindings.reserve(source.stored_block_count());
      for (std::size_t ordinal = 0; ordinal < source.stored_block_count(); ++ordinal)
      {
        bindings.push_back({permute_key(source_keys[ordinal], KeyPermutation), ordinal});
      }
      std::ranges::sort(bindings, {}, &KeyBinding::key);

      keys_.reserve(bindings.size());
      blocks_.reserve(bindings.size());
      for (auto const& binding : bindings)
      {
        keys_.push_back(binding.key);
        auto source_block = source.block_by_ordinal(binding.source_ordinal);
        blocks_.push_back(transform_mapped_block<Operation, DensePermutation>(
            source, source_keys[binding.source_ordinal], std::move(source_block)));
      }
    }

    template <class Function> void for_each_possible_key(Function&& function) const
    {
      auto const sizes = boundary_factor_sizes<static_key_coordinate_count>(codomain_, domain_);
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
      auto const found = std::ranges::lower_bound(keys_, key);
      if (found == keys_.end() || *found != key) return std::nullopt;
      return static_cast<std::size_t>(found - keys_.begin());
    }

    [[no_unique_address]] precision_source_type storage_precision_;
    symmetry::Symmetry symmetry_;
    codomain_type codomain_;
    domain_type domain_;
    [[no_unique_address]] allocation_context_binding_type allocation_context_;
    std::vector<key_type> keys_;
    std::vector<mutable_block_type> blocks_;
};

} // namespace uni20::detail
