/**
 * \file cuda_block_contraction.hpp
 * \brief Lower a bound pairwise worklist to packed GEMMs by coupled charge.
 */
#pragma once

#include <uni20/backend/cublas/gemm.hpp>
#include <uni20/linalg/backends/cuda/mdspec_traits.hpp>
#include <uni20/linalg/backends/cuda/segmented_copy_kernel.hpp>
#include <uni20/symmetry/block_tensor.hpp>
#include <uni20/symmetry/block_tensor_mapped_view.hpp>
#include <uni20/tensor/cuda_access.hpp>

#include <algorithm>
#include <array>
#include <concepts>
#include <cstddef>
#include <limits>
#include <map>
#include <optional>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace uni20::detail::cuda_block_contraction
{
namespace copy = linalg::detail::cuda_reference;

template <class Scalar, class C, class A, class B>
concept Supported = cublas::CublasScalar<Scalar> && AffineMdspecLike<A> && AffineMdspecLike<B> && AffineMdspecLike<C> &&
                    copy::is_raw_mutable_cuda_mdspec<C> && copy::is_supported_cuda_mdspan<A> &&
                    copy::is_supported_cuda_mdspan<B> && std::same_as<typename C::element_type, Scalar> &&
                    std::same_as<std::remove_const_t<typename A::element_type>, Scalar> &&
                    std::same_as<std::remove_const_t<typename B::element_type>, Scalar>;

// A charge chooses a product. Only a full coordinate tuple chooses a slice
// of that product, including for repeated charges on an irregular leg.
struct Block
{
    std::size_t ordinal;
    std::size_t row;
    std::size_t column;
};

struct Product
{
    std::size_t m = 0, n = 0, k = 0;
    std::size_t a = 0, b = 0, c = 0;
    std::vector<Block> left, right, output;
};

struct Group
{
    std::size_t first;
    std::size_t end;
    std::size_t elements;
    bool holes;
};

struct Plan
{
    std::vector<Product> products;
    std::vector<Group> groups;
    std::size_t peak = 0;
    // Indices in the stable list of bound result groups, not storage ordinals.
    std::vector<std::size_t> ordinary_groups;
};

// Only commit a charge to the plan once every piece fits.
bool add_charge(Plan& plan, Product&& charge, std::size_t limit, std::size_t alignment, bool holes);

// Keep placement and operand transformation per block. A future fusion
// coefficient belongs here, independent of the packed matrix layout.
template <class T> struct Transfer
{
    copy::SegmentedCopyTable table;
    std::vector<cuda::CudaBufferView<T>> views;

    void reserve(std::size_t blocks, std::size_t axes)
    {
      views.reserve(blocks);
      table.segments.reserve(blocks);
      table.axes.reserve(axes);
    }
};

template <class Scalar> struct Transfers
{
    Transfer<Scalar const> pack;
    Transfer<Scalar> unpack;
};

template <cublas::CublasScalar Scalar>
void execute(Plan const& plan, std::vector<Transfers<Scalar>> transfers, cuda::DeviceResources& resources);

template <std::size_t Count, class Key> auto coordinates(Key const& key, std::size_t first = 0)
{
  std::array<std::size_t, Count> result{};
  for (std::size_t i = 0; i < Count; ++i)
    result[i] = key.coordinate(first + i);
  return result;
}

template <class Traits, class Right, class Tuple> auto charge(Right const& right, Tuple const& tuple)
{
  auto q = symmetry::QNum::identity(right.symmetry());
  std::size_t axis = 0;
  auto add = [&](auto const& space) {
    std::size_t coordinate = 0;
    if constexpr (BlockTensorSpaceTraits<std::remove_cvref_t<decltype(space)>>::has_block_coordinate)
      coordinate = tuple[axis++];
    q = q + factor_qnum(space, coordinate);
  };
  [&]<std::size_t... I>(std::index_sequence<I...>) {
    (add(right.codomain().template space<I>()), ...);
  }(std::make_index_sequence<Traits::contracted_count>{});
  return q;
}

inline constexpr auto dimension_limit = std::size_t{std::numeric_limits<int>::max()};

template <class View> std::size_t dimension(View const& view, std::size_t first, std::size_t last)
{
  std::size_t result = 1;
  for (auto i = first; i < last; ++i)
  {
    auto const extent = static_cast<std::size_t>(view.extent(i));
    if (!extent || extent > dimension_limit / result) return 0;
    result *= extent;
  }
  return result;
}

struct Slice
{
    std::size_t offset;
    std::size_t size;
};

template <std::size_t Count> using Slices = std::map<std::array<std::size_t, Count>, Slice>;

template <std::size_t Count, class Get>
Slice slice(Slices<Count>& slices, std::size_t& extent, std::array<std::size_t, Count> const& key, Get size)
{
  auto [it, inserted] = slices.try_emplace(key);
  if (inserted)
  {
    auto const n = size();
    if (n > dimension_limit - extent) return {};
    it->second = {extent, n};
    extent += n;
  }
  return it->second;
}

inline constexpr std::size_t minimum_savings = 64;

template <class Traits, class Bindings, class Left, class Right>
Plan make_plan(Bindings const& bindings, Left const& left, Right const& right, std::size_t limit)
{
  constexpr auto keys = Traits::contracted_key_count;
  constexpr auto rows = Traits::left_type::key_coordinate_count() - keys;
  constexpr auto columns = Traits::right_type::key_coordinate_count() - keys;
  constexpr auto split = Traits::left_type::dense_block_order() - Traits::contracted_dense_count;
  constexpr auto inner = Traits::contracted_dense_count;
  struct Indices
  {
      Slices<rows> m;
      Slices<columns> n;
      std::size_t k = 0;
      std::vector<std::size_t> groups;
  };
  struct Contracted
  {
      std::size_t product;
      Slice k;
  };
  std::vector<Product> products;
  std::size_t group = 0;
  std::map<symmetry::QNum, std::size_t> charges;
  std::map<std::array<std::size_t, keys>, Contracted> contracted;
  std::vector<Indices> indices;
  std::vector<bool> seen_left(left.stored_block_count()), seen_right(right.stored_block_count());
  long double useful = 0;
  std::size_t last = std::numeric_limits<std::size_t>::max();
  for (auto const& binding : bindings)
  {
    auto const& logical = binding.logical;
    auto const key = coordinates<keys>(logical.right_key);
    auto [it, added] = contracted.try_emplace(key);
    if (added)
    {
      // A view may expose a different prefix from its owner's boundary.
      // An unrepresentable intermediate charge must not rule out ordinary dispatch.
      auto q = symmetry::QNum::identity(right.symmetry());
      try
      {
        q = charge<Traits>(right, key);
      }
      catch (std::overflow_error const&)
      {
        return {};
      }
      auto [sector, created] = charges.try_emplace(q, products.size());
      if (created)
      {
        products.emplace_back();
        indices.emplace_back();
      }
      auto const index = sector->second;
      auto& k = products[index].k;
      auto const width = dimension(right.block_by_ordinal(binding.right_ordinal), 0, inner);
      if (!width || width > dimension_limit - k) return {};
      it->second = {index, {k, width}};
      k += width;
      ++indices[index].k;
    }
    auto const [index, k] = it->second;
    auto& product = products[index];
    auto& axes = indices[index];
    auto const m = slice(axes.m, product.m, coordinates<rows>(logical.left_key),
                         [&] { return dimension(left.block_by_ordinal(binding.left_ordinal), 0, split); });
    auto const n = slice(axes.n, product.n, coordinates<columns>(logical.right_key, keys), [&] {
      return dimension(right.block_by_ordinal(binding.right_ordinal), inner, Traits::right_type::dense_block_order());
    });
    if (!m.size || !n.size) return {};
    useful += static_cast<long double>(m.size) * k.size * n.size;
    if (!seen_left[binding.left_ordinal])
    {
      product.left.push_back({binding.left_ordinal, m.offset, k.offset});
      seen_left[binding.left_ordinal] = true;
    }
    if (!seen_right[binding.right_ordinal])
    {
      product.right.push_back({binding.right_ordinal, k.offset, n.offset});
      seen_right[binding.right_ordinal] = true;
    }
    // The worklist is grouped by result. Unique fusion fixes its contracted charge.
    if (last != binding.result_ordinal)
    {
      product.output.push_back({binding.result_ordinal, m.offset, n.offset});
      axes.groups.push_back(group++);
      last = binding.result_ordinal;
    }
  }
  if (bindings.size() - products.size() < minimum_savings) return {};
  long double packed = 0;
  for (auto const& p : products)
    packed += static_cast<long double>(p.m) * p.n * p.k;
  if (packed > 1.25L * useful) return {};

  Plan plan;
  plan.products.reserve(products.size());
  constexpr auto alignment = 16 / sizeof(typename Traits::left_type::value_type);
  for (std::size_t i = 0; i < products.size(); ++i)
  {
    auto& p = products[i];
    auto const& axes = indices[i];
    bool const holes = p.left.size() != axes.m.size() * axes.k || p.right.size() != axes.k * axes.n.size();
    if (!add_charge(plan, std::move(p), limit, alignment, holes))
      plan.ordinary_groups.insert(plan.ordinary_groups.end(), axes.groups.begin(), axes.groups.end());
  }
  std::ranges::sort(plan.ordinary_groups);
  return plan;
}

template <class T, class View>
bool append(Transfer<T>& transfer, View const& view, Block block, std::size_t base, std::size_t ld, std::size_t split,
            cuda::DeviceResources& resources)
{
  constexpr bool pack = std::is_const_v<T>;
  auto const descriptor = view.data_descriptor();
  if (&descriptor.buffer().resources() != &resources) return false;
  if constexpr (!pack)
    if (!view.mapping().is_unique()) return false;
  validate_cuda_descriptor_range(view);
  auto& table = transfer.table;
  auto const first = table.axes.size();
  std::size_t stride = 1;
  for (std::size_t i = 0; i < View::rank(); ++i)
  {
    if (i == split) stride = ld;
    auto const extent = static_cast<std::size_t>(view.extent(i));
    auto const dense = static_cast<std::ptrdiff_t>(stride);
    auto const local = static_cast<std::ptrdiff_t>(view.stride(i));
    if (extent > 1) table.axes.push_back({extent, pack ? dense : local, pack ? local : dense});
    stride *= extent;
  }
  auto const packed = static_cast<std::ptrdiff_t>(base + block.row + ld * block.column);
  auto const local = static_cast<std::ptrdiff_t>(mapping_origin(view.mapping()));
  auto const begin = table.segments.empty() ? 0 : table.segments.back().end;
  table.segments.push_back({nullptr, nullptr, pack ? packed : local, pack ? local : packed, begin, begin + view.size(),
                            first, table.axes.size() - first, copy::is_conjugated_cuda_mdspan<View>});
  transfer.views.push_back(descriptor);
  return true;
}

/// \brief Submit all packable charges, returning the groups still needing ordinary dispatch.
/// \return No value on a full decline, before any work is submitted.
template <class Traits, auto Permutation, class Output, class Left, class Right, class Bindings>
std::optional<std::vector<std::size_t>> try_contract(Output& output, Left const& left, Right const& right,
                                                     Bindings const& bindings)
{
  using Scalar = typename Output::value_type;
  if (bindings.size() <= minimum_savings || left.symmetry().fusion_style() != symmetry::FusionStyle::unique ||
      left.symmetry().braiding_style() != symmetry::BraidingStyle::bosonic)
    return std::nullopt;
  auto read = [](auto const& block) { return mdspec_of(block); };
  auto const first = read(left.block_by_ordinal(bindings.front().left_ordinal));
  if (!first.size()) return std::nullopt;
  auto& resources = first.data_descriptor().buffer().resources();
  auto const limit = resources.contraction_pack_bytes() / sizeof(Scalar);
  if (!limit) return std::nullopt;
  auto plan = make_plan<Traits>(bindings, left, right, limit);
  if (plan.groups.empty()) return std::nullopt;

  constexpr auto inner = Traits::contracted_dense_count;
  constexpr auto rows = Traits::left_type::dense_block_order() - inner;
  std::vector<Transfers<Scalar>> transfers(plan.groups.size());
  for (std::size_t g = 0; g < plan.groups.size(); ++g)
  {
    auto const& group = plan.groups[g];
    auto& t = transfers[g];
    std::size_t a = 0, b = 0, c = 0;
    for (auto i = group.first; i < group.end; ++i)
    {
      auto const& p = plan.products[i];
      a += p.left.size();
      b += p.right.size();
      c += p.output.size();
    }
    t.pack.reserve(a + b, a * Traits::left_type::dense_block_order() + b * Traits::right_type::dense_block_order());
    t.unpack.reserve(c, c * Output::dense_block_order());
    for (auto i = group.first; i < group.end; ++i)
    {
      auto const& p = plan.products[i];
      for (auto const& block : p.left)
        if (!append(t.pack, read(left.block_by_ordinal(block.ordinal)), block, p.a, p.m, rows, resources))
          return std::nullopt;
      for (auto const& block : p.right)
        if (!append(t.pack, read(right.block_by_ordinal(block.ordinal)), block, p.b, p.k, inner, resources))
          return std::nullopt;
      for (auto const& block : p.output)
      {
        auto dest = permute_block<Permutation>(output.block_by_ordinal(block.ordinal));
        if (!append(t.unpack, mdspec_of(dest), block, p.c, p.m, rows, resources)) return std::nullopt;
      }
    }
  }
  execute(plan, std::move(transfers), resources);
  return std::move(plan.ordinary_groups);
}
} // namespace uni20::detail::cuda_block_contraction
