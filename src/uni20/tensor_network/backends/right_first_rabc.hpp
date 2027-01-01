/**
 * \file right_first_rabc.hpp
 * \ingroup tensor_network
 * \brief Storage-domain right-first backend for sparse R/A/B/C contractions.
 */

#pragma once

#include <uni20/config.hpp>
#if UNI20_BACKEND_BLAS
#include <uni20/backend/blas/backend_blas.hpp>
#endif
#include <uni20/async/debug_scheduler.hpp>
#include <uni20/core/runtime_precision.hpp>
#include <uni20/core/scalar_concepts.hpp>
#include <uni20/linalg/backend_selector.hpp>
#include <uni20/linalg/dispatch.hpp>
#include <uni20/linalg/elementwise_functions.hpp>
#include <uni20/linalg/ops/contract.hpp>
#include <uni20/storage/host_storage.hpp>
#include <uni20/symmetry/block_tensor_concepts.hpp>
#include <uni20/symmetry/block_tensor_storage.hpp>
#include <uni20/tensor/access.hpp>
#include <uni20/tensor/mdspec_tensor_view.hpp>
#include <uni20/tensor/precision.hpp>
#include <uni20/tensor/tensor.hpp>
#include <uni20/tensor/transform.hpp>
#include <uni20/tensor_network/backends/grouped_rabc.hpp>
#include <uni20/tensor_network/rabc_contraction_plan.hpp>
#include <uni20/tensor_network/rabc_operation.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <concepts>
#include <cstddef>
#include <limits>
#include <numeric>
#include <span>
#include <stdexcept>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace uni20::tensor_network
{

/// \brief Executor that reuses right-first `(B_b,C_c)` intermediates.
/// \details The retained selector performs each dense pairwise contraction.
///          The sparse logical plan remains order-neutral. One-shot dispatch
///          prepares transient state, while `prepare_rabc_contract` retains
///          grouping and workspace for repeated applications.
/// \tparam IntermediateStorage Dense storage policy used for retained intermediates.
/// \tparam ContractionSelector Dense contraction backend selector.
template <class IntermediateStorage, linalg::KernelBackendSelector ContractionSelector> struct RightFirstRabcBackend
{
    static constexpr std::string_view name = "right_first_rabc";

    ContractionSelector contraction_selector;
};

namespace detail
{

template <class Tensor>
concept ReadableRabcTensor =
    BosonicAbelianBlockTensor<Tensor> && (block_tensor_type_t<Tensor>::dense_block_order() == 2);

template <class Tensor>
concept WritableRabcTensor = ReadableRabcTensor<Tensor> && MutableBlockTensorView<Tensor>;

template <class Output, class Plan, class A, class B, class C>
concept CompatibleRabcOperands =
    WritableRabcTensor<Output> && ReadableRabcTensor<A> && ReadableRabcTensor<B> && ReadableRabcTensor<C> &&
    RabcPlan<Plan> && std::same_as<typename std::remove_cvref_t<Plan>::r_key_type, block_tensor_key_t<Output>> &&
    std::same_as<typename std::remove_cvref_t<Plan>::a_key_type, block_tensor_key_t<A>> &&
    std::same_as<typename std::remove_cvref_t<Plan>::b_key_type, block_tensor_key_t<B>> &&
    std::same_as<typename std::remove_cvref_t<Plan>::c_key_type, block_tensor_key_t<C>> &&
    std::same_as<typename std::remove_cvref_t<Plan>::scalar_type, block_tensor_value_t<Output>> &&
    std::same_as<block_tensor_value_t<Output>, block_tensor_value_t<A>> &&
    std::same_as<block_tensor_value_t<Output>, block_tensor_value_t<B>> &&
    std::same_as<block_tensor_value_t<Output>, block_tensor_value_t<C>>;

template <class Tensor>
using mutable_rabc_mdspec_t = decltype(mdspec_of(std::declval<block_tensor_mutable_block_t<Tensor>&>()));

template <class Tensor>
using const_rabc_mdspec_t = decltype(mdspec_of(std::declval<block_tensor_const_block_t<Tensor> const&>()));

template <class IntermediateStorage, class ContractionSelector, class Output, class Scalar, class A, class B, class C>
consteval bool right_first_types_compatible()
{
  using intermediate_type = ColumnMajorTensor<Scalar, 2, IntermediateStorage>;
  using intermediate_mutable_mdspec = decltype(mdspec_of(std::declval<intermediate_type&>()));
  using intermediate_const_mdspec = decltype(mdspec_of(std::declval<intermediate_type const&>()));
  using output_mdspec = mutable_rabc_mdspec_t<Output>;
  using a_mdspec = const_rabc_mdspec_t<A>;
  using b_mdspec = const_rabc_mdspec_t<B>;
  using c_mdspec = const_rabc_mdspec_t<C>;

  // Match the argument list that contract dispatches after resolving precision.
  auto const total = []<class Out, class Left, class Right> {
    using op = linalg::contract_op<2, 2, 1>;
    if constexpr (has_runtime_precision_v<Scalar>)
      return linalg::probe_dispatch_kernel_types<ContractionSelector const&, op, Out&, Scalar&, Left&, Right&, Scalar&,
                                                 Precision>() == linalg::KernelTypeAcceptance::yes;
    else
      return linalg::probe_dispatch_kernel_types<ContractionSelector const&, op, Out&, Scalar&, Left&, Right&,
                                                 Scalar&>() == linalg::KernelTypeAcceptance::yes;
  };
  return total.template operator()<intermediate_mutable_mdspec, b_mdspec, c_mdspec>() &&
         total.template operator()<output_mdspec, a_mdspec, intermediate_const_mdspec>();
}

template <class IntermediateStorage, uni20::Scalar Scalar, TensorView Prototype>
[[nodiscard]] auto make_rabc_intermediate(Prototype const& prototype, index_type rows,
                                          index_type columns) -> ColumnMajorTensor<Scalar, 2, IntermediateStorage>
{
  using intermediate_type = ColumnMajorTensor<Scalar, 2, IntermediateStorage>;
  if constexpr (requires {
                  mdspec_of(prototype).data_descriptor().buffer().resources();
                  intermediate_type(mdspec_of(prototype).data_descriptor().buffer().resources(), rows, columns);
                })
  {
    auto descriptor = mdspec_of(prototype);
    return intermediate_type(descriptor.data_descriptor().buffer().resources(), rows, columns);
  }
  else
  {
    // Runtime-precision zeros require the precision of both inputs. Let
    // the first contraction declare it when overwriting the intermediate.
    if constexpr (has_runtime_precision_v<Scalar>)
      return intermediate_type(uninitialized, rows, columns);
    else
      return intermediate_type(rows, columns);
  }
}

template <class Function> void execute_rabc_batch(SerialBlockExecution, std::size_t size, Function&& function)
{
  for (std::size_t index = 0; index < size; ++index)
    function(index);
}

template <class Function> void execute_rabc_batch(SchedulerBatchBlockExecution, std::size_t size, Function&& function)
{
  async::execute_batch(size, std::forward<Function>(function), async::BatchIsolation::isolated);
}

template <uni20::RealOrComplex Scalar> struct BoundRabcTerm
{
    std::size_t r_ordinal;
    std::size_t a_ordinal;
    std::size_t b_ordinal;
    std::size_t c_ordinal;
    Scalar coefficient;
    std::size_t first_product = 0; // Shared (B,C) product.
    std::size_t product_end = 0;   // Set on the first term of each (R,A) run.
};

struct RightFirstRabcOutput
{
    std::size_t ordinal;
    std::size_t workspace = 0;
};

template <class Tensor, class Key>
[[nodiscard]] auto bind_rabc_keys(Tensor const& tensor, std::span<Key const> keys) -> std::vector<std::size_t>
{
  std::vector<std::size_t> result;
  result.reserve(keys.size());
  for (auto const& key : keys)
  {
    auto const found = std::ranges::lower_bound(tensor.stored_keys(), key);
    if (found == tensor.stored_keys().end() || *found != key)
      throw std::invalid_argument("R/A/B/C logical key is not stored by its operand");
    result.push_back(static_cast<std::size_t>(found - tensor.stored_keys().begin()));
  }
  return result;
}

template <class Output, class Plan, class A, class B, class C>
  requires CompatibleRabcOperands<Output, Plan, A, B, C>
[[nodiscard]] auto bind_rabc_operands(Output const& output, Plan const& plan, A const& a, B const& b, C const& c)
    -> std::vector<BoundRabcTerm<typename std::remove_cvref_t<Plan>::scalar_type>>
{
  using scalar_type = typename std::remove_cvref_t<Plan>::scalar_type;
  auto const r_ordinals = bind_rabc_keys(output, plan.r_keys());
  auto const a_ordinals = bind_rabc_keys(a, plan.a_keys());
  auto const b_ordinals = bind_rabc_keys(b, plan.b_keys());
  auto const c_ordinals = bind_rabc_keys(c, plan.c_keys());

  std::vector<BoundRabcTerm<scalar_type>> result;
  result.reserve(plan.term_count());
  for (auto const& term : plan.terms())
  {
    BoundRabcTerm<scalar_type> binding{.r_ordinal = r_ordinals[term.r_key_index],
                                       .a_ordinal = a_ordinals[term.a_key_index],
                                       .b_ordinal = b_ordinals[term.b_key_index],
                                       .c_ordinal = c_ordinals[term.c_key_index],
                                       .coefficient = term.coefficient};

    auto const output_block = output.block_by_ordinal(binding.r_ordinal);
    auto const a_block = a.block_by_ordinal(binding.a_ordinal);
    auto const b_block = b.block_by_ordinal(binding.b_ordinal);
    auto const c_block = c.block_by_ordinal(binding.c_ordinal);
    if (a_block.extent(1) != b_block.extent(0) || b_block.extent(1) != c_block.extent(1) ||
        output_block.extent(0) != a_block.extent(0) || output_block.extent(1) != c_block.extent(0))
      throw std::invalid_argument("R/A/B/C contraction term has incompatible dense block extents");
    result.push_back(std::move(binding));
  }

  return result;
}

struct RightFirstRabcGroup
{
    std::size_t b_ordinal;
    std::size_t c_ordinal;
};

template <class Terms> [[nodiscard]] auto make_right_first_groups(Terms& terms) -> std::vector<RightFirstRabcGroup>
{
  std::vector<std::size_t> order(terms.size());
  std::iota(order.begin(), order.end(), std::size_t{});
  std::ranges::stable_sort(order, [&](std::size_t lhs, std::size_t rhs) {
    return std::tuple{terms[lhs].b_ordinal, terms[lhs].c_ordinal} <
           std::tuple{terms[rhs].b_ordinal, terms[rhs].c_ordinal};
  });

  std::vector<RightFirstRabcGroup> groups;
  groups.reserve(order.size());
  for (std::size_t const term_index : order)
  {
    auto const& term = terms[term_index];
    if (groups.empty() || groups.back().b_ordinal != term.b_ordinal || groups.back().c_ordinal != term.c_ordinal)
      groups.push_back({.b_ordinal = term.b_ordinal, .c_ordinal = term.c_ordinal});
    terms[term_index].first_product = groups.size() - 1;
  }
  return groups;
}

struct UnassignedRabcProducts
{
    static constexpr bool transposed = false;
};

// The environment join already numbers the distinct (B,C) pairs. The
// transposed layout stores C B^T and contracts its second axis.
template <bool Transposed> struct JoinedRabcProducts
{
    static constexpr bool transposed = Transposed;
    std::size_t count;
};

// Fixed-precision host products are disjoint column-major slices. Keep
// offsets rather than pointers so a copied schedule owns its own workspace.
template <class Scalar> class PackedRabcProducts {
    using matrix_type = DenseMatrix<Scalar>;
    using extents_type = typename matrix_type::extents_type;
    using span_type = decltype(std::declval<matrix_type&>().mdspan());
    using const_span_type = decltype(std::declval<matrix_type const&>().mdspan());

    struct Slice
    {
        std::size_t offset;
        extents_type extents;
    };
    std::vector<Slice> slices_;
    HostBuffer<Scalar> buffer_;

  public:
    PackedRabcProducts() = default;

    template <class B, class C>
    PackedRabcProducts(std::span<RightFirstRabcGroup const> groups, B const& b, C const& c, bool transpose)
    {
      slices_.reserve(groups.size());
      std::size_t total = 0;
      for (auto const& group : groups)
      {
        auto const m = b.block_by_ordinal(group.b_ordinal).extent(0);
        auto const n = c.block_by_ordinal(group.c_ordinal).extent(0);
        std::array<std::size_t, 2> const shape{static_cast<std::size_t>(m), static_cast<std::size_t>(n)};
        auto const size = uni20::detail::checked_block_size(shape);
        if (size > std::numeric_limits<std::size_t>::max() - total)
          throw std::length_error("R/A/B/C workspace size overflows size_t");
        slices_.push_back({total, transpose ? extents_type(n, m) : extents_type(m, n)});
        total += size;
      }
      // Every first product overwrites its slice with beta = 0.
      buffer_ = HostBuffer<Scalar>(total);
    }

    auto operator[](std::size_t i)
    {
      auto const& slice = slices_[i];
      auto* data = buffer_.data() + slice.offset;
      return MdspecTensorView<span_type, const_span_type, HostStorage>{span_type(data, slice.extents),
                                                                       const_span_type(data, slice.extents)};
    }

    auto operator[](std::size_t i) const
    {
      auto const& slice = slices_[i];
      const_span_type span(buffer_.data() + slice.offset, slice.extents);
      return MdspecTensorView<const_span_type, const_span_type, HostStorage>{span, span};
    }
};

// Planning and execution must agree on which terms share their final product.
template <class Storage> inline constexpr bool rabc_sums_intermediates = std::same_as<Storage, HostStorage>;

/// Order and execute already bound, shape-compatible terms.
/// The caller owns the logical keys and the block families. Ordinals and
/// extents must stay fixed, but the schedule never caches input values.
template <class IntermediateStorage, uni20::RealOrComplex Scalar, linalg::KernelBackendSelector ContractionSelector,
          class Products = UnassignedRabcProducts>
class RightFirstRabcSchedule {
    static constexpr bool joined = !std::same_as<Products, UnassignedRabcProducts>;
    static constexpr bool transposed = Products::transposed;
#if UNI20_BACKEND_CUBLAS
    // Compare to the built-in selector, without consulting a user's override.
    using contraction = linalg::contract_op<2, 2, 1>;
    using cuda_selector = decltype(linalg::backend_selector_default<contraction, CudaStorage>::select(
        contraction{}, CudaStorage::backend_selector()));
    static constexpr bool use_grouped = !joined && std::same_as<IntermediateStorage, CudaStorage> &&
                                        cublas::GroupedGemmScalar<Scalar> &&
                                        std::same_as<ContractionSelector, cuda_selector>;
    struct Unused
    {};
    [[no_unique_address]] std::conditional_t<use_grouped, GroupedRabc<Scalar>, Unused> grouped_;
#endif

  public:
    using scalar_type = Scalar;
    using intermediate_type = ColumnMajorTensor<scalar_type, 2, IntermediateStorage>;

    template <class Output, class A, class B, class C>
    RightFirstRabcSchedule(
        linalg::backend_list<RightFirstRabcBackend<IntermediateStorage, ContractionSelector>> selector,
        Output const& output, std::vector<BoundRabcTerm<Scalar>> terms, A const& a, B const& b, C const& c,
        Products products = {})
        : RightFirstRabcSchedule(std::move(std::get<0>(selector.entries).contraction_selector), output,
                                 std::move(terms), a, b, c, products)
    {}

    template <class Output, class A, class B, class C>
    RightFirstRabcSchedule(ContractionSelector selector, Output const& output, std::vector<BoundRabcTerm<Scalar>> terms,
                           A const& a, B const& b, C const& c, Products products = {})
        : selector_(std::move(selector)), bound_terms_(std::move(terms))
    {
      auto const order = [](auto const& t) { return std::tuple{t.r_ordinal, t.a_ordinal, t.b_ordinal, t.c_ordinal}; };
      if constexpr (joined)
      {
        groups_.resize(products.count);
        for (auto const& t : bound_terms_)
          groups_[t.first_product] = {t.b_ordinal, t.c_ordinal};
      }
      else
      {
        std::ranges::stable_sort(bound_terms_, {}, order);
        groups_ = detail::make_right_first_groups(bound_terms_);
      }

      if constexpr (pack_products)
        intermediates_ = PackedRabcProducts<Scalar>(groups_, b, c, transposed);
      else
      {
        intermediates_.reserve(groups_.size());
        for (auto const& group : groups_)
        {
          auto const& b_block = b.block_by_ordinal(group.b_ordinal);
          auto const m = b_block.extent(0);
          auto const n = c.block_by_ordinal(group.c_ordinal).extent(0);
          intermediates_.push_back(detail::make_rabc_intermediate<IntermediateStorage, scalar_type>(
              b_block, transposed ? n : m, transposed ? m : n));
        }
      }

      output_offsets_.assign(output.stored_block_count() + 1, 0);
      for (auto const& term : bound_terms_)
        ++output_offsets_[term.r_ordinal + 1];
      std::partial_sum(output_offsets_.begin(), output_offsets_.end(), output_offsets_.begin());

      // Within one output, terms with the same A share a final product.
      // Their intermediate matrices all have the same logical shape.
      std::size_t largest_sum = 0;
      std::size_t outputs_with_sums = 0;
      output_order_.reserve(output.stored_block_count());
      using policy = typename block_tensor_type_t<Output>::storage_policy::block_execution_policy;
      auto const concurrency = std::same_as<policy, SchedulerBatchBlockExecution> ? async::batch_concurrency() : 1;
      // Only competing workers benefit from scheduling larger outputs first.
      std::vector<long double> output_cost(concurrency > 1 ? output.stored_block_count() : 0);
      for (std::size_t r = 0; r < output.stored_block_count(); ++r)
      {
        auto& entry = output_order_.emplace_back(detail::RightFirstRabcOutput{.ordinal = r});
        bool needs_sum = false;
        auto const last = output_offsets_[r + 1];
        if constexpr (joined)
        {
          // The join already groups by output. Only terms within
          // this output may need reordering after choosing the first site.
          auto run = std::span(bound_terms_).subspan(output_offsets_[r], last - output_offsets_[r]);
          if (!std::ranges::is_sorted(run, {}, order)) std::ranges::sort(run, {}, order);
        }
        for (auto i = output_offsets_[r]; i < last;)
        {
          auto& term = bound_terms_[i];
          auto const& y = intermediates_[term.first_product];
          auto end = i + 1;
          if constexpr (rabc_sums_intermediates<IntermediateStorage>)
          {
            while (end < last && bound_terms_[end].a_ordinal == term.a_ordinal)
              ++end;
            if (end > i + 1)
            {
              needs_sum = true;
              largest_sum = std::max<std::size_t>(largest_sum, y.mdspan().size());
              if (concurrency > 1) output_cost[r] += static_cast<long double>(end - i) * y.mdspan().size();
            }
          }
          term.product_end = end;
          if (concurrency > 1)
          {
            auto const& a_block = a.block_by_ordinal(term.a_ordinal);
            output_cost[r] +=
                static_cast<long double>(a_block.extent(0)) * a_block.extent(1) * y.extent(transposed ? 0 : 1);
          }
          i = end;
        }
        if (needs_sum) entry.workspace = outputs_with_sums++;
      }
#if UNI20_BACKEND_CUBLAS
      if constexpr (use_grouped) grouped_.prepare(groups_, bound_terms_, output_offsets_, a, b, c);
#endif
      if (outputs_with_sums)
      {
        auto const count = std::min(outputs_with_sums, concurrency);
        sums_.reserve(count);
        for (std::size_t i = 0; i < count; ++i)
          sums_.emplace_back(largest_sum);
        share_workspace_ = count < outputs_with_sums;
      }
      if (concurrency > 1)
        std::ranges::stable_sort(output_order_, [&](auto const& lhs, auto const& rhs) {
          return output_cost[lhs.ordinal] > output_cost[rhs.ordinal];
        });
    }

    template <class Output, class A, class B, class C>
    void operator()(Output& output, A const& a, B const& b, C const& c)
    {
#if UNI20_BACKEND_CUBLAS
      if constexpr (use_grouped)
        if (grouped_.try_apply(groups_, bound_terms_, intermediates_, output, a, b, c)) return;
#endif
      using execution_policy = typename block_tensor_type_t<Output>::storage_policy::block_execution_policy;
      constexpr std::array<std::pair<std::size_t, std::size_t>, 1> right_dimensions{std::pair{1U, 1U}};
      detail::execute_rabc_batch(execution_policy{}, groups_.size(), [&](std::size_t group_index) {
        auto const& group = groups_[group_index];
        auto const& b_block = b.block_by_ordinal(group.b_ordinal);
        auto const& c_block = c.block_by_ordinal(group.c_ordinal);
        auto&& product = intermediates_[group_index];
        if constexpr (transposed)
          linalg::contract(selector_, product, scalar_type{1}, c_block, b_block, right_dimensions, scalar_type{});
        else
          linalg::contract(selector_, product, scalar_type{1}, b_block, c_block, right_dimensions, scalar_type{});
      });

      constexpr std::array<std::pair<std::size_t, std::size_t>, 1> left_dimensions{std::pair{1U, transposed ? 1U : 0U}};
      auto const evaluate = [&](std::size_t output_ordinal, std::size_t workspace) {
        auto output_block = output.block_by_ordinal(output_ordinal);
        std::size_t const first = output_offsets_[output_ordinal];
        std::size_t const last = output_offsets_[output_ordinal + 1];
        if (first == last)
        {
          uni20::fill(output_block, scalar_type{});
          return;
        }

        for (std::size_t index = first; index < last; index = bound_terms_[index].product_end)
        {
          auto const& term = bound_terms_[index];
          auto const& a_block = a.block_by_ordinal(term.a_ordinal);
          scalar_type const beta = index == first ? scalar_type{} : scalar_type{1};
          if constexpr (rabc_sums_intermediates<IntermediateStorage>)
          {
            if (term.product_end > index + 1)
            {
              auto const sum = this->sum_intermediates(sums_[workspace], index, term.product_end, a_block, output_block,
                                                       index != first);
              linalg::contract(selector_, output_block, scalar_type{1}, a_block, sum, left_dimensions, beta);
              continue;
            }
          }
          linalg::contract(selector_, output_block, term.coefficient, a_block, intermediates_[term.first_product],
                           left_dimensions, beta);
        }
      };

      if (!share_workspace_)
      {
        // Each output needing a sum has its own buffer. Keep scheduling
        // individual outputs, even when only a few of them need sums.
        detail::execute_rabc_batch(execution_policy{}, output_order_.size(), [&](std::size_t i) {
          evaluate(output_order_[i].ordinal, output_order_[i].workspace);
        });
      }
      else
      {
        // Even a single buffer must run inside the scheduler's arena.
        // A batch item owns a buffer until it finishes. Claim the heaviest
        // remaining output after each block without relying on thread IDs.
        if (sums_.size() == 1)
        {
          detail::execute_rabc_batch(execution_policy{}, 1, [&](std::size_t) {
            for (auto const& entry : output_order_)
              evaluate(entry.ordinal, 0);
          });
          return;
        }
        std::atomic<std::size_t> next{0};
        detail::execute_rabc_batch(execution_policy{}, sums_.size(), [&](std::size_t workspace) {
          for (;;)
          {
            auto const i = next.fetch_add(1, std::memory_order_relaxed);
            if (i >= output_order_.size()) break;
            evaluate(output_order_[i].ordinal, workspace);
          }
        });
      }
    }

    /// \brief Return the number of retained `(B,C)` intermediate blocks.
    [[nodiscard]] auto intermediate_count() const noexcept -> std::size_t { return groups_.size(); }

  private:
    // Only our own compact host intermediates use this linear traversal.
    // User blocks still go through the selected dense contraction backend.
    template <class Left, class Output>
    auto sum_intermediates(HostBuffer<scalar_type>& buffer, std::size_t first, std::size_t last, Left const& a,
                           Output const& output, bool accumulate) const
    {
      auto const& y = intermediates_[bound_terms_[first].first_product];
      using span_type = decltype(y.mdspan());
      static_assert(DefaultAccessorMdspanLike<span_type> && span_type::is_always_exhaustive());
      using view_type = MdspecTensorView<span_type, span_type, HostStorage>;
      typename view_type::precision_source_type precision;
      if constexpr (has_runtime_precision_v<scalar_type>)
      {
        auto p = common_default_precision(a, y);
        for (auto i = first + 1; i < last; ++i)
          p = common_precision(p, precision_of(intermediates_[bound_terms_[i].first_product]));
        if (accumulate) p = common_precision(p, precision_of(output));
        buffer.reset_precision(p);
        precision = typename view_type::precision_source_type(buffer);
      }

      // Keep the destination chunk hot while visiting every source in plan
      // order. The first source overwrites the previous contents of scratch.
      constexpr std::size_t chunk = 16384 / sizeof(scalar_type);
      std::size_t const size = y.mdspan().size();
      for (std::size_t start = 0; start < size; start += chunk)
      {
        auto const count = std::min(chunk, size - start);
        auto* const z = buffer.data() + start;
        for (auto i = first; i < last; ++i)
        {
          auto const* const x = intermediates_[bound_terms_[i].first_product].mdspan().data_handle() + start;
          auto const f = [&] {
            if constexpr (has_runtime_precision_v<scalar_type>)
              return scalar_at_precision<scalar_type>(bound_terms_[i].coefficient, buffer.default_precision());
            else
              return bound_terms_[i].coefficient;
          }();
#if UNI20_BACKEND_BLAS
          if constexpr (uni20::detail::has_builtin_blas_real_backend_v<scalar_type> ||
                        uni20::detail::has_builtin_blas_complex_backend_v<scalar_type>)
          {
            // Avoid provider overhead on tiny blocks and short tails.
            static_assert(std::in_range<blas_int>(chunk));
            if (count >= 64)
            {
              if (i == first) std::fill_n(z, count, scalar_type{});
              uni20::blas::axpy(static_cast<blas_int>(count), f, x, 1, z, 1);
              continue;
            }
          }
#endif
          if (i == first)
            for (std::size_t j = 0; j < count; ++j)
              z[j] = f * x[j];
          else
            for (std::size_t j = 0; j < count; ++j)
              z[j] += f * x[j];
        }
      }
      span_type const sum{buffer.data(), y.mdspan().mapping()};
      return view_type{sum, sum, precision};
    }

    ContractionSelector selector_;
    std::vector<detail::BoundRabcTerm<scalar_type>> bound_terms_;
    std::vector<detail::RightFirstRabcGroup> groups_;
    static constexpr bool pack_products =
        joined && rabc_sums_intermediates<IntermediateStorage> && !has_runtime_precision_v<Scalar>;
    std::conditional_t<pack_products, PackedRabcProducts<Scalar>, std::vector<intermediate_type>> intermediates_;
    std::vector<std::size_t> output_offsets_;
    std::vector<detail::RightFirstRabcOutput> output_order_;
    std::vector<HostBuffer<scalar_type>> sums_;
    bool share_workspace_ = false;
};

} // namespace detail

/// \brief Prepared right-first executor for one fixed R/A/B/C structure.
/// \details Construction binds logical keys to storage ordinals, validates
///          dense extents and schedules the distinct `(B,C)` products and
///          output blocks. On the host, each `(R,A)` group uses one final
///          product. Preparation allocates the intermediates and any sum
///          buffers. The prepared object is tied to the plan and block
///          structures used at construction and is not safe for concurrent
///          execution.
/// \tparam IntermediateStorage Dense storage policy used for retained intermediates.
/// \tparam Plan Execution-neutral logical coefficient plan.
/// \tparam ContractionSelector Dense contraction backend selector.
template <class IntermediateStorage, RabcPlan Plan, linalg::KernelBackendSelector ContractionSelector>
class PreparedRightFirstRabcContraction {
  public:
    using plan_type = std::remove_cvref_t<Plan>;
    using scalar_type = typename plan_type::scalar_type;
    using contraction_selector_type = ContractionSelector;

    using intermediate_type = ColumnMajorTensor<scalar_type, 2, IntermediateStorage>;

    /// \brief Compile a fixed execution schedule and allocate its workspace.
    /// \param selector Dense contraction selector retained for every application.
    /// \param output Prototype defining output block ordinals and extents.
    /// \param plan Execution-neutral coefficient plan retained by value.
    /// \param a Prototype left block family.
    /// \param b Prototype center block family.
    /// \param c Prototype right block family.
    template <detail::WritableRabcTensor Output, detail::ReadableRabcTensor A, detail::ReadableRabcTensor B,
              detail::ReadableRabcTensor C>
      requires detail::CompatibleRabcOperands<Output, plan_type, A, B, C>
    PreparedRightFirstRabcContraction(contraction_selector_type selector, Output const& output, plan_type plan,
                                      A const& a, B const& b, C const& c)
        : plan_(std::move(plan)),
          schedule_(std::move(selector), output, detail::bind_rabc_operands(output, plan_, a, b, c), a, b, c)
    {}

    /// \brief Execute using the retained schedule and workspace.
    /// \pre All operands have the same stored logical-key sequences and dense
    ///      extents supplied at construction, and output storage does not
    ///      overlap an input.
    /// \param output Fixed-structure output block family.
    /// \param a Left block family matching the prepared prototype.
    /// \param b Center block family matching the prepared prototype.
    /// \param c Right block family matching the prepared prototype.
    template <detail::WritableRabcTensor Output, detail::ReadableRabcTensor A, detail::ReadableRabcTensor B,
              detail::ReadableRabcTensor C>
      requires detail::CompatibleRabcOperands<Output, plan_type, A, B, C>
    void operator()(Output& output, A const& a, B const& b, C const& c)
    {
      schedule_(output, a, b, c);
    }

    /// \brief Return the number of retained `(B,C)` intermediate blocks.
    [[nodiscard]] auto intermediate_count() const noexcept -> std::size_t { return schedule_.intermediate_count(); }

    /// \brief Return the immutable execution-neutral coefficient plan.
    [[nodiscard]] auto plan() const noexcept -> plan_type const& { return plan_; }

  private:
    plan_type plan_;
    detail::RightFirstRabcSchedule<IntermediateStorage, scalar_type, ContractionSelector> schedule_;
};

/// \brief Report right-first eligibility for matrix-block operands.
template <class IntermediateStorage, class ContractionSelector, detail::WritableRabcTensor Output, RabcPlan Plan,
          detail::ReadableRabcTensor A, detail::ReadableRabcTensor B, detail::ReadableRabcTensor C>
  requires detail::CompatibleRabcOperands<Output, Plan, A, B, C>
consteval auto kernel_accepts_types(RightFirstRabcBackend<IntermediateStorage, ContractionSelector> const&,
                                    rabc_contract_op const&, Output&, Plan const&, A const&, B const&, C const&)
{
  using scalar_type = typename std::remove_cvref_t<Plan>::scalar_type;
  if constexpr (detail::right_first_types_compatible<IntermediateStorage, ContractionSelector, Output, scalar_type, A,
                                                     B, C>())
    return linalg::kernel_types_yes;
  else
    return linalg::kernel_types_no;
}

/// \brief Execute a storage-domain right-first R/A/B/C contraction.
template <class IntermediateStorage, class ContractionSelector, class Output, class Plan, class A, class B, class C>
auto try_kernel(RightFirstRabcBackend<IntermediateStorage, ContractionSelector> const& backend, rabc_contract_op const&,
                Output& output, Plan const& plan, A const& a, B const& b, C const& c) -> linalg::KernelAttempt
{
  PreparedRightFirstRabcContraction<IntermediateStorage, std::remove_cvref_t<Plan>, ContractionSelector> prepared(
      backend.contraction_selector, output, plan, a, b, c);
  prepared(output, a, b, c);
  return linalg::KernelAttempt::success;
}

} // namespace uni20::tensor_network
