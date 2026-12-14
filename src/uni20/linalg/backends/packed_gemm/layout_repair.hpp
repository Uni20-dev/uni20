/**
 * \file layout_repair.hpp
 * \brief Shared host GEMM layouts for an ordered set of block products.
 */
#pragma once

#include <uni20/linalg/backends/packed_gemm/contract.hpp>

#if UNI20_BACKEND_BLAS
#include <uni20/linalg/blas/gemm.hpp>
#include <uni20/storage/host_storage.hpp>

#include <algorithm>
#include <cstddef>
#include <functional>
#include <limits>
#include <span>
#include <vector>

namespace uni20::linalg::detail::packed_contraction
{
// Each ordinal denotes the same logical block throughout one contraction.
// Different ordinals may have different extents, strides and leading dimensions.
inline constexpr std::size_t not_cached = std::numeric_limits<std::size_t>::max();

template <std::size_t Rank> struct BlockLayout
{
    std::size_t uses = 0;
    OperandPlan<Rank> plan{};
    std::size_t offset = not_cached;
};

template <class S, std::size_t Rank> auto block_workspace(S* data, auto const& block, OperandPlan<Rank> const& plan)
{
  using Shape = dextents<index_type, Rank>;
  return mdspan<S, Shape, layout_stride>{data,
                                         layout_stride::mapping<Shape>{Shape{block.extents()}, plan.scratch_strides}};
}

// A single order across products is what makes a packed block reusable. Sample
// the largest participating block to avoid letting singleton axes decide order.
// This choice affects cost only. Check the actual layout of every used block.
template <class Blocks, class Get> auto representative(Blocks const& blocks, Get get)
{
  std::size_t largest = 0, best = 0;
  for (std::size_t i = 0; i < blocks.size(); ++i)
    if (blocks[i].uses)
    {
      auto size = static_cast<std::size_t>(get(i).size());
      if (size > largest)
      {
        largest = size;
        best = i;
      }
    }
  return get(best);
}

struct PackCandidate
{
    std::size_t uses;
    std::size_t elements;
    std::size_t* offset;
};

// Retain all reused inputs if possible. Under pressure reserve two local
// packs first, then prefer the highest number of reads per byte stored.
inline std::size_t assign_packs(std::vector<PackCandidate>& candidates, std::size_t budget, std::size_t local)
{
  auto remaining = budget;
  for (auto const& entry : candidates)
  {
    if (entry.elements > remaining)
    {
      budget -= local;
      std::ranges::stable_sort(candidates, std::greater{}, &PackCandidate::uses);
      break;
    }
    remaining -= entry.elements;
  }
  std::size_t used = 0;
  for (auto const& entry : candidates)
    if (entry.elements <= budget - used)
    {
      *entry.offset = used;
      used += entry.elements;
    }
  return used;
}

// Each binding joins a left suffix to a right prefix. The output getter
// exposes the logical left-then-right free axes. The offsets delimit stable
// reduction groups, with one destination block per group. A decline must
// leave all blocks untouched for ordinary per-product dispatch.
template <std::size_t K, bool Parallel, class Bindings, class GetLeft, class GetRight, class GetOutput, class Batch>
bool try_grouped(PackedGemmContractionBackend<BlasBackend> const& backend, Bindings const& bindings,
                 std::span<std::size_t const> groups, std::size_t left_count, GetLeft left, std::size_t right_count,
                 GetRight right, GetOutput output, Batch batch)
{
  using A = decltype(left(0));
  using B = decltype(right(0));
  using C = decltype(output(0));
  using S = typename C::value_type;
  constexpr auto M = A::rank() - K;
  constexpr auto N = B::rank() - K;
  if (bindings.size() < 2) return false;
  auto const count = groups.size() - 1;

  std::vector<BlockLayout<A::rank()>> a(left_count);
  std::vector<BlockLayout<B::rank()>> b(right_count);
  for (auto const& item : bindings)
  {
    ++a[item.left_ordinal].uses;
    ++b[item.right_ordinal].uses;
  }
  auto sample_a = representative(a, left);
  auto sample_b = representative(b, right);
  auto m = axes_from<M>(0), cm = axes_from<M>(0);
  auto n = axes_from<N>(K), cn = axes_from<N>(M);
  auto ka = axes_from<K>(M), kb = axes_from<K>(0);
  if constexpr (M > 1) order_by(sample_a, m, cm);
  if constexpr (N > 1) order_by(sample_b, n, cn);
  // Prefer the K order of the side with more blocks to leave it in place.
  if (left_count >= right_count)
    order_by(sample_a, ka, kb);
  else
    order_by(sample_b, kb, ka);

  // A split reduction is the case where a batch over free axes cannot
  // generally replace packing. Leave jointly contiguous reductions alone.
  bool split = false;
  std::vector<PackCandidate> candidates;
  auto prepare = [&](auto& inputs, auto get, auto rows, auto cols, auto k) {
    std::size_t biggest = 0, single = 0;
    for (std::size_t i = 0; i < inputs.size(); ++i)
    {
      auto& entry = inputs[i];
      if (!entry.uses) continue;
      auto src = get(i);
      if (!supported_mapping(src)) return std::pair{not_cached, not_cached};
      split |= !group(src, k).contiguous;
      entry.plan = operand(src, rows, cols);
      auto size = entry.plan.elements;
      if (size)
      {
        biggest = std::max(biggest, size);
        if (entry.uses == 1)
          single = std::max(single, size);
        else
          candidates.push_back({entry.uses, size, &entry.offset});
      }
    }
    return std::pair{biggest, single};
  };
  auto const [max_a, single_a] = prepare(a, left, m, ka, ka);
  auto const [max_b, single_b] = prepare(b, right, kb, n, kb);
  if (!split || max_a == not_cached || max_b == not_cached) return false;

  auto destination = [&](std::size_t g) { return output(bindings[groups[g]].result_ordinal); };
  std::vector<OperandPlan<C::rank()>> c(count);
  std::size_t max_c = 0;
  for (std::size_t g = 0; g < count; ++g)
  {
    auto dst = destination(g);
    if (!supported_mapping(dst)) return false;
    c[g] = operand(dst, cm, cn);
    max_c = std::max(max_c, c[g].elements);
  }

  // The prospective compact descriptors are for metadata probes only.
  using Read = mdspan<S const, dextents<index_type, 2>, layout_stride>;
  using Write = mdspan<S, dextents<index_type, 2>, layout_stride>;
  for (std::size_t g = 0; g < count; ++g)
  {
    auto mc = matrix<Write>(destination(g), c[g]);
    for (std::size_t i = groups[g]; i < groups[g + 1]; ++i)
    {
      auto const& item = bindings[i];
      auto ma = matrix<Read>(left(item.left_ordinal), a[item.left_ordinal].plan);
      auto mb = matrix<Read>(right(item.right_ordinal), b[item.right_ordinal].plan);
      if (packed_gemm_probe(backend.gemm_backend, S{}, mc, ma, mb) != KernelAttempt::success) return false;
    }
  }

  auto const limit = backend.max_scratch_bytes / sizeof(S);
  if (max_c > limit || max_a > limit - max_c || max_b > limit - max_c - max_a) return false;
  auto const cached =
      assign_packs(candidates, limit - max_c - single_a - single_b, max_a - single_a + max_b - single_b);
  auto uncached = [](auto const& blocks) {
    std::size_t biggest = 0;
    for (auto const& entry : blocks)
      if (entry.offset == not_cached) biggest = std::max(biggest, entry.plan.elements);
    return biggest;
  };
  auto const local_a = uncached(a), local_b = uncached(b);
  auto const stride = local_a + local_b + max_c;
  // Each simultaneous group gets a disjoint scratch interval. Serial
  // storage reuses one interval for all groups, including large outputs.
  std::size_t lanes = 1;
  if constexpr (Parallel) lanes = stride ? std::min(count, (limit - cached) / stride) : count;
  HostBuffer<S> scratch(cached + lanes * stride);

  auto pack = [&](auto const& entry, auto src, S* data) {
    auto dst = block_workspace(data, src, entry.plan);
    copy<HostStorage>(dst, src);
  };
  // The packing batch completes before any group reads shared scratch.
  if (cached)
    batch(a.size() + b.size(), [&](std::size_t i) {
      if (i < a.size())
      {
        if (a[i].offset != not_cached) pack(a[i], left(i), scratch.data() + a[i].offset);
      }
      else
      {
        i -= a.size();
        if (b[i].offset != not_cached) pack(b[i], right(i), scratch.data() + b[i].offset);
      }
    });

  auto input = [&](auto const& entry, auto src, S* local) {
    if (!entry.plan.elements) return matrix<Read>(src, entry.plan);
    auto data = entry.offset == not_cached ? local : scratch.data() + entry.offset;
    if (entry.offset == not_cached) pack(entry, src, data);
    return matrix<Read>(block_workspace(data, src, entry.plan), entry.plan);
  };
  auto execute = [&](std::size_t g, std::size_t lane) {
    auto dst = destination(g);
    auto* local = scratch.data() + cached + lane * stride;
    auto* result = local + local_a + local_b;
    auto mc = c[g].elements ? matrix<Write>(block_workspace(result, dst, c[g]), c[g]) : matrix<Write>(dst, c[g]);
    for (auto i = groups[g]; i < groups[g + 1]; ++i)
    {
      auto const& item = bindings[i];
      auto ma = input(a[item.left_ordinal], left(item.left_ordinal), local);
      auto mb = input(b[item.right_ordinal], right(item.right_ordinal), local + local_a);
      dispatch_kernel(backend.gemm_backend, gemm_op{}, mc, S{1}, ma, mb, i == groups[g] ? S{} : S{1});
    }
    if (c[g].elements)
    {
      auto src = block_workspace(static_cast<S const*>(result), dst, c[g]);
      copy<HostStorage>(dst, src);
    }
  };
  if constexpr (Parallel)
  {
    for (std::size_t start = 0; start < count; start += lanes)
      batch(std::min(lanes, count - start), [&](std::size_t lane) { execute(start + lane, lane); });
  }
  else
    for (std::size_t g = 0; g < count; ++g)
      execute(g, 0);
  return true;
}
} // namespace uni20::linalg::detail::packed_contraction
#endif
