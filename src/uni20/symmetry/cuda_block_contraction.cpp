#include <uni20/symmetry/cuda_block_contraction.hpp>

#include <uni20/backend/cuda/stream_allocation.hpp>
#include <uni20/linalg/backends/cuda/segmented_copy.hpp>

namespace uni20::detail::cuda_block_contraction
{
namespace
{
// Choose the nearest internal slice boundary to the midpoint. A slice
// starts at zero only if it is the first one in this piece.
std::size_t bisect(Product const& p, bool rows)
{
  auto const extent = rows ? p.m : p.n;
  std::size_t cut = 0;
  for (auto const& block : rows ? p.left : p.right)
  {
    auto const at = rows ? block.row : block.column;
    if (std::min(at, extent - at) > std::min(cut, extent - cut)) cut = at;
  }
  return cut;
}

void split_blocks(std::vector<Block>& lower, std::vector<Block>& upper, std::size_t Block::*axis, std::size_t cut)
{
  auto first = std::partition(lower.begin(), lower.end(), [=](Block const& block) { return block.*axis < cut; });
  upper.assign(first, lower.end());
  lower.erase(first, lower.end());
  for (auto& block : upper)
    block.*axis -= cut;
}

std::size_t aligned(std::size_t size, std::size_t alignment) { return (size + alignment - 1) / alignment * alignment; }

// Splitting M or N keeps all K contributions in one GEMM per output
// element. The operand on the other axis is copied into both pieces.
bool split_charge(Product& p, std::size_t limit, std::size_t alignment, std::vector<Product>& pieces)
{
  if (p.output.empty()) return true;
  // All three dimensions fit a cuBLAS int.
  p.b = aligned(p.m * p.k, alignment);
  p.c = p.b + aligned(p.k * p.n, alignment);
  if (p.c + aligned(p.m * p.n, alignment) <= limit)
  {
    pieces.push_back(std::move(p));
    return true;
  }

  bool rows = p.m >= p.n;
  auto cut = bisect(p, rows);
  if (!cut)
  {
    rows = !rows;
    cut = bisect(p, rows);
    if (!cut) return false;
  }

  Product upper;
  upper.k = p.k;
  if (rows)
  {
    upper.m = p.m - cut;
    p.m = cut;
    upper.n = p.n;
    split_blocks(p.left, upper.left, &Block::row, cut);
    upper.right = p.right;
  }
  else
  {
    upper.n = p.n - cut;
    p.n = cut;
    upper.m = p.m;
    split_blocks(p.right, upper.right, &Block::column, cut);
    upper.left = p.left;
  }
  split_blocks(p.output, upper.output, rows ? &Block::row : &Block::column, cut);
  return split_charge(p, limit, alignment, pieces) && split_charge(upper, limit, alignment, pieces);
}
} // namespace

bool add_charge(Plan& plan, Product&& charge, std::size_t limit, std::size_t alignment, bool holes)
{
  auto const first = plan.products.size();
  if (!split_charge(charge, limit, alignment, plan.products))
  {
    plan.products.resize(first);
    return false;
  }
  for (auto i = first; i < plan.products.size(); ++i)
  {
    auto& p = plan.products[i];
    auto const size = p.c + aligned(p.m * p.n, alignment);
    if (plan.groups.empty() || size > limit - plan.groups.back().elements) plan.groups.push_back({i, i, 0, false});
    auto& group = plan.groups.back();
    p.a = group.elements;
    p.b += p.a;
    p.c += p.a;
    group.elements += size;
    group.end = i + 1;
    group.holes |= holes;
    plan.peak = std::max(plan.peak, group.elements);
  }
  return true;
}

template <cublas::CublasScalar Scalar>
void execute(Plan const& plan, std::vector<Transfers<Scalar>> transfers, cuda::DeviceResources& resources)
{
  auto execution = cublas::execution_pool(resources).acquire();
  auto const& stream = execution.stream();
  cuda::ScopedDevice guard(stream.device());
  bool const pools = resources.device().capabilities().memory_pools_supported;
  cuda::StreamAllocation<Scalar> scratch(stream, plan.peak, pools);
  auto* data = scratch.data();

  // Multiple blocks can share a completion ledger. Bind all pointers before
  // submitting any work and publish just one completion after the last group.
  std::size_t blocks = 0;
  for (auto const& t : transfers)
    blocks += t.pack.views.size() + t.unpack.views.size();
  copy::SegmentedCopyAccess<Scalar> accesses(stream, blocks);
  for (auto& t : transfers)
    for (std::size_t i = 0; i < t.unpack.views.size(); ++i)
    {
      auto& segment = t.unpack.table.segments[i];
      segment.destination = accesses.destination(t.unpack.views[i]);
      segment.source = data;
    }
  for (auto& t : transfers)
    for (std::size_t i = 0; i < t.pack.views.size(); ++i)
    {
      auto& segment = t.pack.table.segments[i];
      segment.source = accesses.source(t.pack.views[i]);
      segment.destination = data;
    }
  constexpr auto representation = copy::copy_representation<Scalar>();
  for (std::size_t g = 0; g < plan.groups.size(); ++g)
  {
    auto const& group = plan.groups[g];
    if (group.holes)
      cuda::check(cudaMemsetAsync(data, 0, group.elements * sizeof(Scalar), stream.native_handle()),
                  "clear missing CUDA blocks", stream.device());
    copy::enqueue_segmented_copy(std::move(transfers[g].pack.table), representation, stream, pools);
    for (auto i = group.first; i < group.end; ++i)
    {
      auto const& p = plan.products[i];
      auto const m = static_cast<int>(p.m), n = static_cast<int>(p.n), k = static_cast<int>(p.k);
      cublas::gemm(execution, 'N', 'N', m, n, k, Scalar{1}, data + p.a, m, data + p.b, k, Scalar{0}, data + p.c, m);
    }
    copy::enqueue_segmented_copy(std::move(transfers[g].unpack.table), representation, stream, pools);
  }
  std::move(accesses).release();
}

template void execute<float>(Plan const&, std::vector<Transfers<float>>, cuda::DeviceResources&);
template void execute<double>(Plan const&, std::vector<Transfers<double>>, cuda::DeviceResources&);
template void execute<cfloat>(Plan const&, std::vector<Transfers<cfloat>>, cuda::DeviceResources&);
template void execute<cdouble>(Plan const&, std::vector<Transfers<cdouble>>, cuda::DeviceResources&);
} // namespace uni20::detail::cuda_block_contraction
