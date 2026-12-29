#include <uni20/symmetry/cuda_block_contraction.hpp>

#include <uni20/backend/cuda/stream_allocation.hpp>
#include <uni20/linalg/backends/cuda/segmented_copy.hpp>

namespace uni20::detail::cuda_block_contraction
{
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
