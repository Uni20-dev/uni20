#include "segmented_copy.hpp"

#include <uni20/backend/cuda/stream_allocation.hpp>

namespace uni20::linalg::detail::cuda_reference
{
namespace
{
void CUDART_CB release_copy_table(void* data) noexcept { delete static_cast<SegmentedCopyTable*>(data); }
} // namespace

void enqueue_segmented_copy(SegmentedCopyTable table, CopyRepresentation representation, cuda::Stream const& stream,
                            bool pools)
{
  if (table.segments.empty()) return;
  auto host = std::make_unique<SegmentedCopyTable>(std::move(table));
  cuda::StreamAllocation<CopySegment> segments(stream, host->segments.size(), pools);
  cuda::StreamAllocation<CopyAxis> axes(stream, host->axes.size(), pools);
  auto const handle = stream.native_handle();
  auto const device = stream.device();
  try
  {
    auto upload = [&]<class T>(T* dst, std::vector<T> const& src) {
      if (!src.empty())
        cuda::check(cudaMemcpyAsync(dst, src.data(), sizeof(T) * src.size(), cudaMemcpyHostToDevice, handle),
                    "upload CUDA segmented copy descriptors", device);
    };
    upload(segments.data(), host->segments);
    upload(axes.data(), host->axes);
    launch_segmented_copy(segments.data(), host->segments.size(), axes.data(), host->segments.back().end,
                          representation, handle, device);
    // The callback owns only ordinary host memory. Device tables are freed
    // in stream order by StreamAllocation.
    cuda::check(cudaLaunchHostFunc(handle, release_copy_table, host.get()), "release CUDA segmented copy descriptors",
                device);
    host.release();
  }
  catch (...)
  {
    cuda::detail::synchronize_after_failed_publication(stream, "release CUDA segmented copy descriptors");
    throw;
  }
}
} // namespace uni20::linalg::detail::cuda_reference
