#include "blas.hpp"

#include <uni20/async/debug_scheduler.hpp>

#include <utility>

namespace uni20::linalg::detail::looped_gemm_contraction_backend
{
std::size_t Schedule::concurrency() { return async::batch_concurrency(); }

void Schedule::run(gemm_batch_op batch, std::size_t reuse, Product const& product)
{
  std::vector<extent_strides<3>> axes;
  axes.reserve(outer.size() + 1);
  axes.emplace_back(batch.count, batch.output_stride, batch.lhs_stride, batch.rhs_stride);
  axes.insert(axes.end(), outer.begin(), outer.end());
  // The first axis varies fastest. Keep a staged input fixed where possible,
  // then put nearby output slices in the same range. Otherwise interleaved
  // matrices can make every participant write to the same set of pages.
  if (groups > 1)
    std::ranges::sort(
        axes, {}, [=](auto const& axis) { return std::pair{reuse != 0 && axis.strides[reuse] != 0, axis.strides[0]}; });

  auto const width = products / groups;
  auto const extra = products % groups;
  auto run_group = [&](std::size_t group) {
    auto const first = group * width + std::min(group, extra);
    auto const end = first + width + (group < extra);
    std::array<index_type, 3> previous{};
    for (auto i = first; i < end; ++i)
    {
      auto const offsets = contraction_strides::offsets_for(axes, i);
      product(group, offsets, i == first || offsets[1] != previous[1], i == first || offsets[2] != previous[2]);
      previous = offsets;
    }
  };
  if (groups == 1)
    run_group(0);
  else
    async::execute_batch(groups, run_group, async::BatchIsolation::isolated);
  submitted = true;
}
} // namespace uni20::linalg::detail::looped_gemm_contraction_backend
