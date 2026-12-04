#include "tiled_permutation.hpp"
#include <uni20/async/debug_scheduler.hpp>

namespace uni20::linalg::tiled_detail
{
void run_isolated_batches(std::size_t count, std::function<void(std::size_t)> const& run)
{
  async::execute_batch(count, run, async::BatchIsolation::isolated);
}
} // namespace uni20::linalg::tiled_detail
