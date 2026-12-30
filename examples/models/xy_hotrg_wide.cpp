// The flow and the dense comparison of the XY HOTRG program in fp80 and mpreal. These two types have a
// source file of their own to bound the memory that compiling one file needs.
#include "xy_hotrg_flow.hpp"

#include <stdexcept>

namespace uni20::examples::xy_hotrg
{
namespace
{
#if UNI20_HAS_MPLAPACK_FLOAT80 || UNI20_HAS_MPLAPACK_MPREAL
template <class R> int run(options const& o, outputs& out, uni20::Precision p)
{
  if (o.dense) return run_dense<R>(o, out, p);
  if (o.block_threads) return run_flow<R>(o, out, p, xy_model::block_vertex<R, ParallelPackedSparseBlockStorage<>>);
  return run_flow<R>(o, out, p, xy_model::block_vertex<R>);
}
#endif
} // namespace

int calculate_wide(options const& o, [[maybe_unused]] outputs& out)
{
#if UNI20_HAS_MPLAPACK_FLOAT80
  if (o.precision == "fp80") return run<float80>(o, out, uni20::native_precision<float80>());
#endif
#if UNI20_HAS_MPLAPACK_MPREAL
  if (o.precision == "mpreal") return run<mpreal>(o, out, uni20::Precision::bits(o.bits.value_or(128)));
#endif
  throw std::invalid_argument("unsupported precision " + o.precision + " in this build");
}
} // namespace uni20::examples::xy_hotrg
