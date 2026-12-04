#include <uni20/linalg/backends/blas/gemm_batch.hpp>
#include <uni20/backend/blas/threading.hpp>

#include <benchmark/benchmark.h>

#include <algorithm>
#include <array>
#include <concepts>
#include <string>
#include <vector>

namespace
{
using namespace uni20;
using namespace uni20::linalg;
using uni20::linalg::detail::blas_backend::GemmBatchCall;

template <class S> void measure(benchmark::State& state, GemmBatchCall path, bool hotrg)
{
#if UNI20_BACKEND_BLIS || UNI20_BACKEND_OPENBLAS
  uni20::blas::detail::initialize_blas_threads();
#endif
  auto const n = static_cast<std::size_t>(state.range(0));
  auto const count = static_cast<std::size_t>(state.range(1));
  auto const entries = n * n;
  gemm_batch_op const batch{count, entries, hotrg ? 0 : entries, hotrg ? n : entries};
  std::vector<S> a(count * entries, S(1)), b((hotrg ? 1 : count) * entries, S(2)), c(count * entries);
  using Extents = dextents<index_type, 2>;
  using Mapping = layout_stride::mapping<Extents>;
  auto map = [&](std::size_t ld) {
    return Mapping{Extents{n, n}, std::array<index_type, 2>{1, static_cast<index_type>(ld)}};
  };
  mdspan<S const, Extents, layout_stride> lhs(a.data(), map(n)), rhs(b.data(), map(n));
  mdspan<S, Extents, layout_stride> out(c.data(), map(hotrg ? n * count : n));
  auto preparation = linalg::blas::detail::prepare_gemm<S>(out, lhs, rhs);
  if (!preparation.plan.has_work || preparation.plan.swapped_inputs)
  {
    state.SkipWithError("could not prepare a column-major GEMM");
    return;
  }
  auto submit = [&] {
    if (path == GemmBatchCall::loop)
    {
      linalg::detail::blas_backend::run_prepared_batch_loop(batch, preparation.plan, S(1), S(0));
      return true;
    }
#if UNI20_USE_CBLAS_GEMM_BATCH || UNI20_USE_CBLAS_GEMM_BATCH_STRIDED
    return linalg::detail::blas_backend::try_native_batch(batch, preparation.plan, S(1), S(0), path) == path;
#else
    return false;
#endif
  };
  if (!submit())
  {
    state.SkipWithError("requested provider call declined");
    return;
  }
  if (!std::ranges::all_of(c, [=](S value) { return value == S(2 * n); }))
  {
    state.SkipWithError("incorrect batch result");
    return;
  }
  for (auto _ : state)
  {
    if (!submit())
    {
      state.SkipWithError("requested provider call declined");
      break;
    }
    benchmark::ClobberMemory();
  }
}

template <class S> void register_cases(std::string scalar)
{
  // Compare paths consecutively for each shape so that host load and clock
  // changes across a long sweep affect both sides of a comparison similarly.
  for (int n : {4, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512})
    for (int count : {2, 3, 4, 5, 6, 8, 16, 32, 128})
      for (bool hotrg : {false, true})
      {
        // Larger HOTRG batches reproduce the double-precision sector contraction.
        if (count > 16 && (!std::same_as<S, double> || !hotrg || n < 128 || n > 256)) continue;
        auto add = [&](char const* name, GemmBatchCall path) {
          auto label = scalar + (hotrg ? "/hotrg/" : "/packed/") + name;
          benchmark::RegisterBenchmark(label.c_str(), &measure<S>, path, hotrg)->Args({n, count})->UseRealTime();
        };
        add("loop", GemmBatchCall::loop);
#if UNI20_USE_CBLAS_GEMM_BATCH
        add("grouped", GemmBatchCall::grouped);
#endif
#if UNI20_USE_CBLAS_GEMM_BATCH_STRIDED
        if (!hotrg) add("strided", GemmBatchCall::strided);
#endif
      }
}
[[maybe_unused]] auto const registered = [] {
  register_cases<float>("float");
  register_cases<double>("double");
  register_cases<cfloat>("cfloat");
  register_cases<cdouble>("cdouble");
  return true;
}();
} // namespace
