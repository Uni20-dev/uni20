#include <uni20/symmetry/qnum.hpp>

#include <benchmark/benchmark.h>

namespace
{
using namespace uni20::symmetry;

// Three spin halves coupled to spin one half. The spectator charges are
// (1,-1,2) with output 2, so the product uses distinct packed keys.
template <bool Product, bool Matrix> void SymbolLookup(benchmark::State& state)
{
  Symmetry const sym(Product ? "S:SU(2),N:U(1)" : "S:SU(2)");
  auto label = [&](int j, int n) {
    SU2 const spin{uni20::from_twice(j)};
    if constexpr (Product)
      return make_qnum(sym, {{"S", spin}, {"N", n}});
    else
      return make_qnum(sym, {{"S", spin}});
  };
  auto const a = label(1, 1), b = label(1, -1), c = label(1, 2), d = label(1, 2);
  auto const e = label(0, 0), f = label(2, 1);
  auto const table = sym.symbols<double>();
  // Prime the two stores with 256 other keys before timing one hot entry.
  auto const unit = QNum::identity(sym);
  for (int j = 0; j < 256; ++j)
  {
    auto const x = label(j, 0);
    table.F_matrix(x, unit, unit, x);
  }
  auto lookup = [&] {
    if constexpr (Matrix)
      return table.F_matrix(a, b, c, d);
    else
      return table.F(a, b, c, d, e, f);
  };
  auto warm = lookup();
  benchmark::DoNotOptimize(warm);
  for (auto _ : state)
  {
    auto value = lookup();
    benchmark::DoNotOptimize(value);
  }
}

BENCHMARK_TEMPLATE(SymbolLookup, false, false)->Name("Symbols/SU2/F");
BENCHMARK_TEMPLATE(SymbolLookup, false, true)->Name("Symbols/SU2/F_matrix");
BENCHMARK_TEMPLATE(SymbolLookup, true, false)->Name("Symbols/SU2xU1/F");
BENCHMARK_TEMPLATE(SymbolLookup, true, true)->Name("Symbols/SU2xU1/F_matrix");
} // namespace
