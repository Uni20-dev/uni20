#include <uni20/symmetry/qnum.hpp>

#include <benchmark/benchmark.h>

namespace
{
using namespace uni20::symmetry;

struct Labels
{
    QNum a, b, c, d, e, f;
};

constexpr auto entry = [](SymbolTable<double> table, Labels const& q) { return table.F(q.a, q.b, q.c, q.d, q.e, q.f); };
constexpr auto matrix = [](SymbolTable<double> table, Labels const& q) { return table.F_matrix(q.a, q.b, q.c, q.d); };
constexpr auto exchange = [](SymbolTable<double> table, Labels const& q) { return table.R(q.a, q.b, q.e); };
constexpr auto indicator = [](SymbolTable<double> table, Labels const& q) { return table.kappa(q.a); };

// Three spin halves coupled to spin one half. The spectator charges are
// (1,-1,2) with output 2, so the product uses distinct packed keys.
template <bool Product, auto Lookup> void SymbolLookup(benchmark::State& state)
{
  Symmetry const sym(Product ? "S:SU(2),N:U(1)" : "S:SU(2)");
  auto label = [&](int j, int n) {
    SU2 const spin{uni20::from_twice(j)};
    if constexpr (Product)
      return make_qnum(sym, {{"S", spin}, {"N", n}});
    else
      return make_qnum(sym, {{"S", spin}});
  };
  Labels const q{label(1, 1), label(1, -1), label(1, 2), label(1, 2), label(0, 0), label(2, 1)};
  auto const table = sym.symbols<double>();
  // Prime the measured table with 256 other keys before timing one hot entry.
  auto const unit = QNum::identity(sym);
  for (int j = 2; j < 258; ++j)
  {
    auto const x = label(j, 0);
    Lookup(table, {x, unit, unit, x, x, unit});
  }
  auto warm = Lookup(table, q);
  benchmark::DoNotOptimize(warm);
  for (auto _ : state)
  {
    auto value = Lookup(table, q);
    benchmark::DoNotOptimize(value);
  }
}

BENCHMARK_TEMPLATE(SymbolLookup, false, entry)->Name("Symbols/SU2/F");
BENCHMARK_TEMPLATE(SymbolLookup, false, matrix)->Name("Symbols/SU2/F_matrix");
BENCHMARK_TEMPLATE(SymbolLookup, false, exchange)->Name("Symbols/SU2/R");
BENCHMARK_TEMPLATE(SymbolLookup, false, indicator)->Name("Symbols/SU2/kappa");
BENCHMARK_TEMPLATE(SymbolLookup, true, entry)->Name("Symbols/SU2xU1/F");
BENCHMARK_TEMPLATE(SymbolLookup, true, matrix)->Name("Symbols/SU2xU1/F_matrix");
BENCHMARK_TEMPLATE(SymbolLookup, true, exchange)->Name("Symbols/SU2xU1/R");
BENCHMARK_TEMPLATE(SymbolLookup, true, indicator)->Name("Symbols/SU2xU1/kappa");
} // namespace
