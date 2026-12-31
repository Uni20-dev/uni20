#include <uni20/async/tbb_scheduler.hpp>
#include <uni20/symmetry/qnum.hpp>

#include "../numerics/scalar_precision_context.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <concepts>
#include <format>
#include <optional>
#include <ranges>
#include <utility>
#include <vector>

namespace
{
using namespace uni20;
using namespace uni20::symmetry;
using uni20::detail::ExactSymbol;

template <class T>
concept ImplicitPrecision = requires(Symmetry s) { s.symbols<T>(); };
static_assert(ImplicitPrecision<double> && !ImplicitPrecision<uni20::complex<double>> &&
              !ImplicitPrecision<ExactSymbol>);
static_assert(std::is_trivially_copyable_v<SymbolTable<double>>);
static_assert(std::is_trivially_copyable_v<FMatrix<double>>);
static_assert(std::same_as<FusionChannel, BasicFusionChannel<QNum>>);
static_assert(std::same_as<detail::SymmetryFactorBase::Channel, BasicFusionChannel<std::uint64_t>>);
static_assert(std::same_as<decltype(Symmetry{}.fuse(QNum{}, QNum{})), FusionChannelList>);
static_assert(std::ranges::random_access_range<FusionChannelList>);
static_assert(std::is_trivially_copyable_v<FusionChannelList>);
static_assert(std::same_as<std::ranges::range_reference_t<FusionChannelList const>, FusionChannel>);
static_assert(std::same_as<decltype(std::declval<FusionChannelList const&>()[0]), FusionChannel>);
#if UNI20_HAS_MPREAL
static_assert(!ImplicitPrecision<mpreal>);
#endif

// A one-sector factor makes evaluations observable without a production
// cache inspection API. Its U(1) spectator changes the packed labels.
class CountingUnit final : public detail::SymmetryFactorBase {
  public:
    mutable std::atomic<int> evaluations{0}, sums{0}, duals{0};
    auto fusion_style() const -> FusionStyle override { return FusionStyle::unique; }
    auto braiding_style() const -> BraidingStyle override { return BraidingStyle::bosonic; }
    bool has_trivial_associator() const override { return true; }
    auto packing_axis() const -> detail::ChargeAxis override { return {1, detail::ChargeSteps::nonnegative, 1}; }
    auto type_name() const -> std::string_view override { return "CountingUnit"; }
    auto dual_code(Code) const -> Code override
    {
      ++duals;
      return 0;
    }
    auto degree_code(Code) const -> int override { return 1; }
    auto add_codes(Code, Code) const -> Code override
    {
      ++sums;
      return 0;
    }
    auto format_code(Code, label_notation) const -> std::string override { return "0"; }
    auto exact_F_code(Code, Code, Code, Code, Code, Code) const -> Symbol override
    {
      ++evaluations;
      return Symbol(1);
    }
};

TEST(ChargeArithmetic, ConcurrentColdProductsReuseSuccessfulResults)
{
  CountingUnit counter;
  detail::SymmetryImpl const product({{"U", &counter}, {"N", &detail::u1_factor()}});
  Symmetry const sym{&product};
  Symmetry const single{"N:U(1)"};

  // The unit contributes only code zero, so the product ranks equal the U(1) ranks.
  // Several tasks visit the same keys as both initially empty tables grow.
  async::TbbScheduler scheduler{4};
  std::array<std::array<QNum, 2>, 1024> results;
  scheduler.execute_batch(results.size(), [&](std::size_t i) {
    QNum const a(sym, i % 128);
    results[i] = {a + QNum(sym, 1), dual(a)};
  });
  auto const sums = counter.sums.load();
  auto const duals = counter.duals.load();
  EXPECT_GE(sums, 128);
  EXPECT_GE(duals, 128);
  for (std::size_t i = 0; i < results.size(); ++i)
  {
    QNum const q(single, i % 128);
    EXPECT_EQ(results[i][0].raw_code(), (q + QNum(single, 1)).raw_code());
    EXPECT_EQ(results[i][1].raw_code(), dual(q).raw_code());
    QNum const a(sym, i % 128);
    EXPECT_EQ(results[i][0], a + QNum(sym, 1));
    EXPECT_EQ(results[i][1], dual(a));
  }
  EXPECT_EQ(counter.sums.load(), sums);
  EXPECT_EQ(counter.duals.load(), duals);
  EXPECT_THROW((void)(QNum(sym, 2) + QNum(single, 1)), std::invalid_argument);
  EXPECT_THROW((void)(QNum(sym, 0) + QNum{}), std::logic_error);
  EXPECT_THROW((void)dual(QNum{}), std::logic_error);

  detail::SymmetryImpl const other({{"U", &counter}, {"M", &detail::u1_factor()}});
  Symmetry const second{&other};
  EXPECT_EQ(QNum(second, 2) + QNum(second, 1), QNum::identity(second));
  EXPECT_EQ(dual(QNum(second, 2)), QNum(second, 1));
  EXPECT_EQ(counter.sums.load(), sums + 1);
  EXPECT_EQ(counter.duals.load(), duals + 1);
}

TEST(ChargeArithmetic, FailedProductOperationsAreRetried)
{
  CountingUnit counter;
  detail::SymmetryImpl const product({{"U", &counter}, {"N", &detail::u1_factor()}});
  Symmetry const sym{&product};
  QNum const last(sym, detail::qnum_inline_code_max);
  for (int attempt = 1; attempt <= 2; ++attempt)
  {
    EXPECT_THROW((void)(last + last), std::overflow_error);
    EXPECT_THROW((void)(last + QNum(sym, 1)), std::overflow_error);
    EXPECT_THROW((void)dual(last), std::overflow_error);
    EXPECT_EQ(counter.sums.load(), 2 * attempt);
    EXPECT_EQ(counter.duals.load(), attempt);
  }
}

TEST(SymmetrySymbols, ReuseLocalCoefficientAcrossSpectatorsAndPrecisions)
{
  CountingUnit counter;
  detail::SymmetryImpl const first({{"U", &counter}, {"N", &detail::u1_factor()}});
  detail::SymmetryImpl const second({{"U", &counter}, {"Q", &detail::u1_factor()}});
  Symmetry const s{&first};
  auto const table = s.symbols<double>();
  auto const unit = QNum::identity(s);
  auto const other = make_qnum(s, {{"N", 1}});
  async::TbbScheduler scheduler{4};
  std::array<double, 32> values{};
  scheduler.execute_batch(values.size(), [&](std::size_t i) {
    auto const a = i % 2 ? unit : other;
    values[i] = i % 4 < 2 ? table.F(a, unit, unit, a, a, unit) : table.F_matrix(a, unit, unit, a)[0, 0];
  });
  EXPECT_TRUE(std::ranges::all_of(values, [](double x) { return x == 1; }));
  EXPECT_EQ(Symmetry{&first}.symbols<double>().F(unit, unit, unit, unit, unit, unit), 1);
  EXPECT_EQ(s.symbols<float>().F(unit, unit, unit, unit, unit, unit), 1.0f);
  EXPECT_EQ(counter.evaluations.load(), 1);
  Symmetry const separate{&second};
  auto const z = QNum::identity(separate);
  EXPECT_EQ(separate.symbols<double>().F(z, z, z, z, z, z), 1);
  EXPECT_EQ(counter.evaluations.load(), 2);
}

// A4 fusion from the mathematics reference. The triplet occurs twice in its own square.
class TripletFactor final : public detail::SymmetryFactorBase {
  public:
    mutable std::atomic<int> enumerations{0};
    auto fusion_style() const -> FusionStyle override { return FusionStyle::generic; }
    auto braiding_style() const -> BraidingStyle override { return BraidingStyle::bosonic; }
    bool has_trivial_associator() const override { return false; }
    auto packing_axis() const -> detail::ChargeAxis override { return {4, detail::ChargeSteps::nonnegative, 1}; }
    auto type_name() const -> std::string_view override { return "TripletFactor"; }
    auto dual_code(Code a) const -> Code override { return a == 1 || a == 2 ? 3 - a : a; }
    auto degree_code(Code a) const -> int override { return a == 3 ? 3 : 1; }
    auto add_codes(Code, Code) const -> Code override { throw std::logic_error("fusion is not unique"); }
    auto format_code(Code a, label_notation) const -> std::string override { return std::to_string(a); }
    auto fuse_codes(Code a, Code b) const -> std::vector<Channel> override
    {
      ++enumerations;
      if (a == 3 && b == 3) return {{0, 0}, {1, 0}, {2, 0}, {3, 0}, {3, 1}};
      if (a == 3 || b == 3) return {{3, 0}};
      return {{(a + b) % 3, 0}};
    }
    auto exact_F_code(Code, Code, Code, Code, Code, Code) const -> Symbol override
    {
      throw std::runtime_error("ambiguous vertices reached the scalar F lookup");
    }
};

TEST(SymmetrySymbols, PackedChannelsOrderVerticesWithinProductSectors)
{
  TripletFactor factor;
  detail::SymmetryImpl const impl({{"A", &factor}, {"B", &factor}});
  Symmetry const s{&impl};
  QNum const pair(s, impl.pack(std::array<std::uint64_t, 2>{3, 3}));
  EXPECT_THROW((void)(pair + pair), std::invalid_argument);
  EXPECT_EQ(dual(pair), pair);
  auto const outputs = s.fuse(pair, pair);
  EXPECT_EQ(outputs.symmetry(), s);
  ASSERT_EQ(outputs.size(), 25);
  auto const unit = QNum::identity(s);
  EXPECT_EQ(outputs.front(), (FusionChannel{unit, 0}));
  EXPECT_EQ(outputs.back(), (FusionChannel{pair, 3}));
  std::size_t pos = 0;
  for (std::size_t i = 0; i < 16; ++i)
  {
    QNum const sector(s, i);
    auto const codes = impl.unpack(i);
    std::size_t const count = (codes[0] == 3 ? 2 : 1) * (codes[1] == 3 ? 2 : 1);
    EXPECT_EQ(multiplicity(pair, pair, sector), count);
    for (std::size_t index = 0; index < count; ++index, ++pos)
    {
      EXPECT_EQ(outputs[pos], (FusionChannel{sector, index}));
      EXPECT_EQ(outputs.begin()[pos], outputs[pos]);
    }
  }
  EXPECT_EQ(pos, outputs.size());
  EXPECT_EQ(multiplicity(unit, pair, pair), 1);
  EXPECT_EQ(multiplicity(unit, pair, unit), 0);

  // On both trees only the first vertex repeats when the final sector is the unit.
  EXPECT_THROW(s.symbols<double>().F_matrix(pair, pair, pair, unit), std::logic_error);
  // A unit in the middle makes the first vertex unique on both trees. Only the second repeats.
  EXPECT_THROW(s.symbols<double>().F_matrix(pair, unit, pair, pair), std::logic_error);
}

TEST(FusionCache, OrderedPairsAndZeroMultiplicitiesHaveIndependentEntries)
{
  TripletFactor factor;
  detail::SymmetryImpl const impl({{"A", &factor}});
  Symmetry const sym{&impl};
  QNum const a(sym, 1), b(sym, 2), unit(sym, 0);
  auto const ab = sym.fuse(a, b);
  EXPECT_EQ(ab, sym.fuse(a, b));
  EXPECT_EQ(factor.enumerations.load(), 1);
  EXPECT_EQ(ab, sym.fuse(b, a)); // Equal values at two distinct ordered keys.
  EXPECT_EQ(factor.enumerations.load(), 2);
  EXPECT_EQ(ab.front(), (FusionChannel{unit, 0}));

  // This factor counts by enumerating. A repeated zero must hit too.
  for (int pass = 0; pass < 2; ++pass)
  {
    EXPECT_EQ(multiplicity(a, b, a), 0);
    EXPECT_EQ(multiplicity(a, b, unit), 1);
  }
  EXPECT_EQ(factor.enumerations.load(), 4);
  QNum const foreign(Symmetry{"N:U(1)"}, 1);
  EXPECT_THROW(sym.fuse(foreign, b), std::invalid_argument);
  EXPECT_THROW(multiplicity(a, b, foreign), std::invalid_argument);
  EXPECT_THROW(sym.fuse(QNum{}, b), std::logic_error);
  EXPECT_THROW(multiplicity(a, b, QNum{}), std::logic_error);
}

TEST(FusionCache, ProductViewsSurviveConcurrentGrowthAndReuseLocalChannels)
{
  TripletFactor factor;
  detail::SymmetryImpl const impl({{"A", &factor}, {"N", &detail::u1_factor()}});
  Symmetry const sym{&impl};
  auto triplet = [&](std::uint64_t code) { return QNum(sym, impl.pack(std::array<std::uint64_t, 2>{3, code})); };
  auto const b = triplet(0);
  auto const saved = sym.fuse(b, b);
  constexpr std::size_t count = 128;
  std::array<std::optional<FusionChannelList>, count * 4> views;
  async::TbbScheduler scheduler{4};
  scheduler.execute_batch(views.size(), [&](std::size_t i) { views[i] = sym.fuse(triplet(i % count), b); });

  EXPECT_EQ(factor.enumerations.load(), 1);
  EXPECT_EQ(saved, sym.fuse(b, b));
  std::array<std::size_t, views.size()> counts;
  scheduler.execute_batch(counts.size(), [&](std::size_t i) {
    auto const a = triplet(i % count);
    counts[i] = multiplicity(a, b, a);
  });
  for (std::size_t i = 0; i < views.size(); ++i)
  {
    auto const a = triplet(i % count);
    auto const view = views[i].value();
    ASSERT_EQ(view.size(), 5u);
    EXPECT_EQ(view, sym.fuse(a, b));
    EXPECT_EQ(counts[i], 2u);
    EXPECT_EQ(std::ranges::count(view, a, &FusionChannel::sector), 2);
  }
}

TEST(FusionCache, UniqueProductsAndUnpackableOutputs)
{
  Symmetry const wide{"A:Parity,B:Parity,C:Parity,D:Parity,E:Parity,F:Parity,G:Parity,H:Parity,N:U(1)"};
  auto const x = make_qnum(wide, {{"A", Parity{-1}}, {"N", 1}});
  auto const sum = x + x;
  auto const copy = wide.fuse(x, x);
  EXPECT_EQ(copy.front(), (FusionChannel{sum, 0}));
  EXPECT_EQ(multiplicity(x, x, sum), 1);
  EXPECT_EQ(multiplicity(x, x, x), 0);

  Symmetry const sym{"Q:U(1)"};
  QNum const last(sym, detail::qnum_inline_code_max), half(sym, 1);
  EXPECT_EQ(multiplicity(last, half, last), 0);
  EXPECT_THROW(sym.fuse(last, half), std::overflow_error);
  EXPECT_EQ(multiplicity(last, half, last), 0);
}

TEST(SymmetrySymbols, ParityStatistics)
{
  for (bool fermion : {false, true})
  {
    Symmetry const s(fermion ? "P:FermionParity" : "P:Parity");
    auto const even = QNum::identity(s);
    auto const odd = fermion ? make_qnum(s, {{"P", FermionParity{-1}}}) : make_qnum(s, {{"P", Parity{-1}}});
    EXPECT_EQ(s.fusion_style(), FusionStyle::unique);
    EXPECT_EQ(s.braiding_style(), fermion ? BraidingStyle::fermionic : BraidingStyle::bosonic);
    EXPECT_TRUE(s.has_trivial_associator());
    EXPECT_EQ(dual(odd), odd);
    EXPECT_EQ(odd + odd, even);
    EXPECT_EQ(s.symbols<double>().twist(odd), (fermion ? -1 : 1));
    EXPECT_EQ(s.symbols<double>().twist(even), 1);
    EXPECT_EQ(s.symbols<double>().dimension(odd), 1);
    EXPECT_EQ(s.symbols<double>().kappa(odd), 1);
    EXPECT_THROW(s.symbols<double>().R(even, odd, even), std::invalid_argument);
    for (auto a : {even, odd})
      for (auto b : {even, odd})
      {
        EXPECT_EQ(s.symbols<double>().R(a, b, a + b), (fermion && a == odd && b == odd ? -1 : 1));
        EXPECT_TRUE(std::ranges::equal(s.fuse(a, b), std::array{FusionChannel{a + b, 0}}));
        EXPECT_EQ(multiplicity(a, b, even), a == b);
        EXPECT_EQ(multiplicity(a, b, odd), a != b);
        for (auto c : {even, odd})
          EXPECT_EQ(s.symbols<double>().F(a, b, c, a + b + c, a + b, b + c), 1);
      }
  }
  EXPECT_THROW(FermionParity{0}, std::invalid_argument);
  EXPECT_THROW(make_qnum(Symmetry{"P:FermionParity"}, {{"P", Parity{-1}}}), std::invalid_argument);
}

TEST(SymmetrySymbols, ConcurrentMatrixViewsSurviveGrowthAndRejectForeignLabels)
{
  Symmetry const sym{"charge:U(1)"};
  auto const table = sym.symbols<double>();
  auto const unit = QNum::identity(sym);
  constexpr std::size_t count = 128;
  std::array<FMatrix<double>, 4 * count> views;
  async::TbbScheduler scheduler{4};
  scheduler.execute_batch(views.size(), [&](std::size_t i) {
    QNum const q(sym, i % count);
    views[i] = table.F_matrix(q, unit, unit, q);
  });

  for (std::size_t i = 0; i < views.size(); ++i)
  {
    QNum const q(sym, i % count);
    auto const& view = views[i];
    ASSERT_EQ(view.left.size(), 1u);
    ASSERT_EQ(view.right.size(), 1u);
    ASSERT_EQ(view.values.size(), 1u);
    EXPECT_EQ(view.left.front(), q);
    EXPECT_EQ(view.right.front(), unit);
    EXPECT_EQ(view.values.front(), 1.0);
    auto const again = table.F_matrix(q, unit, unit, q);
    EXPECT_EQ(view.left.data(), again.left.data());
    EXPECT_EQ(view.right.data(), again.right.data());
    EXPECT_EQ(view.values.data(), again.values.data());
  }
  // Both packed keys are already present, so validation must precede the hit.
  auto const foreign = QNum::identity(Symmetry{"other:U(1)"});
  EXPECT_THROW(table.F_matrix(foreign, unit, unit, unit), std::invalid_argument);
  EXPECT_THROW(table.F(unit, unit, unit, unit, unit, foreign), std::invalid_argument);
}

TEST(SymmetrySymbols, FermionProductAndTrivial)
{
  Symmetry const fermion{"P:FermionParity,N:U(1)"};
  auto const odd = make_qnum(fermion, {{"P", FermionParity{-1}}, {"N", 1}});
  auto const even = odd + odd;
  EXPECT_EQ(fermion_parity_component(even, "P"), FermionParity{1});
  EXPECT_EQ(u1_component(even, "N"), U1(2));
  EXPECT_EQ(fermion.symbols<double>().R(odd, odd, even), -1);
  EXPECT_EQ(fermion.symbols<double>().twist(odd), -1);
  EXPECT_EQ(fermion.symbols<double>().kappa(odd), 1);
  EXPECT_EQ(fermion.symbols<double>().dimension(odd), 1);
  EXPECT_EQ(fermion.symbols<double>().F(odd, odd, odd, even + odd, even, even), 1);

  auto const t = Symmetry::trivial();
  auto const unit = QNum::identity(t);
  EXPECT_TRUE(std::ranges::equal(t.fuse(unit, unit), std::array{FusionChannel{unit, 0}}));
  EXPECT_EQ(multiplicity(unit, unit, unit), 1);
  EXPECT_THROW(multiplicity(unit, odd, unit), std::invalid_argument);
  EXPECT_THROW(multiplicity(unit, unit, odd), std::invalid_argument);
  EXPECT_EQ(multiplicity(odd, odd, even), 1);
  EXPECT_EQ(multiplicity(odd, odd, odd), 0);
  EXPECT_EQ(fermion.fuse(odd, odd).front(), (FusionChannel{even, 0}));
  EXPECT_EQ(t.symbols<double>().F(unit, unit, unit, unit, unit, unit), 1);
  EXPECT_EQ(t.symbols<double>().R(unit, unit, unit), 1.0);
  auto const view = fermion.symbols<double>().F_matrix(odd, odd, odd, even + odd);
  ASSERT_EQ(view.values.size(), 1);
  EXPECT_EQ((view[0, 0]), 1.0);
  EXPECT_EQ(fermion.symbols<float>().twist(odd), -1.0f);
#if UNI20_HAS_FLOAT128
  EXPECT_EQ(fermion.symbols<float128>().twist(odd), float128(-1));
#endif
  EXPECT_EQ(fermion.symbols<long double>().dimension(odd), 1.0L);
  EXPECT_THROW(fermion.symbols<double>(Precision::bits(24)), std::invalid_argument);
  EXPECT_THROW(fermion.symbols<double>().F(odd, odd, odd, odd, even, even), std::invalid_argument);
}

#if !UNI20_HAS_MPREAL
TEST(SymmetrySymbols, SpinRequiresMpfr)
{
  try
  {
    static_cast<void>(Symmetry{"J:SU(2)"});
    FAIL() << "expected the missing MPFR diagnostic";
  }
  catch (std::invalid_argument const& e)
  {
    EXPECT_NE(std::string_view(e.what()).find("MPFR"), std::string_view::npos);
  }
}
#else
auto spin(int twice) -> SU2 { return SU2{from_twice(twice)}; }

auto root(int sign, int n, int d) -> ExactSymbol { return ExactSymbol::root(sign, mpreal(n) / mpreal(d)); }

TEST(FusionCache, SpinMultiplicityDoesNotRequireAllOutputsToFit)
{
  Symmetry const sym{"J:SU(2)"};
  QNum const last(sym, detail::qnum_inline_code_max), previous(sym, detail::qnum_inline_code_max - 1), half(sym, 1);
  EXPECT_EQ(multiplicity(last, half, previous), 1);
  EXPECT_EQ(multiplicity(last, half, last), 0);
  EXPECT_THROW(sym.fuse(last, half), std::overflow_error);
  EXPECT_THROW(sym.fuse(last, half), std::overflow_error);
  EXPECT_EQ(multiplicity(last, half, previous), 1);

  EXPECT_EQ(multiplicity(previous, half, last), 1);
  auto const outputs = sym.fuse(previous, half);
  ASSERT_EQ(outputs.size(), 2u);
  EXPECT_EQ(outputs.back().sector, last);
  EXPECT_EQ(multiplicity(previous, half, last), 1);
}

TEST(SymmetrySymbols, SpinLabelsAndFusion)
{
  Symmetry const s{"J:SU(2)"};
  auto const zero = QNum::identity(s);
  auto const half = make_qnum(s, {{"J", spin(1)}});
  auto const one = make_qnum(s, {{"J", SU2{1}}});
  EXPECT_THROW(SU2{-1}, std::invalid_argument);
  EXPECT_THROW(make_qnum(s, {{"J", 1}}), std::invalid_argument);
  EXPECT_EQ(s.fusion_style(), FusionStyle::multiplicity_free);
  EXPECT_EQ(s.braiding_style(), BraidingStyle::bosonic);
  EXPECT_FALSE(s.has_trivial_associator());
  EXPECT_FALSE(s.is_finite());
  EXPECT_EQ(su2_component(half, "J"), spin(1));
  EXPECT_EQ(std::format("{}", spin(1)), "0.5");
  EXPECT_EQ(fmt::format("{:r}", spin(1)), "1/2");
  EXPECT_EQ(half.raw_code(), 1);
  EXPECT_EQ(dual(half), half);
  EXPECT_EQ(degree(half), 2);
  EXPECT_EQ(s.symbols<double>().dimension(one), 3.0);
  // The dimension of this sector is not representable in fp64.
  auto const p = Precision::bits(128);
  QNum const large(s, 1ULL << 53);
  EXPECT_THROW(degree(large), std::overflow_error);
  EXPECT_EQ(s.symbols<mpreal>(p).dimension(large), mpreal((1ULL << 53) + 1, p));
  EXPECT_THROW(half + zero, std::invalid_argument);
  EXPECT_THROW(s.fuse(half, QNum::identity(Symmetry{"K:SU(2)"})), std::invalid_argument);
  EXPECT_THROW(s.symbols<double>().R(half, half, half), std::invalid_argument);
  EXPECT_THROW(s.symbols<double>().F(half, half, half, half, zero, half), std::invalid_argument);
  EXPECT_THROW(s.symbols<double>(Precision::bits(24)), std::invalid_argument);
  EXPECT_THROW(s.symbols<double>().twist(QNum::identity(Symmetry::trivial())), std::invalid_argument);
  EXPECT_TRUE(s.symbols<double>().F_matrix(half, half, half, zero).values.empty());
  EXPECT_THROW(s.symbols<mpreal>(Precision::exact()), std::invalid_argument);
  EXPECT_THROW(s.symbols<double>().F_matrix(half, half, half, QNum::identity(Symmetry::trivial())),
               std::invalid_argument);
  for (int a = 0; a <= 9; ++a)
    for (int b = 0; b <= 9; ++b)
    {
      auto const x = QNum(s, a), y = QNum(s, b);
      EXPECT_EQ(s.symbols<double>().dimension(x), a + 1);
      EXPECT_EQ(s.symbols<double>().kappa(x), (a % 2 ? -1 : 1));
      EXPECT_EQ(s.symbols<double>().twist(x), 1);
      auto const outputs = s.fuse(x, y);
      ASSERT_EQ(outputs.size(), std::size_t(std::min(a, b) + 1));
      int dimensions = 0;
      for (std::size_t i = 0; i < outputs.size(); ++i)
      {
        auto const& [z, index] = outputs[i];
        EXPECT_EQ(index, 0);
        EXPECT_EQ(multiplicity(x, y, z), 1);
        EXPECT_EQ(z.raw_code(), std::abs(a - b) + 2 * i);
        EXPECT_EQ(s.symbols<double>().R(x, y, z), (outputs.size() - 1 - i) % 2 ? -1.0 : 1.0);
        dimensions += degree(z);
      }
      EXPECT_EQ(dimensions, degree(x) * degree(y));
    }
}

TEST(SymmetrySymbols, RejectsWrappedTriangleSum)
{
  Symmetry const s{"S:SU(2)"};
  constexpr auto n = detail::qnum_inline_code_max - 1;
  QNum const j(s, n), k(s, n / 2);
  // Only (a, b, e) wraps. Its sum is even, so parity alone cannot reject it.
  EXPECT_THROW(s.symbols<double>().F(j, j, k, k, j, k), std::invalid_argument);
}

TEST(SymmetrySymbols, WorkedMatrixClosedFormsAndAdmissibleZero)
{
  Symmetry const s{"S:SU(2)"};
  QNum const zero(s, 0), half(s, 1), one(s, 2), three_halves(s, 3), two(s, 4);
  auto const table = s.symbols<double>();
  auto const m = table.F_matrix(half, half, half, half);
  for (int n = 0; n < 48; ++n)
  {
    QNum const j(s, n);
    table.F_matrix(j, zero, zero, j);
  }
  auto const again = Symmetry{"S:SU(2)"}.symbols<double>().F_matrix(half, half, half, half);
  EXPECT_EQ(m.values.data(), again.values.data());
  EXPECT_EQ(m.left.data(), again.left.data());
  EXPECT_EQ(m.right.data(), again.right.data());
  EXPECT_TRUE(std::ranges::equal(m.left, (std::vector{zero, one})));
  EXPECT_TRUE(std::ranges::equal(m.right, m.left));
  auto const x = math::sqrt(3.0) / 2;
  EXPECT_TRUE(std::ranges::equal(m.values, (std::vector{-0.5, x, x, 0.5})));
  // Distinct row and column labels fix the direction of the basis change.
  auto const mixed = s.symbols<double>().F_matrix(half, half, one, one);
  EXPECT_TRUE(std::ranges::equal(mixed.left, (std::vector{zero, one})));
  EXPECT_TRUE(std::ranges::equal(mixed.right, (std::vector{half, three_halves})));
  EXPECT_EQ((mixed[0, 0]), root(-1, 1, 3).at<double>());
  EXPECT_EQ((mixed[0, 1]), root(1, 2, 3).at<double>());
  auto const z = s.symbols<double>().F_matrix(two, two, three_halves, three_halves);
  ASSERT_EQ(z.values.size(), 16);
  EXPECT_EQ(z.left[2], two);
  EXPECT_EQ(z.right[1], three_halves);
  EXPECT_EQ((z[2, 1]), 0);
  auto const& su2 = *s.factors().front().factor;
  // Coupling two equal spins to the unit fixes the first row independently of the Racah sum.
  for (int n = 1; n <= 12; ++n)
  {
    for (int k = 0; k <= n; ++k)
      EXPECT_EQ(su2.exact_F_code(n, n, n, n, 0, 2 * k), root((n + k) % 2 ? -1 : 1, 2 * k + 1, (n + 1) * (n + 1)));
  }
  QNum const j64(s, 128), j64half(s, 129);
  EXPECT_EQ(su2.exact_F_code(128, 128, 128, 128, 0, 0), root(1, 1, 129 * 129));
  // Independent reference: 129 * sympy.physics.wigner.wigner_6j(*[64]*6).
  auto const reference = mpreal("90367640378561868014524991762418904153140494951487/"
                                "2191321612980924928215855874862683079927760637855150",
                                Precision::exact());
  auto const large = su2.exact_F_code(128, 128, 128, 128, 128, 128);
  EXPECT_TRUE(large.square().is_exact());
  EXPECT_EQ(large.sign(), 1);
  EXPECT_EQ(large.square(), reference * reference);
  EXPECT_EQ(su2.exact_F_code(129, 129, 129, 129, 0, 0), root(-1, 1, 130 * 130));
  EXPECT_EQ(s.fuse(j64, half).back().sector, j64half);
}

TEST(SymmetrySymbols, Products)
{
  Symmetry const p{"S:SU(2),N:U(1)"}, s{"S:SU(2)"};
  auto label = [&](int j, int n) { return make_qnum(p, {{"S", spin(j)}, {"N", n}}); };
  auto const a = label(1, 1), b = label(1, -1), c = label(1, 2), d = label(1, 2);
  auto const e = label(0, 0), f = label(2, 1);
  QNum const h(s, 1);
  EXPECT_EQ(p.symbols<double>().F(a, b, c, d, e, f), s.symbols<double>().F(h, h, h, h, QNum(s, 0), QNum(s, 2)));
  EXPECT_EQ(p.symbols<double>().R(a, b, e), s.symbols<double>().R(h, h, QNum(s, 0)));
  EXPECT_EQ(p.symbols<double>().dimension(a), s.symbols<double>().dimension(h));
  EXPECT_EQ(p.symbols<double>().twist(a), s.symbols<double>().twist(h));
  EXPECT_EQ(p.symbols<double>().kappa(a), s.symbols<double>().kappa(h));
  EXPECT_TRUE(std::ranges::equal(p.symbols<double>().F_matrix(a, b, c, d).right, std::vector{label(0, 1), f}));
  EXPECT_THROW(p.symbols<double>().F(a, b, c, d, e, label(2, 0)), std::invalid_argument);
  EXPECT_THROW(a + b, std::invalid_argument);
  Symmetry const pair{"A:SU(2),B:SU(2)"};
  auto const l = make_qnum(pair, {{"A", SU2{64}}, {"B", SU2{64}}});
  auto const exact = s.factors().front().factor->exact_F_code(128, 128, 128, 128, 128, 128);
  EXPECT_EQ(pair.symbols<double>().F(l, l, l, l, l, l), (exact * exact).at<double>());
  EXPECT_EQ(pair.symbols<double>().dimension(l), 129 * 129);
  auto const j = make_qnum(pair, {{"A", SU2{1}}, {"B", SU2{1}}});
  auto const hh = make_qnum(pair, {{"A", spin(1)}, {"B", spin(1)}});
  auto const zz = QNum::identity(pair);
  // Rounding sqrt(3)/2 before multiplication would give the preceding double.
  EXPECT_EQ(pair.symbols<double>().F(hh, hh, hh, hh, zz, j), 0.75);
  auto const outputs = pair.fuse(j, j);
  ASSERT_EQ(outputs.size(), 9);
  for (auto const& [sector, index] : outputs)
  {
    EXPECT_EQ(index, 0);
    EXPECT_EQ(multiplicity(j, j, sector), 1);
  }
  EXPECT_EQ(multiplicity(j, j, hh), 0);
  EXPECT_TRUE(std::ranges::is_sorted(outputs, {}, &FusionChannel::sector));
  auto const big = make_qnum(pair, {{"A", SU2{30000}}, {"B", SU2{30000}}});
  EXPECT_THROW(degree(big), std::overflow_error);
  EXPECT_EQ(pair.symbols<double>().dimension(big), 60001LL * 60001);
}

auto outputs(Symmetry s, QNum a, QNum b) -> std::vector<QNum>
{
  std::vector<QNum> v;
  for (auto const& ch : s.fuse(a, b))
    v.push_back(ch.sector);
  return v;
}

bool allowed(QNum a, QNum b, QNum c)
{
  auto const x = a.raw_code(), y = b.raw_code(), z = c.raw_code();
  return (x + y + z) % 2 == 0 && z <= x + y && x <= y + z && y <= x + z;
}

using RealType = long double;
constexpr auto tolerance = 32 * uni20::numeric_limits<RealType>::epsilon();

TEST(SymmetrySymbols, UnitaryAndHexagons)
{
  Symmetry const s{"J:SU(2)"};
  auto const table = s.symbols<RealType>();
  for (int i = 0; i <= 4; ++i)
    for (int j = 0; j <= 4; ++j)
      for (int k = 0; k <= 4; ++k)
      {
        QNum const a(s, i), b(s, j), c(s, k);
        for (int l = (i + j + k) % 2; l <= i + j + k; l += 2)
        {
          QNum const d(s, l);
          auto const m = table.F_matrix(a, c, b, d);
          ASSERT_EQ(m.left.size(), m.right.size());
          for (std::size_t row = 0; row < m.left.size(); ++row)
            for (std::size_t col = 0; col < m.right.size(); ++col)
            {
              RealType dot = 0;
              for (std::size_t t = 0; t < m.right.size(); ++t)
                dot += m[row, t] * m[col, t];
              EXPECT_LE(math::abs(dot - RealType(row == col)), tolerance);
              auto const e = m.left[row], f = m.right[col];
              for (bool reverse : {false, true})
              {
                auto R = [&](QNum x, QNum y, QNum z) { return reverse ? table.R(y, x, z) : table.R(x, y, z); };
                auto const lhs = R(c, a, e) * m[row, col] * R(c, b, f);
                RealType rhs = 0;
                for (auto g : outputs(s, a, b))
                  if (allowed(c, g, d)) rhs += table.F(c, a, b, d, e, g) * R(c, g, d) * table.F(a, b, c, d, g, f);
                EXPECT_LE(math::abs(lhs - rhs), tolerance);
              }
            }
        }
      }
}

TEST(SymmetrySymbols, Pentagon)
{
  Symmetry const s{"J:SU(2)"};
  auto const table = s.symbols<RealType>();
  std::array const labels{QNum(s, 0), QNum(s, 1), QNum(s, 2), QNum(s, 3)};
  // Compare both paths from (((ab)f c)g d)e to (a (b (cd)h)i)e.
  for (auto a : labels)
    for (auto b : labels)
      for (auto c : labels)
        for (auto d : labels)
          for (auto f : outputs(s, a, b))
            for (auto g : outputs(s, f, c))
              for (auto e : outputs(s, g, d))
                for (auto h : outputs(s, c, d))
                  for (auto i : outputs(s, b, h))
                  {
                    if (!allowed(a, i, e)) continue;
                    RealType lhs = 0, rhs = 0;
                    if (allowed(f, h, e)) lhs = table.F(f, c, d, e, g, h) * table.F(a, b, h, e, f, i);
                    for (auto j : outputs(s, b, c))
                      if (allowed(a, j, g) && allowed(j, d, i))
                        rhs += table.F(a, b, c, g, f, j) * table.F(a, j, d, e, g, i) * table.F(b, c, d, i, j, h);
                    EXPECT_LE(math::abs(lhs - rhs), tolerance);
                  }
}

// Enclose sqrt(q) by directed MPFR square roots independently of rootn.
// The interval must select a unique nearest result at the target precision.
auto oracle(ExactSymbol const& symbol, Precision p) -> mpreal
{
  auto const work = Precision::bits(2 * p.bit_count() + 64);
  auto bound = [&](mpfr_rnd_t direction) {
    detail::mpfr_value v(work);
    mpfr_set_q(v.value, symbol.square().exact_value().native_handle(), direction);
    mpfr_sqrt(v.value, v.value, direction);
    return mpreal(v.value, p);
  };
  auto const lo = bound(MPFR_RNDD), hi = bound(MPFR_RNDU);
  EXPECT_EQ(lo, hi);
  return symbol.sign() < 0 ? -lo : lo;
}

template <class C> void check_precision()
{
  using T = typename C::real_type;
  auto const p = C::precision();
  Symmetry const s{"S:SU(2)"};
  QNum const h(s, 1), z(s, 0), one(s, 2);
  auto const table = s.symbols<T>(p);
  auto const matrix = table.F_matrix(h, h, h, h);
  C::expect_precision(matrix[0, 1]);
  EXPECT_EQ((matrix[0, 1]), math::sqrt(C::real(3)) / C::real(2));
  for (int spin2 : {1, 2, 3, 6, 12, 32, 128, 130})
  {
    QNum const j(s, spin2);
    for (int e : {0, spin2 / 2 * 2})
      for (int f : {2, spin2 * 2})
      {
        QNum const left(s, e), right(s, f);
        auto const exact = s.factors().front().factor->exact_F_code(spin2, spin2, spin2, spin2, e, f);
        auto const actual = table.F(j, j, j, j, left, right);
        C::expect_precision(actual);
        EXPECT_EQ(mpreal(actual, p), oracle(exact, p));
      }
  }
  EXPECT_EQ(table.R(h, h, z), C::real(-1));
  EXPECT_EQ(table.dimension(one), C::real(3));
}
TEST(SymmetrySymbols, Float32) { check_precision<test::ScalarPrecisionContext<float, false>>(); }
TEST(SymmetrySymbols, Float64) { check_precision<test::ScalarPrecisionContext<double, false>>(); }
#if UNI20_HAS_FLOAT80
TEST(SymmetrySymbols, Float80) { check_precision<test::ScalarPrecisionContext<float80, false>>(); }
#endif
#if UNI20_HAS_FLOAT128
TEST(SymmetrySymbols, Float128) { check_precision<test::ScalarPrecisionContext<float128, false>>(); }
#endif
TEST(SymmetrySymbols, Mpfr)
{
  check_precision<test::ScalarPrecisionContext<mpreal, false, 128>>();
  check_precision<test::ScalarPrecisionContext<mpreal, false, 256>>();
  check_precision<test::ScalarPrecisionContext<mpreal, false, 128>>();
}

TEST(SymmetrySymbols, RoundOnlyOnce)
{
  auto const tiny = uni20::pown(mpreal(2), -300);
  auto const gap = uni20::numeric_limits<float>::denorm_min();
  EXPECT_EQ(ExactSymbol::root(1, tiny).at<float>(), 0.0f);
  EXPECT_EQ(ExactSymbol::root(1, tiny * mpreal("1.000000001", Precision::exact())).at<float>(), gap);
  EXPECT_EQ(ExactSymbol::root(-1, tiny * mpreal(9)).at<float>(), -2 * gap);
  EXPECT_EQ(ExactSymbol::root(1, tiny * mpreal("8.999999999", Precision::exact())).at<float>(), gap);
  EXPECT_EQ(ExactSymbol::root(1, tiny * mpreal("25.000000001", Precision::exact())).at<float>(), 3 * gap);
  auto const square = mpreal("1.000000119209293103495", Precision::exact());
  EXPECT_THROW(ExactSymbol::root(1, mpreal(-1)), std::invalid_argument);
  EXPECT_THROW(ExactSymbol::root(1, mpreal(1, Precision::bits(128))), std::invalid_argument);
  auto const q = root(1, 25, 3);

  EXPECT_EQ(q.at<double>(), 2.8867513459481287);
  EXPECT_EQ(ExactSymbol::root(1, square).at<float>(), 1.0f + uni20::numeric_limits<float>::epsilon());
  EXPECT_THROW(ExactSymbol(1).at<mpreal>(Precision::exact()), std::invalid_argument);
}

TEST(SymmetrySymbols, BorrowedEntriesSurviveTableGrowth)
{
  Symmetry const s{"J:SU(2),N:U(1)"};
  auto const p = Precision::bits(128);
  auto const table = s.symbols<mpreal>(p);
  auto const unit = QNum::identity(s);
  auto const h = make_qnum(s, {{"J", spin(1)}});
  auto const& entry = table.F(h, h, h, h, unit, unit);
  auto const view = table.F_matrix(h, h, h, h);
  auto const& exchange = table.R(h, h, unit);
  auto const& indicator = table.kappa(h);
  auto const& twist = table.twist(h);
  auto const& dimension = table.dimension(h);

  // Vary only the spectator charge, growing every converted table.
  for (int n = 1; n <= 64; ++n)
  {
    auto const x = make_qnum(s, {{"J", spin(1)}, {"N", n}});
    table.F_matrix(x, unit, unit, x);
    table.R(x, unit, x);
    table.kappa(x);
    table.twist(x);
    table.dimension(x);
  }
  auto const same = s.symbols<mpreal>(p);
  EXPECT_EQ(&entry, &same.F(h, h, h, h, unit, unit));
  EXPECT_EQ(view.values.data(), same.F_matrix(h, h, h, h).values.data());
  EXPECT_EQ(&exchange, &same.R(h, h, unit));
  EXPECT_EQ(&indicator, &same.kappa(h));
  EXPECT_EQ(&twist, &same.twist(h));
  EXPECT_EQ(&dimension, &same.dimension(h));
  EXPECT_EQ(entry, mpreal("-0.5", p));
  EXPECT_EQ((view[0, 0]), entry);
  EXPECT_EQ(exchange, mpreal(-1, p));
  EXPECT_EQ(indicator, mpreal(-1, p));
  EXPECT_EQ(twist, mpreal(1, p));
  EXPECT_EQ(dimension, mpreal(2, p));
}

TEST(SymmetrySymbols, ConcurrentRequests)
{
  Symmetry const s{"spin:SU(2)"};
  QNum const h(s, 1), zero(s, 0), one(s, 2);
  async::TbbScheduler scheduler{4};
  auto const bound = s.symbols<mpreal>(Precision::bits(128));
  auto const copy = bound;
  std::array<mpreal, 64> results;
  scheduler.execute_batch(results.size(), [&](std::size_t i) {
    Symmetry const same{"spin:SU(2)"};
    results[i] = same.symbols<mpreal>(Precision::bits(i % 2 ? 128 : 256)).F(h, h, h, h, zero, one);
  });
  EXPECT_EQ(&copy.F(h, h, h, h, zero, one), &s.symbols<mpreal>(Precision::bits(128)).F(h, h, h, h, zero, one));
  EXPECT_NE(&copy.F(h, h, h, h, zero, one), &s.symbols<mpreal>(Precision::bits(256)).F(h, h, h, h, zero, one));
  for (std::size_t i = 0; i < results.size(); ++i)
  {
    auto const p = Precision::bits(i % 2 ? 128 : 256);
    EXPECT_EQ(results[i].precision(), p);
    EXPECT_EQ(results[i], oracle(root(1, 3, 4), p));
  }
}
#endif
} // namespace
