#include <uni20/common/ordered_code_hash.hpp>
#include <uni20/symmetry/qnum.hpp>
#include <uni20/symmetry/qnum_presentation.hpp>

#include <fmt/format.h>
#include <fmt/ranges.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <compare>
#include <concepts>
#include <cstdint>
#include <format>
#include <functional>
#include <map>
#include <ranges>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

using namespace uni20;
using namespace uni20::symmetry;

TEST(SymmetryTest, ParseCanonicalizesSpacing)
{
  Symmetry const sym_a{"N:U(1),Sz:U(1)"};
  Symmetry const sym_b{"  N:U(1) ,  Sz:U(1) "};

  EXPECT_EQ(sym_a, sym_b);
  EXPECT_EQ(sym_a.factor_count(), 2);
  EXPECT_EQ(to_string(sym_a), "N:U(1),Sz:U(1)");
}

TEST(SymmetryTest, TrivialIsTheCanonicalEmptyProduct)
{
  auto const sym = Symmetry::trivial();
  EXPECT_TRUE(sym.valid());
  EXPECT_NE(sym, Symmetry{});
  EXPECT_EQ(sym.factor_count(), 0u);
  EXPECT_TRUE(sym.factors().empty());
  EXPECT_EQ(to_string(sym), "trivial");
  EXPECT_EQ(Symmetry::parse(to_string(sym)), sym);
  EXPECT_EQ(Symmetry{" trivial "}, sym);
  EXPECT_THROW(static_cast<void>(Symmetry{" "}), std::invalid_argument);
  EXPECT_THROW(static_cast<void>(Symmetry{"N:U(1),trivial"}), std::invalid_argument);
  EXPECT_NE(Symmetry{"trivial:U(1)"}, sym);
}

static_assert(std::three_way_comparable<QNum, std::strong_ordering>);

TEST(QNumTest, TrivialSymmetryHasExactlyOneCharge)
{
  auto const sym = Symmetry::trivial();
  auto const q = make_qnum(sym, {});
  EXPECT_TRUE(is_identity(q));
  EXPECT_EQ(q, QNum(sym, 0));
  EXPECT_EQ(q, QNum::identity(sym));
  EXPECT_EQ(q <=> QNum::identity(sym), std::strong_ordering::equal);
  EXPECT_EQ(q + q, q);
  EXPECT_EQ(dual(q), q);
  EXPECT_EQ(degree(q), 1);
  EXPECT_DOUBLE_EQ(sym.symbols<double>().dimension(q), 1.0);
  EXPECT_EQ(to_string(q), "()");
  EXPECT_THROW(static_cast<void>(QNum(sym, 1)), std::invalid_argument);
  EXPECT_THROW(static_cast<void>(QNum(sym, std::uint64_t{1} << 63)), std::overflow_error);
  EXPECT_THROW(static_cast<void>(make_qnum(sym, {{"N", 0}})), std::invalid_argument);

  Symmetry const particle{"N:U(1)"};
  EXPECT_EQ(coerce(q, particle), QNum::identity(particle));
  EXPECT_EQ(coerce(QNum::identity(particle), sym), q);
  EXPECT_THROW(static_cast<void>(coerce(make_qnum(particle, {{"N", 1}}), sym)), std::invalid_argument);
}

TEST(QNumTest, TabularFactorLabelsHaveSeparateNamesAndValues)
{
  using Field = std::pair<std::string, std::string>;
  std::vector<Field> fields;
  auto const collect = [&](std::string_view name, std::string_view value) { fields.emplace_back(name, value); };
  for_each_formatted_factor(QNum::identity(Symmetry::trivial()), collect);
  EXPECT_TRUE(fields.empty());

  Symmetry const sym{"N:U(1),Sz:U(1)"};
  auto const q = make_qnum(sym, {{"Sz", U1{-0.5}}, {"N", 2}});
  for_each_formatted_factor(q, collect);
  EXPECT_EQ(fields, (std::vector<Field>{{"N", "2"}, {"Sz", "-0.5"}}));
  EXPECT_EQ(to_string(q), "N=2,Sz=-0.5");
}

TEST(QNumTest, U1EncodingUsesCanonicalDisplayOrder)
{
  Symmetry const sym{"N:U(1)"};

  auto const zero = make_qnum(sym, {{"N", 0}});
  auto const plus_half = make_qnum(sym, {{"N", U1{half_int{0.5}}}});
  auto const minus_half = make_qnum(sym, {{"N", U1{half_int{-0.5}}}});
  auto const plus_one = make_qnum(sym, {{"N", 1}});
  auto const minus_one = make_qnum(sym, {{"N", -1}});

  EXPECT_EQ(zero.raw_code(), 0);
  EXPECT_EQ(plus_half.raw_code(), 1);
  EXPECT_EQ(minus_half.raw_code(), 2);
  EXPECT_EQ(plus_one.raw_code(), 3);
  EXPECT_EQ(minus_one.raw_code(), 4);

  std::array charges{minus_one, plus_half, plus_one, zero, minus_half};
  std::ranges::sort(charges);
  EXPECT_EQ(charges, (std::array{zero, plus_half, minus_half, plus_one, minus_one}));
  EXPECT_LT(plus_one, minus_one);
  EXPECT_GT(U1{1}, U1{-1});
}

TEST(QNumTest, MapOrdersCyclicChargesByDistanceFromIdentity)
{
  Symmetry const sym{"Q:Z(4)"};
  std::map<QNum, int> residues;
  for (int k : {2, 3, 0, 1})
    residues.emplace(make_qnum(sym, {{"Q", Z(4)(k)}}), k);

  EXPECT_TRUE(std::ranges::equal(residues | std::views::values, std::array{0, 1, 3, 2}));
}

TEST(QNumTest, HashUsesTheCodeWhileEqualityIncludesTheSymmetry)
{
  Symmetry const particles{"N:U(1)"}, spin{"Sz:U(1)"};
  QNum const a{particles, 7}, same{particles, 7}, other{spin, 7};
  auto const hash = std::hash<QNum>{};
  EXPECT_EQ(a, same);
  EXPECT_EQ(hash(a), hash(same));
  EXPECT_NE(a, other);
  EXPECT_EQ(hash(a), hash(other));
  EXPECT_EQ(hash(a), OrderedCodeHash{}(std::array{a.raw_code()}));
  EXPECT_EQ((std::unordered_set<QNum>{a, same, other}).size(), 2u);
  EXPECT_NE(QNum{}, QNum::identity(particles));
  EXPECT_EQ(hash(QNum{}), hash(QNum::identity(particles)));
}

TEST(QNumTest, ReservesHighBitForOutOfLineRepresentation)
{
  Symmetry const sym{"N:U(1)"};
  constexpr auto out_of_line_mask = std::uint64_t{1} << 63;
  constexpr auto boundary_twice = std::int64_t{1} << 62;

  auto const last_inline = make_qnum(sym, {{"N", U1{from_twice(boundary_twice)}}});
  EXPECT_EQ(last_inline.raw_code(), out_of_line_mask - 1);

  auto const first_out_of_line = U1{from_twice(-boundary_twice)};
  EXPECT_THROW(static_cast<void>(make_qnum(sym, {{"N", first_out_of_line}})), std::overflow_error);
  EXPECT_THROW(static_cast<void>(QNum(sym, out_of_line_mask)), std::overflow_error);
}

TEST(QNumTest, DirectProductPackingAlsoReservesHighBit)
{
  Symmetry const sym{"N:U(1),Sz:U(1)"};
  // The inner square alone contains (2 * component_twice - 1)^2 tuples.
  constexpr auto component_twice = std::int64_t{1} << 31;
  auto const component = U1{from_twice(component_twice)};

  EXPECT_THROW(static_cast<void>(make_qnum(sym, {{"N", component}, {"Sz", component}})), std::overflow_error);
}

TEST(QNumTest, BasicU1OperationsWork)
{
  Symmetry const sym{"N:U(1),Sz:U(1)"};
  auto const q1 = make_qnum(sym, {{"N", U1{half_int{2.5}}}, {"Sz", U1{half_int{-0.5}}}});
  auto const q2 = make_qnum(sym, {{"N", U1{half_int{-1.5}}}, {"Sz", U1{half_int{0.5}}}});
  auto const sum = q1 + q2;

  EXPECT_EQ(u1_component(q1, "N"), U1{half_int{2.5}});
  EXPECT_EQ(u1_component(q1, "Sz"), U1{half_int{-0.5}});
  EXPECT_EQ(to_string(q1), "N=2.5,Sz=-0.5");
  EXPECT_EQ(u1_component(dual(q1), "N"), U1{half_int{-2.5}});
  EXPECT_EQ(u1_component(dual(q1), "Sz"), U1{half_int{0.5}});
  EXPECT_EQ(u1_component(sum, "N"), U1{1});
  EXPECT_EQ(u1_component(sum, "Sz"), U1{0});
  EXPECT_TRUE(is_identity(make_qnum(sym, {{"N", 0}, {"Sz", 0}})));
  EXPECT_DOUBLE_EQ(sym.symbols<double>().dimension(q1), 1.0);
  EXPECT_EQ(degree(q1), 1);
}

TEST(QNumTest, IdentityAndMissingComponentsDefaultToZero)
{
  Symmetry const sym{"N:U(1),Sz:U(1)"};

  auto const identity_q = QNum::identity(sym);
  auto const n_only = make_qnum(sym, {{"N", U1{half_int{1.5}}}});

  EXPECT_TRUE(is_identity(identity_q));
  EXPECT_EQ(to_string(identity_q), "N=0,Sz=0");
  EXPECT_EQ(u1_component(n_only, "N"), U1{half_int{1.5}});
  EXPECT_EQ(u1_component(n_only, "Sz"), U1{0});
}

TEST(QNumTest, InvalidInputsThrowUsefulErrors)
{
  Symmetry const sym{"N:U(1),Sz:U(1)"};
  QNum const invalid;

  EXPECT_FALSE(invalid.valid());
  EXPECT_THROW(static_cast<void>(invalid.symmetry()), std::logic_error);
  EXPECT_THROW(static_cast<void>(invalid.raw_code()), std::logic_error);
  EXPECT_THROW(static_cast<void>(is_identity(invalid)), std::logic_error);
  EXPECT_THROW(static_cast<void>(dual(invalid)), std::logic_error);
  EXPECT_THROW(static_cast<void>(invalid + QNum::identity(sym)), std::logic_error);
  EXPECT_THROW(static_cast<void>(QNum::identity(sym) + invalid), std::logic_error);

  EXPECT_THROW(static_cast<void>(make_qnum(sym, {{"Bogus", 0}})), std::invalid_argument);
  EXPECT_THROW(static_cast<void>(make_qnum(sym, {{"N", 0}, {"N", 1}})), std::invalid_argument);
  EXPECT_THROW(static_cast<void>(u1_component(make_qnum(sym, {{"N", 0}}), "Bogus")), std::invalid_argument);
}

TEST(QNumTest, CoercionUsesNamedComponents)
{
  Symmetry const particle{"N:U(1)"};
  Symmetry const full{"N:U(1),Sz:U(1)"};

  auto const n_only = make_qnum(particle, {{"N", U1{half_int{3.5}}}});
  auto const lifted = coerce(n_only, full);

  EXPECT_EQ(u1_component(lifted, "N"), U1{half_int{3.5}});
  EXPECT_EQ(u1_component(lifted, "Sz"), U1{0});

  auto const drop_ok = coerce(make_qnum(full, {{"N", U1{half_int{1.5}}}, {"Sz", U1{0}}}), particle);
  EXPECT_EQ(u1_component(drop_ok, "N"), U1{half_int{1.5}});

  EXPECT_THROW(static_cast<void>(coerce(make_qnum(full, {{"N", U1{1}}, {"Sz", U1{half_int{0.5}}}}), particle)),
               std::invalid_argument);
}

TEST(QNumTest, OperatorPlusRequiresMatchingSymmetry)
{
  auto const n = make_qnum(Symmetry{"N:U(1)"}, {{"N", 1}});
  auto const sz = make_qnum(Symmetry{"Sz:U(1)"}, {{"Sz", 1}});

  EXPECT_THROW(static_cast<void>(n + sz), std::invalid_argument);
}

static_assert(std::ranges::random_access_range<QNumList>);
static_assert(std::same_as<std::ranges::range_reference_t<QNumList const>, QNum>);
static_assert(std::same_as<decltype(std::declval<QNumList const&>()[0]), QNum>);
static_assert(std::same_as<decltype(std::declval<QNumList&>().codes()), std::span<std::uint64_t const>>);

TEST(QNumListTest, CodesRoundTripWithOrderDuplicatesAndSymmetry)
{
  Symmetry const sym{"N:U(1),P:Parity"};
  auto const a = make_qnum(sym, {{"N", -1}, {"P", Parity{-1}}});
  auto const b = QNum::identity(sym);
  QNumList list(sym, {a, b, a});
  EXPECT_TRUE(std::ranges::equal(list.codes(), std::array{a.raw_code(), b.raw_code(), a.raw_code()}));

  QNumList const copy(sym, list.codes());
  EXPECT_NE(copy.codes().data(), list.codes().data());
  list.clear();
  EXPECT_EQ(copy, QNumList(sym, {a, b, a}));
  EXPECT_EQ(copy.end() - copy.begin(), 3);
  EXPECT_EQ(copy.begin()[1], b);
  EXPECT_EQ(*(copy.end() - 1), a);
  EXPECT_EQ(copy[0].symmetry(), sym);
  for (auto q : copy)
    EXPECT_EQ(q.symmetry(), sym);

  EXPECT_EQ(QNumList(sym, list.codes()), list);
  EXPECT_NE(QNumList(Symmetry{"Sz:U(1),P:Parity"}, copy.codes()), copy);
}

TEST(QNumListTest, SinglePassCodesPreserveRepetitionsUntilNormalized)
{
  Symmetry const sym{"P:Parity"};
  std::istringstream input("1 0 1");
  QNumList list(sym, std::ranges::istream_view<std::uint64_t>(input));
  EXPECT_TRUE(std::ranges::equal(list.codes(), std::array{1u, 0u, 1u}));
  list.sort();
  EXPECT_TRUE(std::ranges::equal(list.codes(), std::array{0u, 1u, 1u}));
  list.normalize();
  EXPECT_TRUE(std::ranges::equal(list.codes(), std::array{0u, 1u}));
}

TEST(QNumListTest, ContainsAndNormalizes)
{
  Symmetry const sym{"N:U(1)"};

  QNumList list(sym);
  list.push_back(make_qnum(sym, {{"N", 2}}));
  list.push_back(make_qnum(sym, {{"N", 1}}));
  list.push_back(make_qnum(sym, {{"N", 2}}));

  EXPECT_TRUE(list.contains(make_qnum(sym, {{"N", 1}})));
  EXPECT_FALSE(list.contains(QNum::identity(sym)));

  list.normalize();
  ASSERT_EQ(list.size(), 2);
  EXPECT_EQ(u1_component(list[0], "N"), U1{1});
  EXPECT_EQ(u1_component(list[1], "N"), U1{2});
}

#ifndef NDEBUG
TEST(QNumDeathTest, OrderingRequiresValidChargesOfTheSameSymmetry)
{
  GTEST_FLAG_SET(death_test_style, "threadsafe");
  auto const n = QNum::identity(Symmetry{"N:U(1)"});
  auto const sz = QNum::identity(Symmetry{"Sz:U(1)"});
  EXPECT_DEATH(static_cast<void>(n < sz), "QNum::operator<=>");
  EXPECT_DEATH(static_cast<void>(QNum{} < n), "QNum::operator<=>");
  EXPECT_DEATH(static_cast<void>(n < QNum{}), "QNum::operator<=>");
  EXPECT_DEATH(static_cast<void>(QNum{} <=> QNum{}), "QNum::operator<=>");
}

TEST(QNumListDeathTest, RequiresMatchingSymmetry)
{
  GTEST_FLAG_SET(death_test_style, "threadsafe");
  Symmetry const sym{"N:U(1)"};
  auto const other = QNum::identity(Symmetry{"Sz:U(1)"});
  QNumList list(sym, {QNum::identity(sym)});

  EXPECT_DEATH(list.contains(QNum{}), "QNumList::contains");
  EXPECT_DEATH(list.contains(other), "QNumList::contains");
  EXPECT_DEATH(list.push_back(QNum{}), "QNumList::push_back");
  EXPECT_DEATH(list.push_back(other), "QNumList::push_back");
  EXPECT_DEATH(static_cast<void>(QNumList(sym, {QNum::identity(sym), other})), "QNumList::push_back");
}
#endif

TEST(QNumListTest, ClearPreservesTypedEmptyList)
{
  Symmetry const sym{"N:U(1)"};
  QNumList list(sym, {make_qnum(sym, {{"N", 0}}), make_qnum(sym, {{"N", 1}})});

  list.clear();

  EXPECT_TRUE(list.empty());
  EXPECT_EQ(list.symmetry(), sym);
  list.push_back(make_qnum(sym, {{"N", -1}}));
  EXPECT_EQ(u1_component(list[0], "N"), U1{-1});
}

TEST(QNumTest, FormatsNumericalRangeAndTupleElementsWithoutQuotes)
{
  std::array const halves{half_int{-0.5}, half_int{2}};
  std::pair const charges{U1{-1.5}, Z(3)(half_int{0.5})};
  EXPECT_EQ(fmt::format("{}", halves), "[-0.5, 2]");
  EXPECT_EQ(fmt::format("{::r}", halves), "[-1/2, 2]");
  EXPECT_EQ(fmt::format("{}", charges), "(-1.5, 0.5)");
  Symmetry const sym{"N:U(1),Q:Z(3)"};
  std::pair const labels{sym, QNum::identity(sym)};
  EXPECT_EQ(fmt::format("{}", labels), R"labels(("N:U(1),Q:Z(3)", "N=0,Q=0"))labels");
  std::array const sectors{QNum::identity(sym), make_qnum(sym, {{"N", 1}, {"Q", Z(3)(2)}})};
  EXPECT_EQ(fmt::format("{::}", sectors), "[N=0,Q=0, N=1,Q=2]");
#if defined(__cpp_lib_format_ranges) && __cpp_lib_format_ranges >= 202207L
  EXPECT_EQ(std::format("{}", halves), "[-0.5, 2]");
  EXPECT_EQ(std::format("{::r}", halves), "[-1/2, 2]");
  EXPECT_EQ(std::format("{}", charges), "(-1.5, 0.5)");
  EXPECT_EQ(std::format("{}", labels), R"labels(("N:U(1),Q:Z(3)", "N=0,Q=0"))labels");
  EXPECT_EQ(std::format("{::}", sectors), "[N=0,Q=0, N=1,Q=2]");
#endif
}

TEST(QNumTest, FormatsNamedSectorAsOneField)
{
  auto const q = make_qnum(Symmetry{"N:U(1),Q:Z(3)"}, {{"N", U1{-1.5}}, {"Q", Z(3)(half_int{0.5})}});
  EXPECT_EQ(fmt::format("{}", q), "N=-1.5,Q=0.5");
  EXPECT_EQ(std::format("{:labels}", q), to_string(q));
  EXPECT_EQ(fmt::format("{:labels:r}", q), "N=-3/2,Q=1/2");
  EXPECT_EQ(fmt::format("{:types}", q), "N:U(1)=-1.5,Q:Z(3)=0.5");
  EXPECT_EQ(std::format("{:types:r}", q), "N:U(1)=-3/2,Q:Z(3)=1/2");
  EXPECT_EQ(std::format("{:p}", q), "N=−1½,Q=½");
  EXPECT_EQ(fmt::format("{:values:p:>8}", q), "   −1½,½");
  EXPECT_EQ(fmt::format("{:values}", q), "-1.5,0.5");
  EXPECT_EQ(fmt::format("{:values:r:>{}}", q, 10), "  -3/2,1/2");
  EXPECT_THROW((void)fmt::format(fmt::runtime("{:types:unknown}"), q), fmt::format_error);
  EXPECT_THROW((void)std::vformat("{:both}", std::make_format_args(q)), std::format_error);
  EXPECT_EQ(std::format("{:>14}", q), "  N=-1.5,Q=0.5");
  EXPECT_THROW((void)fmt::format("{}", QNum{}), std::logic_error);
}

TEST(SymmetryTest, FormatsCanonicalSpecificationOrFactorLabels)
{
  Symmetry const sym{" N : U(1) , Q : Z(3) "};
  EXPECT_EQ(fmt::format("{}", sym), "N:U(1),Q:Z(3)");
  EXPECT_EQ(std::format("{}", sym), to_string(sym));
  EXPECT_EQ(fmt::format("{:types}", sym), to_string(sym));
  EXPECT_EQ(Symmetry::parse(std::format("{:types}", sym)), sym);
  EXPECT_EQ(std::format("{:labels}", sym), "N,Q");
  EXPECT_EQ(fmt::format("{:labels:>{}}", sym, 6), "   N,Q");
  EXPECT_EQ(std::format("{:>15}", sym), "  N:U(1),Q:Z(3)");
  EXPECT_THROW((void)fmt::format(fmt::runtime("{:both}"), sym), fmt::format_error);
  EXPECT_THROW((void)std::vformat("{:values}", std::make_format_args(sym)), std::format_error);
  EXPECT_THROW((void)fmt::format("{}", Symmetry{}), std::logic_error);
}

TEST(QNumPresentation, RendersTheSameReportUsingTheDestinationCharsetAndWidths)
{
  namespace p = uni20::presentation;
  p::report_builder report;
  auto& table = report.table("Sectors").column("charge", p::table_alignment::right).column("id");
  {
    Symmetry const sym{"S:U(1),Q:Z(3)"};
    auto const q = make_qnum(sym, {{"S", U1{-1.5}}, {"Q", Z(3)(half_int{2.5})}});
    table.row(p::pretty_charge(q, factor_heading::values), "a")
        .row(p::pretty_charge(QNum::identity(sym), factor_heading::values), "b");
  }

  // Literal cells independently establish the expected widths and padding for each destination.
  auto expected = [](std::string_view charges, p::output_policy const& policy) {
    p::report_builder reference;
    reference.table("Sectors").column("charge", p::table_alignment::right).column("id")
        .row(charges, "a").row("0,0", "b");
    return p::render_plain(reference, policy);
  };
  for (auto charset : {p::text_charset::ascii_replace, p::text_charset::ascii_escape, p::text_charset::utf8})
  {
    auto policy = p::plain_policy();
    policy.charset = charset;
    policy.glyphs = p::glyph_set::ascii;
    for (auto width : {p::ambiguous_width::narrow, p::ambiguous_width::wide})
    {
      policy.ambiguous = width;
      auto const charges = charset == p::text_charset::utf8 ? "−1½,2½" : "-3/2,5/2";
      EXPECT_EQ(p::render_plain(report, policy), expected(charges, policy));
    }
  }
}

TEST(QNumPresentation, PreservesHeadingsAndDefaultDecimalCells)
{
  namespace p = uni20::presentation;
  auto const q = make_qnum(Symmetry{"Sz:U(1)"}, {{"Sz", U1{-1.5}}});
  p::report_builder report;
  report.table("Sector")
      .column("default").column("labels").column("types")
      .row(q, p::pretty_charge(q), p::pretty_charge(q, factor_heading::types));

  auto check = [&](p::output_policy const& policy, std::string_view labels, std::string_view types) {
    p::report_builder reference;
    reference.table("Sector").column("default").column("labels").column("types").row("Sz=-1.5", labels, types);
    EXPECT_EQ(p::render_plain(report, policy), p::render_plain(reference, policy));
  };
  check(p::plain_policy(), "Sz=−1½", "Sz:U(1)=−1½");
  check(p::strict_ascii_policy(), "Sz=-3/2", "Sz:U(1)=-3/2");
}
