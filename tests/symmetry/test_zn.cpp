#include <uni20/symmetry/block_tensor_adjoint.hpp>
#include <uni20/symmetry/block_tensor_contract.hpp>
#include <uni20/symmetry/block_tensor_linear.hpp>
#include <uni20/symmetry/block_tensor_repartition.hpp>
#include <uni20/symmetry/block_tensor_svd.hpp>
#include <uni20/symmetry/qnum.hpp>
#include <uni20/symmetry/zn.hpp>

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <format>
#include <functional>
#include <limits>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace
{

using namespace uni20;
using namespace uni20::symmetry;

// The charge k/2, from its doubled value k.
auto halves(std::int64_t twice) -> half_int { return from_twice(static_cast<half_int::value_type>(twice)); }

// Twice the residue of a named Z(N) component, so that half-integer charges compare as integers.
auto twice_residue(QNum const& q, std::string_view name) -> std::int64_t
{
  return zn_component(q, name).value().twice();
}

// Cyclic charges are usable in constant expressions.
static_assert(Z(3)(5) == Z(3)(2));
static_assert(Z(3)(-1).value() == half_int{2});
static_assert(dual(Z(3)(1)) == Z(3)(2));
static_assert(Z(3)(2) + Z(3)(2) == Z(3)(1));
static_assert(Z(3)(1) - Z(3)(2) == Z(3)(2));
static_assert(Z(4)(2).order() == 4);
static_assert(Z(1)(3) == Z(1)(0));

// The residue of a named Z(N) component that holds an integer charge.
auto residue(QNum const& q, std::string_view name) -> std::int64_t { return zn_component(q, name).value().to_int(); }

TEST(ZnTest, ParsesAnyOrderAndKeepsOneFactorPerOrder)
{
  Symmetry const three{"Q:Z(3)"};
  Symmetry const spaced{"  Q : Z(3) "};
  Symmetry const twelve{"Q:Z(12)"};

  EXPECT_EQ(to_string(three), "Q:Z(3)");
  EXPECT_EQ(three, spaced);
  EXPECT_NE(three, twelve);
  EXPECT_EQ(to_string(twelve), "Q:Z(12)");

  EXPECT_EQ(&detail::zn_factor(3), &detail::zn_factor(3));
  EXPECT_NE(&detail::zn_factor(3), &detail::zn_factor(4));
  EXPECT_EQ(detail::zn_factor(3).order(), 3u);
  EXPECT_EQ(detail::zn_factor(3).type_name(), "Z(3)");
}

TEST(ZnTest, RefusesNamesThatAreNotAPositiveOrder)
{
  for (auto const* kind : {"Z(0)", "Z()", "Z(3", "Z(-3)", "Z(+3)", "Z(03)", "Z( 3)", "Z(3) x", "Z(3.0)", "Z(three)",
                           "Z(99999999999999999999999)", "Z(4611686018427387905)"})
  {
    EXPECT_THROW(static_cast<void>(Symmetry{std::string{"Q:"} + kind}), std::invalid_argument) << kind;
  }
  // Names of another form are not offered to the family at all.
  EXPECT_THROW(static_cast<void>(Symmetry{"Q:z(3)"}), std::invalid_argument);
  EXPECT_THROW(static_cast<void>(Symmetry{"Q:Z3"}), std::invalid_argument);
  // The orders run from 1 to 2^62.
  EXPECT_NO_THROW(static_cast<void>(Symmetry{"Q:Z(1)"}));
  EXPECT_NO_THROW(static_cast<void>(Symmetry{"Q:Z(4611686018427387904)"}));
}

TEST(ZnValueTest, CarriesItsOrderAndReducesModuloN)
{
  auto const two = Z(3)(2);
  EXPECT_EQ(two.order(), 3u);
  EXPECT_EQ(two.value(), half_int{2});
  EXPECT_EQ(two, (ZN{3, 2}));

  EXPECT_EQ(Z(3)(5), two);
  EXPECT_EQ(Z(3)(-1), two);
  EXPECT_EQ(Z(3)(-3), Z(3)(0));
  EXPECT_EQ(Z(3)(halves(7)), Z(3)(halves(1)));
  EXPECT_EQ(Z(3)(halves(-1)), Z(3)(halves(5)));
  EXPECT_EQ(Z(3)(halves(-1)).value(), halves(5));

  // The same residue in another group is another charge.
  EXPECT_NE(Z(3)(1), Z(4)(1));

  EXPECT_EQ(to_string(two), "2");
  EXPECT_EQ(to_string(Z(3)(halves(5))), "2.5");
  EXPECT_EQ(std::format("{}", Z(3)(halves(5))), "2.5");
  EXPECT_EQ(fmt::format("{:p}", Z(3)(halves(-1))), "2½");
  EXPECT_EQ(std::format("{:r}", Z(3)(halves(-1))), "5/2");
  std::ostringstream out;
  out << Z(3)(halves(1));
  EXPECT_EQ(out.str(), "0.5");
  EXPECT_EQ(std::hash<ZN>{}(Z(3)(5)), std::hash<ZN>{}(two));
}

TEST(ZnValueTest, RefusesAnOrderOutsideOneToTwoToTheSixtyTwo)
{
  EXPECT_THROW(static_cast<void>(Z(0)), std::invalid_argument);
  EXPECT_THROW(static_cast<void>(ZN(0, 0)), std::invalid_argument);
  EXPECT_THROW(static_cast<void>(Z((std::uint64_t{1} << 62) + 1)), std::invalid_argument);

  auto const largest = Z(std::uint64_t{1} << 62);
  EXPECT_EQ(dual(largest(1)) + largest(1), largest(0));
  EXPECT_EQ(dual(largest(halves(1))) + largest(halves(1)), largest(0));

  // The largest stored values: twice the residue N - 1/2 is 2N - 1, and their sum, 4N - 2, is the
  // largest intermediate of any addition.  The most negative doubled charge reduces to 0.
  auto const top = largest(halves(-1));
  EXPECT_EQ(top.twice(), (std::uint64_t{1} << 63) - 1);
  EXPECT_EQ(top + top, largest(-1));
  EXPECT_EQ(top - top, largest(0));
  EXPECT_EQ(dual(top), largest(halves(1)));
  EXPECT_EQ(largest(halves(std::numeric_limits<std::int64_t>::min())), largest(0));
  EXPECT_EQ(largest(halves(std::numeric_limits<std::int64_t>::min() + 1)), largest(halves(1)));

  // The factor of the largest order: its last code is the charge N/2, and the two codes before it
  // are the charges on either side of that one.
  std::uint64_t const order = std::uint64_t{1} << 62;
  auto const& factor = detail::zn_factor(order);
  std::uint64_t const last = 2 * order - 1;
  auto const antipode = largest(halves(std::int64_t{1} << 62));
  EXPECT_EQ(make_qnum(Symmetry{"Q:Z(4611686018427387904)"}, {{"Q", antipode}}).raw_code(), last);
  EXPECT_EQ(factor.decode(last), antipode);
  EXPECT_EQ(factor.encode(antipode), last);
  EXPECT_EQ(factor.dual_code(last), last);
  EXPECT_EQ(factor.add_codes(last, last), 0u);
  EXPECT_EQ(factor.dual_code(last - 1), last - 2);
  EXPECT_EQ(factor.add_codes(last - 1, last - 2), 0u);
  EXPECT_EQ(factor.add_codes(last, 1), last - 1);
  EXPECT_EQ(factor.decode(last - 1), antipode + largest(halves(1)));
  EXPECT_EQ(factor.decode(last - 2), antipode - largest(halves(1)));
  EXPECT_THROW(static_cast<void>(factor.decode(last + 1)), std::invalid_argument);
}

TEST(ZnValueTest, HalfIntegerChargesOfZ3FuseModuloThree)
{
  auto const half = Z(3)(halves(1));
  EXPECT_EQ(half + half, Z(3)(1));
  EXPECT_EQ(dual(half), Z(3)(halves(5)));
  EXPECT_EQ(half + Z(3)(halves(5)), Z(3)(0));
  EXPECT_EQ(Z(3)(1) - half, half);

  // The same three statements on packed quantum numbers.
  Symmetry const sym{"Q:Z(3)"};
  auto const q_half = make_qnum(sym, {{"Q", half}});
  EXPECT_EQ(q_half + q_half, make_qnum(sym, {{"Q", Z(3)(1)}}));
  EXPECT_EQ(dual(q_half), make_qnum(sym, {{"Q", Z(3)(halves(5))}}));
  EXPECT_TRUE(is_identity(q_half + make_qnum(sym, {{"Q", Z(3)(halves(5))}})));
  EXPECT_EQ(to_string(q_half), "Q=0.5");
  EXPECT_EQ(to_string(dual(q_half)), "Q=2.5");
}

TEST(ZnValueTest, ValuesOfDifferentOrdersDoNotCombine)
{
  EXPECT_THROW(static_cast<void>(Z(3)(1) + Z(4)(1)), std::invalid_argument);
  EXPECT_THROW(static_cast<void>(Z(3)(1) - Z(4)(1)), std::invalid_argument);
  EXPECT_THROW(static_cast<void>(detail::zn_factor(3).encode(Z(4)(1))), std::invalid_argument);
}

TEST(ZnTest, CodesFollowTheCyclicDistanceFromTheIdentity)
{
  // Raw-code order for Z(3) and Z(4), as doubled residues.  At one distance the residue at most N/2
  // comes first, then its dual, and the charge N/2, its own dual, appears once and last.
  auto const decoded = [](std::uint64_t order) {
    std::vector<std::int64_t> out;
    for (std::uint64_t code = 0; code < 2 * order; ++code)
      out.push_back(detail::zn_factor(order).decode(code).value().twice());
    return out;
  };
  EXPECT_EQ(decoded(3), (std::vector<std::int64_t>{0, 1, 5, 2, 4, 3}));       // 0, 1/2, 5/2, 1, 2, 3/2
  EXPECT_EQ(decoded(4), (std::vector<std::int64_t>{0, 1, 7, 2, 6, 3, 5, 4})); // 0, 1/2, 7/2, 1, 3, 3/2, 5/2, 2

  // With one factor the packed code is the factor-local code.
  Symmetry const sym{"Q:Z(3)"};
  EXPECT_EQ(make_qnum(sym, {{"Q", Z(3)(0)}}).raw_code(), 0u);
  EXPECT_EQ(make_qnum(sym, {{"Q", Z(3)(1)}}).raw_code(), 3u);
  EXPECT_EQ(make_qnum(sym, {{"Q", Z(3)(2)}}).raw_code(), 4u);
  EXPECT_EQ(make_qnum(sym, {{"Q", Z(3)(halves(3))}}).raw_code(), 5u);

  for (std::uint64_t const order : {1u, 2u, 3u, 4u, 7u, 12u})
  {
    auto const& factor = detail::zn_factor(order);
    std::set<std::int64_t> seen;
    std::int64_t previous_distance = 0;
    std::int64_t previous_twice = 0;
    for (std::uint64_t code = 0; code < 2 * order; ++code)
    {
      auto const value = factor.decode(code);
      EXPECT_EQ(factor.encode(value), code);
      EXPECT_EQ(factor.dual_code(code), factor.encode(dual(value)));
      EXPECT_TRUE(seen.insert(value.value().twice()).second);

      auto const twice = value.value().twice();
      auto const period = 2 * static_cast<std::int64_t>(order);
      auto const distance = std::min(twice, period - twice);
      EXPECT_GE(distance, previous_distance);

      // The first charge at a distance is the residue at most N/2; a second one is its dual.
      if (code > 0 && distance == previous_distance)
      {
        EXPECT_EQ(previous_twice, distance);
        EXPECT_EQ(twice, period - distance);
      }
      else
      {
        EXPECT_EQ(twice, distance);
      }
      previous_distance = distance;
      previous_twice = twice;
    }
    EXPECT_EQ(seen.size(), 2 * order);
    EXPECT_EQ(previous_distance, static_cast<std::int64_t>(order));

    EXPECT_THROW(static_cast<void>(factor.decode(2 * order)), std::invalid_argument);
    EXPECT_THROW(static_cast<void>(factor.add_codes(1, 2 * order)), std::invalid_argument);
    EXPECT_THROW(static_cast<void>(factor.dual_code(2 * order)), std::invalid_argument);
  }
}

TEST(ZnTest, GroupLawsHoldForSeveralOrders)
{
  for (int const order : {1, 2, 3, 4, 7, 12})
  {
    Symmetry const sym{"Q:Z(" + std::to_string(order) + ")"};
    auto const group = Z(static_cast<std::uint64_t>(order));
    // The charge a/2, for a = 0, ..., 2N-1.
    auto const charge = [&](int a) { return make_qnum(sym, {{"Q", group(halves(a))}}); };
    int const period = 2 * order;

    for (int a = 0; a < period; ++a)
    {
      EXPECT_EQ(charge(a) + charge(0), charge(a));
      EXPECT_TRUE(is_identity(charge(a) + dual(charge(a))));
      EXPECT_EQ(twice_residue(dual(charge(a)), "Q"), (period - a) % period);
      EXPECT_DOUBLE_EQ(sym.symbols<double>().dimension(charge(a)), 1.0);
      EXPECT_EQ(degree(charge(a)), 1);
      for (int b = 0; b < period; ++b)
      {
        EXPECT_EQ(twice_residue(charge(a) + charge(b), "Q"), (a + b) % period);
        EXPECT_EQ(charge(a) + charge(b), charge(b) + charge(a));
        for (int c = 0; c < period; ++c)
          EXPECT_EQ((charge(a) + charge(b)) + charge(c), charge(a) + (charge(b) + charge(c)));
      }
    }
  }
}

TEST(ZnTest, OrderOneHasTheChargesZeroAndOneHalf)
{
  // Every integer charge of Z(1) is the identity; the charge 1/2 is the projective label.
  Symmetry const sym{"Q:Z(1)"};
  auto const zero = make_qnum(sym, {{"Q", Z(1)(0)}});
  auto const half = make_qnum(sym, {{"Q", Z(1)(halves(1))}});

  EXPECT_TRUE(is_identity(zero));
  EXPECT_EQ(zero.raw_code(), 0u);
  EXPECT_EQ(half.raw_code(), 1u);
  EXPECT_EQ(dual(half), half);
  EXPECT_TRUE(is_identity(half + half));
  EXPECT_EQ(to_string(half), "Q=0.5");

  EXPECT_EQ(Z(1)(5), Z(1)(0));
  EXPECT_EQ(Z(1)(halves(-1)), Z(1)(halves(1)));
  EXPECT_EQ(zn_component(half, "Q"), Z(1)(halves(1)));
  EXPECT_THROW(static_cast<void>(detail::zn_factor(1).decode(2)), std::invalid_argument);

  // Beside other factors.
  Symmetry const mixed{"N:U(1),Q:Z(1),P:Z(2)"};
  auto const q = make_qnum(mixed, {{"N", 1}, {"Q", Z(1)(halves(1))}, {"P", Z(2)(1)}});
  EXPECT_TRUE(is_identity(q + dual(q)));
  EXPECT_EQ(to_string(q), "N=1,Q=0.5,P=1");
}

TEST(ZnTest, ExtractedValuesAddLikePackedCharges)
{
  Symmetry const sym{"Q:Z(3)"};
  auto const two = make_qnum(sym, {{"Q", Z(3)(2)}});

  // 2 + 2 = 1 in Z(3), whether the packed charges or the extracted values are added.
  EXPECT_EQ(zn_component(two + two, "Q"), Z(3)(1));
  EXPECT_EQ(zn_component(two, "Q") + zn_component(two, "Q"), Z(3)(1));

  for (int a = 0; a < 6; ++a)
    for (int b = 0; b < 6; ++b)
    {
      auto const qa = make_qnum(sym, {{"Q", Z(3)(halves(a))}});
      auto const qb = make_qnum(sym, {{"Q", Z(3)(halves(b))}});
      EXPECT_EQ(zn_component(qa + qb, "Q"), zn_component(qa, "Q") + zn_component(qb, "Q"));
      EXPECT_EQ(zn_component(dual(qa), "Q"), dual(zn_component(qa, "Q")));
      EXPECT_EQ(make_qnum(sym, {{"Q", zn_component(qa, "Q")}}), qa);
    }
}

TEST(ZnTest, IntegerChargesOfZ2AreTheirOwnDuals)
{
  Symmetry const parity{"P:Z(2)"};
  for (int value : {0, 1})
  {
    auto const q = make_qnum(parity, {{"P", Z(2)(value)}});
    EXPECT_EQ(dual(q), q);
  }
  EXPECT_TRUE(is_identity(make_qnum(parity, {{"P", Z(2)(1)}}) + make_qnum(parity, {{"P", Z(2)(1)}})));

  // The two half-integer charges are each other's duals, and each squares to the charge 1.
  auto const half = make_qnum(parity, {{"P", Z(2)(halves(1))}});
  EXPECT_EQ(dual(half), make_qnum(parity, {{"P", Z(2)(halves(3))}}));
  EXPECT_EQ(half + half, make_qnum(parity, {{"P", Z(2)(1)}}));
}

TEST(ZnTest, MixesWithU1AndWithAnotherOrderInOneSymmetry)
{
  Symmetry const sym{"N:U(1),Q:Z(3),P:Z(2)"};
  EXPECT_EQ(to_string(sym), "N:U(1),Q:Z(3),P:Z(2)");

  auto const q1 = make_qnum(sym, {{"N", U1{half_int{1.5}}}, {"Q", Z(3)(2)}, {"P", Z(2)(1)}});
  auto const q2 = make_qnum(sym, {{"N", -2}, {"Q", Z(3)(2)}, {"P", Z(2)(1)}});
  auto const sum = q1 + q2;

  EXPECT_EQ(u1_component(sum, "N"), U1{half_int{-0.5}});
  EXPECT_EQ(zn_component(sum, "Q"), Z(3)(1));
  EXPECT_EQ(zn_component(sum, "P"), Z(2)(0));
  EXPECT_EQ(to_string(q1), "N=1.5,Q=2,P=1");

  auto const conjugate = dual(q1);
  EXPECT_EQ(u1_component(conjugate, "N"), U1{half_int{-1.5}});
  EXPECT_EQ(zn_component(conjugate, "Q"), Z(3)(1));
  EXPECT_EQ(zn_component(conjugate, "P"), Z(2)(1));
  EXPECT_TRUE(is_identity(q1 + conjugate));

  // A component that is not named is the identity of its factor.
  auto const only_q = make_qnum(sym, {{"Q", Z(3)(halves(1))}});
  EXPECT_EQ(u1_component(only_q, "N"), U1{0});
  EXPECT_EQ(zn_component(only_q, "P"), Z(2)(0));
  EXPECT_EQ(to_string(only_q), "N=0,Q=0.5,P=0");
}

TEST(ZnTest, AValueMustBelongToTheFactorOfItsComponent)
{
  Symmetry const sym{"N:U(1),Q:Z(3)"};

  // A U(1) value, or the integer that converts to one, is not a Z(3) charge.
  EXPECT_THROW(static_cast<void>(make_qnum(sym, {{"Q", 1}})), std::invalid_argument);
  EXPECT_THROW(static_cast<void>(make_qnum(sym, {{"Q", U1{1}}})), std::invalid_argument);
  // A cyclic charge is not a U(1) charge, and a Z(4) charge is not a Z(3) charge.
  EXPECT_THROW(static_cast<void>(make_qnum(sym, {{"N", Z(3)(1)}})), std::invalid_argument);
  EXPECT_THROW(static_cast<void>(make_qnum(sym, {{"Q", Z(4)(1)}})), std::invalid_argument);

  auto const q = make_qnum(sym, {{"N", 1}, {"Q", Z(3)(1)}});
  EXPECT_THROW(static_cast<void>(u1_component(q, "Q")), std::invalid_argument);
  EXPECT_THROW(static_cast<void>(zn_component(q, "N")), std::invalid_argument);
  EXPECT_THROW(static_cast<void>(zn_component(q, "R")), std::invalid_argument);
}

TEST(ZnTest, CoercionAlignsEqualOrdersAndRefusesOthers)
{
  Symmetry const clock{"Q:Z(3)"};
  Symmetry const full{"N:U(1),Q:Z(3)"};
  auto const two = make_qnum(clock, {{"Q", Z(3)(2)}});

  auto const lifted = coerce(two, full);
  EXPECT_EQ(zn_component(lifted, "Q"), Z(3)(2));
  EXPECT_EQ(u1_component(lifted, "N"), U1{0});
  EXPECT_EQ(coerce(lifted, clock), two);

  // A component of another order, or a U(1) component of the same name, is a different factor.
  EXPECT_THROW(static_cast<void>(coerce(two, Symmetry{"Q:Z(4)"})), std::invalid_argument);
  EXPECT_THROW(static_cast<void>(coerce(two, Symmetry{"Q:U(1)"})), std::invalid_argument);
}

// A tensor T : (a, b) -> (c, d) with every Z(3) charge on every leg.
using Leg = BlockSpace;
using Z3Tensor = BlockTensor<double, Codomain<Leg, Leg>, Domain<Leg, Leg>, PackedSparseBlockStorage<>>;

// Copy a view into an owning tensor with the view's boundary and stored keys.
template <class View> auto owned(View const& view)
{
  using Out = BlockTensor<typename View::value_type, typename View::codomain_type, typename View::domain_type,
                          PackedSparseBlockStorage<>>;
  using Key = typename Out::key_type;
  Out out(view.symmetry(), view.codomain(), view.domain(),
          std::vector<Key>(view.stored_keys().begin(), view.stored_keys().end()));
  copy(out, view);
  return out;
}

auto z3_leg(Symmetry const& sym, std::array<std::size_t, 3> const& dims, std::string const& label) -> Leg
{
  std::vector<BlockSector> sectors;
  for (int value = 0; value < 3; ++value)
    sectors.push_back({make_qnum(sym, {{"Q", Z(3)(value)}}), dims[static_cast<std::size_t>(value)]});
  return Leg(sym, sectors, label);
}

auto z3_tensor(Symmetry const& sym) -> Z3Tensor
{
  auto const codomain = Codomain{z3_leg(sym, {2, 1, 2}, "a"), z3_leg(sym, {1, 2, 1}, "b")};
  auto const domain = Domain{z3_leg(sym, {2, 2, 1}, "c"), z3_leg(sym, {1, 1, 2}, "d")};
  using Complete = BlockTensor<double, Codomain<Leg, Leg>, Domain<Leg, Leg>, PackedCompleteBlockStorage<>>;
  auto keys = Complete(sym, codomain, domain).legal_block_keys();
  Z3Tensor t(sym, codomain, domain, std::move(keys));

  // Fixed pseudo-random elements in (-1/2, 1/2).
  std::uint64_t seed = 0x9E3779B97F4A7C15ull;
  for (auto const& key : t.stored_keys())
  {
    auto block = t.block(key);
    for (index_type i = 0; i < block.extent(0); ++i)
      for (index_type j = 0; j < block.extent(1); ++j)
        for (index_type k = 0; k < block.extent(2); ++k)
          for (index_type l = 0; l < block.extent(3); ++l)
          {
            seed = seed * 6364136223846793005ull + 1442695040888963407ull;
            block[i, j, k, l] = static_cast<double>(seed >> 11) * 0x1.0p-53 - 0.5;
          }
  }
  return t;
}

// The first dense index of every sector of a space, with the total dimension last.
auto offsets(BlockSpace const& space) -> std::vector<std::size_t>
{
  std::vector<std::size_t> out;
  std::size_t total = 0;
  for (auto const& sector : space.sectors())
  {
    out.push_back(total);
    total += sector.dim;
  }
  out.push_back(total);
  return out;
}

// A four-leg tensor as one dense array over the full leg bases; blocks it does not store are zero.
struct Dense
{
    std::array<std::size_t, 4> n{};
    std::vector<double> data;

    auto at(std::size_t a, std::size_t b, std::size_t c, std::size_t d) -> double&
    {
      return data[((a * n[1] + b) * n[2] + c) * n[3] + d];
    }
    auto at(std::size_t a, std::size_t b, std::size_t c, std::size_t d) const -> double
    {
      return data[((a * n[1] + b) * n[2] + c) * n[3] + d];
    }
};

template <class Tensor> auto dense_of(Tensor const& t) -> Dense
{
  std::array<std::vector<std::size_t>, 4> const off{
      offsets(t.codomain().template space<0>()), offsets(t.codomain().template space<1>()),
      offsets(t.domain().template space<0>()), offsets(t.domain().template space<1>())};
  Dense out;
  for (std::size_t axis = 0; axis < 4; ++axis)
    out.n[axis] = off[axis].back();
  out.data.assign(out.n[0] * out.n[1] * out.n[2] * out.n[3], 0.0);
  for (auto const& key : t.stored_keys())
  {
    auto const block = t.block(key);
    for (index_type i = 0; i < block.extent(0); ++i)
      for (index_type j = 0; j < block.extent(1); ++j)
        for (index_type k = 0; k < block.extent(2); ++k)
          for (index_type l = 0; l < block.extent(3); ++l)
            out.at(off[0][key.coordinate(0)] + static_cast<std::size_t>(i),
                   off[1][key.coordinate(1)] + static_cast<std::size_t>(j),
                   off[2][key.coordinate(2)] + static_cast<std::size_t>(k),
                   off[3][key.coordinate(3)] + static_cast<std::size_t>(l)) = block[i, j, k, l];
  }
  return out;
}

TEST(ZnBlockTensorTest, StoresExactlyTheBlocksThatConserveChargeModuloThree)
{
  Symmetry const sym{"Q:Z(3)"};
  auto const t = z3_tensor(sym);

  // q_a + q_b = q_c + q_d modulo 3 has 27 solutions among the 81 combinations.
  EXPECT_EQ(t.stored_block_count(), 27u);
  for (auto const& key : t.stored_keys())
  {
    auto const qa = residue(t.codomain().template space<0>()[key.coordinate(0)].q, "Q");
    auto const qb = residue(t.codomain().template space<1>()[key.coordinate(1)].q, "Q");
    auto const qc = residue(t.domain().template space<0>()[key.coordinate(2)].q, "Q");
    auto const qd = residue(t.domain().template space<1>()[key.coordinate(3)].q, "Q");
    EXPECT_EQ((qa + qb) % 3, (qc + qd) % 3);
  }
}

TEST(ZnBlockTensorTest, ContractionMatchesTheDenseSum)
{
  Symmetry const sym{"Q:Z(3)"};
  auto const t = z3_tensor(sym);

  // G : (a, b) -> (a', b') = T T^T, against sum_{c, d} T[a, b, c, d] T[a', b', c, d].
  auto const gram = contract_adjacent<2>(t, owned(adjoint(t)));
  auto const dense_t = dense_of(t);
  auto const dense_gram = dense_of(gram);

  double worst = 0.0, largest = 0.0;
  for (std::size_t a = 0; a < dense_t.n[0]; ++a)
    for (std::size_t b = 0; b < dense_t.n[1]; ++b)
      for (std::size_t a2 = 0; a2 < dense_t.n[0]; ++a2)
        for (std::size_t b2 = 0; b2 < dense_t.n[1]; ++b2)
        {
          double sum = 0.0;
          for (std::size_t c = 0; c < dense_t.n[2]; ++c)
            for (std::size_t d = 0; d < dense_t.n[3]; ++d)
              sum += dense_t.at(a, b, c, d) * dense_t.at(a2, b2, c, d);
          worst = std::max(worst, std::abs(sum - dense_gram.at(a, b, a2, b2)));
          largest = std::max(largest, std::abs(sum));
        }
  EXPECT_GT(largest, 0.1);
  EXPECT_LE(worst, 1e-14 * largest);
}

TEST(ZnBlockTensorTest, BendingALegDualizesItsChargeAndKeepsTheNorm)
{
  Symmetry const sym{"Q:Z(3)"};
  auto const t = z3_tensor(sym);

  // (a, b) -> (c, d) becomes (a, b, d-bar) -> (c).
  auto const bent = owned(repartition<MorphismSide::Domain, BoundaryEnd::Right>(t));
  EXPECT_EQ(bent.stored_block_count(), t.stored_block_count());
  EXPECT_NEAR(norm_host(bent), norm_host(t), 1e-14 * norm_host(t));

  std::set<std::int64_t> bent_charges;
  for (auto const& sector : bent.codomain().template space<2>().sectors())
    bent_charges.insert(residue(sector.q, "Q"));
  EXPECT_EQ(bent_charges, (std::set<std::int64_t>{0, 1, 2}));
  for (auto const& key : bent.stored_keys())
  {
    auto const qa = residue(bent.codomain().template space<0>()[key.coordinate(0)].q, "Q");
    auto const qb = residue(bent.codomain().template space<1>()[key.coordinate(1)].q, "Q");
    auto const qd_bar = residue(bent.codomain().template space<2>()[key.coordinate(2)].q, "Q");
    auto const qc = residue(bent.domain().template space<0>()[key.coordinate(3)].q, "Q");
    EXPECT_EQ((qa + qb + qd_bar) % 3, qc);
  }
}

TEST(ZnBlockTensorTest, BlockSvdLabelsStatesByResidueAndKeepsTheNorm)
{
  Symmetry const sym{"Q:Z(3)"};
  auto const t = z3_tensor(sym);

  auto const decomposition = block_svd(t);
  auto const spectrum = decomposition.spectrum();
  double sum_of_squares = 0.0;
  std::set<std::int64_t> charges;
  for (auto const& state : spectrum)
  {
    sum_of_squares += state.singular_value * state.singular_value;
    charges.insert(residue(state.id.sector, "Q"));
  }
  double const norm = norm_host(t);
  EXPECT_NEAR(sum_of_squares, norm * norm, 1e-13 * norm * norm);
  EXPECT_EQ(charges, (std::set<std::int64_t>{0, 1, 2}));
}

TEST(ZnBlockTensorTest, HalfIntegerLegsFuseIntoIntegerSectors)
{
  Symmetry const sym{"Q:Z(3)"};
  auto const leg = [&](std::array<int, 3> const& twice_charges, std::array<std::size_t, 3> const& dims,
                       std::string const& label) {
    std::vector<BlockSector> sectors;
    for (std::size_t i = 0; i < 3; ++i)
      sectors.push_back({make_qnum(sym, {{"Q", Z(3)(halves(twice_charges[i]))}}), dims[i]});
    return Leg(sym, sectors, label);
  };

  // T : (a, b) -> (c) with the charges 1/2, 3/2, 5/2 on a and b, and 0, 1, 2 on c.
  using Tensor = BlockTensor<double, Codomain<Leg, Leg>, Domain<Leg>, PackedSparseBlockStorage<>>;
  using Complete = BlockTensor<double, Codomain<Leg, Leg>, Domain<Leg>, PackedCompleteBlockStorage<>>;
  auto const codomain = Codomain{leg({1, 3, 5}, {2, 1, 2}, "a"), leg({1, 3, 5}, {1, 2, 1}, "b")};
  auto const domain = Domain{leg({0, 2, 4}, {2, 2, 1}, "c")};
  auto keys = Complete(sym, codomain, domain).legal_block_keys();
  Tensor t(sym, codomain, domain, std::move(keys));

  // Every pair of half-integer charges has exactly one integer sum modulo 3.
  EXPECT_EQ(t.stored_block_count(), 9u);
  std::uint64_t seed = 0x9E3779B97F4A7C15ull;
  for (auto const& key : t.stored_keys())
  {
    auto const qa = twice_residue(t.codomain().template space<0>()[key.coordinate(0)].q, "Q");
    auto const qb = twice_residue(t.codomain().template space<1>()[key.coordinate(1)].q, "Q");
    auto const qc = twice_residue(t.domain().template space<0>()[key.coordinate(2)].q, "Q");
    EXPECT_EQ(qa % 2, 1);
    EXPECT_EQ(qb % 2, 1);
    EXPECT_EQ((qa + qb) % 6, qc);

    auto block = t.block(key);
    for (index_type i = 0; i < block.extent(0); ++i)
      for (index_type j = 0; j < block.extent(1); ++j)
        for (index_type k = 0; k < block.extent(2); ++k)
        {
          seed = seed * 6364136223846793005ull + 1442695040888963407ull;
          block[i, j, k] = static_cast<double>(seed >> 11) * 0x1.0p-53 - 0.5;
        }
  }

  // The singular vectors carry the integer charges of the fused pair.
  auto const decomposition = block_svd(t);
  double sum_of_squares = 0.0;
  std::set<std::int64_t> charges;
  for (auto const& state : decomposition.spectrum())
  {
    sum_of_squares += state.singular_value * state.singular_value;
    charges.insert(twice_residue(state.id.sector, "Q"));
  }
  double const norm = norm_host(t);
  EXPECT_GT(norm, 0.1);
  EXPECT_NEAR(sum_of_squares, norm * norm, 1e-13 * norm * norm);
  EXPECT_EQ(charges, (std::set<std::int64_t>{0, 2, 4}));
}

} // namespace
