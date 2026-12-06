#include <uni20/symmetry/block_tensor_adjoint.hpp>
#include <uni20/symmetry/block_tensor_contract.hpp>
#include <uni20/symmetry/block_tensor_linear.hpp>
#include <uni20/symmetry/block_tensor_repartition.hpp>
#include <uni20/symmetry/block_tensor_svd.hpp>
#include <uni20/symmetry/qnum.hpp>
#include <uni20/symmetry/zn.hpp>

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace
{

using namespace uni20;

// The residue of a named Z(N) component, as an integer.
auto residue(QNum const& q, std::string_view name) -> std::int64_t { return u1_component(q, name).value().to_int(); }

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
  EXPECT_EQ(detail::zn_factor(3).modulus(), 3u);
  EXPECT_EQ(detail::zn_factor(3).type_name(), "Z(3)");
}

TEST(ZnTest, RefusesNamesThatAreNotAnOrderOfAtLeastTwo)
{
  for (auto const* kind : {"Z(1)", "Z(0)", "Z()", "Z(3", "Z(-3)", "Z(+3)", "Z(03)", "Z( 3)", "Z(3) x", "Z(3.0)",
                           "Z(three)", "Z(99999999999999999999999)", "Z(4611686018427387905)"})
  {
    EXPECT_THROW(static_cast<void>(Symmetry{std::string{"Q:"} + kind}), std::invalid_argument) << kind;
  }
  // Names of another form are not offered to the family at all.
  EXPECT_THROW(static_cast<void>(Symmetry{"Q:z(3)"}), std::invalid_argument);
  EXPECT_THROW(static_cast<void>(Symmetry{"Q:Z3"}), std::invalid_argument);
  // The largest order is 2^62.
  EXPECT_NO_THROW(static_cast<void>(Symmetry{"Q:Z(4611686018427387904)"}));
}

TEST(ZnTest, ChargesAreU1IntegersTakenModuloN)
{
  Symmetry const sym{"Q:Z(3)"};

  EXPECT_EQ(make_qnum(sym, {{"Q", 5}}), make_qnum(sym, {{"Q", 2}}));
  EXPECT_EQ(make_qnum(sym, {{"Q", -1}}), make_qnum(sym, {{"Q", 2}}));
  EXPECT_EQ(make_qnum(sym, {{"Q", -3}}), make_qnum(sym, {{"Q", 0}}));
  EXPECT_TRUE(is_identity(make_qnum(sym, {{"Q", 3}})));
  EXPECT_EQ(u1_component(make_qnum(sym, {{"Q", -4}}), "Q"), U1{2});
  EXPECT_EQ(to_string(make_qnum(sym, {{"Q", 7}})), "Q=1");

  // The code is the residue, so the canonical order is 0, 1, ..., N-1.
  for (int value = 0; value < 3; ++value)
    EXPECT_EQ(make_qnum(sym, {{"Q", value}}).raw_code(), static_cast<std::uint64_t>(value));

  EXPECT_THROW(static_cast<void>(make_qnum(sym, {{"Q", U1{half_int{0.5}}}})), std::invalid_argument);
  EXPECT_THROW(static_cast<void>(detail::zn_factor(3).decode(3)), std::invalid_argument);
  EXPECT_THROW(static_cast<void>(detail::zn_factor(3).add_codes(1, 3)), std::invalid_argument);
}

TEST(ZnTest, GroupLawsHoldForSeveralOrders)
{
  for (int const order : {2, 3, 4, 7, 12})
  {
    Symmetry const sym{"Q:Z(" + std::to_string(order) + ")"};
    auto const charge = [&](int value) { return make_qnum(sym, {{"Q", value}}); };

    for (int a = 0; a < order; ++a)
    {
      EXPECT_EQ(charge(a) + charge(0), charge(a));
      EXPECT_TRUE(is_identity(charge(a) + dual(charge(a))));
      EXPECT_EQ(residue(dual(charge(a)), "Q"), (order - a) % order);
      EXPECT_DOUBLE_EQ(qdim(charge(a)), 1.0);
      EXPECT_EQ(degree(charge(a)), 1);
      for (int b = 0; b < order; ++b)
      {
        EXPECT_EQ(residue(charge(a) + charge(b), "Q"), (a + b) % order);
        EXPECT_EQ(charge(a) + charge(b), charge(b) + charge(a));
        for (int c = 0; c < order; ++c)
          EXPECT_EQ((charge(a) + charge(b)) + charge(c), charge(a) + (charge(b) + charge(c)));
      }
    }
  }
}

TEST(ZnTest, EveryChargeOfZ2IsItsOwnDual)
{
  Symmetry const parity{"P:Z(2)"};
  for (int value : {0, 1})
  {
    auto const q = make_qnum(parity, {{"P", value}});
    EXPECT_EQ(dual(q), q);
  }
  EXPECT_TRUE(is_identity(make_qnum(parity, {{"P", 1}}) + make_qnum(parity, {{"P", 1}})));
}

TEST(ZnTest, MixesWithU1AndWithAnotherOrderInOneSymmetry)
{
  Symmetry const sym{"N:U(1),Q:Z(3),P:Z(2)"};
  EXPECT_EQ(to_string(sym), "N:U(1),Q:Z(3),P:Z(2)");

  auto const q1 = make_qnum(sym, {{"N", U1{half_int{1.5}}}, {"Q", 2}, {"P", 1}});
  auto const q2 = make_qnum(sym, {{"N", -2}, {"Q", 2}, {"P", 1}});
  auto const sum = q1 + q2;

  EXPECT_EQ(u1_component(sum, "N"), U1{half_int{-0.5}});
  EXPECT_EQ(residue(sum, "Q"), 1);
  EXPECT_EQ(residue(sum, "P"), 0);
  EXPECT_EQ(to_string(q1), "N=1.5,Q=2,P=1");

  auto const conjugate = dual(q1);
  EXPECT_EQ(u1_component(conjugate, "N"), U1{half_int{-1.5}});
  EXPECT_EQ(residue(conjugate, "Q"), 1);
  EXPECT_EQ(residue(conjugate, "P"), 1);
  EXPECT_TRUE(is_identity(q1 + conjugate));
}

TEST(ZnTest, CoercionAlignsEqualOrdersAndRefusesOthers)
{
  Symmetry const clock{"Q:Z(3)"};
  Symmetry const full{"N:U(1),Q:Z(3)"};
  auto const two = make_qnum(clock, {{"Q", 2}});

  auto const lifted = coerce(two, full);
  EXPECT_EQ(residue(lifted, "Q"), 2);
  EXPECT_EQ(u1_component(lifted, "N"), U1{0});
  EXPECT_EQ(coerce(lifted, clock), two);

  // A component of another order, or a U(1) component of the same name, is a different factor.
  EXPECT_THROW(static_cast<void>(coerce(two, Symmetry{"Q:Z(4)"})), std::invalid_argument);
  EXPECT_THROW(static_cast<void>(coerce(two, Symmetry{"Q:U(1)"})), std::invalid_argument);
}

// A tensor T : (a, b) -> (c, d) with every Z(3) charge on every leg.
using Leg = BlockSpace;
using Z3Tensor = BlockTensor<double, Domain<Leg, Leg>, Codomain<Leg, Leg>, PackedSparseBlockStorage<>>;

// Copy a view into an owning tensor with the view's boundary and stored keys.
template <class View> auto owned(View const& view)
{
  using Out = BlockTensor<typename View::value_type, typename View::domain_type, typename View::codomain_type,
                          PackedSparseBlockStorage<>>;
  using Key = typename Out::key_type;
  Out out(view.symmetry(), view.domain(), view.codomain(),
          std::vector<Key>(view.stored_keys().begin(), view.stored_keys().end()));
  copy(out, view);
  return out;
}

auto z3_leg(Symmetry const& sym, std::array<std::size_t, 3> const& dims, std::string const& label) -> Leg
{
  std::vector<BlockSector> sectors;
  for (int value = 0; value < 3; ++value)
    sectors.push_back({make_qnum(sym, {{"Q", value}}), dims[static_cast<std::size_t>(value)]});
  return Leg(sym, sectors, label);
}

auto z3_tensor(Symmetry const& sym) -> Z3Tensor
{
  auto const domain = Domain{z3_leg(sym, {2, 1, 2}, "a"), z3_leg(sym, {1, 2, 1}, "b")};
  auto const codomain = Codomain{z3_leg(sym, {2, 2, 1}, "c"), z3_leg(sym, {1, 1, 2}, "d")};
  using Complete = BlockTensor<double, Domain<Leg, Leg>, Codomain<Leg, Leg>, PackedCompleteBlockStorage<>>;
  auto keys = Complete(sym, domain, codomain).legal_block_keys();
  Z3Tensor t(sym, domain, codomain, std::move(keys));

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
      offsets(t.domain().template space<0>()), offsets(t.domain().template space<1>()),
      offsets(t.codomain().template space<0>()), offsets(t.codomain().template space<1>())};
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
    auto const qa = residue(t.domain().template space<0>()[key.coordinate(0)].q, "Q");
    auto const qb = residue(t.domain().template space<1>()[key.coordinate(1)].q, "Q");
    auto const qc = residue(t.codomain().template space<0>()[key.coordinate(2)].q, "Q");
    auto const qd = residue(t.codomain().template space<1>()[key.coordinate(3)].q, "Q");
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
  auto const bent = owned(repartition<MorphismSide::Codomain, BoundaryEnd::Right>(t));
  EXPECT_EQ(bent.stored_block_count(), t.stored_block_count());
  EXPECT_NEAR(norm_host(bent), norm_host(t), 1e-14 * norm_host(t));

  std::set<std::int64_t> bent_charges;
  for (auto const& sector : bent.domain().template space<2>().sectors())
    bent_charges.insert(residue(sector.q, "Q"));
  EXPECT_EQ(bent_charges, (std::set<std::int64_t>{0, 1, 2}));
  for (auto const& key : bent.stored_keys())
  {
    auto const qa = residue(bent.domain().template space<0>()[key.coordinate(0)].q, "Q");
    auto const qb = residue(bent.domain().template space<1>()[key.coordinate(1)].q, "Q");
    auto const qd_bar = residue(bent.domain().template space<2>()[key.coordinate(2)].q, "Q");
    auto const qc = residue(bent.codomain().template space<0>()[key.coordinate(3)].q, "Q");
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

} // namespace
