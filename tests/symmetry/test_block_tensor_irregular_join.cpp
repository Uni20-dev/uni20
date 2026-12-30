#include "block_tensor_irregular_cases.hpp"
#include "block_tensor_test_indices.hpp"
#include <uni20/symmetry/block_tensor_join.hpp>

namespace
{
using namespace irregular_test;
using Complete = PackedCompleteBlockStorage<>;
using Sparse = PackedSparseBlockStorage<>;

template <class T>
concept CanRegularize = requires(T x) { regularize_leg(x); };
static_assert(CanRegularize<IrregularSpace> && CanRegularize<Dual<IrregularSpace>>);
static_assert(!CanRegularize<LocalSpace> && !CanRegularize<BlockSpace>);

template <class Tensor> void check_packing(Tensor const& input)
{
  auto const& leg = input.codomain().template space<0>();
  auto const map = regularize_leg(leg);
  auto const expected = regularize(leg);
  EXPECT_EQ(map.joined_space(), expected.regular);
  auto const packed_rows = contract(map, input);
  EXPECT_EQ(packed_rows.domain(), input.domain());
  auto const packed = contract(packed_rows, adjoint(map));
  EXPECT_EQ(packed.domain(), Domain{expected.regular});
  EXPECT_EQ(packed.codomain(), Codomain{expected.regular});
  auto const& matrix = on_host(packed);
  auto const& original = on_host(input);
  for (auto const key : original.legal_block_keys())
  {
    auto const& row = expected.block_mapping[key.coordinate(0)];
    auto const& col = expected.block_mapping[key.coordinate(1)];
    auto const whole = matrix.block(Key{{row.block_index, col.block_index}});
    auto const piece = original.find_block(key);
    for (std::size_t j = 0; j < col.size(); ++j)
      for (std::size_t i = 0; i < row.size(); ++i)
        EXPECT_EQ((whole[row.first + i, col.first + j]), (piece ? (*piece)[i, j] : 0.));
  }

  // A split restores the original basis, including zero pieces of any stored sector.
  auto const restored = contract(adjoint(map), contract(packed, map));
  EXPECT_EQ(restored.codomain(), input.codomain());
  EXPECT_EQ(restored.domain(), input.domain());
  Matrix<IrregularSpace, Complete> reference(input.symmetry(), input.codomain(), input.domain());
  copy(reference, original);
  check_blocks(reference, restored);
}

TEST(IrregularLegMap, PacksAtTheRecordedOffsetsAndRestoresZeroPieces)
{
  DroppedSpin const sample;
  check_packing(sample.reduced);
  check_packing(coupled_matrix());

  auto const map = regularize_leg(sample.dropped);
  auto const stored = materialize_join<double>(map);
  check_blocks(contract(stored, sample.reduced), contract(map, sample.reduced));
  auto other = sample.dropped;
  other.set_label("other");
  EXPECT_THROW((void)contract(regularize_leg(other), sample.reduced), std::invalid_argument);
  EXPECT_THROW((void)contract(sample.reduced, adjoint(regularize_leg(other))), std::invalid_argument);
}

TEST(IrregularLegMap, DualUsesPrimalOffsetsAndKeepsTheLabel)
{
  auto const t = coupled_matrix();
  auto const& leg = t.domain().space<0>();
  auto const map = regularize_leg(dual(leg));
  EXPECT_EQ(map.joined_space(), dual(regularize(leg).regular));
  auto const packed = contract(map, transpose(t));
  EXPECT_EQ(packed.codomain(), Codomain{map.joined_space()});
  auto const columns = contract(t, adjoint(regularize_leg(leg)));
  check_blocks(transpose(columns), packed);
  auto const back = contract(adjoint(map), packed);
  check_blocks(t, transpose(back));
}

// A regular join groups pairs by charge. Express the same operation in two
// steps, first preserving every pair, then coalescing equal charges.
struct Product
{
    Symmetry sym{"N:U(1)"};
    QNum zero = QNum::identity(sym);
    QNum one = make_qnum(sym, {{"N", 1}});
    BlockSpace a{sym, {{zero, 2}, {one, 3}}, "a"};
    BlockSpace b{sym, {{zero, 3}, {one, 2}}, "b"};
    IrregularSpace x{sym, a.sectors(), a.label()};
    IrregularSpace y{sym, b.sectors(), b.label()};
    BlockSpace out{sym, {{zero, 1}, {one, 2}, {one + one, 1}}};
    template <class Leg> using Three = BlockTensor<double, Codomain<BlockSpace>, Domain<Leg, Leg>, Complete>;
    Three<BlockSpace> regular{sym, Codomain{out}, Domain{a, b}};
    Three<IrregularSpace> separate{sym, Codomain{out}, Domain{x, y}};

    Product()
    {
      double next = 0;
      for (auto key : regular.stored_keys())
      {
        auto source = regular.block(key);
        auto target = separate.block(key);
        test::for_each_block_index(source, [&](auto... i) { source[i...] = target[i...] = ++next; });
      }
    }
};

template <class Tensor> void check_product(Product const& p, Tensor const& t)
{
  auto const direct = join_legs(p.a, p.b);
  auto const join = join_legs(p.x, p.y);
  auto const pack = regularize_leg(join.joined_space());
  EXPECT_EQ(direct.joined_space(), pack.joined_space());
  EXPECT_TRUE(join.joined_space().label().empty());
  ASSERT_EQ(join.joined_space().size(), 4u);
  for (std::size_t i = 0; i < 2; ++i)
    for (std::size_t j = 0; j < 2; ++j)
    {
      auto const& piece = join.piece({i, j});
      EXPECT_EQ(piece.sector, 2 * i + j);
      EXPECT_EQ(piece.offset, 0u);
      EXPECT_EQ(pack.piece({piece.sector}).sector, direct.piece({i, j}).sector);
      EXPECT_EQ(pack.piece({piece.sector}).offset, direct.piece({i, j}).offset);
    }
  auto const joined = contract(t, adjoint(join));
  auto const reference = contract(p.regular, adjoint(direct));
  check_blocks(reference, contract(joined, adjoint(pack)));
  check_blocks(p.separate, contract(joined, join));
  auto const outputs = contract(join, adjoint(t));
  check_blocks(adjoint(reference), contract(pack, outputs));
  check_blocks(adjoint(p.separate), contract(adjoint(join), outputs));
}

TEST(IrregularLegMap, RegularJoinEqualsThePackedProduct)
{
  Product const p;
  check_product(p, p.separate);
  auto const map = join_legs(p.x, p.y);
  auto const stored = materialize_join<double>(map);
  check_blocks(contract(p.separate, adjoint(stored)), contract(p.separate, adjoint(map)));
}

TEST(IrregularLegMap, DroppingSpinAndJoiningAgreeAtEachPair)
{
  Symmetry const both{"N:U(1),Sz:U(1)"};
  auto q = [&](int spin) { return make_qnum(both, {{"N", 1}, {"Sz", spin}}); };
  BlockSpace const a(both, {{q(0), 2}, {q(1), 3}});
  BlockSpace const b(both, {{q(0), 1}, {q(3), 2}});
  auto const before = join_legs(a, b);
  auto t = materialize_join<double>(before);
  ASSERT_EQ(before.joined_space().size(), 4u);

  Symmetry const number{"N:U(1)"};
  auto drop = [&](BlockSpace const& space) {
    std::vector<BlockSector> sectors;
    for (auto const& [charge, dim] : space)
      sectors.push_back({make_qnum(number, {{"N", u1_component(charge, "N")}}), dim});
    return IrregularSpace(number, sectors);
  };
  auto const x = drop(a), y = drop(b), out = drop(before.joined_space());
  auto const after = join_legs(x, y);
  using Map = BlockTensor<double, Codomain<IrregularSpace>, Domain<IrregularSpace, IrregularSpace>, Sparse>;
  Map reduced(number, Codomain{out}, Domain{x, y}, std::vector(t.stored_keys().begin(), t.stored_keys().end()));
  double value = 0;
  for (auto const key : t.stored_keys())
  {
    auto source = t.block(key);
    auto target = reduced.block(key);
    test::for_each_block_index(source, [&](auto... i) { source[i...] = target[i...] = ++value; });
  }

  auto const original = contract(t, adjoint(before));
  auto const projected = contract(reduced, adjoint(after));
  ASSERT_EQ(projected.stored_block_count(), 4u);
  bool reordered = false;
  for (auto const key : t.stored_keys())
  {
    auto const old_index = key.coordinate(0);
    auto const new_index = 2 * key.coordinate(1) + key.coordinate(2);
    reordered |= old_index != new_index;
    EXPECT_EQ(out[old_index], after.joined_space()[new_index]);
    auto first = original.block(Key{{old_index, old_index}});
    auto second = projected.block(Key{{old_index, new_index}});
    ASSERT_EQ(first.extents(), second.extents());
    test::for_each_block_index(first, [&](auto... i) { EXPECT_EQ(first[i...], second[i...]); });
  }
  EXPECT_TRUE(reordered);
  check_blocks(reduced, contract(projected, after));
}

TEST(IrregularLegMap, FixedLocalAndBlockPartnersPreserveEveryOccurrence)
{
  Product const p;
  auto const fixed = join_legs(QNumSpace(p.one), dual(p.x));
  EXPECT_EQ(fixed.joined_space(), IrregularSpace(p.sym, {{p.one, 2}, {p.zero, 3}}));
  auto const mixed = join_legs(p.x, p.b);
  EXPECT_EQ(mixed.joined_space(), join_legs(p.x, p.y).joined_space());
  auto const local = join_legs(p.x, LocalSpace(p.sym, {p.zero, p.zero}));
  EXPECT_EQ(local.joined_space(), IrregularSpace(p.sym, {{p.zero, 2}, {p.zero, 2}, {p.one, 3}, {p.one, 3}}));
  auto const explicit_map = materialize_join<double>(local);
  auto const joined = contract(explicit_map, adjoint(local));
  EXPECT_EQ(joined.stored_block_count(), 4u);
  check_blocks(explicit_map, contract(joined, local));

  IrregularSpace const empty(p.sym, "empty");
  EXPECT_TRUE(join_legs(p.b, empty).joined_space().empty());
  auto const map = regularize_leg(empty);
  Matrix<> zero(p.sym, Codomain{empty}, Domain{empty}, {});
  EXPECT_EQ(contract(map, zero).stored_block_count(), 0u);
  EXPECT_EQ(map.joined_space(), BlockSpace(p.sym, "empty"));
}

#if UNI20_HAS_MPREAL
TEST(IrregularLegMap, SparsePiecesAndZerosKeepTheirPrecisionWithAnExtraInput)
{
  Product const p;
  IrregularSpace const leg(p.sym, {{p.zero, 2}, {p.zero, 3}});
  auto const map = regularize_leg(leg);
  using T = BlockTensor<mpreal, Codomain<>, Domain<IrregularSpace, IrregularSpace>, Sparse>;
  auto const bits = Precision::bits(173);
  T t(p.sym, Codomain{}, Domain{leg, leg}, {Key{{0, 1}}}, bits);
  t.block(Key{{0, 1}})[1, 2] = mpreal{7};
  auto const packed = contract_adjacent<1>(t, adjoint(map));
  EXPECT_EQ(precision_of(packed), bits);
  auto const block = packed.block(Key{{0, 0}});
  EXPECT_EQ((block[1, 4]), (mpreal{7, bits}));
  EXPECT_EQ((block[1, 1]), (mpreal{0, bits}));
  auto const back = contract_adjacent<1>(packed, map);
  EXPECT_EQ(precision_of(back), bits);
  EXPECT_EQ(back.stored_block_count(), 2u);
  EXPECT_EQ((back.block(Key{{0, 1}})[1, 2]), (mpreal{7, bits}));
}
#endif

#if UNI20_BACKEND_CUDA
TEST(IrregularLegMap, CudaPacksAndSplitsInputsAndOutputs)
{
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess || !count) GTEST_SKIP() << "CUDA device unavailable";
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}, .streams_per_device = 2});
  auto& resources = runtime.device_resources(0);
  check_packing(to_device(DroppedSpin{}.reduced, resources));
  check_packing(to_device(coupled_matrix(), resources));
  Product const p;
  check_product(p, to_device(p.separate, resources));
}
#endif
} // namespace
