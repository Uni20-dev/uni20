#include "block_tensor_irregular_cases.hpp"
#include <uni20/symmetry/block_tensor_join.hpp>

namespace
{
using namespace irregular_test;

template <class A, class B>
concept Joinable = requires(A a, B b) { join_legs(a, b); };
static_assert(!Joinable<IrregularSpace, LocalSpace>);
static_assert(!Joinable<BlockSpace, Dual<IrregularSpace>>);

TEST(IrregularBlockTensor, DroppingSpinPreservesSparseKeysAndValues)
{
  DroppedSpin const sample;
  check_drop(sample, sample.reduced);
}

TEST(IrregularBlockTensor, CompleteStorageIncludesRectangularCrossTerms) { check_coupling(coupled_matrix()); }

TEST(IrregularBlockTensor, OrderAndLabelArePartOfTheBasis)
{
  DroppedSpin const sample;
  auto const& a = sample.reduced;
  auto const& leg = sample.dropped;
  auto const sym = sample.number;
  auto const q = leg.qnums()[0];
  IrregularSpace const reversed(sym, {{q, leg.dims()[1]}, {q, leg.dims()[0]}}, leg.label());
  IrregularSpace const renamed(sym, leg.sectors(), "other");
  for (auto const& other : {reversed, renamed})
  {
    Matrix<> b(sym, Codomain{other}, Domain{leg}, {Key{{0, 0}}, Key{{1, 1}}});
    EXPECT_THROW((void)contract(a, b), std::invalid_argument);
    EXPECT_THROW((void)trace<BoundaryEnd::Right>(b), std::invalid_argument);
    EXPECT_THROW((void)add(a, b), std::invalid_argument);
    EXPECT_THROW((void)krylov::BlockTensorVectorOps<Matrix<>>(a).vector_dimension(b), std::invalid_argument);
  }
}

TEST(IrregularBlockTensor, EmptyAndSingleDualBlock)
{
  Symmetry const sym{"N:U(1)"};
  IrregularSpace const empty(sym);
  Matrix<IrregularSpace, PackedCompleteBlockStorage<>> zero(sym, Codomain{empty}, Domain{empty});
  EXPECT_EQ(contract(zero, zero).stored_block_count(), 0u);
  IrregularSpace const leg(sym, {{make_qnum(sym, {{"N", 1}}), 3}});
  BlockSpace const opposite(sym, {{make_qnum(sym, {{"N", -1}}), 2}});
  using Map = BlockTensor<double, Codomain<Dual<IrregularSpace>>, Domain<BlockSpace>, PackedCompleteBlockStorage<>>;
  Map map(sym, Codomain{dual(leg)}, Domain{opposite});
  ASSERT_EQ(map.stored_block_count(), 1u);
  map.block(Key{{0, 0}})[2, 1] = 5;
  auto const gram = contract(map, adjoint(map));
  EXPECT_EQ(gram.codomain(), map.codomain());
  EXPECT_EQ((gram.block(Key{{0, 0}})[2, 2]), 25.);
}
} // namespace
