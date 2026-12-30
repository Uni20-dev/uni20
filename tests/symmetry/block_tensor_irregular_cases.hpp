#pragma once

#include <uni20/krylov/block_tensor_vector.hpp>
#include <uni20/symmetry/block_tensor_adjoint.hpp>
#include <uni20/symmetry/block_tensor_contract.hpp>
#include <uni20/symmetry/block_tensor_permute.hpp>
#include <uni20/symmetry/block_tensor_repartition.hpp>
#include <uni20/symmetry/block_tensor_trace.hpp>
#include <uni20/symmetry/block_tensor_transfer.hpp>
#include <uni20/symmetry/u1.hpp>

#include <gtest/gtest.h>

#include <algorithm>
#include <vector>

namespace irregular_test
{
using namespace uni20;
using namespace uni20::symmetry;
using Key = BlockKey<2>;
template <class Leg = IrregularSpace, class Storage = PackedSparseBlockStorage<>>
using Matrix = BlockTensor<double, Codomain<Leg>, Domain<Leg>, Storage>;

template <class Tensor> decltype(auto) on_host(Tensor const& tensor)
{
#if UNI20_BACKEND_CUDA
  if constexpr (!ImmediateBlockTensorView<Tensor>)
    return to_host(tensor);
  else
#endif
    return (tensor);
}

template <class Expected, class Actual>
void check_blocks(Expected const& expected, Actual const& result, double tolerance = 0)
{
  auto const& actual = on_host(result);
  ASSERT_TRUE(std::ranges::equal(expected.stored_keys(), actual.stored_keys()));
  for (auto const key : expected.stored_keys())
  {
    auto const x = expected.block(key);
    auto const y = actual.block(key);
    ASSERT_EQ(x.extents(), y.extents());
    for (index_type j = 0; j < x.extent(1); ++j)
      for (index_type i = 0; i < x.extent(0); ++i)
        EXPECT_NEAR((x[i, j]), (y[i, j]), tolerance);
  }
}

// Relabel only the charges. Each old coordinate and every stored element keeps its position.
struct DroppedSpin
{
    Symmetry both{"N:U(1),Sz:U(1)"};
    Symmetry number{"N:U(1)"};
    BlockSpace basis{
        both, {{make_qnum(both, {{"N", 1}, {"Sz", 0}}), 2}, {make_qnum(both, {{"N", 1}, {"Sz", 1}}), 3}}, "bond"};
    IrregularSpace dropped{
        number,
        {{make_qnum(number, {{"N", 1}}), basis.dims()[0]}, {make_qnum(number, {{"N", 1}}), basis.dims()[1]}},
        "bond"};
    Matrix<BlockSpace> original{both, Codomain{basis}, Domain{basis}, {Key{{0, 0}}, Key{{1, 1}}}};
    Matrix<> reduced{number, Codomain{dropped}, Domain{dropped}, {Key{{0, 0}}, Key{{1, 1}}}};

    DroppedSpin()
    {
      double value = 1;
      for (auto key : original.stored_keys())
      {
        auto x = original.block(key);
        auto y = reduced.block(key);
        for (index_type j = 0; j < x.extent(1); ++j)
          for (index_type i = 0; i < x.extent(0); ++i)
            x[i, j] = y[i, j] = value++;
      }
    }
};

template <class Tensor> void check_drop(DroppedSpin const& sample, Tensor const& a)
{
  auto const& original = sample.original;
  EXPECT_EQ(a.legal_block_count(), 4u);
  EXPECT_FALSE(a.contains(Key{{0, 1}}));
  EXPECT_EQ(a.domain(), sample.reduced.domain());
  EXPECT_EQ(a.codomain(), sample.reduced.codomain());
  check_blocks(original, a);
  check_blocks(contract(original, adjoint(original)), contract(a, adjoint(a)));
  check_blocks(contract(original, original), contract_adjacent<1, BoundaryEnd::Left>(a, a));
  EXPECT_EQ(on_host(trace<BoundaryEnd::Left>(a)).block(BlockKey<0>{})[],
            trace<BoundaryEnd::Left>(original).block(BlockKey<0>{})[]);
  auto const bent = repartition<2>(a);
  auto const swapped = repartition<1>(permute<1, 0>(bent));
  check_blocks(contract(transpose(original), transpose(original)), contract(swapped, transpose(a)));

  krylov::BlockTensorVectorOps<Tensor> ops(a);
  EXPECT_EQ(ops.problem_dimension(), 13u);
  auto v = ops.allocate_like(a);
  add(v, a, a);
  check_blocks(add(original, original), v);
  ops.copy(v, a);
  ops.scal(v, 3.);
  ops.axpy(v, -2., a);
  check_blocks(original, v);
  EXPECT_EQ(ops.inner_product(a, v), 819.);
  EXPECT_NEAR(ops.norm(v), norm_host(original), 1e-13);
  ops.set_zero(v);
  EXPECT_EQ(ops.norm(v), 0.);
}

// The two N=1 blocks are separated. The rectangular cross terms are legal and
// contribute to products, but neither contributes to the trace.
inline auto coupled_matrix()
{
  Symmetry const sym{"N:U(1)"};
  auto const q = make_qnum(sym, {{"N", 1}});
  IrregularSpace const leg(sym, {{q, 2}, {QNum::identity(sym), 1}, {q, 3}}, "bond");
  Matrix<IrregularSpace, PackedCompleteBlockStorage<>> a(sym, Codomain{leg}, Domain{leg});
  a.block(Key{{0, 0}})[0, 0] = 9;
  a.block(Key{{0, 0}})[1, 1] = 6;
  a.block(Key{{1, 1}})[0, 0] = 4;
  a.block(Key{{2, 2}})[0, 0] = 7;
  a.block(Key{{2, 2}})[1, 1] = 5;
  a.block(Key{{2, 2}})[2, 2] = 3;
  a.block(Key{{0, 2}})[0, 0] = a.block(Key{{2, 0}})[0, 0] = 1;
  a.block(Key{{0, 2}})[1, 2] = a.block(Key{{2, 0}})[2, 1] = 2;
  return a;
}

template <class Tensor> void check_coupling(Tensor const& a)
{
  EXPECT_EQ(a.stored_block_count(), 5u);
  EXPECT_EQ(krylov::BlockTensorVectorOps<Tensor>(a).problem_dimension(), 26u);
  EXPECT_EQ(on_host(trace<BoundaryEnd::Right>(a)).block(BlockKey<0>{})[], 34.);
  EXPECT_EQ(on_host(trace<BoundaryEnd::Left>(a)).block(BlockKey<0>{})[], 34.);
  auto const square = contract(a, a);
  auto const& host = on_host(square);
  ASSERT_EQ(host.stored_block_count(), 5u);
  EXPECT_EQ((host.block(Key{{0, 0}})[1, 1]), 40.);
  EXPECT_EQ((host.block(Key{{0, 2}})[1, 2]), 18.);
  EXPECT_EQ((host.block(Key{{2, 0}})[0, 0]), 16.);
  EXPECT_EQ((host.block(Key{{2, 2}})[2, 2]), 13.);

  auto const bend = repartition<MorphismSide::Domain, BoundaryEnd::Right>(a);
  auto const back = repartition<MorphismSide::Codomain, BoundaryEnd::Right>(bend);
  EXPECT_EQ(back.domain(), a.domain());
  check_blocks(host, contract(back, a));
}
} // namespace irregular_test
