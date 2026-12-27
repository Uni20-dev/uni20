#pragma once

#include "block_tensor_test_indices.hpp"
#include <gtest/gtest.h>
#include <uni20/krylov/block_tensor_vector.hpp>
#include <uni20/symmetry/block_tensor_eigh.hpp>
#include <uni20/symmetry/block_tensor_join.hpp>
#include <uni20/symmetry/block_tensor_repartition.hpp>
#include <uni20/symmetry/block_tensor_svd.hpp>
#include <uni20/symmetry/block_tensor_trace.hpp>
#include <uni20/symmetry/block_tensor_transfer.hpp>
#include <uni20/symmetry/parity.hpp>
#include <uni20/symmetry/u1.hpp>
#include <uni20/tensor/copy.hpp>

namespace uni20::test::planar
{
using namespace symmetry;
using Fermionic = Category<FusionStyle::unique, BraidingStyle::fermionic>;

// Two odd states with the same charge make the odd-odd product and both
// placements of the single odd leg visible in the joined basis.
template <class Cat> auto matrix()
{
  constexpr bool bosonic = std::same_as<Cat, BosonicAbelian>;
  Symmetry sym{bosonic ? "P:Parity,N:U(1)" : "P:FermionParity,N:U(1)"};
  using P = std::conditional_t<bosonic, Parity, FermionParity>;
  auto const odd = make_qnum(sym, {{"P", P{-1}}, {"N", 1}});
  BlockSpace x(sym, {{QNum::identity(sym), 1}, {odd, 2}});
  using Matrix = BlockTensor<cdouble, Codomain<BlockSpace>, Domain<BlockSpace>, PackedSparseBlockStorage<>, Cat>;
  BlockKey<2> const a{{0, 0}}, b{{1, 1}};
  Matrix m(sym, Codomain{x}, Domain{x}, {a, b});
  m.block(a)[0, 0] = 2;
  auto block = m.block(b);
  block[0, 0] = 5;
  block[0, 1] = cdouble(1, 2);
  block[1, 0] = cdouble(1, -2);
  block[1, 1] = -3;
  return m;
}

#if UNI20_BACKEND_CUDA
template <class T> auto download(T const& tensor)
{
  if constexpr (BorrowedBlockTensorView<T>)
  {
    using Packed = BlockTensor<block_tensor_value_t<T>, block_tensor_codomain_t<T>, block_tensor_domain_t<T>,
                               PackedSparseBlockStorage<CudaStorage>, block_tensor_category_t<T>>;
    auto keys = tensor.stored_keys();
    Packed result(uninitialized, tensor.symmetry(), tensor.codomain(), tensor.domain(), {keys.begin(), keys.end()},
                  tensor.allocation_context());
    for (auto key : keys)
    {
      auto block = result.block(key);
      uni20::copy(block, tensor.block(key));
    }
    return to_host(result);
  }
  else
    return to_host(tensor);
}
#endif

// The two symmetries have distinct charge types but identical sector coordinates.
template <class A, class B> void expect_equal(A const& a, B const& b)
{
  static_assert(std::same_as<block_tensor_category_t<A>, Fermionic>);
  static_assert(std::same_as<block_tensor_category_t<B>, BosonicAbelian>);
  static_assert(std::same_as<block_tensor_value_t<A>, block_tensor_value_t<B>>);
  static_assert(ImmediateBlockTensorView<A> == ImmediateBlockTensorView<B>);
#if UNI20_BACKEND_CUDA
  if constexpr (!ImmediateBlockTensorView<A>)
    expect_equal(download(a), download(b));
  else
#endif
  {
    ASSERT_GT(a.stored_block_count(), 0u);
    ASSERT_TRUE(std::ranges::equal(a.stored_keys(), b.stored_keys()));
    for (auto key : a.stored_keys())
    {
      auto x = a.block(key);
      auto y = b.block(key);
      ASSERT_EQ(x.extents(), y.extents());
      using T = block_tensor_value_t<A>;
      for_each_block_index(x, [&](auto... i) { EXPECT_EQ(T(x[i...]), T(y[i...])); });
    }
  }
}

void check_maps(auto const& a, auto const& b)
{
  expect_equal(a, b);
  EXPECT_EQ(precision_of(a), precision_of(b));
  expect_equal(adjoint(a), adjoint(b));
  expect_equal(conj(a), conj(b));
  expect_equal(transpose(a), transpose(b));
  expect_equal(repartition<0>(a), repartition<0>(b));
  expect_equal(repartition<MorphismSide::Domain, BoundaryEnd::Left>(a),
               repartition<MorphismSide::Domain, BoundaryEnd::Left>(b));
  expect_equal(contract(a, a), contract(b, b));
  expect_equal(a * a, b * b);
  auto const aa = tensor_product(a, a);
  auto const bb = tensor_product(b, b);
  expect_equal(aa, bb);
  expect_equal(contract_adjacent<1>(aa, a), contract_adjacent<1>(bb, b));
  expect_equal(contract_adjacent<1, BoundaryEnd::Left>(aa, a), contract_adjacent<1, BoundaryEnd::Left>(bb, b));
  expect_equal(trace<BoundaryEnd::Right>(aa), trace<BoundaryEnd::Right>(bb));
  expect_equal(trace<BoundaryEnd::Left>(aa), trace<BoundaryEnd::Left>(bb));

  auto join = [](auto const& t) {
    return join_legs(t.codomain().template space<0>(), t.codomain().template space<1>());
  };
  auto u = join(aa);
  auto v = join(bb);
  auto left = contract(u, aa);
  auto right = contract(v, bb);
  expect_equal(left, right);
  expect_equal(contract(adjoint(u), left), contract(adjoint(v), right));
  expect_equal(contract(aa, adjoint(u)), contract(bb, adjoint(v)));
}

void check_linear(auto const& a, auto const& b)
{
  // Packed sparse CUDA blocks support addition into an existing output.
  auto initial_output = [](auto const& t) {
    if constexpr (ImmediateBlockTensorView<decltype(t)>)
      return add(t, t);
    else
      return contract(t, t);
  };
  auto x = initial_output(a);
  auto y = initial_output(b);
  expect_equal(x, y);
  contract(x, a, a);
  contract(y, b, b);
  expect_equal(x, y);
  add(x, a, a);
  add(y, b, b);
  expect_equal(x, y);
  assign_scale(x, cdouble(2, 1), a);
  assign_scale(y, cdouble(2, 1), b);
  expect_equal(x, y);
  add_inplace(x, a);
  add_inplace(y, b);
  expect_equal(x, y);
  EXPECT_EQ(inner_product(a, x)[], inner_product(b, y)[]);
  EXPECT_EQ(norm(x)[], norm(y)[]);

  auto workspace = [](auto const& t) {
    krylov::BlockTensorVectorOps<std::remove_cvref_t<decltype(t)>> ops(t);
    auto view = ops.prototype_view(t);
    EXPECT_EQ(ops.vector_dimension(view), 5u);
    auto result = ops.allocate_like(view);
    ops.set_zero(result);
    EXPECT_EQ(ops.norm(result), 0);
    ops.copy(result, t);
    ops.scal(result, cdouble(2, 1));
    ops.axpy(result, cdouble(-1, 2), t);
    return result;
  };
  auto p = workspace(a);
  auto q = workspace(b);
  expect_equal(p, q);
  krylov::BlockTensorVectorOps<decltype(p)> f(a);
  krylov::BlockTensorVectorOps<decltype(q)> g(b);
  EXPECT_EQ(f.inner_product(a, p), g.inner_product(b, q));
  EXPECT_EQ(f.norm(p), g.norm(q));
}

void check_svd(auto const& a, auto const& b)
{
  auto staged = []<class T>(T const& t) {
    auto d = block_svd(t);
    using Cat = block_tensor_category_t<T>;
    static_assert(std::same_as<typename decltype(d)::category_type, Cat>);
    static_assert(std::same_as<typename decltype(d.spectrum())::value_type::category_type, Cat>);
    auto selected = select_svd_states(d.spectrum(), {.maximum_retained_extent = 1});
    auto one = make_svd_selection(d.spectrum(), selected.state_ids());
    return materialize_svd(d, complement_svd_selection(d.spectrum(), one));
  };
  auto factors = [](auto const& x, auto const& y) {
    expect_equal(x.left_singular_vectors, y.left_singular_vectors);
    expect_equal(x.singular_values, y.singular_values);
    expect_equal(x.right_singular_vectors_adjoint, y.right_singular_vectors_adjoint);
  };
  factors(staged(a), staged(b));
  factors(linalg::svd(a), linalg::svd(b));
  auto x = linalg::truncated_svd(a, {.maximum_retained_extent = 2});
  auto y = linalg::truncated_svd(b, {.maximum_retained_extent = 2});
  EXPECT_EQ(x.truncation.retained_rank, 2u);
  EXPECT_EQ(x.truncation.discarded_weight, y.truncation.discarded_weight);
  factors(x, y);
}

void check_eigh(auto const& a, auto const& b)
{
  auto eig = []<class T>(T const& t) {
    auto d = block_eigh(t);
    using Cat = block_tensor_category_t<T>;
    static_assert(std::same_as<typename decltype(d)::category_type, Cat>);
    static_assert(std::same_as<typename decltype(d.spectrum())::value_type::category_type, Cat>);
    auto selected = select_eigh_states(d);
    return materialize_eigh(d, make_eigh_selection(d.spectrum(), selected.state_ids()));
  };
  auto f = eig(a);
  auto g = eig(b);
  expect_equal(f.eigenvalues, g.eigenvalues);
  expect_equal(f.eigenvectors, g.eigenvectors);
}
} // namespace uni20::test::planar
