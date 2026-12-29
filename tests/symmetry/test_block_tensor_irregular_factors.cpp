#include "block_tensor_irregular_cases.hpp"
#include <uni20/symmetry/block_tensor_eigh.hpp>
#include <uni20/symmetry/block_tensor_svd.hpp>

namespace
{
using namespace irregular_test;

// Independently pack the same map by charge. Missing rectangular pieces stay zero.
template <class Tensor> auto regular_reference(Tensor const& a)
{
  auto const plan = regularize(a.codomain().template space<0>());
  Matrix<BlockSpace, PackedCompleteBlockStorage<>> result(a.symmetry(), Codomain{plan.regular}, Domain{plan.regular});
  for (auto key : a.stored_keys())
  {
    auto const& row = plan.block_mapping[key.coordinate(0)];
    auto const& col = plan.block_mapping[key.coordinate(1)];
    auto x = a.block(key);
    auto y = result.block(Key{{row.block_index, col.block_index}});
    for (index_type j = 0; j < x.extent(1); ++j)
      for (index_type i = 0; i < x.extent(0); ++i)
        y[row.first + i, col.first + j] = x[i, j];
  }
  return result;
}

void check_spectra(auto const& svd, auto const& eig, auto const& ref_svd, auto const& ref_eig, double tolerance)
{
  ASSERT_EQ(svd.spectrum().size(), ref_svd.spectrum().size());
  ASSERT_EQ(eig.spectrum().size(), ref_eig.spectrum().size());
  ASSERT_EQ(eig.spectrum().size(), svd.spectrum().size());
  for (std::size_t i = 0; i < svd.spectrum().size(); ++i)
  {
    EXPECT_EQ(svd.spectrum()[i].id, ref_svd.spectrum()[i].id);
    EXPECT_NEAR(svd.spectrum()[i].singular_value, ref_svd.spectrum()[i].singular_value, tolerance);
    EXPECT_EQ(eig.spectrum()[i].id, ref_eig.spectrum()[i].id);
    EXPECT_NEAR(eig.spectrum()[i].eigenvalue, ref_eig.spectrum()[i].eigenvalue, tolerance);
  }
}

template <class Tensor> void check_sparse_factors(Tensor const& a)
{
  auto const gram = contract(a, adjoint(a));
  ASSERT_EQ(gram.stored_block_count(), 2u);
  auto const regular = regular_reference(on_host(gram));
  check_spectra(block_svd(gram), block_eigh(gram), block_svd(regular), block_eigh(regular), 1e-10);
}

template <class Tensor> void check_factors(Tensor const& a)
{
  auto const& host = on_host(a);
  auto const regular = regular_reference(host);
  auto const svd = block_svd(a);
  auto const eig = block_eigh(a);
  auto const ref_eig = block_eigh(regular);
  ASSERT_EQ(svd.sectors().size(), 2u);
  ASSERT_EQ(eig.sectors().size(), 2u);
  ASSERT_EQ(svd.spectrum().size(), 6u);
  constexpr double tolerance = 1e-12;
  check_spectra(svd, eig, block_svd(regular), ref_eig, tolerance);

  auto const all = select_svd_states(svd.spectrum());
  auto const u = materialize_left_singular_vectors(svd, all);
  auto const vh = materialize_right_singular_vectors_adjoint(svd, all);
  EXPECT_EQ(u.codomain(), a.codomain());
  EXPECT_EQ(vh.domain(), a.domain());
  auto const s = materialize_svd(svd, all).singular_values;
  check_blocks(host, contract(on_host(u), contract(s, on_host(vh))), tolerance);
  auto const [lambda, w] = linalg::eigh(a);
  EXPECT_EQ(w.codomain(), a.codomain());
  check_blocks(host, contract(w, contract(lambda, adjoint(w))), tolerance);

  auto const [left, values, right, info] = linalg::truncated_svd(a, {.maximum_retained_extent = 2});
  auto const [d, v, report] = linalg::truncated_eigh(a, {.maximum_retained_extent = 2});
  EXPECT_EQ(info.retained_rank, 2u);
  EXPECT_EQ(report.retained_rank, 2u);
  EXPECT_EQ(left.codomain(), a.codomain());
  EXPECT_EQ(right.domain(), a.domain());
  EXPECT_EQ(v.codomain(), a.codomain());
  // The matrix is positive definite with a gap after the second eigenvalue,
  // so both cuts give the same map, even if the solver chose different signs.
  auto const ref = materialize_eigh(ref_eig, select_eigh_states(ref_eig, 2));
  auto const& vectors = ref.eigenvectors;
  Matrix<BlockSpace, PackedCompleteBlockStorage<>> expected(regular.symmetry(), regular.codomain(), regular.domain());
  contract(expected, vectors, contract(ref.eigenvalues, adjoint(vectors)));
  auto const svd_cut = contract(left, contract(values, right));
  auto const eig_cut = contract(v, contract(d, adjoint(v)));
  check_blocks(expected, regular_reference(on_host(svd_cut)), tolerance);
  check_blocks(expected, regular_reference(on_host(eig_cut)), tolerance);
}

TEST(IrregularBlockTensor, SectorSolversRespectTheOriginalBasis)
{
  check_sparse_factors(DroppedSpin{}.reduced);
  check_factors(coupled_matrix());
}

#if UNI20_BACKEND_CUSOLVER
TEST(IrregularBlockTensor, CudaSectorSolversRespectTheOriginalBasis)
{
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess || !count) GTEST_SKIP() << "CUDA device unavailable";
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}, .streams_per_device = 2});
  check_sparse_factors(to_device(DroppedSpin{}.reduced, runtime.device_resources(0)));
  check_factors(to_device(coupled_matrix(), runtime.device_resources(0)));
}
#endif
} // namespace
