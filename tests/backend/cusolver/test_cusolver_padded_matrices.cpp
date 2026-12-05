#include "padded_matrix.hpp"
#include <gtest/gtest.h>
#include <uni20/linalg/backends/cusolver/qr.hpp>
#include <uni20/linalg/backends/cusolver/selected_eigh.hpp>
#include <uni20/linalg/backends/cusolver/svd.hpp>
#include <uni20/tensor/copy.hpp>

namespace
{
using namespace uni20;
using namespace uni20::linalg;

TEST(CusolverPaddedMatrices, SeparatesOnlyIntersectingDirectProviderArrays)
{
  int devices{};
  if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) GTEST_SKIP() << "CUDA device unavailable";
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}});
  auto& resources = runtime.device_resources(0);
  using namespace uni20::linalg::detail::cusolver_backend;
  auto check = [&](int capacity, int a_offset, int b_offset, bool stage_a, bool stage_b) {
    SCOPED_TRACE(testing::Message() << capacity << " elements, offsets " << a_offset << " and " << b_offset);
    CudaTensor<double, 1> buffer(resources, capacity);
    auto a_view = cusolver_test::padded_square(std::as_const(buffer), 6, a_offset);
    auto b_view = cusolver_test::padded_square(buffer, 6, b_offset);
    auto a = try_matrix_descriptor(a_view);
    auto b = try_matrix_descriptor(b_view);
    ASSERT_TRUE(a && b);
    auto stream = resources.streams().acquire();
    auto access = buffer.storage().write_synchronized_with(stream);
    double const* ap = access.data() + a_offset;
    SolverMatrix factors(*a, ap, stream);
    SolverMatrix rhs(*b, access.data() + b_offset, stream, factors);
    EXPECT_EQ(factors.staged(), stage_a);
    EXPECT_EQ(rhs.staged(), stage_b);
    EXPECT_EQ(rhs.ld(), stage_b ? 3 : 6);
    stream.synchronize();
    access.release_after_synchronization();
  };
  check(24, 0, 3, false, true); // The two row blocks interleave.
  check(24, 3, 0, false, true);
  check(36, 0, 18, false, false); // The pitched ranges meet at a column boundary.
  check(18, 3, 0, true, false);   // The tight factor matrix already occupies separate workspace.
}

TEST(CusolverPaddedMatrices, TightSubmatricesMatchCompactDecompositionsAndPreservePadding)
{
  int devices{};
  if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) GTEST_SKIP() << "CUDA device unavailable";
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}});
  auto& resources = runtime.device_resources(0);
  auto const backend = CusolverBackend{};

  // A view of rows/columns [1,4) in a 4-by-4 backing store starts at offset 5.
  // The offset-4 case has exactly enough trailing storage for the direct path.
  auto exercise = [&](auto op, auto compute, bool compare_work) {
    SCOPED_TRACE(op.name);
    auto run = [&](int offset, int ld, int capacity) {
      Tensor<double, 1> a(capacity), seed(capacity);
      std::fill_n(a.storage().data(), capacity, 17.);
      std::fill_n(seed.storage().data(), capacity, 19.);
      for (int j = 0; j < 3; ++j)
        for (int i = 0; i < 3; ++i)
          a[offset + ld * j + i] = i == j ? 3.0 - i : 0.0;
      auto work = to_device(a, resources), q = to_device(seed, resources), r = to_device(seed, resources);
      CudaTensor<double, 1> values(resources, 3);
      auto ad = cusolver_test::padded_square(work, ld, offset);
      auto qd = cusolver_test::padded_square(q, ld, offset);
      auto rd = cusolver_test::padded_square(r, ld, offset);
      auto wd = values.mdspec();
      EXPECT_EQ(compute(op, ad, qd, rd, wd), KernelAttempt::success);
      return std::array{to_host(work), to_host(q), to_host(r), to_host(values)};
    };
    auto ref = run(0, 3, 9);
    for (auto [offset, ld, size] : {std::array{5, 4, 16}, std::array{2, 5, 15}, std::array{4, 4, 16}})
    {
      SCOPED_TRACE(testing::Message() << "offset=" << offset << ", ld=" << ld);
      auto got = run(offset, ld, size);
      for (int f = 0; f < 3; ++f)
        for (int k = 0; k < size; ++k)
        {
          int pos = k - offset;
          if (pos < 0 || pos / ld >= 3 || pos % ld >= 3)
          {
            EXPECT_EQ(got[f][k], f == 0 ? 17. : 19.);
          }
          else if (f != 0 || compare_work)
          {
            EXPECT_NEAR(got[f][k], ref[f][3 * (pos / ld) + pos % ld], 1e-12);
          }
        }
      for (int i = 0; i < 3; ++i)
        EXPECT_NEAR(got[3][i], ref[3][i], 1e-12);
    }
  };
  exercise(
      orthonormal_basis_op{}, [&](auto op, auto& a, auto&, auto&, auto&) { return try_kernel(backend, op, a); }, true);
  exercise(qr_op{}, [&](auto op, auto& a, auto& q, auto& r, auto&) { return try_kernel(backend, op, q, r, a); }, true);
  exercise(
      self_adjoint_eigh_op{}, [&](auto op, auto& a, auto&, auto&, auto& w) { return try_kernel(backend, op, w, a); },
      true);
  exercise(
      selected_self_adjoint_eigh_op{.indices = {0, 3}},
      [&](auto op, auto& a, auto& q, auto&, auto& w) { return try_kernel(backend, op, w, q, a); }, true);
  exercise(
      singular_values_op{}, [&](auto op, auto& a, auto&, auto&, auto& w) { return try_kernel(backend, op, w, a); },
      false);
  exercise(
      svd_op{}, [&](auto op, auto& a, auto& q, auto& r, auto& w) { return try_kernel(backend, op, w, q, r, a); },
      false);
}
} // namespace
