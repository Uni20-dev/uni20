#include <gtest/gtest.h>
#include <uni20/async/debug_cuda_scheduler.hpp>
#include <uni20/linalg/async/copy.hpp>
#include <uni20/linalg/linalg.hpp>

namespace
{
using namespace uni20;
using namespace uni20::linalg;

class CudaEdgeShapes : public testing::Test {
  protected:
    void SetUp() override
    {
      int count{};
      if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) GTEST_SKIP() << "requires a CUDA device";
    }
};
class EmptyMatrix : public CudaEdgeShapes, public testing::WithParamInterface<std::pair<int, int>> {};
INSTANTIATE_TEST_SUITE_P(Shapes, EmptyMatrix, testing::Values(std::pair{0, 3}, std::pair{3, 0}, std::pair{0, 0}));

template <class Op, class Test> void each_selector(Op op, Test test)
{
  {
    SCOPED_TRACE("default CUDA selector");
    test(select_backend_for_storage<CudaStorage>(op), true);
  }
  auto forced = [&](auto backend) {
    SCOPED_TRACE(backend.name);
    test(backend, false);
  };
  forced(CudaReferenceBackend{});
#if UNI20_BACKEND_CUBLAS
  forced(CublasBackend{});
#endif
#if UNI20_BACKEND_CUTENSOR
  forced(CutensorBackend{});
#endif
#if UNI20_BACKEND_CUSOLVER
  forced(CusolverBackend{});
#endif
#if UNI20_BACKEND_CUTENSORNET
  forced(CutensornetBackend{});
#endif
}
template <class B, class Op, class... Args> bool attempt(B backend, Op op, Args&&... args)
{
  if constexpr (requires { try_dispatch_kernel(backend, op, args...); })
    return try_dispatch_kernel(backend, op, args...);
  else
    return false;
}
template <class T> auto place(T const& x)
{
  if constexpr (Scalar<T>)
    return x;
  else
    return to_device(x, 0);
}
template <class T> decltype(auto) operand(T& x)
{
  if constexpr (Scalar<T>)
    return (x);
  else
    return mdspec_of(x);
}
template <class T> void compare(T const& actual, T const& expected)
{
  if constexpr (Scalar<T>)
    EXPECT_EQ(actual, expected);
  else
  {
    ASSERT_EQ(actual.extents(), expected.extents());
    for (index_type i = 0; i < actual.size(); ++i)
      EXPECT_EQ(actual.storage().data()[i], expected.storage().data()[i]);
  }
}

// A forced provider may decline a shape. Check its output on both paths.
// The storage-selected route must complete every supported operation.
template <class Op, class Out, class Call, class... In>
void check(Op op, Out const& initial, Call call, In const&... input)
{
  SCOPED_TRACE(op.name);
  auto expected = initial;
  auto run = [&](auto backend, auto& out, auto const&... in) {
    decltype(auto) dst = operand(out);
    return call(backend, op, dst, operand(in)...);
  };
  ASSERT_TRUE(run(CpuReferenceBackend{}, expected, input...));
  auto inputs = std::tuple{place(input)...};
  each_selector(op, [&](auto backend, bool required) {
    auto output = place(initial);
    auto accepted = std::apply([&](auto const&... in) { return run(backend, output, in...); }, inputs);
    if (required)
    {
      EXPECT_TRUE(accepted);
    }
    if constexpr (Scalar<Out>)
      compare(output, accepted ? expected : initial);
    else
      compare(to_host(output), accepted ? expected : initial);
  });
}
constexpr auto direct = [](auto backend, auto op, auto& out, auto... in) { return attempt(backend, op, out, in...); };
constexpr auto product = [](auto backend, auto op, auto& out, auto a, auto b) {
  return attempt(backend, op, out, 2., a, b, -3.);
};

template <class T> void elementwise(T const& seed, T const& input)
{
  check(copy_op{}, seed, direct, input);
  check(transform_op{scale{2.}}, seed, direct, input);
  check(transform_inplace_op{add_scaled{-2.}}, seed, direct, input);
  check(transform_inplace_op{axpby{-2., 3.}}, seed, direct, input);
  check(conjugate_inplace_op{}, seed, direct);
}
template <class T> void reductions(T const& input)
{
  constexpr auto rank = T::rank();
  auto op = sum_reduction_op<rank, rank>{.axes = all_reduction_axes<rank>()};
  check(op, 19., direct, input);
  check(norm_op{}, 19., direct, input);
  check(inner_product_op{}, 19., direct, input, input);
  ScalarTensor<double> seed;
  seed[] = 19.;
  check(op, seed, direct, input);
  check(norm_op{}, seed, direct, input);
  check(inner_product_op{}, seed, direct, input, input);
}
TEST_P(EmptyMatrix, ElementwiseAndReductions)
{
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}});
  auto [m, n] = GetParam();
  DenseMatrix<double> a(m, n);
  elementwise(a, a);
  reductions(a);
  check(
      copy_op{}, DenseMatrix<double>(n, m),
      [](auto backend, auto op, auto& out, auto in) {
        auto transposed = uni20::permute<1, 0>(in);
        return attempt(backend, op, out, transposed);
      },
      a);
  check(matrix_set_op{MatrixRegion::All}, a, [](auto b, auto op, auto& out) { return attempt(b, op, out, 2., -1.); });
  for (auto kind : {MatrixNorm::One, MatrixNorm::Infinity, MatrixNorm::Frobenius, MatrixNorm::MaxAbs})
  {
    check(matrix_norm_op{kind}, 19., direct, a);
    ScalarTensor<double> seed;
    seed[] = 19.;
    check(matrix_norm_op{kind}, seed, direct, a);
  }
  for (std::size_t axis : {0u, 1u})
  {
    Tensor<double, 1> seed(axis == 0 ? n : m);
    fill(seed, 19.);
    check(sum_reduction_op<2, 1>{.axes = make_reduction_axes<2>(axis)}, seed, direct, a);
  }
}
TEST_P(EmptyMatrix, EmptyMaximumUsesHostErrorPolicy)
{
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}});
  auto [m, n] = GetParam();
  DenseMatrix<double> host(m, n);
  auto device = to_device(host, 0);
  auto raw = mdspec_of(std::as_const(device));
  auto& options = tracer::get_formatting_options();
  auto old = options.errors_abort();
  options.set_errors_abort(false);
  EXPECT_THROW((void)maximum_host(host), std::runtime_error);
  EXPECT_THROW((void)maximum_host(device), std::runtime_error);
  each_selector(maximum_op{}, [&](auto backend, bool) {
    double output = 17.;
    if (probe_dispatch_kernel(backend, maximum_op{}, output, raw) == KernelTypeAcceptance::no) return;
    EXPECT_THROW((void)attempt(backend, maximum_op{}, output, raw), std::runtime_error);
    EXPECT_EQ(output, 17.);
  });
  options.set_errors_abort(old);
}
TEST_F(CudaEdgeShapes, RankZeroIsOneElement)
{
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}});
  ScalarTensor<double> input, output;
  input[] = -4.;
  output[] = 7.;
  elementwise(output, input);
  reductions(input);
  check(maximum_op{}, 19., direct, input);
  auto axes = make_contraction_axes<0, 0>(std::array<std::pair<std::size_t, std::size_t>, 0>{});
  check(contract_op<0, 0, 0>{axes}, output, product, input, input);
  for (int length : {0, 3})
  {
    Tensor<double, 1> vector(length), seed(length);
    fill(vector, 2.);
    fill(seed, 5.);
    auto left = make_contraction_axes<0, 1>(std::array<std::pair<std::size_t, std::size_t>, 0>{});
    auto right = make_contraction_axes<1, 0>(std::array<std::pair<std::size_t, std::size_t>, 0>{});
    check(contract_op<0, 1, 0>{left}, seed, product, input, vector);
    check(contract_op<1, 0, 0>{right}, seed, product, vector, input);
  }
  ScalarTensor<cdouble> z;
  z[] = cdouble{3., 4.};
  check(conjugate_inplace_op{}, z, direct);
}
TEST_P(EmptyMatrix, Products)
{
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}});
  auto [m, n] = GetParam();
  auto axes = make_contraction_axes<2, 2>(std::array<std::pair<std::size_t, std::size_t>, 1>{{{1, 0}}});
  for (auto k : {0, 2})
  {
    DenseMatrix<double> output(m, n), lhs(m, k), rhs(k, n);
    check(gemm_op{}, output, product, lhs, rhs);
    check(contract_op<2, 2, 1>{axes}, output, product, lhs, rhs);
  }
  DenseMatrix<double> lhs(m, n), rhs(n, 2), output(m, 2);
  fill(output, 7.);
  check(gemm_op{}, output, product, lhs, rhs);
  check(contract_op<2, 2, 1>{axes}, output, product, lhs, rhs);
  Tensor<double, 1> x(n), y(m);
  fill(y, 7.);
  check(gemv_op{}, y, product, lhs, x);
  auto dot = make_contraction_axes<1, 1>(std::array<std::pair<std::size_t, std::size_t>, 1>{{{0, 0}}});
  ScalarTensor<double> scalar;
  scalar[] = 7.;
  check(contract_op<1, 1, 1>{dot}, scalar, product, Tensor<double, 1>(0), Tensor<double, 1>(0));
}

TEST_P(EmptyMatrix, BatchesPreserveEmptyOutputsAndScaleZeroProducts)
{
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}});
  auto [m, n] = GetParam();
  auto batch_product = [](auto backend, auto op, auto& out, auto a, auto b) {
    if constexpr (std::same_as<decltype(backend), CpuReferenceBackend>)
      return attempt(PortableGemmBatchBackend{backend}, op, out, 2., a, b, -3.);
    else
      return attempt(backend, op, out, 2., a, b, -3.);
  };
  DenseMatrix<double> output(m, n), lhs(m, 2), rhs(2, n);
  check(gemm_batch_op{2, 0, 0, 0}, output, batch_product, lhs, rhs);
  DenseMatrix<double> result(2, 3);
  fill(result, 7.);
  for (std::size_t count : {0u, 1u})
    check(gemm_batch_op{count, 0, 0, 0}, result, batch_product, DenseMatrix<double>(2, 0), DenseMatrix<double>(0, 3));
}

#if UNI20_BACKEND_CUSOLVER || UNI20_BACKEND_CUTENSORNET
TEST_P(EmptyMatrix, ReducedFactorShapesAndTruncation)
{
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}});
  auto [m, n] = GetParam();
  DenseMatrix<double> host(m, n);
  auto device = to_device(host, 0);
  auto ref_qr = qr(host);
  auto ref_svd = truncated_svd(host);
  auto check_qr = [&](auto const& result) {
    compare(to_host(result.q), ref_qr.q);
    compare(to_host(result.r), ref_qr.r);
  };
  auto check_truncated = [&](auto const& result) {
    compare(to_host(result.left_singular_vectors), ref_svd.left_singular_vectors);
    compare(to_host(result.right_singular_vectors_adjoint), ref_svd.right_singular_vectors_adjoint);
    compare(to_host(result.singular_values), ref_svd.singular_values);
    EXPECT_EQ(result.truncation.available_rank, ref_svd.truncation.available_rank);
    EXPECT_EQ(result.truncation.retained_rank, ref_svd.truncation.retained_rank);
    EXPECT_EQ(result.truncation.original_squared_norm, ref_svd.truncation.original_squared_norm);
    EXPECT_EQ(result.truncation.discarded_weight, ref_svd.truncation.discarded_weight);
  };
#if UNI20_BACKEND_CUSOLVER
  check_qr(qr(device));
  check_qr(qr(CusolverBackend{}, device));
  check_truncated(truncated_svd(device));
  check_truncated(truncated_svd(CusolverBackend{}, device));
  auto work = device.mdspec();
  each_selector(qr_op{}, [&](auto backend, bool required) {
    auto q = to_device(ref_qr.q, 0), r = to_device(ref_qr.r, 0);
    auto qd = q.mdspec(), rd = r.mdspec();
    bool accepted = attempt(backend, qr_op{}, qd, rd, work);
    EXPECT_TRUE(accepted || !required);
    compare(to_host(q), ref_qr.q);
    compare(to_host(r), ref_qr.r);
  });
  auto singular = singular_values(CusolverBackend{}, device);
  compare(to_host(singular), ref_svd.singular_values);
  if (m == n)
  {
    auto expected = eigh(host);
    each_selector(self_adjoint_eigh_op{}, [&](auto backend, bool required) {
      auto values = to_device(expected.eigenvalues, 0);
      auto wd = values.mdspec();
      bool accepted = attempt(backend, self_adjoint_eigh_op{}, wd, work);
      EXPECT_TRUE(accepted || !required);
      compare(to_host(values), expected.eigenvalues);
    });
    auto check_eigen = [&](auto const& e) {
      compare(to_host(e.eigenvalues), expected.eigenvalues);
      compare(to_host(e.eigenvectors), expected.eigenvectors);
    };
    check_eigen(eigh(device));
    check_eigen(eigh(CusolverBackend{}, device));
  }
#endif
#if UNI20_BACKEND_CUTENSORNET
  check_qr(qr(CutensornetBackend{}, device));
  check_truncated(truncated_svd(CutensornetBackend{}, device));
#endif
}

#endif

TEST_P(EmptyMatrix, DeviceSvdCompletesFullFactors)
{
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}});
  auto [m, n] = GetParam();
  DenseMatrix<double> a(m, n);
  for (auto extent : {SvdVectorExtent::Reduced, SvdVectorExtent::Full})
  {
    auto expected = svd(a, SvdOptions{.left = extent, .right = extent});
    svd_op op{.left = extent, .right = extent};
    each_selector(op, [&](auto selector, bool required) {
      auto input = to_device(a, 0);
      CudaTensor<double, 1> s(0);
      DenseMatrix<double> l(m, expected.left_singular_vectors.extent(1)),
          r(expected.right_singular_vectors_adjoint.extent(0), n);
      fill(l, 17.);
      fill(r, 19.);
      auto left = to_device(l, 0), right = to_device(r, 0);
      auto work = mdspec_of(input), ld = mdspec_of(left), rd = mdspec_of(right);
      auto sd = mdspec_of(s);
      auto accepted = attempt(selector, op, sd, ld, rd, work);
      if (required)
      {
        EXPECT_TRUE(accepted);
      }
      compare(to_host(left), accepted ? expected.left_singular_vectors : l);
      compare(to_host(right), accepted ? expected.right_singular_vectors_adjoint : r);
    });
  }
}
#if UNI20_BACKEND_CUSOLVER
TEST_P(EmptyMatrix, SquareSolvesAndFactors)
{
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}});
  auto [m, n] = GetParam();
  DenseMatrix<double> host(m, n);
  auto a = to_device(host, 0);
  if (m != n)
  {
    // Errors originate at the square-matrix API boundary before device dispatch.
    auto& options = tracer::get_formatting_options();
    auto old = options.errors_abort();
    options.set_errors_abort(false);
    EXPECT_THROW((void)lu_factor(host), std::runtime_error);
    EXPECT_THROW((void)lu_factor(a), std::runtime_error);
    EXPECT_THROW((void)lu_factor(CusolverBackend{}, a), std::runtime_error);
    DenseMatrix<double> rhs(m, 1);
    auto b = to_device(rhs, 0);
    EXPECT_THROW((void)solve(host, rhs), std::runtime_error);
    EXPECT_THROW((void)solve(a, b), std::runtime_error);
    EXPECT_THROW((void)eigh(host), std::runtime_error);
    EXPECT_THROW((void)eigh(a), std::runtime_error);
    options.set_errors_abort(old);
    return;
  }
  auto expected = lu_factor(CpuReferenceBackend{}, host);
  CudaTensor<std::int64_t, 1> pivots(0);
  auto ad = a.mdspec();
  auto ac = std::as_const(a).mdspec();
  auto pd = pivots.mdspec();
  auto pc = std::as_const(pivots).mdspec();
  each_selector(lu_factor_op{}, [&](auto backend, bool required) {
    SolveInfo info{.status = SolveStatus::singular, .pivot = 7};
    LuNorms<double> norms{17., 19.};
    bool accepted = attempt(backend, lu_factor_op{}, ad, pd, &norms, info, SolveOptions<double>{});
    EXPECT_TRUE(accepted || !required);
    EXPECT_EQ(info.succeeded(), accepted);
    EXPECT_EQ(norms.one, accepted ? expected.norms()->one : 17.);
    EXPECT_EQ(norms.infinity, accepted ? expected.norms()->infinity : 19.);
  });
  for (auto width : {0, 3})
  {
    DenseMatrix<double> rhs(m, width);
    auto b = to_device(rhs, 0);
    auto x = lu_solve(expected, rhs);
    auto bd = b.mdspec();
    auto check_attempt = [&](auto op, auto call) {
      each_selector(op, [&](auto backend, bool required) {
        SolveInfo info{.status = SolveStatus::singular, .pivot = 7};
        bool accepted = call(backend, op, info);
        EXPECT_TRUE(accepted || !required);
        EXPECT_EQ(info.succeeded(), accepted);
        compare(to_host(b), x);
      });
    };
    check_attempt(lu_solve_op{},
                  [&](auto backend, auto op, auto& info) { return attempt(backend, op, ac, pc, bd, info); });
    check_attempt(linear_solve_op{}, [&](auto backend, auto op, auto& info) {
      return attempt(backend, op, ad, bd, info, SolveOptions<double>{});
    });
    auto check_solve = [&](auto const& factors, auto const& repeated, auto const& direct_result) {
      EXPECT_EQ(factors.order(), expected.order());
      EXPECT_TRUE(factors.pivots_host().empty());
      EXPECT_EQ(factors.norms()->one, expected.norms()->one);
      compare(to_host(repeated), x);
      compare(to_host(direct_result), x);
    };
    auto f = lu_factor(a);
    check_solve(f, lu_solve(f, b), solve(a, b));
    auto g = lu_factor(CusolverBackend{}, a);
    check_solve(g, lu_solve(CusolverBackend{}, g, b), solve(CusolverBackend{}, a, b));
  }
}
#endif

TEST_F(CudaEdgeShapes, ZeroExtentOnEachTensorAxis)
{
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}});
  for (auto dims : {std::array{0, 2, 3}, std::array{2, 0, 3}, std::array{2, 3, 0}, std::array{0, 0, 0}})
  {
    SCOPED_TRACE(testing::PrintToString(dims));
    Tensor<double, 3> input(dims[0], dims[1], dims[2]);
    elementwise(input, input);
    reductions(input);
#if UNI20_BACKEND_CUTENSORNET
    auto resident = to_device(input, 0);
    auto partitioned = qr(CutensornetBackend{}, resident, std::array{2, 0}, std::array{1});
    auto truncated = truncated_svd(CutensornetBackend{}, resident, std::array{2, 0}, std::array{1});
    EXPECT_EQ(partitioned.q.extent(0), dims[2]);
    EXPECT_EQ(partitioned.q.extent(1), dims[0]);
    EXPECT_EQ(partitioned.q.extent(2), 0);
    EXPECT_EQ(partitioned.r.extent(0), 0);
    EXPECT_EQ(partitioned.r.extent(1), dims[1]);
    EXPECT_EQ(truncated.left_singular_vectors.extents(), partitioned.q.extents());
    EXPECT_EQ(truncated.right_singular_vectors_adjoint.extents(), partitioned.r.extents());
    EXPECT_EQ(truncated.singular_values.size(), 0);
    EXPECT_EQ(truncated.truncation.retained_rank, 0u);
#endif
    for (std::size_t axis = 0; axis < 3; ++axis)
    {
      auto axes = make_reduction_axes<3>(axis);
      DenseMatrix<double> seed(dims[axes.surviving[0]], dims[axes.surviving[1]]);
      fill(seed, 19.);
      check(sum_reduction_op<3, 1>{.axes = axes}, seed, direct, input);
    }
  }
}

TEST_P(EmptyMatrix, AsyncRoundTripRetainsShapeAndRankZeroValue)
{
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}});
  async::DebugCudaScheduler scheduler(uni20::cuda::Device::get(0));
  async::ScopedScheduler scoped(&scheduler);
  auto [m, n] = GetParam();
  async::Async<DenseMatrix<double>> host = DenseMatrix<double>(m, n);
  auto device = to_device(host, 0);
  auto returned = to_host(device);
  auto const& result = returned.get_wait(scheduler);
  EXPECT_EQ(result.extent(0), m);
  EXPECT_EQ(result.extent(1), n);
  EXPECT_EQ(result.size(), 0);
  ScalarTensor<double> seed;
  seed[] = -11.;
  async::Async<ScalarTensor<double>> scalar = seed;
  auto resident = to_device(scalar, 0);
  auto copied = to_host(resident);
  EXPECT_EQ(copied.get_wait(scheduler)[], -11.);
}
} // namespace
