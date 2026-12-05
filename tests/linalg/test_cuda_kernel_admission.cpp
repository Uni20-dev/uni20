#include <uni20/async/debug_cuda_scheduler.hpp>
#include <uni20/linalg/async/matrix_product.hpp>
#include <uni20/linalg/async/reductions.hpp>
#include <uni20/linalg/async/transform.hpp>
#include <uni20/mdspan/layout_signed_stride.hpp>
#include <uni20/tensor/copy.hpp>
#if UNI20_BACKEND_CUSOLVER
#include <uni20/linalg/async/self_adjoint_eigh.hpp>
#include <uni20/linalg/async/svd.hpp>
#include <uni20/linalg/ops/lq.hpp>
#endif

#include <gtest/gtest.h>

namespace
{
using namespace uni20;
using namespace uni20::linalg;

class CudaKernelAdmission : public testing::Test {
  protected:
    void SetUp() override
    {
      int count{};
      if (cudaGetDeviceCount(&count) != cudaSuccess || !count) GTEST_SKIP() << "CUDA device unavailable";
    }
};

async::AsyncTask mark_progress(bool& ran)
{
  ran = true;
  co_return;
}

template <class Selector, class Operation, class... Args>
async::AsyncTask dispatch_and_signal(async::WriteBuffer<bool> done, Selector selector, Operation op, Args&... args)
{
  auto writer = done.storage();
  auto& storage = co_await writer;
  co_await co_dispatch_kernel(selector, op, args...);
  storage.emplace(true);
}

// Drain the single scheduler thread while the test retains the only stream.
void check_progress(async::DebugCudaScheduler& scheduler)
{
  bool ran = false;
  async::schedule(mark_progress(ran));
  scheduler.run_all(async::ExternalWaitPolicy::allow);
  EXPECT_TRUE(ran);
  EXPECT_GT(scheduler.external_waits(), 0U);
}

TEST_F(CudaKernelAdmission, PublicReferenceTransformAndReductionWaitForOperandPool)
{
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}});
  uni20::cuda::DeviceResources resources({.device = uni20::cuda::Device::get(0), .stream_count = 1});
  Tensor<double, 1> host(2);
  host[0] = 3;
  host[1] = -2;
  async::Async<CudaTensor<double, 1>> input = to_device(host, resources);
  async::Async<CudaTensor<double, 1>> output = to_device(host, resources);
  async::Async<CudaTensor<double, 1>> fresh;
  async::DebugCudaScheduler scheduler;
  async::ScopedScheduler scoped(&scheduler);
  auto held = resources.streams().acquire();
  assign_transform(CudaReferenceBackend{}, output, scale{4.0}, input);
  assign_transform(CudaReferenceBackend{}, fresh, multiply_add{}, input, input, input);
  auto sum = sum_host(CudaReferenceBackend{}, input);
  auto out = output.read();
  auto allocated = fresh.read();
  auto scalar = sum.read();
  check_progress(scheduler);
  EXPECT_FALSE(out.await_ready());
  EXPECT_FALSE(allocated.await_ready());
  EXPECT_FALSE(scalar.await_ready());
  held = {};
  auto values = to_host(out.get_wait(scheduler));
  EXPECT_EQ(values[0], 12);
  EXPECT_EQ(values[1], -8);
  auto const& new_tensor = allocated.get_wait(scheduler);
  EXPECT_EQ(&new_tensor.storage().resources(), &resources);
  auto new_values = to_host(new_tensor);
  EXPECT_EQ(new_values[0], 12);
  EXPECT_EQ(new_values[1], 2);
  EXPECT_EQ(scalar.get_wait(scheduler), 1);
}

TEST_F(CudaKernelAdmission, ConjugatedScalarCopyAndSharedBufferUpdateWaitForOperandPool)
{
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}, .streams_per_device = 1});
  auto& resources = runtime.device_resources(0);
  Tensor<cfloat, 1> host(2);
  host[0] = {11, -4};
  host[1] = {2, 3};
  auto storage = to_device(host, resources);
  using Shape = extents<index_type>;
  CudaTensor<cfloat, 0> copied(uninitialized, resources, Shape{});
  auto copy_out = copied.mdspec();
  auto scalar_at = [](auto base, std::size_t offset) {
    using Base = decltype(base);
    using Spec = mdspec<typename Base::element_type, Shape, layout_signed_stride, typename Base::accessor_type,
                        typename Base::data_descriptor_type>;
    return Spec{base.data_descriptor().offset_by(offset), typename Spec::mapping_type{}, base.accessor()};
  };
  auto input = uni20::conj(scalar_at(std::as_const(storage).mdspec(), 1));
  static_assert(!StridedMdspecLike<decltype(input)>);
  auto update_out = scalar_at(storage.mdspec(), 0);

  async::DebugCudaScheduler scheduler;
  async::ScopedScheduler scoped(&scheduler);
  auto held = resources.streams().acquire();
  async::Async<bool> copy_done, update_done;
  async::schedule(dispatch_and_signal(copy_done.write(), CudaReferenceBackend{},
                                      transform_inplace_op{axpby{cfloat{1}, cfloat{0}}}, copy_out, input));
  async::schedule(dispatch_and_signal(update_done.write(), CudaReferenceBackend{},
                                      transform_inplace_op{axpby{cfloat{-2}, cfloat{3}}}, update_out, input));
  check_progress(scheduler);
  EXPECT_EQ(scheduler.external_waits(), 2U);
  held = {};
  EXPECT_TRUE(copy_done.get_wait(scheduler));
  EXPECT_TRUE(update_done.get_wait(scheduler));
  EXPECT_EQ(to_host(copied)[], (cfloat{2, -3}));
  auto values = to_host(storage);
  EXPECT_EQ(values[0], (cfloat{29, -6}));
  EXPECT_EQ(values[1], host[1]);
}

TEST_F(CudaKernelAdmission, DefaultTiledTransformsWaitForOperandPool)
{
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}});
  uni20::cuda::DeviceResources resources({.device = uni20::cuda::Device::get(0), .stream_count = 1});
  Tensor<double, 1> host(2);
  host[0] = 3;
  host[1] = -2;
  using Vector = CudaTensor<double, 1>;
  async::Async<Vector> input = to_device(host, resources);
  async::Async<Vector> negated = Vector(uninitialized, resources, 2);
  async::Async<Vector> doubled = Vector(uninitialized, resources, 2);
  async::Async<Vector> fused = Vector(uninitialized, resources, 2);

  async::DebugCudaScheduler scheduler;
  async::ScopedScheduler scoped(&scheduler);
  auto held = resources.streams().acquire();
  assign_transform(negated, negate{}, input);
  assign_transform(doubled, add{}, input, input);
  assign_transform(fused, multiply_add{}, input, input, input);
  auto unary = negated.read();
  auto binary = doubled.read();
  auto ternary = fused.read();
  check_progress(scheduler);
  EXPECT_EQ(scheduler.external_waits(), 3U);
  EXPECT_FALSE(unary.await_ready());
  EXPECT_FALSE(binary.await_ready());
  EXPECT_FALSE(ternary.await_ready());

  held = {};
  auto negated_values = to_host(unary.get_wait(scheduler));
  auto doubled_values = to_host(binary.get_wait(scheduler));
  auto fused_values = to_host(ternary.get_wait(scheduler));
  for (index_type i = 0; i < 2; ++i)
  {
    EXPECT_EQ(negated_values[i], -host[i]);
    EXPECT_EQ(doubled_values[i], host[i] + host[i]);
    EXPECT_EQ(fused_values[i], host[i] * host[i] + host[i]);
  }
}

TEST_F(CudaKernelAdmission, TiledCopyAndScaleWaitForOperandPool)
{
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}, .streams_per_device = 1});
  auto& resources = runtime.device_resources(0);
  RowMajorTensor<double, 2> host(2, 3);
  host[1, 2] = -7;
  auto source = to_device(host, resources);
  CudaMatrix<double> copied(uninitialized, resources, 2, 3), scaled(uninitialized, resources, 2, 3);
  auto in = mdspec_of(std::as_const(source));
  auto first = mdspec_of(copied);
  auto second = mdspec_of(scaled);
  async::DebugCudaScheduler scheduler;
  async::ScopedScheduler scoped(&scheduler);
  auto held = resources.streams().acquire();
  async::Async<bool> copy_done, scale_done;
  async::schedule(dispatch_and_signal(copy_done.write(), CudaTilingBackend{}, copy_op{}, first, in));
  async::schedule(dispatch_and_signal(scale_done.write(), CudaTilingBackend{}, transform_op{scale{2.}}, second, in));
  check_progress(scheduler);
  EXPECT_EQ(scheduler.external_waits(), 2U);
  held = {};
  EXPECT_TRUE(copy_done.get_wait(scheduler));
  EXPECT_TRUE(scale_done.get_wait(scheduler));
  EXPECT_EQ((to_host(copied)[1, 2]), -7.);
  EXPECT_EQ((to_host(scaled)[1, 2]), -14.);
}

TEST_F(CudaKernelAdmission, DirectProductResizeAndFreshProductUseCallerPool)
{
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}});
  uni20::cuda::DeviceResources resources({.device = uni20::cuda::Device::get(0), .stream_count = 1});
  DenseMatrix<double> host(1, 1);
  host[0, 0] = 6;
  auto input = to_device(host, resources);
  using Matrix = decltype(input);
  Matrix output(uninitialized, resources, 2, 2);
  auto fresh = async::make_unconstructed_shared_storage<Matrix>();
  auto in = mdspec_of(std::as_const(input));
  double alpha = 1;
  async::DebugCudaScheduler scheduler;
  async::ScopedScheduler scoped(&scheduler);
  auto held = resources.streams().acquire();
  async::Async<bool> first, second;
  async::schedule(
      dispatch_and_signal(first.write(), CudaReferenceBackend{}, assign_product_op{}, output, alpha, in, in));
  async::schedule(
      dispatch_and_signal(second.write(), CudaReferenceBackend{}, assign_product_op{}, fresh, alpha, in, in));
  check_progress(scheduler);
  EXPECT_EQ(scheduler.external_waits(), 2U);
  EXPECT_FALSE(fresh.constructed());
  EXPECT_EQ(output.extent(0), 2);
  held = {};
  EXPECT_TRUE(first.get_wait(scheduler));
  EXPECT_TRUE(second.get_wait(scheduler));
  EXPECT_EQ(&fresh->storage().resources(), &resources);
  auto a = to_host(output);
  auto b = to_host(*fresh);
  EXPECT_DOUBLE_EQ((a[0, 0]), 36);
  EXPECT_DOUBLE_EQ((b[0, 0]), 36);
}

#if UNI20_BACKEND_CUSOLVER
TEST_F(CudaKernelAdmission, ReducedLqWaitsBeforeTransposingItsWorkspace)
{
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}, .streams_per_device = 1});
  auto& resources = runtime.device_resources(0);
  DenseMatrix<double> host(1, 2);
  host[0, 0] = 3.;
  host[0, 1] = 4.;
  auto work = to_device(host, resources);
  CudaMatrix<double> l(uninitialized, resources, 1, 1), q(uninitialized, resources, 1, 2);
  auto left = mdspec_of(l), basis = mdspec_of(q), a = mdspec_of(work);
  async::DebugCudaScheduler scheduler;
  async::ScopedScheduler scoped(&scheduler);
  auto held = resources.streams().acquire();
  async::Async<bool> done;
  async::schedule(dispatch_and_signal(done.write(), CusolverBackend{}, lq_op{}, left, basis, a));
  check_progress(scheduler);
  EXPECT_EQ(scheduler.external_waits(), 1U);
  held = {};
  EXPECT_TRUE(done.get_wait(scheduler));
  auto factor = to_host(l), rows = to_host(q);
  EXPECT_DOUBLE_EQ((factor[0, 0] * rows[0, 0]), 3.);
  EXPECT_DOUBLE_EQ((factor[0, 0] * rows[0, 1]), 4.);
}

TEST_F(CudaKernelAdmission, CusolverWaitsForHandleBeforeReservingAnAvailableStream)
{
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}});
  uni20::cuda::DeviceResources resources({.device = uni20::cuda::Device::get(0), .stream_count = 2});
  auto& solver = uni20::cusolver::execution_pool(resources, 1);
  DenseMatrix<double> host(1, 1);
  host[0, 0] = 7;
  auto work = to_device(host, resources);
  CudaTensor<double, 1> result(uninitialized, resources, 1);
  auto svd_work = to_device(host, resources);
  CudaMatrix<double> svd_factor(uninitialized, resources, 1, 1);
  CudaTensor<double, 1> spectrum(uninitialized, resources, 1);
  auto svd_matrix = mdspec_of(svd_work);
  auto factor = mdspec_of(svd_factor);
  auto singular_values = mdspec_of(spectrum);
  auto matrix = mdspec_of(work);
  auto values = mdspec_of(result);
  async::DebugCudaScheduler scheduler;
  async::ScopedScheduler scoped(&scheduler);
  auto held = solver.acquire();
  async::Async<bool> completed, svd_completed;
  async::schedule(dispatch_and_signal(completed.write(), CusolverBackend{},
                                      self_adjoint_eigh_op{.compute_vectors = false}, values, matrix));
  async::schedule(dispatch_and_signal(svd_completed.write(), CusolverBackend{}, svd_right_op{SvdVectorExtent::Reduced},
                                      singular_values, factor, svd_matrix));
  check_progress(scheduler);
  EXPECT_EQ(scheduler.external_waits(), 2U);
  auto free = resources.streams().try_acquire();
  EXPECT_TRUE(free.has_value());
  free.reset();
  held = {};
  EXPECT_TRUE(completed.get_wait(scheduler));
  EXPECT_TRUE(svd_completed.get_wait(scheduler));
  EXPECT_DOUBLE_EQ(to_host(spectrum)[0], 7);
  auto got = to_host(result);
  EXPECT_DOUBLE_EQ(got[0], 7);
}

TEST_F(CudaKernelAdmission, OneSidedSvdWaitsForSoleStreamAndReturnsDeviceFactors)
{
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}});
  uni20::cuda::DeviceResources resources({.device = uni20::cuda::Device::get(0), .stream_count = 1});
  DenseMatrix<cdouble> host(2, 3);
  cdouble const i{0, 1};
  host[0, 0] = 1;
  host[0, 1] = i;
  host[1, 0] = i;
  host[1, 1] = -1;
  async::Async<CudaMatrix<cdouble>> input = to_device(host, resources);
  async::Async<CudaMatrix<cdouble>> disposable = to_device(host, resources);
  async::DebugCudaScheduler scheduler;
  async::ScopedScheduler scoped(&scheduler);
  auto held = resources.streams().acquire();
  auto left = svd_left(input);
  auto right = svd_right(std::move(disposable), SvdVectorExtent::Full);
  auto u = left.left_singular_vectors.read();
  auto vh = right.right_singular_vectors_adjoint.read();
  check_progress(scheduler);
  EXPECT_EQ(scheduler.external_waits(), 2U);
  EXPECT_FALSE(u.await_ready());
  EXPECT_FALSE(vh.await_ready());
  held = {};

  auto const& left_device = u.get_wait(scheduler);
  auto const& right_device = vh.get_wait(scheduler);
  EXPECT_EQ(&left_device.storage().resources(), &resources);
  EXPECT_EQ(&right_device.storage().resources(), &resources);
  auto left_basis = to_host(left_device);
  auto right_basis = to_host(right_device);
  ASSERT_EQ(left_basis.cols(), 2);
  ASSERT_EQ(right_basis.rows(), 3);
  auto left_values = to_host(left.singular_values.get_wait(scheduler));
  auto right_values = to_host(right.singular_values.get_wait(scheduler));
  EXPECT_NEAR(left_values[0], 2., 1e-12);
  EXPECT_NEAR(right_values[0], 2., 1e-12);
  // Relative phases distinguish a plain transpose from a conjugate transpose.
  EXPECT_NEAR((std::abs(left_basis[1, 0] - i * left_basis[0, 0])), 0., 1e-12);
  EXPECT_NEAR((std::abs(right_basis[0, 1] - i * right_basis[0, 0])), 0., 1e-12);
}

TEST_F(CudaKernelAdmission, CusolverLeafAndAllocatingOperationsWaitForSoleStream)
{
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}, .streams_per_device = 1});
  auto& resources = runtime.device_resources(0);
  DenseMatrix<double> host(2, 2);
  host[0, 0] = 3;
  host[1, 1] = 4;
  auto work = to_device(host, resources);
  CudaTensor<double, 1> values(uninitialized, resources, 2);
  auto w = mdspec_of(work);
  auto v = mdspec_of(values);
  async::Async<decltype(work)> input = to_device(host, resources);
  async::Async<decltype(work)> disposable = to_device(host, resources);
  async::DebugCudaScheduler scheduler;
  async::ScopedScheduler scoped(&scheduler);
  auto held = resources.streams().acquire();
  async::Async<bool> completed;
  async::schedule(
      dispatch_and_signal(completed.write(), CusolverBackend{}, self_adjoint_eigh_op{.compute_vectors = false}, v, w));
  auto eig = eigh(CusolverBackend{}, input);
  auto consumed = eigh(CusolverBackend{}, std::move(disposable));
  auto sv = singular_values(CusolverBackend{}, input);
  auto e = eig.eigenvalues.read();
  auto s = sv.read();
  check_progress(scheduler);
  EXPECT_FALSE(e.await_ready());
  EXPECT_FALSE(s.await_ready());
  EXPECT_EQ(scheduler.external_waits(), 4U);
  held = {};
  auto eigenvalues = to_host(e.get_wait(scheduler));
  EXPECT_DOUBLE_EQ(eigenvalues[0], 3);
  EXPECT_DOUBLE_EQ(eigenvalues[1], 4);
  auto consumed_values = to_host(consumed.eigenvalues.get_wait(scheduler));
  EXPECT_DOUBLE_EQ(consumed_values[1], 4);
  auto singular = to_host(s.get_wait(scheduler));
  EXPECT_DOUBLE_EQ(singular[0], 4);
  EXPECT_DOUBLE_EQ(singular[1], 3);
  EXPECT_TRUE(completed.get_wait(scheduler));
  auto direct = to_host(values);
  EXPECT_DOUBLE_EQ(direct[0], 3);
  EXPECT_DOUBLE_EQ(direct[1], 4);
}
#endif

#if UNI20_BACKEND_CUTENSOR
TEST_F(CudaKernelAdmission, CutensorPermutationWaitsForOperandPool)
{
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}});
  uni20::cuda::DeviceResources resources({.device = uni20::cuda::Device::get(0), .stream_count = 1});
  RowMajorTensor<double, 2> host(2, 3);
  host[0, 2] = 5;
  auto source = to_device(host, resources);
  CudaMatrix<double, ColumnMajor> output(uninitialized, resources, 2, 3);
  auto src = mdspec_of(std::as_const(source));
  auto dst = mdspec_of(output);
  async::DebugCudaScheduler scheduler;
  async::ScopedScheduler scoped(&scheduler);
  auto held = resources.streams().acquire();
  async::Async<bool> completed;
  async::schedule(dispatch_and_signal(completed.write(), CutensorBackend{}, transform_op{scale{3.0}}, dst, src));
  check_progress(scheduler);
  EXPECT_EQ(scheduler.external_waits(), 1U);
  held = {};
  EXPECT_TRUE(completed.get_wait(scheduler));
  auto result = to_host(output);
  EXPECT_EQ((result[0, 2]), 15);
  EXPECT_EQ((result[1, 0]), 0);
}
#endif
} // namespace
