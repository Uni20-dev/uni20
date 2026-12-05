#include <uni20/async/debug_cuda_scheduler.hpp>
#include <uni20/linalg/async/lq.hpp>
#include <uni20/linalg/async/qr.hpp>
#include <uni20/linalg/async/self_adjoint_eigh.hpp>

#include <gtest/gtest.h>

namespace
{
using namespace uni20;
using namespace uni20::linalg;

template <class Layout, bool Consume, class Factorize> void check_after_eigh(Factorize factorize)
{
  int devices{};
  if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) GTEST_SKIP() << "CUDA device unavailable";
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}, .streams_per_device = 1});
  auto& resources = runtime.device_resources(0);
  DenseMatrix<double> diagonal(2, 2);
  diagonal[0, 0] = 2.;
  diagonal[1, 1] = 5.;
  async::Async<CudaMatrix<double>> eig_input = to_device(diagonal, resources);
  DenseMatrix<double, Layout> original(3, 2);
  for (index_type i = 0; i < 3; ++i)
    for (index_type j = 0; j < 2; ++j)
      original[i, j] = (i == j ? 3. : 0.) + i - j;
  async::Async<CudaMatrix<double, Layout>> input = to_device(original, resources);

  async::DebugCudaScheduler scheduler({.order = async::DebugSchedulerOrder::fifo});
  async::ScopedScheduler scope(&scheduler);
  auto held = resources.streams().acquire();
  auto eig = eigh(eig_input);
  scheduler.run_all(async::ExternalWaitPolicy::allow);
  ASSERT_EQ(scheduler.external_waits(), 1U);

  auto [left, right] = [&] {
    if constexpr (Consume)
      return factorize(std::move(input));
    else
      return factorize(std::as_const(input));
  }();
  // The stream goes to eigh. QR/LQ must yield the scheduler so eigh can release it.
  held = {};
  auto const& left_device = left.get_wait(scheduler);
  auto const& right_device = right.get_wait(scheduler);
  EXPECT_EQ(&left_device.storage().resources(), &resources);
  EXPECT_EQ(&right_device.storage().resources(), &resources);
  auto a = to_host(left_device);
  auto b = to_host(right_device);
  ASSERT_EQ(a.rows(), 3);
  ASSERT_EQ(a.cols(), 2);
  ASSERT_EQ(b.rows(), 2);
  ASSERT_EQ(b.cols(), 2);
  for (index_type i = 0; i < 3; ++i)
    for (index_type j = 0; j < 2; ++j)
      EXPECT_NEAR((a[i, 0] * b[0, j] + a[i, 1] * b[1, j]), (original[i, j]), 1e-12);
  auto spectrum = to_host(eig.eigenvalues.get_wait(scheduler));
  EXPECT_EQ(spectrum[0], 2.);
  EXPECT_EQ(spectrum[1], 5.);
  if constexpr (!Consume)
  {
    auto preserved = to_host(input.get_wait(scheduler));
    for (index_type i = 0; i < 3; ++i)
      for (index_type j = 0; j < 2; ++j)
        EXPECT_EQ((preserved[i, j]), (original[i, j]));
  }
}

TEST(CudaAsyncQrLq, EighThenPreservingQr)
{
  check_after_eigh<ColumnMajor, false>([](auto&& input) { return qr(input); });
}
TEST(CudaAsyncQrLq, EighThenConsumingQr)
{
  check_after_eigh<ColumnMajor, true>([](auto&& input) { return qr(std::move(input)); });
}
TEST(CudaAsyncQrLq, EighThenPreservingLq)
{
  check_after_eigh<RowMajor, false>([](auto&& input) { return lq(input); });
}
TEST(CudaAsyncQrLq, EighThenConsumingLq)
{
  check_after_eigh<RowMajor, true>([](auto&& input) { return lq(std::move(input)); });
}
#if UNI20_BACKEND_CUTENSORNET
TEST(CudaAsyncQrLq, PreservingQrSkipsSynchronousCutensornet)
{
  check_after_eigh<ColumnMajor, false>(
      [](auto const& input) { return qr(backend_list{CutensornetBackend{}, CusolverBackend{}}, input); });
}
#endif
} // namespace
