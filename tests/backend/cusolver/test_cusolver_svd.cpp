#include <uni20/async/debug_scheduler.hpp>
#include <uni20/async/tbb_scheduler.hpp>
#include <uni20/backend/cusolver/execution.hpp>
#include <uni20/linalg/async/svd.hpp>
#include <uni20/linalg/backends/cusolver/host_memory.hpp>
#include <uni20/linalg/ops/svd.hpp>
#include <uni20/linalg/ops/truncated_svd.hpp>
#include <uni20/linalg/svd_errors.hpp>
#include <uni20/storage/cuda_storage.hpp>
#include <uni20/symmetry/block_tensor.hpp>
#include <uni20/symmetry/block_tensor_linear.hpp>
#include <uni20/symmetry/block_tensor_svd.hpp>
#include <uni20/tensor/copy.hpp>
#include <uni20/tensor/tensor.hpp>

#include <cuda_runtime_api.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <memory>
#include <optional>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

namespace
{

class ErrorModeGuard {
  public:
    ErrorModeGuard() : previous_(tracer::get_formatting_options().errors_abort())
    {
      tracer::get_formatting_options().set_errors_abort(false);
    }

    ~ErrorModeGuard() { tracer::get_formatting_options().set_errors_abort(previous_); }

  private:
    bool previous_;
};

class CusolverSvdTest : public ::testing::Test {
  protected:
    void SetUp() override
    {
      cudaError_t const status = cudaGetDeviceCount(&device_count_);
      if (status != cudaSuccess) GTEST_SKIP() << "CUDA device discovery failed: " << cudaGetErrorString(status);
      if (device_count_ == 0) GTEST_SKIP() << "no CUDA devices are available";
    }

    int device_count_ = 0;
};

TEST_F(CusolverSvdTest, SubmissionErrorDrainsPinnedHostReadback)
{
  uni20::cuda::DeviceResources resources({.device = uni20::cuda::Device::get(0), .stream_count = 1});
  uni20::cuda::ScopedDevice device(0);
  auto stream = resources.streams().acquire();
  uni20::cuda::StreamAllocation<unsigned char> value(stream, 1,
                                                     resources.device().capabilities().memory_pools_supported);
  void* raw{};
  ASSERT_EQ(cudaMallocHost(&raw, 1), cudaSuccess);
  std::unique_ptr<unsigned char, decltype(&cudaFreeHost)> status(static_cast<unsigned char*>(raw), cudaFreeHost);
  *status = 0;
  uni20::cuda::Completion copied;
  struct SubmissionError
  {};
  auto submit = [&] {
    uni20::cuda::check(cudaMemsetAsync(value.data(), 17, 1, stream.native_handle()), "set diagnostic", 0);
    // Keep the one-byte readback pending long enough to observe a missing drain on unwind.
    auto delay_readback = [](void*) { std::this_thread::sleep_for(std::chrono::milliseconds{50}); };
    uni20::cuda::check(cudaLaunchHostFunc(stream.native_handle(), delay_readback, nullptr), "delay pinned readback", 0);
    uni20::cuda::check(cudaMemcpyAsync(status.get(), value.data(), 1, cudaMemcpyDeviceToHost, stream.native_handle()),
                       "read pinned diagnostic", 0);
    copied = stream.record_completion();
    throw SubmissionError{};
  };
  EXPECT_THROW(uni20::linalg::detail::cusolver_backend::submit_with_host_memory(stream, submit), SubmissionError);
  ASSERT_TRUE(copied);
  EXPECT_TRUE(copied.ready());
  copied.synchronize();
  EXPECT_EQ(*status, 17);
}

struct CudaSvdOperands
{
    uni20::CudaMatrix<double> matrix;
    uni20::CudaTensor<double, 1> values;
    uni20::CudaMatrix<double> left;
    uni20::CudaMatrix<double> right_adjoint;
};

[[nodiscard]] CudaSvdOperands make_operands(uni20::cuda::DeviceResources& resources, double scale)
{
  uni20::ColumnMajorTensor<double, 2> host_matrix(3, 2);
  host_matrix[0, 0] = 3.0 * scale;
  host_matrix[1, 0] = 0.0;
  host_matrix[2, 0] = 0.0;
  host_matrix[0, 1] = 0.0;
  host_matrix[1, 1] = 2.0 * scale;
  host_matrix[2, 1] = 0.0;

  CudaSvdOperands result{.matrix = uni20::CudaMatrix<double>(resources, 3, 2),
                         .values = uni20::CudaTensor<double, 1>(resources, 2),
                         .left = uni20::CudaMatrix<double>(resources, 3, 2),
                         .right_adjoint = uni20::CudaMatrix<double>(resources, 2, 2)};
  uni20::copy(result.matrix, host_matrix);
  return result;
}

void expect_reconstruction(CudaSvdOperands const& operands, double scale)
{
  uni20::ColumnMajorTensor<double, 1> values(2);
  uni20::ColumnMajorTensor<double, 2> left(3, 2);
  uni20::ColumnMajorTensor<double, 2> right_adjoint(2, 2);
  uni20::copy(values, operands.values);
  uni20::copy(left, operands.left);
  uni20::copy(right_adjoint, operands.right_adjoint);

  EXPECT_NEAR(values[0], 3.0 * scale, 1.0e-12);
  EXPECT_NEAR(values[1], 2.0 * scale, 1.0e-12);
  for (uni20::index_type row = 0; row < 3; ++row)
  {
    for (uni20::index_type column = 0; column < 2; ++column)
    {
      double reconstructed = 0.0;
      for (uni20::index_type inner = 0; inner < 2; ++inner)
        reconstructed += left[row, inner] * values[inner] * right_adjoint[inner, column];
      double const expected = row == column ? (row == 0 ? 3.0 : 2.0) * scale : 0.0;
      EXPECT_NEAR(reconstructed, expected, 1.0e-11);
    }
  }
}

TEST_F(CusolverSvdTest, DestructiveTensorSvdReconstructsTallMatrix)
{
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}, .streams_per_device = 2});
  auto& resources = runtime.device_resources(0);
  auto operands = make_operands(resources, 1.0);

  uni20::linalg::singular_value_decomposition(uni20::linalg::CusolverBackend{}, operands.values, operands.left,
                                              operands.right_adjoint, operands.matrix);

  expect_reconstruction(operands, 1.0);
}

TEST_F(CusolverSvdTest, DestructiveSvdRefusedDriverIsNamed)
{
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}, .streams_per_device = 2});
  auto& resources = runtime.device_resources(0);
  auto operands = make_operands(resources, 1.0);
  ErrorModeGuard const throwing;

  try
  {
    uni20::linalg::singular_value_decomposition(uni20::linalg::CusolverBackend{}, operands.values, operands.left,
                                                operands.right_adjoint, operands.matrix,
                                                {.driver = uni20::linalg::SvdDriver::DivideAndConquer});
    FAIL() << "a refused SVD driver ran";
  }
  catch (uni20::linalg::SvdDriverDispatchError const& error)
  {
    EXPECT_EQ(error.driver(), uni20::linalg::SvdDriver::DivideAndConquer);
    EXPECT_EQ(error.operation(), "svd");
  }
}

TEST_F(CusolverSvdTest, DestructiveSvdRefusedDriverIsNamedWithTheDefaultSelector)
{
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}, .streams_per_device = 2});
  auto& resources = runtime.device_resources(0);
  auto operands = make_operands(resources, 1.0);
  ErrorModeGuard const throwing;

  try
  {
    uni20::linalg::singular_value_decomposition(operands.values, operands.left, operands.right_adjoint, operands.matrix,
                                                {.driver = uni20::linalg::SvdDriver::DivideAndConquer});
    FAIL() << "a refused SVD driver ran";
  }
  catch (uni20::linalg::SvdDriverDispatchError const& error)
  {
    EXPECT_EQ(error.driver(), uni20::linalg::SvdDriver::DivideAndConquer);
    EXPECT_EQ(error.operation(), "svd");
    EXPECT_GT(std::ranges::count_if(error.backend_attempts(),
                                    [](auto const& attempt) { return attempt.runtime_result.has_value(); }),
              1);
  }
}

TEST_F(CusolverSvdTest, OneSidedDivideAndConquerIsRejected)
{
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}, .streams_per_device = 2});
  auto& resources = runtime.device_resources(0);
  auto const reduced = uni20::linalg::SvdVectorExtent::Reduced;
  auto const dc = uni20::linalg::SvdDriver::DivideAndConquer;

  for (auto [rows, cols] : {std::pair{6, 4}, std::pair{4, 6}, std::pair{0, 3}})
  {
    SCOPED_TRACE(testing::Message() << rows << " x " << cols);
    uni20::CudaMatrix<double> const matrix(resources, rows, cols);
    EXPECT_THROW((void)uni20::linalg::svd_left(matrix, reduced, dc), std::invalid_argument);
    EXPECT_THROW((void)uni20::linalg::svd_right(matrix, reduced, dc), std::invalid_argument);
    EXPECT_THROW((void)uni20::linalg::svd_left(uni20::linalg::CusolverBackend{}, matrix, reduced, dc),
                 std::invalid_argument);
    EXPECT_THROW((void)uni20::linalg::svd_right(uni20::linalg::CusolverBackend{}, matrix, reduced, dc),
                 std::invalid_argument);
    uni20::CudaMatrix<double> left_input(resources, rows, cols);
    EXPECT_THROW((void)uni20::linalg::svd_left(std::move(left_input), reduced, dc), std::invalid_argument);
    uni20::CudaMatrix<double> right_input(resources, rows, cols);
    EXPECT_THROW((void)uni20::linalg::svd_right(std::move(right_input), reduced, dc), std::invalid_argument);
  }
}

TEST_F(CusolverSvdTest, OneSidedKernelDeclinesDivideAndConquer)
{
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}, .streams_per_device = 2});
  auto& resources = runtime.device_resources(0);
  auto operands = make_operands(resources, 1.0);
  auto const dc = uni20::linalg::SvdDriver::DivideAndConquer;
  auto values = operands.values.mdspec();
  auto left = operands.left.mdspec();
  auto right = operands.right_adjoint.mdspec();
  auto matrix = operands.matrix.mdspec();

  EXPECT_EQ(uni20::linalg::try_kernel(uni20::linalg::CusolverBackend{}, uni20::linalg::svd_left_op{.driver = dc},
                                      values, left, matrix),
            uni20::linalg::KernelAttempt::unsupported_instance);
  EXPECT_EQ(uni20::linalg::try_kernel(uni20::linalg::CusolverBackend{}, uni20::linalg::svd_right_op{.driver = dc},
                                      values, right, matrix),
            uni20::linalg::KernelAttempt::unsupported_instance);
  // The same operands run with the Default driver, so the driver alone was declined.
  EXPECT_EQ(
      uni20::linalg::try_kernel(uni20::linalg::CusolverBackend{}, uni20::linalg::svd_left_op{}, values, left, matrix),
      uni20::linalg::KernelAttempt::success);
  EXPECT_EQ(
      uni20::linalg::try_kernel(uni20::linalg::CusolverBackend{}, uni20::linalg::svd_right_op{}, values, right, matrix),
      uni20::linalg::KernelAttempt::success);
}

TEST_F(CusolverSvdTest, OneSidedDriverIsRefusedBeforeThePrecision)
{
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}, .streams_per_device = 2});
  auto& resources = runtime.device_resources(0);
  uni20::CudaMatrix<double> const matrix(resources, 6, 4);
  auto const reduced = uni20::linalg::SvdVectorExtent::Reduced;
  auto const dc = uni20::linalg::SvdDriver::DivideAndConquer;
  std::optional<uni20::Precision> const mismatched = uni20::Precision::bits(24);
  auto expect_driver_refusal = [](auto const& call) {
    try
    {
      call();
      FAIL() << "a refused SVD driver ran";
    }
    catch (std::invalid_argument const& error)
    {
      EXPECT_STREQ(error.what(), "CUDA SVD does not support SvdDriver::DivideAndConquer");
    }
  };

  // The precision alone is refused too.
  EXPECT_THROW((void)uni20::linalg::svd_left(matrix, reduced, uni20::linalg::SvdDriver::Default, mismatched),
               std::invalid_argument);
  EXPECT_THROW((void)uni20::linalg::svd_right(matrix, reduced, uni20::linalg::SvdDriver::Default, mismatched),
               std::invalid_argument);
  expect_driver_refusal([&] { (void)uni20::linalg::svd_left(matrix, reduced, dc, mismatched); });
  expect_driver_refusal([&] { (void)uni20::linalg::svd_right(matrix, reduced, dc, mismatched); });
}

TEST_F(CusolverSvdTest, DenseDivideAndConquerIsStillRejected)
{
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}, .streams_per_device = 2});
  auto& resources = runtime.device_resources(0);
  uni20::CudaMatrix<double> const matrix(resources, 6, 4);
  uni20::linalg::SvdOptions const options{.driver = uni20::linalg::SvdDriver::DivideAndConquer};
  auto expect_driver_refusal = [](auto const& call) {
    try
    {
      call();
      FAIL() << "a refused SVD driver ran";
    }
    catch (std::invalid_argument const& error)
    {
      EXPECT_STREQ(error.what(), "CUDA SVD does not support SvdDriver::DivideAndConquer");
    }
  };

  expect_driver_refusal([&] { (void)uni20::linalg::svd(matrix, options); });
  expect_driver_refusal([&] { (void)uni20::linalg::truncated_svd(matrix, {}, options); });
}

TEST_F(CusolverSvdTest, AsyncOneSidedDivideAndConquerIsRejected)
{
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}, .streams_per_device = 2});
  auto& resources = runtime.device_resources(0);
  uni20::async::DebugScheduler scheduler;
  uni20::async::ScopedScheduler scoped(&scheduler);
  auto const reduced = uni20::linalg::SvdVectorExtent::Reduced;
  auto const dc = uni20::linalg::SvdDriver::DivideAndConquer;
  using Matrix = uni20::CudaMatrix<double>;

  for (auto [rows, cols] : {std::pair{6, 4}, std::pair{0, 3}})
  {
    SCOPED_TRACE(testing::Message() << rows << " x " << cols);
    uni20::async::Async<Matrix> preserved = Matrix(resources, rows, cols);
    EXPECT_THROW(
        {
          auto result = uni20::linalg::svd_left(preserved, reduced, dc);
          (void)result.singular_values.get_wait(scheduler);
        },
        std::invalid_argument);
    EXPECT_THROW(
        {
          auto result = uni20::linalg::svd_right(preserved, reduced, dc);
          (void)result.singular_values.get_wait(scheduler);
        },
        std::invalid_argument);
    EXPECT_THROW(
        {
          auto result =
              uni20::linalg::svd_left(uni20::async::Async<Matrix>(Matrix(resources, rows, cols)), reduced, dc);
          (void)result.singular_values.get_wait(scheduler);
        },
        std::invalid_argument);
    EXPECT_THROW(
        {
          auto result =
              uni20::linalg::svd_right(uni20::async::Async<Matrix>(Matrix(resources, rows, cols)), reduced, dc);
          (void)result.singular_values.get_wait(scheduler);
        },
        std::invalid_argument);
  }
}

TEST_F(CusolverSvdTest, CanonicalExecutionPoolDefaultsToTwoHandlesAndSupportsConfiguration)
{
  uni20::cuda::DeviceResources capped_resources({.device = uni20::cuda::Device::get(0), .stream_count = 1});
  EXPECT_EQ(uni20::cusolver::execution_pool(capped_resources).handle_count(), 1);

  uni20::cuda::DeviceResources default_resources({.device = uni20::cuda::Device::get(0), .stream_count = 4});
  auto& default_pool = uni20::cusolver::execution_pool(default_resources);
  EXPECT_EQ(default_pool.handle_count(), 2);

  uni20::cuda::DeviceResources configured_resources({.device = uni20::cuda::Device::get(0), .stream_count = 4});
  auto& configured = uni20::cusolver::execution_pool(configured_resources, 3);
  auto& reused = uni20::cusolver::execution_pool(configured_resources);
  EXPECT_EQ(configured.handle_count(), 3);
  EXPECT_EQ(&reused, &configured);
}

TEST_F(CusolverSvdTest, SchedulerBatchRunsIndependentProviderCalls)
{
  constexpr std::size_t sector_count = 4;
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}, .streams_per_device = sector_count});
  auto& resources = runtime.device_resources(0);
  uni20::async::TbbScheduler scheduler{sector_count};
  uni20::async::ScopedScheduler scoped_scheduler(&scheduler);

  std::vector<CudaSvdOperands> sectors;
  sectors.reserve(sector_count);
  for (std::size_t sector = 0; sector < sector_count; ++sector)
    sectors.push_back(make_operands(resources, static_cast<double>(sector + 1)));

  uni20::async::execute_batch(sector_count, [&](std::size_t sector) {
    auto& operands = sectors[sector];
    uni20::linalg::singular_value_decomposition(uni20::linalg::CusolverBackend{}, operands.values, operands.left,
                                                operands.right_adjoint, operands.matrix);
  });

  auto& pool = uni20::cusolver::execution_pool(resources);
  EXPECT_EQ(pool.handle_count(), 2);
  for (std::size_t sector = 0; sector < sector_count; ++sector)
    expect_reconstruction(sectors[sector], static_cast<double>(sector + 1));
}

TEST_F(CusolverSvdTest, ParallelPackedBlockSvdDispatchesIndependentChargeSectors)
{
  using host_storage = uni20::PackedCompleteBlockStorage<>;
  using cuda_storage = uni20::ParallelPackedCompleteBlockStorage<uni20::CudaStorage>;
  using domain_type = uni20::Domain<uni20::BlockSpace>;
  using codomain_type = uni20::Codomain<uni20::BlockSpace>;
  using host_tensor = uni20::BlockTensor<double, codomain_type, domain_type, host_storage>;
  using cuda_tensor = uni20::BlockTensor<double, codomain_type, domain_type, cuda_storage>;

  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}, .streams_per_device = 4});
  uni20::async::TbbScheduler scheduler{4};
  uni20::async::ScopedScheduler scoped_scheduler(&scheduler);
  uni20::symmetry::Symmetry const symmetry{"N:U(1)"};
  auto const q0 = uni20::symmetry::QNum::identity(symmetry);
  auto const q1 = uni20::symmetry::make_qnum(symmetry, {{"N", 1}});
  uni20::BlockSpace const domain_space(symmetry, {{q0, 2}, {q1, 2}}, "domain");
  uni20::BlockSpace const codomain_space(symmetry, {{q0, 3}, {q1, 4}}, "codomain");

  host_tensor host(symmetry, codomain_type{codomain_space}, domain_type{domain_space});
  for (std::size_t ordinal = 0; ordinal < host.stored_block_count(); ++ordinal)
  {
    auto block = host.block_by_ordinal(ordinal);
    for (uni20::index_type column = 0; column < block.extent(1); ++column)
      for (uni20::index_type row = 0; row < block.extent(0); ++row)
        block[row, column] = 0.0;
    double const scale = static_cast<double>(ordinal + 1);
    block[0, 0] = 3.0 * scale;
    block[1, 1] = 2.0 * scale;
  }

  cuda_tensor device(symmetry, codomain_type{codomain_space}, domain_type{domain_space});
  for (std::size_t ordinal = 0; ordinal < host.stored_block_count(); ++ordinal)
  {
    auto device_block = device.block_by_ordinal(ordinal);
    auto host_block = host.block_by_ordinal(ordinal);
    uni20::copy(device_block, host_block);
  }
  auto decomposition = uni20::block_svd(std::as_const(device));

  ASSERT_EQ(decomposition.sectors().size(), 2U);
  ASSERT_EQ(decomposition.spectrum().size(), 4U);
  EXPECT_NEAR(decomposition.spectrum()[0].singular_value, 6.0, 1.0e-12);
  EXPECT_NEAR(decomposition.spectrum()[1].singular_value, 4.0, 1.0e-12);
  EXPECT_NEAR(decomposition.spectrum()[2].singular_value, 3.0, 1.0e-12);
  EXPECT_NEAR(decomposition.spectrum()[3].singular_value, 2.0, 1.0e-12);
}

TEST_F(CusolverSvdTest, WideBlockSvdDeclinesDivideAndConquer)
{
  using storage = uni20::PackedCompleteBlockStorage<uni20::CudaStorage>;
  using matrix_type =
      uni20::BlockTensor<double, uni20::Codomain<uni20::BlockSpace>, uni20::Domain<uni20::BlockSpace>, storage>;
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}, .streams_per_device = 2});
  uni20::symmetry::Symmetry const symmetry{"N:U(1)"};
  auto const q0 = uni20::symmetry::QNum::identity(symmetry);
  uni20::BlockSpace const domain(symmetry, {{q0, 3}}, "domain");
  uni20::BlockSpace const codomain(symmetry, {{q0, 2}}, "codomain");
  matrix_type matrix(symmetry, uni20::Codomain{codomain}, uni20::Domain{domain});
  uni20::ColumnMajorTensor<double, 2> block(2, 3);
  block[0, 0] = 3.0;
  block[1, 1] = 2.0;
  uni20::copy(matrix.block_by_ordinal(0), block);

  EXPECT_THROW((void)uni20::block_svd(matrix, {.driver = uni20::linalg::SvdDriver::DivideAndConquer}),
               std::invalid_argument);
}

TEST_F(CusolverSvdTest, BlockSvdRefusesJacobi)
{
  using storage = uni20::PackedCompleteBlockStorage<uni20::CudaStorage>;
  using matrix_type =
      uni20::BlockTensor<double, uni20::Codomain<uni20::BlockSpace>, uni20::Domain<uni20::BlockSpace>, storage>;
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}, .streams_per_device = 2});
  uni20::symmetry::Symmetry const symmetry{"N:U(1)"};
  auto const q0 = uni20::symmetry::QNum::identity(symmetry);
  uni20::BlockSpace const bond(symmetry, {{q0, 2}}, "bond");
  matrix_type matrix(symmetry, uni20::Codomain{bond}, uni20::Domain{bond});
  uni20::ColumnMajorTensor<double, 2> block(2, 2);
  block[0, 0] = 3.0;
  block[1, 1] = 2.0;
  uni20::copy(matrix.block_by_ordinal(0), block);

  try
  {
    (void)uni20::block_svd(matrix, {.driver = uni20::linalg::SvdDriver::Jacobi});
    FAIL() << "a refused SVD driver ran";
  }
  catch (std::invalid_argument const& error)
  {
    EXPECT_STREQ(error.what(), "BlockTensor SVD does not support SvdDriver::Jacobi");
  }
}

TEST_F(CusolverSvdTest, FullRightNullSpaceRetainsUnmatchedDomainCharge)
{
  using storage = uni20::PackedCompleteBlockStorage<uni20::CudaStorage>;
  using domain_type = uni20::Domain<uni20::BlockSpace>;
  using codomain_type = uni20::Codomain<uni20::BlockSpace>;
  using matrix_type = uni20::BlockTensor<double, codomain_type, domain_type, storage>;

  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}, .streams_per_device = 2});
  uni20::symmetry::Symmetry const symmetry{"N:U(1)"};
  auto const q0 = uni20::symmetry::QNum::identity(symmetry);
  auto const q1 = uni20::symmetry::make_qnum(symmetry, {{"N", 1}});
  uni20::BlockSpace const domain_space(symmetry, {{q0, 1}, {q1, 2}}, "domain");
  uni20::BlockSpace const codomain_space(symmetry, {{q0, 1}}, "codomain");
  matrix_type matrix(symmetry, codomain_type{codomain_space}, domain_type{domain_space});

  uni20::ColumnMajorTensor<double, 2> host_block(1, 1);
  host_block[0, 0] = 2.0;
  uni20::copy(matrix.block(typename matrix_type::key_type{{0, 0}}), host_block);

  auto decomposition =
      uni20::block_svd(std::as_const(matrix), uni20::linalg::SvdOptions{.right = uni20::linalg::SvdVectorExtent::Full});
  auto selection = decomposition.right_null_space();
  ASSERT_EQ(selection.state_ids().size(), 2U);
  auto null_vectors = uni20::materialize_right_singular_vectors_adjoint(decomposition, selection);
  using null_key_type = typename decltype(null_vectors)::key_type;
  auto device_vectors = null_vectors.block(null_key_type{{0, 1}});
  uni20::ColumnMajorTensor<double, 2> host_vectors(2, 2);
  uni20::copy(host_vectors, device_vectors);

  for (uni20::index_type row = 0; row < 2; ++row)
    for (uni20::index_type column = 0; column < 2; ++column)
      EXPECT_DOUBLE_EQ((host_vectors[row, column]), row == column ? 1.0 : 0.0);
}

TEST_F(CusolverSvdTest, FullLeftNullSpaceRetainsUnmatchedCodomainCharge)
{
  using storage = uni20::PackedCompleteBlockStorage<uni20::CudaStorage>;
  using domain_type = uni20::Domain<uni20::BlockSpace>;
  using codomain_type = uni20::Codomain<uni20::BlockSpace>;
  using matrix_type = uni20::BlockTensor<double, codomain_type, domain_type, storage>;

  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}, .streams_per_device = 2});
  uni20::symmetry::Symmetry const symmetry{"N:U(1)"};
  auto const q0 = uni20::symmetry::QNum::identity(symmetry);
  auto const q1 = uni20::symmetry::make_qnum(symmetry, {{"N", 1}});
  uni20::BlockSpace const domain_space(symmetry, {{q0, 1}}, "domain");
  uni20::BlockSpace const codomain_space(symmetry, {{q0, 1}, {q1, 2}}, "codomain");
  matrix_type matrix(symmetry, codomain_type{codomain_space}, domain_type{domain_space});

  uni20::ColumnMajorTensor<double, 2> host_block(1, 1);
  host_block[0, 0] = 2.0;
  uni20::copy(matrix.block(typename matrix_type::key_type{{0, 0}}), host_block);

  auto decomposition =
      uni20::block_svd(std::as_const(matrix), uni20::linalg::SvdOptions{.left = uni20::linalg::SvdVectorExtent::Full});
  auto selection = decomposition.left_null_space();
  ASSERT_EQ(selection.state_ids().size(), 2U);
  auto null_vectors = uni20::materialize_left_singular_vectors(decomposition, selection);
  using null_key_type = typename decltype(null_vectors)::key_type;
  auto device_vectors = null_vectors.block(null_key_type{{1, 0}});
  uni20::ColumnMajorTensor<double, 2> host_vectors(2, 2);
  uni20::copy(host_vectors, device_vectors);

  for (uni20::index_type row = 0; row < 2; ++row)
    for (uni20::index_type column = 0; column < 2; ++column)
      EXPECT_DOUBLE_EQ((host_vectors[column, row]), row == column ? 1.0 : 0.0);
}

} // namespace
