#include <uni20/async/cuda_task.hpp>
#include <uni20/async/debug_cuda_scheduler.hpp>
#include <uni20/backend/cublas/cublas_error_presentation.hpp>
#include <uni20/backend/cublas/gemm.hpp>
#include <uni20/backend/cublas/gemm_grouped_batch.hpp>
#include <uni20/backend/cublas/level1.hpp>
#include <uni20/backend/cublas/task_awaiters.hpp>
#include <uni20/backend/cuda/buffer.hpp>
#include <uni20/backend/cuda/stream_allocation.hpp>
#include <uni20/common/presentation.hpp>
#include <uni20/core/numeric_limits.hpp>
#include <uni20/core/types.hpp>
#include <uni20/linalg/async/matrix_product.hpp>
#include <uni20/linalg/backends/cublas/gemm.hpp>
#include <uni20/linalg/backends/cublas/gemm_task.hpp>
#include <uni20/linalg/cublas/gemm.hpp>
#include <uni20/linalg/dispatch_diagnostics.hpp>
#include <uni20/linalg/ops/contract.hpp>
#include <uni20/linalg/ops/gemm.hpp>
#include <uni20/tensor/conjugate.hpp>
#include <uni20/tensor/permute.hpp>
#include <uni20/tensor/reductions.hpp>
#include <uni20/tensor/tensor.hpp>

#include "../../linalg/gemm_conformance.hpp"
#include "../../linalg/gemm_batch_cases.hpp"
#include "../../linalg/hotrg_middle_contraction_case.hpp"

#include <cuda_runtime_api.h>
#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace
{

template <class Tensor> class CudaMatrixView {
  public:
    using tensor_type = Tensor;
    using element_type = typename tensor_type::element_type;
    using storage_policy = typename tensor_type::storage_policy;
    using index_type = uni20::index_type;
    using extents_type = uni20::dextents<index_type, 2>;
    using mapping_type = uni20::layout_stride::mapping<extents_type>;
    using accessor_type = typename tensor_type::device_accessor_type;
    using const_accessor_type = typename tensor_type::const_device_accessor_type;
    using descriptor_type = uni20::cuda::CudaBufferView<element_type>;
    using const_descriptor_type = uni20::cuda::CudaBufferView<element_type const>;
    using mdspec_type = uni20::mdspec<element_type, extents_type, uni20::layout_stride, accessor_type, descriptor_type>;
    using const_mdspec_type = uni20::mdspec<element_type const, extents_type, uni20::layout_stride, const_accessor_type,
                                            const_descriptor_type>;

    CudaMatrixView(tensor_type& tensor, std::size_t offset, index_type rows, index_type cols,
                   std::array<index_type, 2> strides)
        : tensor_(&tensor), offset_(offset), mapping_(extents_type{rows, cols}, strides)
    {
      auto const span_size = static_cast<std::size_t>(mapping_.required_span_size());
      CHECK(offset_ <= tensor.storage().size() && span_size <= tensor.storage().size() - offset_);
    }

    [[nodiscard]] static constexpr auto backend_selector() noexcept { return storage_policy::backend_selector(); }

    [[nodiscard]] auto mdspec() noexcept -> mdspec_type
    {
      auto span = tensor_->mdspec();
      return mdspec_type(span.data_descriptor().offset_by(offset_), mapping_, span.accessor());
    }

    [[nodiscard]] auto mdspec() const noexcept -> const_mdspec_type
    {
      auto const& tensor = std::as_const(*tensor_);
      auto span = tensor.mdspec();
      return const_mdspec_type(span.data_descriptor().offset_by(offset_), mapping_, span.accessor());
    }

    [[nodiscard]] auto extents() const noexcept -> extents_type const& { return mapping_.extents(); }
    [[nodiscard]] auto extent(std::size_t axis) const noexcept { return mapping_.extents().extent(axis); }
    [[nodiscard]] auto mapping() const noexcept -> mapping_type const& { return mapping_; }

  private:
    tensor_type* tensor_;
    std::size_t offset_;
    mapping_type mapping_;
};

template <class Tensor> class DescriptorCountingCudaTensorView {
  public:
    using tensor_type = Tensor;
    using element_type = typename tensor_type::element_type;
    using storage_policy = typename tensor_type::storage_policy;
    using extents_type = typename tensor_type::extents_type;

    DescriptorCountingCudaTensorView(tensor_type& tensor, std::size_t& descriptor_count)
        : tensor_(&tensor), descriptor_count_(&descriptor_count)
    {}

    [[nodiscard]] static constexpr auto backend_selector() noexcept { return storage_policy::backend_selector(); }

    [[nodiscard]] auto mdspec()
    {
      ++*descriptor_count_;
      return tensor_->mdspec();
    }

    [[nodiscard]] auto mdspec() const
    {
      ++*descriptor_count_;
      return std::as_const(*tensor_).mdspec();
    }

    [[nodiscard]] auto extents() const noexcept -> extents_type const& { return tensor_->extents(); }
    [[nodiscard]] auto extent(std::size_t axis) const noexcept { return tensor_->extent(axis); }

    void reset_shape(extents_type const& extents) { tensor_->reset_shape(extents); }

    template <class Placement> [[nodiscard]] bool storage_is_compatible(Placement const& placement) const
    {
      return tensor_->storage_is_compatible(placement);
    }

    template <class Placement> void replace(extents_type const& extents, Placement const& placement)
    {
      tensor_->replace(extents, placement);
    }

  private:
    tensor_type* tensor_;
    std::size_t* descriptor_count_;
};

template <class ElementType> struct UnrecognizedCudaAccessor
{
    using element_type = ElementType;
    using reference = uni20::cuda::CudaBufferView<element_type>;
    using data_handle_type = reference;
    using offset_policy = UnrecognizedCudaAccessor;
    using offset_type = std::size_t;

    [[nodiscard]] constexpr reference access(data_handle_type handle, std::size_t offset) const noexcept
    {
      return handle.offset_by(offset);
    }

    [[nodiscard]] constexpr data_handle_type offset(data_handle_type handle, std::size_t offset) const noexcept
    {
      return handle.offset_by(offset);
    }
};

using cuda_test_extents = uni20::dextents<uni20::index_type, 2>;
using writable_cuda_span = uni20::mdspec<double, cuda_test_extents, uni20::layout_left,
                                         uni20::cuda::CudaPointerAccessor<double>, uni20::cuda::CudaBufferView<double>>;
using readable_cuda_span =
    uni20::mdspec<double const, cuda_test_extents, uni20::layout_left, uni20::cuda::CudaPointerAccessor<double const>,
                  uni20::cuda::CudaBufferView<double const>>;
using unrecognized_cuda_span =
    uni20::mdspec<double const, cuda_test_extents, uni20::layout_left, UnrecognizedCudaAccessor<double const>,
                  uni20::cuda::CudaBufferView<double const>>;

template <class Input>
concept cublas_gemm_accepts_input_accessor =
    requires(writable_cuda_span& output, Input& input, readable_cuda_span& rhs) {
      uni20::linalg::detail::cublas_backend::try_gemm(output, 1.0, input, rhs, 0.0);
    };

static_assert(cublas_gemm_accepts_input_accessor<readable_cuda_span>);
static_assert(!cublas_gemm_accepts_input_accessor<unrecognized_cuda_span>);
static_assert(uni20::linalg::probe_dispatch_kernel_types<uni20::linalg::CudaReferenceBackend, uni20::linalg::gemm_op,
                                                         writable_cuda_span&, double, unrecognized_cuda_span&,
                                                         readable_cuda_span&, double>() ==
              uni20::linalg::KernelTypeAcceptance::no);

class CublasExecutionTest : public ::testing::Test {
  protected:
    void SetUp() override
    {
      cudaError_t const status = cudaGetDeviceCount(&device_count_);
      if (status != cudaSuccess)
      {
        GTEST_SKIP() << "CUDA device discovery failed: " << cudaGetErrorString(status);
      }
      if (device_count_ == 0) GTEST_SKIP() << "no CUDA devices are available";
      device_ = 0;
    }

    int device_count_ = 0;
    int device_ = -1;
};

class CudaGemmPlatform {
  public:
    static constexpr std::size_t expected_backend_candidates = 2;

    explicit CudaGemmPlatform(int device) : resources_({.device = uni20::cuda::Device::get(device), .stream_count = 2})
    {}

    template <class Scalar, class Layout> [[nodiscard]] auto make_matrix(uni20::index_type rows, uni20::index_type cols)
    {
      return uni20::CudaMatrix<Scalar, Layout>(resources_, rows, cols);
    }

    template <class Scalar>
    [[nodiscard]] auto make_strided_matrix(uni20::index_type rows, uni20::index_type cols,
                                           std::array<uni20::index_type, 2> strides)
    {
      using matrix_type = uni20::Tensor<Scalar, 2, uni20::CudaStorage, uni20::layout_stride>;
      using extents_type = typename matrix_type::extents_type;
      typename matrix_type::mapping_type mapping(extents_type{rows, cols}, strides);
      typename matrix_type::storage_type storage(resources_, mapping.required_span_size());
      return matrix_type::adopt_storage(std::move(mapping), std::move(storage));
    }

    template <class Tensor>
    void write_physical(Tensor& tensor, std::vector<uni20::tensor_element_t<Tensor>> const& values)
    {
      auto span = tensor.mdspec();
      auto view = span.data_descriptor();
      auto& buffer = view.buffer();
      uni20::cuda::ScopedDevice device_scope(buffer.device().ordinal());
      ASSERT_EQ(values.size(), static_cast<std::size_t>(span.mapping().required_span_size()));
      ASSERT_LE(view.element_offset(), buffer.size());
      ASSERT_LE(values.size(), buffer.size() - view.element_offset());
      auto stream = resources_.streams().acquire();
      {
        auto write = buffer.write_synchronized_with(stream);
        ASSERT_EQ(cudaMemcpyAsync(write.data() + view.element_offset(), values.data(),
                                  values.size() * sizeof(values[0]), cudaMemcpyHostToDevice, stream.native_handle()),
                  cudaSuccess);
      }
      stream.synchronize();
    }

    template <class Tensor>
    [[nodiscard]] auto read_physical(Tensor const& tensor) -> std::vector<uni20::tensor_element_t<Tensor>>
    {
      auto span = tensor.mdspec();
      auto view = span.data_descriptor();
      auto const& buffer = view.buffer();
      uni20::cuda::ScopedDevice device_scope(buffer.device().ordinal());
      std::vector<uni20::tensor_element_t<Tensor>> values(span.mapping().required_span_size());
      CHECK(view.element_offset() <= buffer.size() && values.size() <= buffer.size() - view.element_offset());
      auto stream = resources_.streams().acquire();
      {
        auto read = buffer.read_synchronized_with(stream);
        EXPECT_EQ(cudaMemcpyAsync(values.data(), read.data() + view.element_offset(), values.size() * sizeof(values[0]),
                                  cudaMemcpyDeviceToHost, stream.native_handle()),
                  cudaSuccess);
      }
      stream.synchronize();
      return values;
    }

    [[nodiscard]] auto resources() noexcept -> uni20::cuda::DeviceResources& { return resources_; }

    template <class Selector, class OutputTensor, class Scalar, class LhsTensor, class RhsTensor>
    [[nodiscard]] auto kernel_type_candidates(Selector const& selector, OutputTensor& output, Scalar alpha,
                                              LhsTensor const& lhs, RhsTensor const& rhs, Scalar beta)
    {
      auto output_span = uni20::mdspec_of(output);
      auto lhs_span = uni20::mdspec_of(lhs);
      auto rhs_span = uni20::mdspec_of(rhs);
      return uni20::linalg::kernel_type_candidates(selector, uni20::linalg::gemm_op{}, output_span, alpha, lhs_span,
                                                   rhs_span, beta);
    }

    template <class Backend, class OutputTensor, class Scalar, class LhsTensor, class RhsTensor>
    void gemm(Backend const& backend, OutputTensor& output, Scalar alpha, LhsTensor const& lhs, RhsTensor const& rhs,
              Scalar beta)
    {
      uni20::linalg::gemm(backend, output, alpha, lhs, rhs, beta);
    }

  private:
    uni20::cuda::DeviceResources resources_;
};

static_assert(!std::is_copy_constructible_v<uni20::cublas::ExecutionLease>);
static_assert(std::is_move_constructible_v<uni20::cublas::ExecutionLease>);
static_assert(uni20::async::CudaTaskAwaitable<
              decltype(uni20::cublas::acquire_execution(std::declval<uni20::cublas::ExecutionPool&>()))>);

struct PreparedOutputObserverBackend
{
    static constexpr std::string_view name = "prepared-output-observer";
    bool* observed = nullptr;
};

template <class OutputTensor, class Scalar, class LhsTensor, class RhsTensor>
consteval auto kernel_accepts_types(PreparedOutputObserverBackend const&, uni20::linalg::assign_product_op const&,
                                    OutputTensor&, Scalar const&, LhsTensor&, RhsTensor&)
{
  return uni20::linalg::kernel_types_yes;
}

template <class OutputTensor, class Scalar, class LhsTensor, class RhsTensor>
auto try_kernel(PreparedOutputObserverBackend backend, uni20::linalg::assign_product_op const&, OutputTensor& output,
                Scalar const&, LhsTensor const&, RhsTensor const&) -> uni20::linalg::KernelAttempt
{
  *backend.observed = output.extent(0) == 2 && output.extent(1) == 2;
  return uni20::linalg::KernelAttempt::success;
}

TEST(CublasGemmTest, TransposedProductRetainsInnerExtent)
{
  namespace blas = uni20::linalg::blas;
  blas::BlasWritableMatrix<double> output{.rows = 2, .cols = 4, .leading_dimension = 2};
  blas::BlasReadableMatrix<double> lhs{
      .rows = 3, .cols = 2, .leading_dimension = 3, .transform = blas::MatrixTransform::transpose};
  blas::BlasReadableMatrix<double> rhs{.rows = 3, .cols = 4, .leading_dimension = 3};
  using uni20::linalg::cublas::detail::require_gemm_shape;
  EXPECT_EQ(require_gemm_shape(output, lhs, rhs), 3);
  rhs.rows = 2;
  EXPECT_DEATH((void)require_gemm_shape(output, lhs, rhs), "lhs_cols");
  rhs.rows = 3;
  ++output.rows;
  EXPECT_DEATH((void)require_gemm_shape(output, lhs, rhs), "output.rows");
  --output.rows;
  ++output.cols;
  EXPECT_DEATH((void)require_gemm_shape(output, lhs, rhs), "output.cols");
}

TEST(CublasGemmDeathTest, RejectsNegativeProviderDimensions)
{
  EXPECT_DEATH(static_cast<void>(uni20::linalg::cublas::detail::cublas_int(-1)), "value >= 0");
}

TEST(CublasErrorTest, RendersThroughPresentationLayer)
{
  uni20::cublas::CublasError error(CUBLAS_STATUS_INVALID_VALUE, "cublasDgemm", 1);
  auto policy = uni20::presentation::plain_policy();
  policy.glyphs = uni20::presentation::glyph_set::ascii;
  auto const rendered = uni20::presentation::render_plain(uni20::cublas::diagnostic_report(error), policy);

  EXPECT_NE(rendered.find("[FAIL] cuBLAS 'cublasDgemm' failed"), std::string::npos) << rendered;
  EXPECT_NE(rendered.find("CUBLAS_STATUS_INVALID_VALUE"), std::string::npos) << rendered;
  EXPECT_NE(rendered.find("Device"), std::string::npos) << rendered;
}

TEST(CublasErrorTest, CheckedProviderFailureRaisesStructuredException)
{
  bool const previous_errors_abort = tracer::get_formatting_options().errors_abort();
  tracer::get_formatting_options().set_errors_abort(false);
  try
  {
    uni20::cublas::check(CUBLAS_STATUS_INVALID_VALUE, "cublasDgemm", 1);
    ADD_FAILURE() << "failed cuBLAS status should raise CublasError";
  }
  catch (uni20::cublas::CublasError const& error)
  {
    EXPECT_EQ(error.status(), CUBLAS_STATUS_INVALID_VALUE);
    EXPECT_EQ(error.operation(), "cublasDgemm");
    EXPECT_EQ(error.device(), 1);
  }
  catch (...)
  {
    ADD_FAILURE() << "failed cuBLAS status raised the wrong exception type";
  }
  tracer::get_formatting_options().set_errors_abort(previous_errors_abort);
}

TEST_F(CublasExecutionTest, CanonicalExecutionPoolDefaultsToStreamCapacityAndSupportsConfiguration)
{
  uni20::cuda::DeviceResources default_resources({.device = uni20::cuda::Device::get(device_), .stream_count = 3});
  EXPECT_EQ(uni20::cublas::execution_pool(default_resources).handle_count(), 3);

  uni20::cuda::DeviceResources resources({.device = uni20::cuda::Device::get(device_), .stream_count = 4});

  auto& configured = uni20::cublas::execution_pool(resources, 2);
  auto& reused = uni20::cublas::execution_pool(resources);

  EXPECT_EQ(configured.handle_count(), 2);
  EXPECT_EQ(&reused, &configured);
}

template <uni20::cublas::GroupedGemmScalar S> void check_grouped_gemm(int device)
{
  uni20::cuda::ScopedDevice guard(device);
  uni20::cuda::DeviceResources resources({.device = uni20::cuda::Device::get(device), .stream_count = 1});
  auto execution = uni20::cublas::execution_pool(resources).acquire();
  auto const& stream = execution.stream();
  auto const pools = resources.device().capabilities().memory_pools_supported;

  // The first group shares B and requests its transpose. The last product
  // has different dimensions, transforms and scales, including nonzero beta.
  using group = uni20::cublas::GemmGroup<S>;
  std::array const groups{group{CUBLAS_OP_N, CUBLAS_OP_T, 2, 2, 2, 2, 2, 2, S{1}, S{0}, 2},
                          group{CUBLAS_OP_N, CUBLAS_OP_N, 1, 2, 1, 1, 1, 1, S{-2}, S{0.5}}};
  uni20::cublas::GroupedGemm<S> batch(groups);
  ASSERT_EQ(batch.size(), 3U);

  std::array<S, 11> input{1, 3, 2, 4, 2, 6, 4, 8, 2, 3, 5};
  // beta = 0 must overwrite the first two matrices without using old values.
  auto const nan = uni20::numeric_limits<S>::quiet_NaN();
  std::array<S, 10> output{nan, nan, nan, nan, nan, nan, nan, nan, 4, 6};
  uni20::cuda::StreamAllocation<S> x(stream, input.size(), pools);
  uni20::cuda::StreamAllocation<S> y(stream, output.size(), pools);
  auto const ptr = x.data();
  auto const dst = y.data();
  std::array<S*, 9> pointers{ptr, ptr + 4, ptr + 8, ptr, ptr, ptr + 9, dst, dst + 4, dst + 8};
  uni20::cuda::StreamAllocation<S*> table(stream, pointers.size(), pools);
  auto const native = stream.native_handle();
  ASSERT_EQ(cudaMemcpyAsync(ptr, input.data(), sizeof(input), cudaMemcpyHostToDevice, native), cudaSuccess);
  ASSERT_EQ(cudaMemcpyAsync(dst, output.data(), sizeof(output), cudaMemcpyHostToDevice, native), cudaSuccess);
  ASSERT_EQ(cudaMemcpyAsync(table.data(), pointers.data(), sizeof(pointers), cudaMemcpyHostToDevice, native),
            cudaSuccess);
  batch.submit(execution, table.data(), table.data() + 3, table.data() + 6);
  ASSERT_EQ(cudaMemcpyAsync(output.data(), dst, sizeof(output), cudaMemcpyDeviceToHost, native), cudaSuccess);
  stream.synchronize();
  EXPECT_EQ(output, (std::array<S, 10>{5, 11, 11, 25, 10, 22, 22, 50, -10, -17}));
}

#if UNI20_CUBLAS_HAS_SGEMM_GROUPED_BATCHED
TEST_F(CublasExecutionTest, GroupedFloatGemmUsesEachGroupsParameters) { check_grouped_gemm<float>(device_); }
#endif
#if UNI20_CUBLAS_HAS_DGEMM_GROUPED_BATCHED
TEST_F(CublasExecutionTest, GroupedDoubleGemmUsesEachGroupsParameters) { check_grouped_gemm<double>(device_); }
#endif

template <class Scalar> void check_column_major_gemm(int device)
{
  uni20::cuda::DeviceResources resources({.device = uni20::cuda::Device::get(device), .stream_count = 2});
  uni20::cublas::ExecutionPool executions(resources.streams(), 1);
  uni20::cuda::CudaBuffer<Scalar> lhs(resources, 6);
  uni20::cuda::CudaBuffer<Scalar> rhs(resources, 6);
  uni20::cuda::CudaBuffer<Scalar> output(resources, 4);

  // Column-major matrices: lhs is 2x3, rhs is 3x2.
  std::array<Scalar, 6> const host_lhs{Scalar{1}, Scalar{4}, Scalar{2}, Scalar{5}, Scalar{3}, Scalar{6}};
  std::array<Scalar, 6> const host_rhs{Scalar{7}, Scalar{9}, Scalar{11}, Scalar{8}, Scalar{10}, Scalar{12}};
  std::array<Scalar, 4> host_output{};

  auto execution = executions.acquire();
  {
    auto lhs_write = lhs.write_synchronized_with(execution.stream());
    auto rhs_write = rhs.write_synchronized_with(execution.stream());
    ASSERT_EQ(cudaMemcpyAsync(lhs_write.data(), host_lhs.data(), lhs_write.size_bytes(), cudaMemcpyHostToDevice,
                              execution.stream().native_handle()),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpyAsync(rhs_write.data(), host_rhs.data(), rhs_write.size_bytes(), cudaMemcpyHostToDevice,
                              execution.stream().native_handle()),
              cudaSuccess);
  }
  {
    auto lhs_read = lhs.read_synchronized_with(execution.stream());
    auto rhs_read = rhs.read_synchronized_with(execution.stream());
    auto output_write = output.write_synchronized_with(execution.stream());

    uni20::linalg::blas::BlasWritableMatrix<Scalar> output_matrix{
        .data = output_write.data(), .rows = 2, .cols = 2, .leading_dimension = 2};
    uni20::linalg::blas::BlasReadableMatrix<Scalar> lhs_matrix{
        .data = lhs_read.data(), .rows = 2, .cols = 3, .leading_dimension = 2};
    uni20::linalg::blas::BlasReadableMatrix<Scalar> rhs_matrix{
        .data = rhs_read.data(), .rows = 3, .cols = 2, .leading_dimension = 3};
    uni20::linalg::cublas::gemm(execution, output_matrix, Scalar{1}, lhs_matrix, rhs_matrix, Scalar{});
  }
  {
    auto output_read = output.read_synchronized_with(execution.stream());
    ASSERT_EQ(cudaMemcpyAsync(host_output.data(), output_read.data(), output_read.size_bytes(), cudaMemcpyDeviceToHost,
                              execution.stream().native_handle()),
              cudaSuccess);
  }
  execution.stream().synchronize();

  EXPECT_EQ(host_output[0], Scalar{58});
  EXPECT_EQ(host_output[1], Scalar{139});
  EXPECT_EQ(host_output[2], Scalar{64});
  EXPECT_EQ(host_output[3], Scalar{154});

  execution.release();
  resources.streams().synchronize();
}

template <class Tensor> void upload_tensor(Tensor& tensor, std::span<uni20::tensor_element_t<Tensor> const> values)
{
  ASSERT_EQ(values.size(), tensor.storage().size());
  uni20::cuda::ScopedDevice device_scope(tensor.storage().device().ordinal());
  auto stream = tensor.storage().resources().streams().acquire();
  {
    auto write = tensor.storage().write_synchronized_with(stream);
    ASSERT_EQ(cudaMemcpyAsync(write.data(), values.data(), write.size_bytes(), cudaMemcpyHostToDevice,
                              stream.native_handle()),
              cudaSuccess);
  }
  stream.synchronize();
}

template <class Tensor> auto download_tensor(Tensor const& tensor) -> std::vector<uni20::tensor_element_t<Tensor>>
{
  std::vector<uni20::tensor_element_t<Tensor>> values(tensor.storage().size());
  uni20::cuda::ScopedDevice device_scope(tensor.storage().device().ordinal());
  auto stream = tensor.storage().resources().streams().acquire();
  {
    auto read = tensor.storage().read_synchronized_with(stream);
    EXPECT_EQ(
        cudaMemcpyAsync(values.data(), read.data(), read.size_bytes(), cudaMemcpyDeviceToHost, stream.native_handle()),
        cudaSuccess);
  }
  stream.synchronize();
  return values;
}

[[maybe_unused, nodiscard]] auto selected_backend(std::vector<uni20::linalg::dispatch_diagnostics::event> const& events,
                                    std::string_view operation) -> std::optional<std::string_view>
{
  for (auto const& event : events)
  {
    if (event.operation == operation && event.selected_backend()) return *event.selected_backend();
  }
  return std::nullopt;
}

template <class Scalar> void check_complex_conjugate_transpose_gemm(int device)
{
  using real_type = typename Scalar::value_type;
  uni20::cuda::DeviceResources resources({.device = uni20::cuda::Device::get(device), .stream_count = 1});
  uni20::cublas::ExecutionPool executions(resources.streams(), 1);
  uni20::cuda::CudaBuffer<Scalar> lhs(resources, 2);
  uni20::cuda::CudaBuffer<Scalar> rhs(resources, 2);
  uni20::cuda::CudaBuffer<Scalar> output(resources, 1);

  std::array<Scalar, 2> const host_lhs{Scalar{real_type{1}, real_type{2}}, Scalar{real_type{3}, real_type{-1}}};
  std::array<Scalar, 2> const host_rhs{Scalar{real_type{2}, real_type{-1}}, Scalar{real_type{-1}, real_type{4}}};
  Scalar host_output{};

  auto execution = executions.acquire();
  {
    auto lhs_write = lhs.write_synchronized_with(execution.stream());
    auto rhs_write = rhs.write_synchronized_with(execution.stream());
    ASSERT_EQ(cudaMemcpyAsync(lhs_write.data(), host_lhs.data(), lhs_write.size_bytes(), cudaMemcpyHostToDevice,
                              execution.stream().native_handle()),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpyAsync(rhs_write.data(), host_rhs.data(), rhs_write.size_bytes(), cudaMemcpyHostToDevice,
                              execution.stream().native_handle()),
              cudaSuccess);
  }
  {
    auto lhs_read = lhs.read_synchronized_with(execution.stream());
    auto rhs_read = rhs.read_synchronized_with(execution.stream());
    auto output_write = output.write_synchronized_with(execution.stream());

    uni20::cublas::gemm(execution, 'C', 'N', 1, 1, 2, Scalar{real_type{1}}, lhs_read.data(), 2, rhs_read.data(), 2,
                        Scalar{}, output_write.data(), 1);
  }
  {
    auto output_read = output.read_synchronized_with(execution.stream());
    ASSERT_EQ(cudaMemcpyAsync(&host_output, output_read.data(), output_read.size_bytes(), cudaMemcpyDeviceToHost,
                              execution.stream().native_handle()),
              cudaSuccess);
  }
  execution.stream().synchronize();

  EXPECT_EQ(host_output, Scalar(real_type{-7}, real_type{6}));

  execution.release();
  resources.streams().synchronize();
}

TEST_F(CublasExecutionTest, ReusesHandleWithAnotherIdleStream)
{
  uni20::cuda::StreamPool streams({.device = device_, .stream_count = 2});
  uni20::cublas::ExecutionPool executions(streams, 1);

  auto first = executions.acquire();
  auto retained_first_stream = first.stream();
  cudaStream_t const first_native_stream = retained_first_stream.native_handle();
  first.release();
  retained_first_stream.synchronize();

  EXPECT_EQ(executions.idle_handle_count(), 1);
  EXPECT_EQ(streams.leased_stream_count(), 1);
  EXPECT_EQ(streams.idle_stream_count(), 1);

  auto second = executions.acquire();
  EXPECT_NE(second.stream().native_handle(), first_native_stream);

  second.release();
  retained_first_stream = {};
  streams.synchronize();
  EXPECT_EQ(executions.idle_handle_count(), 1);
  EXPECT_EQ(streams.idle_stream_count(), 2);
}

TEST_F(CublasExecutionTest, AsyncAcquisitionReservesHandleBeforeWaitingForStream)
{
  uni20::cuda::StreamPool streams({.device = device_, .stream_count = 1});
  uni20::cublas::ExecutionPool executions(streams, 1);
  auto occupied_stream = streams.acquire();

  uni20::async::DebugCudaScheduler scheduler(uni20::cuda::Device::get(device_));
  bool acquired = false;
  auto task = [](uni20::cublas::ExecutionPool& pool, bool& result) static -> uni20::async::CudaTask {
    auto execution = co_await uni20::cublas::acquire_execution(pool);
    result = static_cast<bool>(execution);
    co_return;
  }(executions, acquired);

  scheduler.schedule(std::move(task), device_);
  scheduler.run();

  EXPECT_FALSE(acquired);
  EXPECT_EQ(executions.idle_handle_count(), 0);

  occupied_stream = {};
  streams.synchronize();
  scheduler.run_all();

  EXPECT_TRUE(acquired);
  streams.synchronize();
  EXPECT_EQ(executions.idle_handle_count(), 1);
  EXPECT_EQ(streams.idle_stream_count(), 1);
}

TEST_F(CublasExecutionTest, AsyncTensorAssignAndAddProductUseCudaTaskLowering)
{
  using matrix_type = uni20::CudaMatrix<double>;
  using async_matrix_type = uni20::async::Async<matrix_type>;
  auto runtime =
      uni20::cuda::initialize({.device_ordinals = {device_}, .default_device = device_, .streams_per_device = 2});
  auto& resources = runtime.device_resources(device_);
  matrix_type lhs_value(resources, 2, 3);
  matrix_type rhs_value(resources, 3, 2);
  matrix_type output_value(resources, 2, 2);
  std::array<double, 6> const lhs_values{1, 4, 2, 5, 3, 6};
  std::array<double, 6> const rhs_values{7, 9, 11, 8, 10, 12};
  std::array<double, 4> const initial_output{1, 2, 3, 4};
  upload_tensor(lhs_value, std::span<double const>{lhs_values});
  upload_tensor(rhs_value, std::span<double const>{rhs_values});
  upload_tensor(output_value, std::span<double const>{initial_output});

  async_matrix_type lhs(std::move(lhs_value));
  async_matrix_type rhs(std::move(rhs_value));
  async_matrix_type assigned;
  async_matrix_type updated(std::move(output_value));
  uni20::async::DebugCudaScheduler scheduler(uni20::cuda::Device::get(device_));
  uni20::async::ScopedScheduler scoped(&scheduler);

  uni20::linalg::assign_product(assigned, lhs, rhs);
  EXPECT_EQ(download_tensor(assigned.get_wait(scheduler)), (std::vector<double>{58, 139, 64, 154}));

  uni20::linalg::add_product(updated, lhs, rhs, 2.0);
  EXPECT_EQ(download_tensor(updated.get_wait(scheduler)), (std::vector<double>{117, 280, 131, 312}));
}

TEST_F(CublasExecutionTest, AsyncOutputRemainsPendingUntilCublasSubmissionCompletes)
{
  using matrix_type = uni20::CudaMatrix<double>;
  using async_matrix_type = uni20::async::Async<matrix_type>;
  uni20::cuda::DeviceResources resources({.device = uni20::cuda::Device::get(device_), .stream_count = 2});
  matrix_type lhs_value(resources, 1, 1);
  matrix_type rhs_value(resources, 1, 1);
  matrix_type output_value(resources, 1, 1);
  std::array<double, 1> const lhs_values{6};
  std::array<double, 1> const rhs_values{7};
  upload_tensor(lhs_value, std::span<double const>{lhs_values});
  upload_tensor(rhs_value, std::span<double const>{rhs_values});

  auto& executions = uni20::cublas::execution_pool(resources);
  std::vector<uni20::cublas::ExecutionLease> occupied;
  occupied.reserve(executions.handle_count());
  for (std::size_t i = 0; i < executions.handle_count(); ++i)
  {
    occupied.push_back(executions.acquire());
  }

  async_matrix_type lhs(std::move(lhs_value));
  async_matrix_type rhs(std::move(rhs_value));
  async_matrix_type output(std::move(output_value));
  uni20::async::DebugCudaScheduler scheduler(uni20::cuda::Device::get(device_));
  uni20::async::ScopedScheduler scoped(&scheduler);

  uni20::linalg::gemm(output, 1.0, lhs, rhs, 0.0);
  auto output_reader = output.read();
  // The test holds every execution handle, so the product task stays suspended whatever the
  // timing; say so rather than have run_all() report the external wait.
  scheduler.run_all(uni20::async::ExternalWaitPolicy::allow);
  EXPECT_FALSE(output_reader.await_ready());

  occupied.clear();
  resources.streams().synchronize();
  // The released handle resumes the task from a CUDA host callback, so wait for the result.
  EXPECT_EQ(download_tensor(output_reader.get_wait(scheduler)), (std::vector<double>{42}));
  EXPECT_TRUE(output_reader.await_ready());
}

TEST_F(CublasExecutionTest, AsyncEmptyOutputDoesNotWaitForCublasExecutionResources)
{
  using matrix_type = uni20::CudaMatrix<double>;
  using async_matrix_type = uni20::async::Async<matrix_type>;
  auto runtime =
      uni20::cuda::initialize({.device_ordinals = {device_}, .default_device = device_, .streams_per_device = 1});
  auto& resources = runtime.device_resources(device_);
  matrix_type lhs_value(resources, 0, 3);
  matrix_type rhs_value(resources, 3, 2);

  auto& executions = uni20::cublas::execution_pool(resources);
  std::vector<uni20::cublas::ExecutionLease> occupied;
  occupied.reserve(executions.handle_count());
  for (std::size_t i = 0; i < executions.handle_count(); ++i)
  {
    occupied.push_back(executions.acquire());
  }

  async_matrix_type lhs(std::move(lhs_value));
  async_matrix_type rhs(std::move(rhs_value));
  async_matrix_type output;
  uni20::async::DebugCudaScheduler scheduler(uni20::cuda::Device::get(device_));
  uni20::async::ScopedScheduler scoped(&scheduler);

  uni20::linalg::assign_product(output, lhs, rhs);
  auto output_reader = output.read();
  scheduler.run_all();
  ASSERT_TRUE(output_reader.await_ready());

  occupied.clear();
  resources.streams().synchronize();
  auto const& result = output_reader.get_wait(scheduler);
  EXPECT_EQ(result.rows(), 0);
  EXPECT_EQ(result.cols(), 2);
  EXPECT_EQ(executions.idle_handle_count(), executions.handle_count());
}

TEST_F(CublasExecutionTest, AsyncTensorProductMigratesToOperandDevice)
{
  if (device_count_ < 2) GTEST_SKIP() << "test requires at least two CUDA devices";

  using matrix_type = uni20::CudaMatrix<double>;
  using async_matrix_type = uni20::async::Async<matrix_type>;
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0, 1}, .default_device = 0, .streams_per_device = 1});
  auto& resources = runtime.device_resources(1);
  matrix_type lhs_value(resources, 1, 1);
  matrix_type rhs_value(resources, 1, 1);
  std::array<double, 1> const lhs_values{6};
  std::array<double, 1> const rhs_values{7};
  upload_tensor(lhs_value, std::span<double const>{lhs_values});
  upload_tensor(rhs_value, std::span<double const>{rhs_values});

  async_matrix_type lhs(std::move(lhs_value));
  async_matrix_type rhs(std::move(rhs_value));
  async_matrix_type output;
  uni20::async::DebugCudaScheduler scheduler(uni20::cuda::Device::get(0));
  uni20::async::ScopedScheduler scoped(&scheduler);

  uni20::linalg::assign_product(output, lhs, rhs);

  auto const& result = output.get_wait(scheduler);
  EXPECT_EQ(result.storage().device().ordinal(), 1);
  EXPECT_EQ(download_tensor(result), (std::vector<double>{42}));
}

TEST_F(CublasExecutionTest, TensorProductMigratesConcreteOutputToOperandDevice)
{
  if (device_count_ < 2) GTEST_SKIP() << "test requires at least two CUDA devices";

  using matrix_type = uni20::CudaMatrix<double>;
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0, 1}, .default_device = 0, .streams_per_device = 2});
  auto& output_resources = runtime.device_resources(0);
  auto& input_resources = runtime.device_resources(1);
  matrix_type lhs(input_resources, 1, 1);
  matrix_type rhs(input_resources, 1, 1);
  matrix_type output(output_resources, 2, 2);
  std::array<double, 1> const lhs_values{6};
  std::array<double, 1> const rhs_values{7};
  upload_tensor(lhs, std::span<double const>{lhs_values});
  upload_tensor(rhs, std::span<double const>{rhs_values});

  uni20::linalg::assign_product(output, lhs, rhs);

  EXPECT_EQ(output.rows(), 1);
  EXPECT_EQ(output.cols(), 1);
  EXPECT_EQ(output.storage().device().ordinal(), 1);
  EXPECT_EQ(download_tensor(output), (std::vector<double>{42}));
}

TEST_F(CublasExecutionTest, TensorProductResizePreservesCompatibleDeviceResources)
{
  using matrix_type = uni20::CudaMatrix<double>;
  uni20::cuda::DeviceResources resources({.device = uni20::cuda::Device::get(device_), .stream_count = 2});
  matrix_type lhs(resources, 1, 1);
  matrix_type rhs(resources, 1, 1);
  matrix_type output(resources, 2, 2);
  std::array<double, 1> const lhs_values{6};
  std::array<double, 1> const rhs_values{7};
  upload_tensor(lhs, std::span<double const>{lhs_values});
  upload_tensor(rhs, std::span<double const>{rhs_values});

  uni20::linalg::assign_product(output, lhs, rhs);

  EXPECT_EQ(&output.storage().resources(), &resources);
  EXPECT_EQ(output.rows(), 1);
  EXPECT_EQ(output.cols(), 1);
  EXPECT_EQ(download_tensor(output), (std::vector<double>{42}));
}

TEST_F(CublasExecutionTest, TensorProductDeviceMismatchDeclinesBeforeReplacingOutput)
{
  if (device_count_ < 2) GTEST_SKIP() << "test requires at least two CUDA devices";

  using matrix_type = uni20::CudaMatrix<double>;
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0, 1}, .default_device = 0, .streams_per_device = 2});
  auto& device_zero_resources = runtime.device_resources(0);
  auto& device_one_resources = runtime.device_resources(1);
  matrix_type lhs(device_one_resources, 1, 1);
  matrix_type rhs(device_zero_resources, 1, 1);
  matrix_type output(device_zero_resources, 1, 1);
  std::array<double, 1> const lhs_values{6};
  std::array<double, 1> const rhs_values{7};
  std::array<double, 1> const output_values{5};
  upload_tensor(lhs, std::span<double const>{lhs_values});
  upload_tensor(rhs, std::span<double const>{rhs_values});
  upload_tensor(output, std::span<double const>{output_values});
  auto lhs_span = uni20::mdspec_of(std::as_const(lhs));
  auto rhs_span = uni20::mdspec_of(std::as_const(rhs));

  EXPECT_EQ(uni20::linalg::try_kernel(uni20::linalg::CublasBackend{}, uni20::linalg::assign_product_op{}, output, 1.0,
                                      lhs_span, rhs_span),
            uni20::linalg::KernelAttempt::incompatible_devices);

  EXPECT_EQ(output.storage().device().ordinal(), 0);
  EXPECT_EQ(download_tensor(output), (std::vector<double>{5}));
}

TEST_F(CublasExecutionTest, EmptyTensorProductAcceptsCrossDeviceInputs)
{
  if (device_count_ < 2) GTEST_SKIP() << "test requires at least two CUDA devices";

  using matrix_type = uni20::CudaMatrix<double>;
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0, 1}, .default_device = 0, .streams_per_device = 1});
  auto& lhs_resources = runtime.device_resources(0);
  auto& rhs_resources = runtime.device_resources(1);
  matrix_type lhs(lhs_resources, 0, 2);
  matrix_type rhs(rhs_resources, 2, 3);
  auto lhs_span = uni20::mdspec_of(std::as_const(lhs));
  auto rhs_span = uni20::mdspec_of(std::as_const(rhs));

  matrix_type output(rhs_resources, 1, 1);
  EXPECT_EQ(uni20::linalg::try_kernel(uni20::linalg::CublasBackend{}, uni20::linalg::assign_product_op{}, output, 1.0,
                                      lhs_span, rhs_span),
            uni20::linalg::KernelAttempt::success);
  EXPECT_EQ(output.rows(), 0);
  EXPECT_EQ(output.cols(), 3);
  EXPECT_EQ(output.storage().device().ordinal(), 0);

  auto blocking_storage = uni20::async::make_unconstructed_shared_storage<matrix_type>();
  EXPECT_EQ(uni20::linalg::try_kernel(uni20::linalg::CublasBackend{}, uni20::linalg::assign_product_op{},
                                      blocking_storage, 1.0, lhs_span, rhs_span),
            uni20::linalg::KernelAttempt::success);
  ASSERT_TRUE(blocking_storage.constructed());
  EXPECT_EQ(blocking_storage->rows(), 0);
  EXPECT_EQ(blocking_storage->cols(), 3);
  EXPECT_EQ(blocking_storage->storage().device().ordinal(), 0);

  matrix_type task_output(rhs_resources, 1, 1);
  auto task_attempt = uni20::linalg::try_make_kernel_task(
      uni20::linalg::CublasBackend{}, uni20::linalg::assign_product_op{}, task_output, 1.0, lhs_span, rhs_span);
  EXPECT_EQ(task_attempt.attempt(), uni20::linalg::KernelAttempt::success);
  EXPECT_FALSE(task_attempt.has_task());
  EXPECT_EQ(task_output.rows(), 0);
  EXPECT_EQ(task_output.cols(), 3);
  EXPECT_EQ(task_output.storage().device().ordinal(), 0);

  auto task_storage = uni20::async::make_unconstructed_shared_storage<matrix_type>();
  auto storage_task_attempt = uni20::linalg::try_make_kernel_task(
      uni20::linalg::CublasBackend{}, uni20::linalg::assign_product_op{}, task_storage, 1.0, lhs_span, rhs_span);
  EXPECT_EQ(storage_task_attempt.attempt(), uni20::linalg::KernelAttempt::success);
  EXPECT_FALSE(storage_task_attempt.has_task());
  ASSERT_TRUE(task_storage.constructed());
  EXPECT_EQ(task_storage->rows(), 0);
  EXPECT_EQ(task_storage->cols(), 3);
  EXPECT_EQ(task_storage->storage().device().ordinal(), 0);
}

TEST_F(CublasExecutionTest, ComputesColumnMajorRealGemm)
{
  check_column_major_gemm<float>(device_);
  check_column_major_gemm<double>(device_);
}

TEST_F(CublasExecutionTest, ComputesComplexConjugateTransposeGemm)
{
  check_complex_conjugate_transpose_gemm<uni20::cfloat>(device_);
  check_complex_conjugate_transpose_gemm<uni20::cdouble>(device_);
}

TEST_F(CublasExecutionTest, AsyncZeroInnerProductOnlyNeedsAStream)
{
  using Matrix = uni20::CudaMatrix<double>;
  using Async = uni20::async::Async<Matrix>;
  auto runtime =
      uni20::cuda::initialize({.device_ordinals = {device_}, .default_device = device_, .streams_per_device = 2});
  auto& resources = runtime.device_resources(device_);
  auto& pool = uni20::cublas::execution_pool(resources, 1);
  Matrix seed(resources, 2, 3);
  upload_tensor(seed, std::array{1., 2., 3., 4., 5., 6.});
  Async a(Matrix(resources, 2, 0)), b(Matrix(resources, 0, 3)), output(std::move(seed));
  uni20::async::DebugCudaScheduler scheduler(uni20::cuda::Device::get(device_));
  uni20::async::ScopedScheduler scoped(&scheduler);
  auto held = pool.acquire();
  uni20::linalg::gemm(uni20::linalg::CublasBackend{}, output, 1., a, b, 0.);
  auto read = output.read();
  scheduler.run_all(uni20::async::ExternalWaitPolicy::allow);
  resources.streams().synchronize();
  scheduler.run_all(uni20::async::ExternalWaitPolicy::allow);
  bool const finished = read.await_ready();
  held.release();
  EXPECT_TRUE(finished);
  auto const& got = read.get_wait(scheduler);
  ASSERT_EQ(got.extent(0), 2);
  ASSERT_EQ(got.extent(1), 3);
  EXPECT_EQ(download_tensor(got), std::vector<double>(6, 0.));
}

TEST_F(CublasExecutionTest, ZeroInnerExtentScalesOutputWithNullInputs)
{
  uni20::cuda::DeviceResources resources({.device = uni20::cuda::Device::get(device_), .stream_count = 1});
  uni20::cublas::ExecutionPool executions(resources.streams(), 1);
  uni20::cuda::CudaBuffer<double> output(resources, 4);
  std::array<double, 4> const initial{1.0, 2.0, 3.0, 4.0};
  std::array<double, 4> result{};

  auto execution = executions.acquire();
  {
    auto write = output.write_synchronized_with(execution.stream());
    ASSERT_EQ(cudaMemcpyAsync(write.data(), initial.data(), write.size_bytes(), cudaMemcpyHostToDevice,
                              execution.stream().native_handle()),
              cudaSuccess);
  }
  {
    auto write = output.write_synchronized_with(execution.stream());
    uni20::cublas::gemm(execution, 'N', 'N', 2, 2, 0, 1.0, static_cast<double const*>(nullptr), 2,
                        static_cast<double const*>(nullptr), 1, 3.0, write.data(), 2);
  }
  {
    auto read = output.read_synchronized_with(execution.stream());
    ASSERT_EQ(cudaMemcpyAsync(result.data(), read.data(), read.size_bytes(), cudaMemcpyDeviceToHost,
                              execution.stream().native_handle()),
              cudaSuccess);
  }
  execution.stream().synchronize();

  EXPECT_EQ(result, (std::array<double, 4>{3.0, 6.0, 9.0, 12.0}));

  execution.release();
  resources.streams().synchronize();
}

TEST_F(CublasExecutionTest, TensorGemmDispatchesFromColumnMajorCudaTensorViews)
{
  using matrix_type = uni20::CudaMatrix<double>;
  uni20::cuda::DeviceResources resources({.device = uni20::cuda::Device::get(device_), .stream_count = 2});
  matrix_type lhs(resources, 2, 3);
  matrix_type rhs(resources, 3, 2);
  matrix_type output(resources, 2, 2);

  std::array<double, 6> const lhs_values{1, 4, 2, 5, 3, 6};
  std::array<double, 6> const rhs_values{7, 9, 11, 8, 10, 12};
  upload_tensor(lhs, std::span<double const>{lhs_values});
  upload_tensor(rhs, std::span<double const>{rhs_values});

  uni20::linalg::gemm(output, 1.0, lhs, rhs, 0.0);

  EXPECT_EQ(download_tensor(output), (std::vector<double>{58, 139, 64, 154}));

  uni20::linalg::gemm(output, 1.0, lhs, rhs, 1.0);

  EXPECT_EQ(download_tensor(output), (std::vector<double>{116, 278, 128, 308}));
}

TEST_F(CublasExecutionTest, DefaultTensorContractionRetainsCudaGemmSelector)
{
  namespace diagnostics = uni20::linalg::dispatch_diagnostics;
  std::vector<diagnostics::event> events;
  diagnostics::scoped_sink capture([&](diagnostics::event const& event) { events.push_back(event); });
  uni20::cuda::DeviceResources resources({.device = uni20::cuda::Device::get(device_), .stream_count = 2});
  uni20::CudaMatrix<double> lhs(resources, 2, 3);
  uni20::CudaMatrix<double> rhs(resources, 3, 2);
  uni20::CudaMatrix<double> output(resources, 2, 2);

  std::array<double, 6> const lhs_values{1, 4, 2, 5, 3, 6};
  std::array<double, 6> const rhs_values{7, 9, 11, 8, 10, 12};
  upload_tensor(lhs, std::span<double const>{lhs_values});
  upload_tensor(rhs, std::span<double const>{rhs_values});

  std::array<std::pair<std::size_t, std::size_t>, 1> const axes{{{1, 0}}};
  uni20::linalg::contract(output, 1.0, lhs, rhs, axes, 0.0);

  EXPECT_EQ(download_tensor(output), (std::vector<double>{58, 139, 64, 154}));
#if UNI20_ENABLE_DISPATCH_DIAGNOSTICS
  EXPECT_EQ(selected_backend(events, "contract"), "direct_gemm_contraction");
  EXPECT_EQ(selected_backend(events, "gemm"), "cublas");
#endif
}

TEST_F(CublasExecutionTest, OperationDispatchAcceptsNormalizedMdspecsRatherThanTensorViews)
{
  using matrix_type = uni20::CudaMatrix<double>;
  uni20::cuda::DeviceResources resources({.device = uni20::cuda::Device::get(device_), .stream_count = 2});
  matrix_type lhs(resources, 2, 3);
  matrix_type rhs(resources, 3, 2);
  matrix_type output(resources, 2, 2);
  auto output_span = output.mdspec();
  auto lhs_span = uni20::mdspec_of(std::as_const(lhs));
  auto rhs_span = uni20::mdspec_of(std::as_const(rhs));

  EXPECT_EQ(uni20::linalg::probe_dispatch_kernel(uni20::linalg::CublasBackend{}, uni20::linalg::gemm_op{}, output_span,
                                                 1.0, lhs_span, rhs_span, 0.0),
            uni20::linalg::KernelTypeAcceptance::maybe);
  EXPECT_EQ(uni20::linalg::probe_dispatch_kernel(uni20::linalg::CublasBackend{}, uni20::linalg::gemm_op{}, output, 1.0,
                                                 lhs, rhs, 0.0),
            uni20::linalg::KernelTypeAcceptance::no);
  EXPECT_EQ(uni20::linalg::probe_dispatch_kernel(uni20::linalg::CublasBackend{}, uni20::linalg::assign_product_op{},
                                                 output, 1.0, lhs_span, rhs_span),
            uni20::linalg::KernelTypeAcceptance::maybe);
  EXPECT_EQ(uni20::linalg::probe_dispatch_kernel(uni20::linalg::CublasBackend{}, uni20::linalg::assign_product_op{},
                                                 output, 1.0, lhs, rhs),
            uni20::linalg::KernelTypeAcceptance::no);
}

TEST_F(CublasExecutionTest, TensorGemmConformanceScalarsAndCanonicalLayouts)
{
  CudaGemmPlatform platform(device_);
  uni20::test::gemm_conformance::check_all_scalar_and_layout_cases(platform);
}

TEST_F(CublasExecutionTest, TensorGemmConformancePaddedLeadingDimensions)
{
  CudaGemmPlatform platform(device_);
  uni20::test::gemm_conformance::check_all_padded_layout_cases(platform);
}

TEST_F(CublasExecutionTest, TensorGemmConformanceConjugatingInputs)
{
  CudaGemmPlatform platform(device_);
  uni20::test::gemm_conformance::check_all_conjugating_input_cases(platform);
}

TEST_F(CublasExecutionTest, TensorGemmSupportsOffsetTransposeView)
{
  CudaGemmPlatform platform(device_);
  auto lhs_storage = platform.make_matrix<double, uni20::ColumnMajor>(4, 4);
  auto rhs_storage = platform.make_matrix<double, uni20::ColumnMajor>(4, 4);
  auto output_storage = platform.make_matrix<double, uni20::ColumnMajor>(4, 4);
  CudaMatrixView lhs(lhs_storage, 2, 2, 3, {3, 1});
  CudaMatrixView rhs(rhs_storage, 4, 3, 2, {1, 4});
  CudaMatrixView output(output_storage, 3, 2, 2, {1, 3});

  std::vector<double> const lhs_values{1.0, 2.0, 3.0, 4.0, 5.0, 6.0};
  std::vector<double> const rhs_values{7.0, 8.0, 9.0, 10.0, 11.0, 12.0};
  std::vector<double> const output_values{1.0, 2.0, 3.0, 4.0};
  double const alpha = 2.0;
  double const beta = 3.0;
  auto const expected = uni20::test::gemm_conformance::reference_gemm<double>(output_values, lhs_values, rhs_values, 2,
                                                                              3, 2, alpha, beta);

  uni20::test::gemm_conformance::write_logical(platform, lhs, lhs_values);
  uni20::test::gemm_conformance::write_logical(platform, rhs, rhs_values);
  uni20::test::gemm_conformance::expect_each_candidate(platform, output, alpha, lhs, rhs, beta, output_values,
                                                       expected);
}

TEST_F(CublasExecutionTest, TensorGemmSupportsOffsetConjugateTransposeView)
{
  using scalar_type = uni20::complex<double>;
  CudaGemmPlatform platform(device_);
  auto lhs_storage = platform.make_matrix<scalar_type, uni20::ColumnMajor>(4, 4);
  auto rhs_storage = platform.make_matrix<scalar_type, uni20::ColumnMajor>(4, 4);
  auto output_storage = platform.make_matrix<scalar_type, uni20::ColumnMajor>(4, 4);
  CudaMatrixView lhs(lhs_storage, 2, 2, 3, {3, 1});
  CudaMatrixView rhs(rhs_storage, 4, 3, 2, {1, 4});
  CudaMatrixView output(output_storage, 3, 2, 2, {1, 3});

  std::vector<scalar_type> const lhs_values{{1.0, 2.0}, {2.0, -1.0}, {3.0, 1.0}, {4.0, -2.0}, {5.0, 3.0}, {6.0, -1.0}};
  std::vector<scalar_type> const rhs_values{{1.0, -1.0}, {2.0, 1.0}, {3.0, 2.0}, {4.0, -1.0}, {5.0, 1.0}, {6.0, 2.0}};
  std::vector<scalar_type> const output_values{{1.0, 1.0}, {2.0, -1.0}, {3.0, 2.0}, {4.0, -2.0}};
  std::vector<scalar_type> conjugated_lhs_values;
  conjugated_lhs_values.reserve(lhs_values.size());
  for (auto const value : lhs_values)
  {
    conjugated_lhs_values.push_back(uni20::conj(value));
  }
  scalar_type const alpha{2.0, -1.0};
  scalar_type const beta{-1.0, 0.5};
  auto const expected = uni20::test::gemm_conformance::reference_gemm<scalar_type>(output_values, conjugated_lhs_values,
                                                                                   rhs_values, 2, 3, 2, alpha, beta);

  uni20::test::gemm_conformance::write_logical(platform, lhs, lhs_values);
  uni20::test::gemm_conformance::write_logical(platform, rhs, rhs_values);
  auto conjugated_lhs = uni20::conj(lhs);
  uni20::test::gemm_conformance::expect_each_candidate(platform, output, alpha, conjugated_lhs, rhs, beta,
                                                       output_values, expected);
}

TEST_F(CublasExecutionTest, UnsupportedLayoutDeclinesBeforeAcquiringExecutionResources)
{
  CudaGemmPlatform platform(device_);
  auto lhs_storage = platform.make_matrix<double, uni20::ColumnMajor>(4, 4);
  auto rhs = platform.make_matrix<double, uni20::ColumnMajor>(2, 2);
  auto output = platform.make_matrix<double, uni20::ColumnMajor>(2, 2);
  CudaMatrixView lhs(lhs_storage, 0, 2, 2, {2, 5});
  std::vector<double> const initial_output{1.0, 2.0, 3.0, 4.0};
  uni20::test::gemm_conformance::write_logical(platform, output, initial_output);

  auto& executions = uni20::cublas::execution_pool(platform.resources());
  platform.resources().streams().synchronize();
  auto const idle_handles = executions.idle_handle_count();
  auto const idle_streams = platform.resources().streams().idle_stream_count();
  auto const leased_streams = platform.resources().streams().leased_stream_count();

  EXPECT_EQ(uni20::linalg::detail::cublas_backend::try_gemm(output.mdspec(), 1.0, lhs.mdspec(), rhs.mdspec(), 0.0),
            uni20::linalg::KernelAttempt::unsupported_layout);
  EXPECT_EQ(executions.idle_handle_count(), idle_handles);
  EXPECT_EQ(platform.resources().streams().idle_stream_count(), idle_streams);
  EXPECT_EQ(platform.resources().streams().leased_stream_count(), leased_streams);
  EXPECT_EQ(uni20::test::gemm_conformance::read_logical(platform, output), initial_output);
}

TEST_F(CublasExecutionTest, AssignProductFallbackReceivesProvisionallyPreparedOutput)
{
  using matrix_type = uni20::CudaMatrix<double>;
  auto runtime =
      uni20::cuda::initialize({.device_ordinals = {device_}, .default_device = device_, .streams_per_device = 1});
  auto& resources = runtime.device_resources(device_);
  matrix_type lhs_storage(resources, 4, 4);
  CudaMatrixView lhs(lhs_storage, 0, 2, 2, {2, 5});
  matrix_type rhs(resources, 2, 2);
  matrix_type output(resources, 1, 1);
  bool fallback_observed_prepared_output = false;
  auto selector = uni20::linalg::backend_list{uni20::linalg::CublasBackend{},
                                              PreparedOutputObserverBackend{&fallback_observed_prepared_output}};
  auto lhs_span = uni20::mdspec_of(std::as_const(lhs));
  auto rhs_span = uni20::mdspec_of(std::as_const(rhs));

  EXPECT_TRUE(uni20::linalg::try_dispatch_kernel(selector, uni20::linalg::assign_product_op{}, output, 1.0, lhs_span,
                                                 rhs_span));
  EXPECT_TRUE(fallback_observed_prepared_output);
  EXPECT_EQ(output.rows(), 2);
  EXPECT_EQ(output.cols(), 2);
}

TEST_F(CublasExecutionTest, AssignProductDeclineMayConstructDeferredOutput)
{
  using matrix_type = uni20::CudaMatrix<double>;
  auto runtime =
      uni20::cuda::initialize({.device_ordinals = {device_}, .default_device = device_, .streams_per_device = 1});
  auto& resources = runtime.device_resources(device_);
  matrix_type lhs_storage(resources, 4, 4);
  CudaMatrixView lhs(lhs_storage, 0, 2, 2, {2, 5});
  matrix_type rhs(resources, 2, 2);
  double const alpha = 1.0;
  auto lhs_span = uni20::mdspec_of(std::as_const(lhs));
  auto rhs_span = uni20::mdspec_of(std::as_const(rhs));

  auto blocking_output = uni20::async::make_unconstructed_shared_storage<matrix_type>();
  EXPECT_EQ(uni20::linalg::try_kernel(uni20::linalg::CublasBackend{}, uni20::linalg::assign_product_op{},
                                      blocking_output, alpha, lhs_span, rhs_span),
            uni20::linalg::KernelAttempt::unsupported_layout);
  ASSERT_TRUE(blocking_output.constructed());
  EXPECT_EQ(blocking_output->rows(), 2);
  EXPECT_EQ(blocking_output->cols(), 2);

  auto task_output = uni20::async::make_unconstructed_shared_storage<matrix_type>();
  auto task_attempt = uni20::linalg::try_make_kernel_task(
      uni20::linalg::CublasBackend{}, uni20::linalg::assign_product_op{}, task_output, alpha, lhs_span, rhs_span);
  EXPECT_EQ(task_attempt.attempt(), uni20::linalg::KernelAttempt::unsupported_layout);
  EXPECT_FALSE(task_attempt.has_task());
  ASSERT_TRUE(task_output.constructed());
  EXPECT_EQ(task_output->rows(), 2);
  EXPECT_EQ(task_output->cols(), 2);
}

TEST_F(CublasExecutionTest, AssignProductConsumesNormalizedInputsAndLowersPreparedOutputOnce)
{
  using matrix_type = uni20::CudaMatrix<double>;
  uni20::cuda::DeviceResources resources({.device = uni20::cuda::Device::get(device_), .stream_count = 2});
  matrix_type lhs(resources, 2, 3);
  matrix_type rhs(resources, 3, 2);
  matrix_type output(resources, 1, 1);
  std::array<double, 6> const lhs_values{1, 4, 2, 5, 3, 6};
  std::array<double, 6> const rhs_values{7, 9, 11, 8, 10, 12};
  upload_tensor(lhs, std::span<double const>{lhs_values});
  upload_tensor(rhs, std::span<double const>{rhs_values});

  std::size_t output_descriptor_count = 0;
  std::size_t lhs_descriptor_count = 0;
  std::size_t rhs_descriptor_count = 0;
  DescriptorCountingCudaTensorView output_view(output, output_descriptor_count);
  DescriptorCountingCudaTensorView lhs_view(lhs, lhs_descriptor_count);
  DescriptorCountingCudaTensorView rhs_view(rhs, rhs_descriptor_count);
  auto lhs_span = uni20::mdspec_of(std::as_const(lhs_view));
  auto rhs_span = uni20::mdspec_of(std::as_const(rhs_view));

  EXPECT_EQ(uni20::linalg::try_kernel(uni20::linalg::CublasBackend{}, uni20::linalg::assign_product_op{}, output_view,
                                      1.0, lhs_span, rhs_span),
            uni20::linalg::KernelAttempt::success);
  EXPECT_EQ(output_descriptor_count, 1);
  EXPECT_EQ(lhs_descriptor_count, 1);
  EXPECT_EQ(rhs_descriptor_count, 1);
  EXPECT_EQ(download_tensor(output), (std::vector<double>{58, 139, 64, 154}));

  output.reset_shape(matrix_type::extents_type{1, 1});
  output_descriptor_count = 0;
  lhs_descriptor_count = 0;
  rhs_descriptor_count = 0;
  auto task_lhs_span = uni20::mdspec_of(std::as_const(lhs_view));
  auto task_rhs_span = uni20::mdspec_of(std::as_const(rhs_view));

  auto task_attempt =
      uni20::linalg::try_make_kernel_task(uni20::linalg::CublasBackend{}, uni20::linalg::assign_product_op{},
                                          output_view, 1.0, task_lhs_span, task_rhs_span);
  ASSERT_EQ(task_attempt.attempt(), uni20::linalg::KernelAttempt::success);
  ASSERT_TRUE(task_attempt.has_task());
  EXPECT_EQ(output_descriptor_count, 1);
  EXPECT_EQ(lhs_descriptor_count, 1);
  EXPECT_EQ(rhs_descriptor_count, 1);

  bool completed = false;
  auto task = [](auto kernel_task, bool& done) static -> uni20::async::CudaTask {
    co_await std::move(kernel_task);
    done = true;
    co_return;
  }(std::move(task_attempt).take_task(), completed);

  uni20::async::DebugCudaScheduler scheduler(uni20::cuda::Device::get(device_));
  scheduler.schedule(std::move(task), device_);
  // The kernel task suspends on CUDA resources that resume it from a host
  // callback, so wait for it to finish rather than run_all().
  scheduler.wait_for([&completed] { return completed; });
  EXPECT_TRUE(completed);
  EXPECT_EQ(download_tensor(output), (std::vector<double>{58, 139, 64, 154}));
}

TEST_F(CublasExecutionTest, TensorGemmRejectsExactOutputInputAlias)
{
  GTEST_FLAG_SET(death_test_style, "threadsafe");
  EXPECT_DEATH(
      {
        uni20::cuda::DeviceResources resources({.device = uni20::cuda::Device::get(0), .stream_count = 1});
        uni20::CudaMatrix<double> output(resources, 2, 2);
        uni20::CudaMatrix<double> rhs(resources, 2, 2);
        uni20::linalg::gemm(output, 1.0, output, rhs, 0.0);
      },
      "must not overlap an input");
}

TEST_F(CublasExecutionTest, TensorGemmRejectsPartialOutputInputAlias)
{
  GTEST_FLAG_SET(death_test_style, "threadsafe");
  EXPECT_DEATH(
      {
        uni20::cuda::DeviceResources resources({.device = uni20::cuda::Device::get(0), .stream_count = 1});
        uni20::CudaMatrix<double> shared_storage(resources, 4, 4);
        uni20::CudaMatrix<double> rhs(resources, 2, 2);
        CudaMatrixView output(shared_storage, 0, 2, 2, {1, 3});
        CudaMatrixView lhs(shared_storage, 1, 2, 2, {1, 3});
        uni20::linalg::gemm(output, 1.0, lhs, rhs, 0.0);
      },
      "must not overlap an input");
}

TEST_F(CublasExecutionTest, TensorGemmDeclinesCrossDeviceOperands)
{
  if (device_count_ < 2) GTEST_SKIP() << "test requires at least two CUDA devices";

  uni20::cuda::DeviceResources device0({.device = uni20::cuda::Device::get(0), .stream_count = 1});
  uni20::cuda::DeviceResources device1({.device = uni20::cuda::Device::get(1), .stream_count = 1});
  uni20::CudaMatrix<double> output(device0, 2, 2);
  uni20::CudaMatrix<double> lhs(device0, 2, 2);
  uni20::CudaMatrix<double> rhs(device1, 2, 2);
  auto output_span = uni20::mdspec_of(output);
  auto lhs_span = uni20::mdspec_of(std::as_const(lhs));
  auto rhs_span = uni20::mdspec_of(std::as_const(rhs));

  EXPECT_EQ(uni20::linalg::try_kernel(uni20::linalg::CublasBackend{}, uni20::linalg::gemm_op{}, output_span, 1.0,
                                      lhs_span, rhs_span, 0.0),
            uni20::linalg::KernelAttempt::incompatible_devices);

  auto task_attempt = uni20::linalg::try_make_kernel_task(uni20::linalg::CublasBackend{}, uni20::linalg::gemm_op{},
                                                          output_span, 1.0, lhs_span, rhs_span, 0.0);
  EXPECT_EQ(task_attempt.attempt(), uni20::linalg::KernelAttempt::incompatible_devices);
  EXPECT_FALSE(task_attempt.has_task());
}

TEST_F(CublasExecutionTest, TensorGemmNormalizesRowMajorCudaOutput)
{
  using matrix_type = uni20::CudaMatrix<double, uni20::RowMajor>;
  uni20::cuda::DeviceResources resources({.device = uni20::cuda::Device::get(device_), .stream_count = 2});
  matrix_type lhs(resources, 2, 3);
  matrix_type rhs(resources, 3, 2);
  matrix_type output(resources, 2, 2);

  std::array<double, 6> const lhs_values{1, 2, 3, 4, 5, 6};
  std::array<double, 6> const rhs_values{7, 8, 9, 10, 11, 12};
  upload_tensor(lhs, std::span<double const>{lhs_values});
  upload_tensor(rhs, std::span<double const>{rhs_values});

  uni20::linalg::gemm(output, 1.0, lhs, rhs, 0.0);

  EXPECT_EQ(download_tensor(output), (std::vector<double>{58, 64, 139, 154}));
}

TEST_F(CublasExecutionTest, TensorGemmLowersConjugatingCudaAccessor)
{
  using scalar_type = uni20::cdouble;
  using row_matrix_type = uni20::CudaMatrix<scalar_type, uni20::RowMajor>;
  using column_matrix_type = uni20::CudaMatrix<scalar_type>;
  uni20::cuda::DeviceResources resources({.device = uni20::cuda::Device::get(device_), .stream_count = 2});
  row_matrix_type lhs(resources, 1, 2);
  column_matrix_type rhs(resources, 2, 1);
  column_matrix_type output(resources, 1, 1);

  std::array<scalar_type, 2> const lhs_values{scalar_type{1, 2}, scalar_type{3, -1}};
  std::array<scalar_type, 2> const rhs_values{scalar_type{2, -1}, scalar_type{-1, 4}};
  upload_tensor(lhs, std::span<scalar_type const>{lhs_values});
  upload_tensor(rhs, std::span<scalar_type const>{rhs_values});

  auto conjugated_lhs = uni20::conj(lhs);
  uni20::linalg::gemm(output, scalar_type{1}, conjugated_lhs, rhs, scalar_type{});

  EXPECT_EQ(download_tensor(output), (std::vector<scalar_type>{scalar_type{-7, 6}}));
}

TEST_F(CublasExecutionTest, TensorGemmEmptyOutputSucceedsBeforeOperandStaging)
{
  using matrix_type = uni20::CudaMatrix<double, uni20::RowMajor>;
  uni20::cuda::DeviceResources resources({.device = uni20::cuda::Device::get(device_), .stream_count = 1});
  matrix_type lhs(resources, 0, 3);
  matrix_type rhs(resources, 3, 2);
  matrix_type output(resources, 0, 2);

  EXPECT_EQ(uni20::linalg::detail::cublas_backend::try_gemm(output.mdspec(), 1.0, lhs.mdspec(), rhs.mdspec(), 0.0),
            uni20::linalg::KernelAttempt::success);
}

template <class S> void check_gemm_batch(int device)
{
  namespace batch = uni20::test::gemm_batch;
  using namespace uni20::linalg;
  uni20::cuda::DeviceResources resources({.device = uni20::cuda::Device::get(device), .stream_count = 1});
  for (auto const& test : batch::cases)
  {
    SCOPED_TRACE(test.name);
    auto const a = batch::values<S>(test.lhs(), test.batch.count, test.batch.lhs_stride, 1);
    auto const b = batch::values<S>(test.rhs(), test.batch.count, test.batch.rhs_stride, 2);
    auto const c = batch::values<S>(test.output(), test.batch.count, test.batch.output_stride, 3);
    auto const expected = batch::expected(test, a, b, c);
    using Tensor = uni20::CudaMatrix<S>;
    Tensor lhs(resources, 1, a.size()), rhs(resources, 1, b.size()), out(resources, 1, c.size());
    if (!a.empty()) upload_tensor(lhs, std::span<S const>{a});
    if (!b.empty()) upload_tensor(rhs, std::span<S const>{b});
    auto view = [](Tensor& tensor, auto const& mapping) {
      return CudaMatrixView<Tensor>{tensor, 0, mapping.extents().extent(0), mapping.extents().extent(1),
                                    {mapping.stride(0), mapping.stride(1)}};
    };
    auto lhs_view = view(lhs, test.lhs()), rhs_view = view(rhs, test.rhs()), out_view = view(out, test.output());
    auto ad = std::as_const(lhs_view).mdspec(), bd = std::as_const(rhs_view).mdspec();
    auto cd = out_view.mdspec();
    auto check = [&](auto backend) {
      upload_tensor(out, std::span<S const>{c});
      dispatch_kernel(backend, test.batch, cd, S(-2), ad, bd, S(test.beta));
      EXPECT_EQ(download_tensor(out), expected);
    };
    check(PortableGemmBatchBackend{CublasBackend{}});
    check(CublasBackend{});
  }
}

TEST_F(CublasExecutionTest, RealAndComplexBatchesMatchIndependentGemms)
{
  check_gemm_batch<float>(device_);
  check_gemm_batch<double>(device_);
  check_gemm_batch<uni20::cfloat>(device_);
  check_gemm_batch<uni20::cdouble>(device_);
}

TEST_F(CublasExecutionTest, TensorGemmScalesOutputForZeroInnerExtent)
{
  using matrix_type = uni20::CudaMatrix<double, uni20::RowMajor>;
  uni20::cuda::DeviceResources resources({.device = uni20::cuda::Device::get(device_), .stream_count = 1});
  matrix_type lhs(resources, 2, 0);
  matrix_type rhs(resources, 0, 2);
  matrix_type output(resources, 2, 2);
  std::array<double, 4> const output_values{1.0, 2.0, 3.0, 4.0};
  upload_tensor(output, std::span<double const>{output_values});

  uni20::linalg::gemm(output, 1.0, lhs, rhs, 3.0);
  EXPECT_EQ(download_tensor(output), (std::vector<double>{3.0, 6.0, 9.0, 12.0}));
}

TEST_F(CublasExecutionTest, TensorReductionsReturnHostScalars)
{
  uni20::cuda::DeviceResources resources({.device = uni20::cuda::Device::get(device_), .stream_count = 2});
  uni20::CudaTensor<double, 1> lhs(resources, 4);
  uni20::CudaTensor<double, 1> rhs(resources, 4);
  std::array<double, 4> const lhs_values{1.0, -2.0, 3.0, -4.0};
  std::array<double, 4> const rhs_values{5.0, 6.0, -7.0, 8.0};
  upload_tensor(lhs, std::span<double const>{lhs_values});
  upload_tensor(rhs, std::span<double const>{rhs_values});

  EXPECT_DOUBLE_EQ(uni20::inner_product_host(lhs, rhs), -60.0);
  EXPECT_DOUBLE_EQ(uni20::norm_host(lhs), std::sqrt(30.0));
}

TEST_F(CublasExecutionTest, ComplexTensorReductionsUseConjugateLinearConvention)
{
  using scalar_type = uni20::cdouble;
  uni20::cuda::DeviceResources resources({.device = uni20::cuda::Device::get(device_), .stream_count = 2});
  uni20::CudaTensor<scalar_type, 1> lhs(resources, 2);
  uni20::CudaTensor<scalar_type, 1> rhs(resources, 2);
  std::array<scalar_type, 2> const lhs_values{scalar_type{1, 2}, scalar_type{3, -1}};
  std::array<scalar_type, 2> const rhs_values{scalar_type{2, -1}, scalar_type{-1, 4}};
  upload_tensor(lhs, std::span<scalar_type const>{lhs_values});
  upload_tensor(rhs, std::span<scalar_type const>{rhs_values});

  EXPECT_EQ(uni20::inner_product_host(lhs, rhs), scalar_type(-7, 6));
  EXPECT_DOUBLE_EQ(uni20::norm_host(lhs), std::sqrt(15.0));
}

TEST_F(CublasExecutionTest, TensorReductionsSupportSinglePrecisionScalars)
{
  using scalar_type = uni20::cfloat;
  uni20::cuda::DeviceResources resources({.device = uni20::cuda::Device::get(device_), .stream_count = 2});
  uni20::CudaTensor<float, 1> real_lhs(resources, 4);
  uni20::CudaTensor<float, 1> real_rhs(resources, 4);
  std::array<float, 4> const real_lhs_values{1.0F, -2.0F, 3.0F, -4.0F};
  std::array<float, 4> const real_rhs_values{5.0F, 6.0F, -7.0F, 8.0F};
  upload_tensor(real_lhs, std::span<float const>{real_lhs_values});
  upload_tensor(real_rhs, std::span<float const>{real_rhs_values});

  EXPECT_FLOAT_EQ(uni20::inner_product_host(real_lhs, real_rhs), -60.0F);
  EXPECT_FLOAT_EQ(uni20::norm_host(real_lhs), std::sqrt(30.0F));

  uni20::CudaTensor<scalar_type, 1> complex_lhs(resources, 2);
  uni20::CudaTensor<scalar_type, 1> complex_rhs(resources, 2);
  std::array<scalar_type, 2> const complex_lhs_values{scalar_type{1, 2}, scalar_type{3, -1}};
  std::array<scalar_type, 2> const complex_rhs_values{scalar_type{2, -1}, scalar_type{-1, 4}};
  upload_tensor(complex_lhs, std::span<scalar_type const>{complex_lhs_values});
  upload_tensor(complex_rhs, std::span<scalar_type const>{complex_rhs_values});

  EXPECT_EQ(uni20::inner_product_host(complex_lhs, complex_rhs), scalar_type(-7, 6));
  EXPECT_FLOAT_EQ(uni20::norm_host(complex_lhs), std::sqrt(15.0F));
}

TEST_F(CublasExecutionTest, PermutedEmptyTensorsReduceToZero)
{
  // The permutation preserves zero strides. Both reductions return zero
  // without acquiring any storage.
  uni20::cuda::DeviceResources resources({.device = uni20::cuda::Device::get(device_), .stream_count = 1});
  uni20::CudaTensor<double, 3> tensor(resources, 0, 3, 4);
  auto view = uni20::permute<0, 2, 1>(tensor);
  auto span = uni20::mdspec_of(std::as_const(view));
  ASSERT_TRUE(span.empty());
  EXPECT_TRUE(span.mapping().is_exhaustive());
  EXPECT_EQ(span.mapping().strides(), (std::array<uni20::index_type, 3>{1, 0, 0}));

  double output = 17.0;
  EXPECT_EQ(uni20::linalg::try_kernel(uni20::linalg::CublasBackend{}, uni20::linalg::norm_op{}, output, span),
            uni20::linalg::KernelAttempt::success);
  EXPECT_EQ(output, 0.0);
  output = 17.0;
  EXPECT_EQ(
      uni20::linalg::try_kernel(uni20::linalg::CublasBackend{}, uni20::linalg::inner_product_op{}, output, span, span),
      uni20::linalg::KernelAttempt::success);
  EXPECT_EQ(output, 0.0);

  EXPECT_EQ(uni20::norm_host(view), 0.0);
  EXPECT_EQ(uni20::inner_product_host(view, view), 0.0);
}

TEST_F(CublasExecutionTest, InnerProductDeclinesDifferentLogicalStorageOrders)
{
  uni20::cuda::DeviceResources resources({.device = uni20::cuda::Device::get(device_), .stream_count = 1});
  uni20::CudaTensor<double, 2, uni20::ColumnMajor> lhs(resources, 2, 3);
  uni20::CudaTensor<double, 2, uni20::RowMajor> rhs(resources, 2, 3);
  auto lhs_span = uni20::mdspec_of(std::as_const(lhs));
  auto rhs_span = uni20::mdspec_of(std::as_const(rhs));
  double output = 17.0;

  EXPECT_EQ(uni20::linalg::try_kernel(uni20::linalg::CublasBackend{}, uni20::linalg::inner_product_op{}, output,
                                      lhs_span, rhs_span),
            uni20::linalg::KernelAttempt::unsupported_layout);
  EXPECT_DOUBLE_EQ(output, 17.0);
}

TEST_F(CublasExecutionTest, HotrgMiddleUsesOneCublasBatchWithInterleavedOutput)
{
  uni20::test::HotrgMiddleContractionCase data;
  constexpr auto n = data.n;
  uni20::cuda::DeviceResources resources({.device = uni20::cuda::Device::get(device_), .stream_count = 1});
  uni20::CudaTensor<double, 5, uni20::ColumnMajor> lhs(resources, n, n, n, n, n), output(resources, n, n, n, n, n);
  uni20::CudaTensor<double, 4, uni20::ColumnMajor> rhs(resources, n, n, n, n);
  auto values = [](auto const& tensor) {
    return std::span<double const>{tensor.data(), static_cast<std::size_t>(tensor.size())};
  };
  upload_tensor(lhs, values(data.lhs));
  upload_tensor(rhs, values(data.rhs));
  upload_tensor(output, values(data.output));

  namespace diagnostics = uni20::linalg::dispatch_diagnostics;
  std::vector<diagnostics::event> events;
  diagnostics::scoped_sink capture([&](auto const& event) { events.push_back(event); });
  uni20::linalg::contract(uni20::linalg::LoopedGemmContractionBackend{uni20::linalg::CublasBackend{}}, output, 2., lhs,
                          rhs, data.axes, 3.);
#if UNI20_ENABLE_DISPATCH_DIAGNOSTICS
  EXPECT_EQ(selected_backend(events, "gemm_batch"), "cublas");
  EXPECT_EQ(events.size(), 2);
#endif
  EXPECT_TRUE(std::ranges::equal(download_tensor(output), values(data.expected)));
}

} // namespace
