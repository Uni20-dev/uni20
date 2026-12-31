#include <uni20/core/types.hpp>
#include <uni20/linalg/blas/gemm.hpp>
#include <uni20/linalg/ops/contract.hpp>
#include <uni20/linalg/ops/gemm.hpp>
#include <uni20/linalg/ops/matrix_product.hpp>
#include <uni20/mdspan/mdspan.hpp>
#include <uni20/mdspan/transform_view.hpp>
#include <uni20/tensor/generated.hpp>
#include <uni20/tensor/tensor.hpp>

#include "gemm_conformance.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <concepts>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace
{
using extents_2d = uni20::dextents<uni20::index_type, 2>;
using extents_1d = uni20::dextents<uni20::index_type, 1>;

struct DoubleValue
{
    template <class Scalar> constexpr auto operator()(Scalar value) const { return Scalar{2} * value; }
};

template <class Scalar> using left_mdspan = uni20::mdspan<Scalar, extents_2d, uni20::layout_left>;
template <class Scalar> using vector_mdspan = uni20::mdspan<Scalar, extents_1d, uni20::layout_left>;

using host_backend_selector =
    uni20::linalg::backend_list<uni20::linalg::BlasBackend, uni20::linalg::CpuReferenceBackend>;

template <class BackendSelector, uni20::MutableRankedTensorView<2> OutputTensor, class Scalar,
          uni20::RankedTensorView<2> LhsTensor, uni20::RankedTensorView<2> RhsTensor>
[[nodiscard]] auto normalized_gemm_candidates(BackendSelector&& selector, OutputTensor& output, Scalar alpha,
                                              LhsTensor const& lhs, RhsTensor const& rhs, Scalar beta)
{
  auto output_span = uni20::mdspec_of(output);
  auto lhs_span = uni20::mdspec_of(lhs);
  auto rhs_span = uni20::mdspec_of(rhs);
  return uni20::linalg::kernel_type_candidates(std::forward<BackendSelector>(selector), uni20::linalg::gemm_op{},
                                               output_span, alpha, lhs_span, rhs_span, beta);
}

template <class BackendSelector, uni20::MutableRankedTensorView<2> OutputTensor, class Scalar,
          uni20::RankedTensorView<2> LhsTensor, uni20::RankedTensorView<2> RhsTensor>
[[nodiscard]] auto probe_normalized_gemm(BackendSelector&& selector, OutputTensor& output, Scalar alpha,
                                         LhsTensor const& lhs, RhsTensor const& rhs, Scalar beta)
{
  auto output_span = uni20::mdspec_of(output);
  auto lhs_span = uni20::mdspec_of(lhs);
  auto rhs_span = uni20::mdspec_of(rhs);
  return uni20::linalg::probe_dispatch_kernel(std::forward<BackendSelector>(selector), uni20::linalg::gemm_op{},
                                              output_span, alpha, lhs_span, rhs_span, beta);
}

template <class BackendSelector, uni20::MutableRankedTensorView<2> OutputTensor, class Scalar,
          uni20::RankedTensorView<2> LhsTensor, uni20::RankedTensorView<2> RhsTensor>
[[nodiscard]] bool try_normalized_gemm(BackendSelector&& selector, OutputTensor& output, Scalar alpha,
                                       LhsTensor const& lhs, RhsTensor const& rhs, Scalar beta)
{
  auto output_span = uni20::mdspec_of(output);
  auto lhs_span = uni20::mdspec_of(lhs);
  auto rhs_span = uni20::mdspec_of(rhs);
  return uni20::linalg::try_dispatch_kernel(std::forward<BackendSelector>(selector), uni20::linalg::gemm_op{},
                                            output_span, alpha, lhs_span, rhs_span, beta);
}

template <class BackendSelector, uni20::MutableRankedTensorView<2> OutputTensor, class Scalar,
          uni20::RankedTensorView<2> LhsTensor, uni20::RankedTensorView<2> RhsTensor>
void dispatch_normalized_gemm(BackendSelector&& selector, OutputTensor& output, Scalar alpha, LhsTensor const& lhs,
                              RhsTensor const& rhs, Scalar beta)
{
  auto output_span = uni20::mdspec_of(output);
  auto lhs_span = uni20::mdspec_of(lhs);
  auto rhs_span = uni20::mdspec_of(rhs);
  uni20::linalg::dispatch_kernel(std::forward<BackendSelector>(selector), uni20::linalg::gemm_op{}, output_span, alpha,
                                 lhs_span, rhs_span, beta);
}

template <class Scalar> class ValueTransformMatrixView {
  public:
    using storage_policy = uni20::HostStorage;
    using value_type = std::remove_cv_t<Scalar>;
    using extents_type = extents_2d;
    using index_type = typename extents_type::index_type;
    using base_mdspan_type = left_mdspan<value_type const>;
    using mdspan_type = decltype(uni20::transform_view(DoubleValue{}, std::declval<base_mdspan_type const&>()));

    ValueTransformMatrixView(value_type const* data, index_type rows, index_type cols)
        : span_(uni20::transform_view(DoubleValue{}, base_mdspan_type{data, rows, cols}))
    {}

    [[nodiscard]] auto mdspan() const noexcept -> mdspan_type { return span_; }
    [[nodiscard]] static constexpr auto backend_selector() noexcept -> host_backend_selector
    {
      return host_backend_selector{uni20::linalg::BlasBackend{}, uni20::linalg::CpuReferenceBackend{}};
    }
    [[nodiscard]] auto extents() const noexcept -> extents_type const& { return span_.extents(); }
    [[nodiscard]] auto extent(std::size_t axis) const noexcept -> index_type { return span_.extent(axis); }

  private:
    mdspan_type span_;
};

struct HostGemmPlatform
{
    static constexpr std::size_t expected_backend_candidates = 2;

    template <class Scalar, class Layout> [[nodiscard]] auto make_matrix(uni20::index_type rows, uni20::index_type cols)
    {
      return uni20::DenseMatrix<Scalar, Layout>(rows, cols);
    }

    template <class Scalar>
    [[nodiscard]] auto make_strided_matrix(uni20::index_type rows, uni20::index_type cols,
                                           std::array<uni20::index_type, 2> strides)
    {
      using matrix_type = uni20::StridedTensor<Scalar, 2>;
      return matrix_type(typename matrix_type::extents_type{rows, cols}, strides);
    }

    template <class Tensor>
    void write_physical(Tensor& tensor, std::vector<uni20::tensor_element_t<Tensor>> const& values)
    {
      ASSERT_EQ(values.size(), tensor.storage().size());
      std::ranges::copy(values, tensor.storage().begin());
    }

    template <class Tensor>
    [[nodiscard]] auto read_physical(Tensor const& tensor) -> std::vector<uni20::tensor_element_t<Tensor>>
    {
      return {tensor.storage().begin(), tensor.storage().end()};
    }

    template <class BackendSelector, class OutputTensor, class Scalar, class LhsTensor, class RhsTensor>
    [[nodiscard]] auto kernel_type_candidates(BackendSelector&& selector, OutputTensor& output, Scalar alpha,
                                              LhsTensor const& lhs, RhsTensor const& rhs, Scalar beta)
    {
      return normalized_gemm_candidates(std::forward<BackendSelector>(selector), output, alpha, lhs, rhs, beta);
    }
};

template <class Scalar> class NonStridedMdspan {
  public:
    using element_type = Scalar;
    using value_type = std::remove_cv_t<element_type>;
    using extents_type = extents_2d;
    using layout_type = uni20::layout_left;
    using mapping_type = typename layout_type::template mapping<extents_type>;
    using accessor_type = uni20::default_accessor<element_type>;
    using offset_type = typename extents_type::index_type;
    using data_handle_type = typename accessor_type::data_handle_type;
    using reference = typename accessor_type::reference;
    using index_type = typename extents_type::index_type;

    NonStridedMdspan(data_handle_type data, index_type rows, index_type cols) : span_(data, rows, cols) {}

    static constexpr std::size_t rank() noexcept { return 2; }
    static constexpr std::size_t static_extent(std::size_t axis) noexcept { return extents_type::static_extent(axis); }
    static constexpr bool is_always_strided() noexcept { return false; }

    [[nodiscard]] auto extents() const noexcept -> extents_type const& { return span_.extents(); }
    [[nodiscard]] auto mapping() const noexcept -> mapping_type const& { return span_.mapping(); }
    [[nodiscard]] auto data_handle() const noexcept -> data_handle_type { return span_.data_handle(); }
    [[nodiscard]] auto accessor() const noexcept -> accessor_type const& { return span_.accessor(); }
    [[nodiscard]] auto extent(std::size_t axis) const noexcept { return span_.extent(axis); }

    reference operator[](index_type row, index_type col) const { return span_[row, col]; }

  private:
    left_mdspan<element_type> span_;
};

template <class Scalar> class NonStridedMatrixView {
  public:
    using storage_policy = uni20::HostStorage;
    using value_type = std::remove_cv_t<Scalar>;
    using extents_type = extents_2d;
    using index_type = typename extents_type::index_type;
    using mdspan_type = NonStridedMdspan<Scalar>;
    using const_mdspan_type = NonStridedMdspan<value_type const>;

    NonStridedMatrixView(Scalar* data, index_type rows, index_type cols) : span_(data, rows, cols) {}

    [[nodiscard]] auto mdspan() noexcept -> mdspan_type { return span_; }

    [[nodiscard]] auto mdspan() const noexcept -> const_mdspan_type
    {
      return const_mdspan_type{span_.data_handle(), span_.extent(0), span_.extent(1)};
    }

    [[nodiscard]] static constexpr auto backend_selector() noexcept -> host_backend_selector
    {
      return host_backend_selector{uni20::linalg::BlasBackend{}, uni20::linalg::CpuReferenceBackend{}};
    }

    [[nodiscard]] auto extents() const noexcept -> extents_type const& { return span_.extents(); }
    [[nodiscard]] auto extent(std::size_t axis) const noexcept { return span_.extent(axis); }

    decltype(auto) operator[](index_type row, index_type col) const { return span_[row, col]; }

  private:
    mdspan_type span_;
};

template <class Matrix> void fill_matrix(Matrix&& matrix, std::initializer_list<double> values)
{
  auto it = values.begin();
  for (uni20::index_type row = 0; row < static_cast<uni20::index_type>(matrix.extent(0)); ++row)
  {
    for (uni20::index_type col = 0; col < static_cast<uni20::index_type>(matrix.extent(1)); ++col)
    {
      matrix[row, col] = *it;
      ++it;
    }
  }
}

using uni20::linalg::backend_list;
using uni20::linalg::BlasBackend;
using uni20::linalg::CpuReferenceBackend;
using uni20::linalg::gemm_op;
using uni20::linalg::kernel_types_maybe;
using uni20::linalg::kernel_types_yes;
using uni20::linalg::KernelAttempt;
using uni20::linalg::KernelTypeAcceptance;

namespace selector_customization_test
{
struct Backend
{
    static constexpr std::string_view name = "selector_customization";
};

inline bool backend_was_called = false;

struct StoragePolicy
{
    using backend_selector_type = backend_list<CpuReferenceBackend>;

    [[nodiscard]] static constexpr auto backend_selector() noexcept -> backend_selector_type
    {
      return backend_selector_type{CpuReferenceBackend{}};
    }
};

struct TensorAdapter
{
    using storage_policy = StoragePolicy;
    using const_mdspan_type = left_mdspan<double const>;

    left_mdspan<double> span;

    [[nodiscard]] auto mdspan() noexcept { return span; }
    [[nodiscard]] auto mdspan() const noexcept -> const_mdspan_type
    {
      return const_mdspan_type{span.data_handle(), span.extents()};
    }
    [[nodiscard]] static constexpr auto backend_selector() noexcept { return StoragePolicy::backend_selector(); }
    [[nodiscard]] auto extents() const noexcept { return span.extents(); }
    [[nodiscard]] auto extent(std::size_t axis) const noexcept { return span.extent(axis); }
};

template <uni20::MutableRankedMdspecLike<2> OutputMdspan, class Scalar, uni20::RankedMdspecLike<2> LhsMdspan,
          uni20::RankedMdspecLike<2> RhsMdspan>
consteval auto kernel_accepts_types(Backend const&, gemm_op const&, OutputMdspan&, Scalar const&, LhsMdspan&,
                                    RhsMdspan&, Scalar const&)
{
  return kernel_types_yes;
}

template <class OutputMdspan, class Scalar, class LhsMdspan, class RhsMdspan>
KernelAttempt try_kernel(Backend backend, gemm_op const&, OutputMdspan& output, Scalar alpha, LhsMdspan& lhs,
                         RhsMdspan& rhs, Scalar beta)
{
  (void)backend;
  backend_was_called = true;
  uni20::linalg::cpu::gemm(output, alpha, lhs, rhs, beta);
  return KernelAttempt::success;
}
} // namespace selector_customization_test

namespace host_gemm_test
{
struct StoragePolicy
{
    using backend_selector_type = backend_list<CpuReferenceBackend>;

    [[nodiscard]] static constexpr auto backend_selector() noexcept -> backend_selector_type
    {
      return backend_selector_type{CpuReferenceBackend{}};
    }
};

struct AccessCounts
{
    int reads = 0;
    int writes = 0;
};

class DeferredMatrix {
  public:
    using tensor_type = uni20::DenseMatrix<double>;
    using storage_policy = StoragePolicy;
    using extents_type = typename tensor_type::extents_type;
    using index_type = typename extents_type::index_type;
    using layout_type = typename tensor_type::layout_type;
    using mapping_type = typename layout_type::template mapping<extents_type>;

    struct DataDescriptor
    {
        tensor_type* tensor = nullptr;
        AccessCounts* counts = nullptr;
    };

    using mutable_mdspec_type =
        uni20::mdspec<double, extents_type, layout_type, uni20::default_accessor<double>, DataDescriptor>;
    using const_mdspec_type =
        uni20::mdspec<double const, extents_type, layout_type, uni20::default_accessor<double const>, DataDescriptor>;

    DeferredMatrix(tensor_type& tensor, AccessCounts& counts) noexcept : tensor_(&tensor), counts_(&counts) {}

    [[nodiscard]] auto mdspec() -> mutable_mdspec_type
    {
      return mutable_mdspec_type{DataDescriptor{tensor_, counts_}, mapping_type{tensor_->extents()},
                                 uni20::default_accessor<double>{}};
    }

    [[nodiscard]] auto mdspec() const -> const_mdspec_type
    {
      return const_mdspec_type{DataDescriptor{tensor_, counts_}, mapping_type{tensor_->extents()},
                               uni20::default_accessor<double const>{}};
    }

    [[nodiscard]] static constexpr auto backend_selector() noexcept { return StoragePolicy::backend_selector(); }

    [[nodiscard]] auto extents() const noexcept -> extents_type const& { return tensor_->extents(); }

    [[nodiscard]] auto extent(std::size_t axis) const noexcept -> index_type { return tensor_->extent(axis); }

    [[nodiscard]] tensor_type& tensor() const noexcept { return *tensor_; }

    [[nodiscard]] AccessCounts& counts() const noexcept { return *counts_; }

  private:
    tensor_type* tensor_;
    AccessCounts* counts_;
};

static_assert(uni20::TensorView<DeferredMatrix>);
static_assert(uni20::MutableTensorView<DeferredMatrix>);
static_assert(!uni20::ImmediateTensorView<DeferredMatrix>);

template <class Element, class Extents, class Layout, class Accessor>
  requires std::is_const_v<Element>
[[nodiscard]] auto acquire_host_read_access_sync(
    uni20::mdspec<Element, Extents, Layout, Accessor, DeferredMatrix::DataDescriptor> const& span)
{
  ++span.data_descriptor().counts->reads;
  using mdspan_type = uni20::mdspan<Element, Extents, Layout, Accessor>;
  mdspan_type resolved{span.data_descriptor().tensor->storage().data(), span.mapping(), span.accessor()};
  return uni20::acquire_host_read_access_sync(resolved);
}

template <class Element, class Extents, class Layout, class Accessor>
  requires(!std::is_const_v<Element>)
[[nodiscard]] auto
acquire_host_write_access_sync(uni20::mdspec<Element, Extents, Layout, Accessor, DeferredMatrix::DataDescriptor>& span)
{
  ++span.data_descriptor().counts->writes;
  using mdspan_type = uni20::mdspan<Element, Extents, Layout, Accessor>;
  mdspan_type resolved{span.data_descriptor().tensor->storage().data(), span.mapping(), span.accessor()};
  return uni20::acquire_host_write_access_sync(resolved);
}
} // namespace host_gemm_test

struct TryKernelOnlyBackend
{
    static constexpr std::string_view name = "try_kernel_only";
};

template <class... Args> KernelAttempt try_kernel(TryKernelOnlyBackend, gemm_op const&, Args&&...)
{
  return KernelAttempt::success;
}

struct DecliningBackend
{
    static constexpr std::string_view name = "declining";
    KernelAttempt reason = KernelAttempt::unsupported_instance;
};

struct test_dispatch_op
{
    static constexpr std::string_view name = "test_dispatch";
};

[[maybe_unused]] consteval auto kernel_accepts_types(DecliningBackend const&, test_dispatch_op const&, int&)
{
  return kernel_types_maybe;
}

KernelAttempt try_kernel(DecliningBackend backend, test_dispatch_op, int&) { return backend.reason; }

struct MoveObservable
{
    explicit MoveObservable(int initial_value) : value(initial_value) {}

    MoveObservable(MoveObservable const&) = delete;
    MoveObservable& operator=(MoveObservable const&) = delete;

    MoveObservable(MoveObservable&& other) noexcept : value(std::exchange(other.value, -1)) {}

    MoveObservable& operator=(MoveObservable&& other) noexcept
    {
      value = std::exchange(other.value, -1);
      return *this;
    }

    int value;
};

struct PreservingDecliningBackend
{
    static constexpr std::string_view name = "preserving_decline";
};

struct ObservingBackend
{
    static constexpr std::string_view name = "observing";
    int* observed_value = nullptr;
};

[[maybe_unused]] consteval auto kernel_accepts_types(PreservingDecliningBackend const&, test_dispatch_op const&,
                                                     MoveObservable&)
{
  return kernel_types_maybe;
}

[[maybe_unused]] consteval auto kernel_accepts_types(ObservingBackend const&, test_dispatch_op const&, MoveObservable&)
{
  return kernel_types_yes;
}

template <class Argument>
KernelAttempt try_kernel(PreservingDecliningBackend, test_dispatch_op, Argument&& argument)
{
  CHECK_EQUAL(argument.value, 42);
  return KernelAttempt::unsupported_instance;
}

template <class Argument>
KernelAttempt try_kernel(ObservingBackend backend, test_dispatch_op, Argument&& argument)
{
  *backend.observed_value = argument.value;
  return KernelAttempt::success;
}

struct IncorrectTotalBackend
{
    static constexpr std::string_view name = "incorrect_total";
};

[[maybe_unused]] consteval auto kernel_accepts_types(IncorrectTotalBackend const&, test_dispatch_op const&, int&)
{
  return kernel_types_yes;
}

KernelAttempt try_kernel(IncorrectTotalBackend, test_dispatch_op, int&) { return KernelAttempt::unsupported_instance; }

template <class Backends, class Op, class... Args>
concept HasTryDispatchKernel = requires(Backends const& backends, Op op, Args&&... args) {
  { uni20::linalg::try_dispatch_kernel(backends, op, std::forward<Args>(args)...) } -> std::same_as<bool>;
};

template <class Backends, class Op, class... Args>
concept HasDispatchKernel = requires(Backends const& backends, Op op, Args&&... args) {
  { uni20::linalg::dispatch_kernel(backends, op, std::forward<Args>(args)...) } -> std::same_as<void>;
};

template <class Backends, class Op, class... Args>
concept HasDynamicDispatchKernel = requires(Backends const& backends, Op op, Args&&... args) {
  { uni20::linalg::dynamic_dispatch_kernel(backends, op, std::forward<Args>(args)...) } -> std::same_as<void>;
};

using declining_backends = backend_list<DecliningBackend>;
using unavailable_backends = backend_list<TryKernelOnlyBackend>;

static_assert(HasTryDispatchKernel<declining_backends, test_dispatch_op, int&>);
static_assert(HasDispatchKernel<declining_backends, test_dispatch_op, int&>);
static_assert(!HasTryDispatchKernel<unavailable_backends, test_dispatch_op, int&>);
static_assert(!HasDispatchKernel<unavailable_backends, test_dispatch_op, int&>);
static_assert(HasDynamicDispatchKernel<unavailable_backends, test_dispatch_op, int&>);

static_assert(uni20::RankedMdspanLike<NonStridedMdspan<double>, 2>);
static_assert(uni20::MutableRankedMdspanLike<NonStridedMdspan<double>, 2>);
static_assert(!uni20::StridedMdspanLike<NonStridedMdspan<double>>);
static_assert(uni20::HostWritableMdspec<NonStridedMdspan<double>>);
static_assert(uni20::HostReadableMdspec<NonStridedMdspan<double const>>);
static_assert(uni20::linalg::detail::cpu_gemm_mdspan_types_compatible<
              NonStridedMdspan<double>, double, NonStridedMdspan<double const>, NonStridedMdspan<double const>>());
static_assert(!uni20::MdspanLike<NonStridedMatrixView<double>>);
static_assert(uni20::ImmediateTensorView<NonStridedMatrixView<double>>);
static_assert(uni20::MutableImmediateTensorView<NonStridedMatrixView<double>>);
static_assert(uni20::ImmediateTensorView<ValueTransformMatrixView<double>>);
static_assert(uni20::HostReadableTensor<ValueTransformMatrixView<double>>);
static_assert(uni20::linalg::cpu::GemmCompatible<uni20::host_write_tensor_mdspan_t<uni20::DenseMatrix<double>>, double,
                                                 uni20::host_read_tensor_mdspan_t<ValueTransformMatrixView<double>>,
                                                 uni20::host_read_tensor_mdspan_t<uni20::DenseMatrix<double>>>);
static_assert(uni20::ImmediateTensorView<selector_customization_test::TensorAdapter>);
static_assert(uni20::MutableImmediateTensorView<selector_customization_test::TensorAdapter>);
} // namespace

template <>
struct uni20::linalg::backend_selector_override<uni20::linalg::gemm_op, selector_customization_test::StoragePolicy>
{
    static auto select(uni20::linalg::gemm_op const&)
    {
      return uni20::linalg::backend_list{selector_customization_test::Backend{}};
    }
};

template <>
inline constexpr std::string_view uni20::linalg::kernel_api_version_requirement<DecliningBackend, test_dispatch_op> =
    "test routine requires API 2, configured API 1";

TEST(LinalgGemmDispatchTest, MissingOrNonViableTypeGateIsHardNo)
{
  std::vector<double> storage(1);
  vector_mdspan<double> vector(storage.data(), 1);

  auto candidates =
      uni20::linalg::kernel_type_candidates(backend_list{TryKernelOnlyBackend{}, BlasBackend{}, CpuReferenceBackend{}},
                                            gemm_op{}, vector, 1.0, vector, vector, 0.0);
  static_assert(std::same_as<decltype(candidates), backend_list<>>);

  EXPECT_EQ(uni20::linalg::probe_dispatch_kernel(backend_list{TryKernelOnlyBackend{}}, gemm_op{}, vector, 1.0, vector,
                                                 vector, 0.0),
            KernelTypeAcceptance::no);
  EXPECT_EQ(uni20::linalg::probe_dispatch_kernel(backend_list{CpuReferenceBackend{}}, gemm_op{}, vector, 1.0, vector,
                                                 vector, 0.0),
            KernelTypeAcceptance::no);
  EXPECT_EQ(
      uni20::linalg::probe_dispatch_kernel(backend_list{BlasBackend{}}, gemm_op{}, vector, 1.0, vector, vector, 0.0),
      KernelTypeAcceptance::no);
}

TEST(LinalgGemmDispatchTest, NormalizedMdspansAreKernelDispatchOperands)
{
  std::vector<double> storage(4);
  left_mdspan<double> output(storage.data(), 2, 2);
  left_mdspan<double const> input(storage.data(), 2, 2);
  auto selector = backend_list{BlasBackend{}, CpuReferenceBackend{}};

  auto candidates = uni20::linalg::kernel_type_candidates(selector, gemm_op{}, output, 1.0, input, input, 0.0);
  static_assert(std::same_as<decltype(candidates), backend_list<BlasBackend, CpuReferenceBackend>>);
  EXPECT_EQ(uni20::linalg::probe_dispatch_kernel(selector, gemm_op{}, output, 1.0, input, input, 0.0),
            KernelTypeAcceptance::yes);
}

TEST(LinalgGemmDispatchTest, TypeCandidatesExposeEveryCompatibleGemmBackend)
{
  uni20::DenseMatrix<double> a(2, 2);
  uni20::DenseMatrix<double> b(2, 2);
  uni20::DenseMatrix<double> c(2, 2);
  fill_matrix(a, {1.0, 2.0, 3.0, 4.0});
  fill_matrix(b, {5.0, 6.0, 7.0, 8.0});

  auto selector =
      backend_list{TryKernelOnlyBackend{}, uni20::linalg::LapackBackend{}, BlasBackend{}, CpuReferenceBackend{}};
  auto candidates = normalized_gemm_candidates(selector, c, 1.0, a, b, 0.0);
  static_assert(std::same_as<decltype(candidates), backend_list<BlasBackend, CpuReferenceBackend>>);

  int tested_backends = 0;
  auto test_backend = [&](auto const& backend) {
    fill_matrix(c, {0.0, 0.0, 0.0, 0.0});
    EXPECT_TRUE(try_normalized_gemm(backend, c, 1.0, a, b, 0.0));
    EXPECT_DOUBLE_EQ((c[0, 0]), 19.0);
    EXPECT_DOUBLE_EQ((c[0, 1]), 22.0);
    EXPECT_DOUBLE_EQ((c[1, 0]), 43.0);
    EXPECT_DOUBLE_EQ((c[1, 1]), 50.0);
    ++tested_backends;
  };
  std::apply([&](auto const&... backend) { (test_backend(backend), ...); }, candidates.entries);
  EXPECT_EQ(tested_backends, 2);
}

TEST(GemmBackendConformanceTest, ScalarsAndCanonicalLayouts)
{
  HostGemmPlatform platform;
  uni20::test::gemm_conformance::check_all_scalar_and_layout_cases(platform);
}

TEST(GemmBackendConformanceTest, PaddedLeadingDimensions)
{
  HostGemmPlatform platform;
  uni20::test::gemm_conformance::check_all_padded_layout_cases(platform);
}

TEST(GemmBackendConformanceTest, ConjugatingInputs)
{
  HostGemmPlatform platform;
  uni20::test::gemm_conformance::check_all_conjugating_input_cases(platform);
}

TEST(LinalgGemmDispatchTest, TryAndCheckedDispatchDistinguishRuntimeDecline)
{
  int argument = 0;
  auto backends = backend_list{TryKernelOnlyBackend{}, DecliningBackend{}};

  EXPECT_FALSE(uni20::linalg::try_dispatch_kernel(backends, test_dispatch_op{}, argument));

  bool const previous_errors_abort = tracer::get_formatting_options().errors_abort();
  tracer::get_formatting_options().set_errors_abort(false);

  std::optional<uni20::linalg::KernelDispatchError> captured_error;
  try
  {
    uni20::linalg::dispatch_kernel(backends, test_dispatch_op{}, argument);
    ADD_FAILURE() << "dispatch_kernel should have raised KernelDispatchError";
  }
  catch (uni20::linalg::KernelDispatchError const& error)
  {
    captured_error = error;
  }
  catch (std::exception const& error)
  {
    ADD_FAILURE() << "dispatch_kernel raised the wrong exception type: " << error.what();
  }

  EXPECT_THROW(
      uni20::linalg::dynamic_dispatch_kernel(backend_list{TryKernelOnlyBackend{}}, test_dispatch_op{}, argument),
      uni20::linalg::KernelDispatchError);
  tracer::get_formatting_options().set_errors_abort(previous_errors_abort);

  ASSERT_TRUE(captured_error.has_value());
  EXPECT_EQ(captured_error->operation(), "test_dispatch");
  EXPECT_EQ(captured_error->failure(), uni20::linalg::KernelDispatchFailure::all_candidates_declined);
  ASSERT_EQ(captured_error->backend_attempts().size(), 2);
  EXPECT_EQ(captured_error->backend_attempts()[0].backend, "try_kernel_only");
  EXPECT_EQ(captured_error->backend_attempts()[0].type_acceptance, KernelTypeAcceptance::no);
  EXPECT_FALSE(captured_error->backend_attempts()[0].runtime_result.has_value());
  EXPECT_EQ(captured_error->backend_attempts()[1].backend, "declining");
  EXPECT_EQ(captured_error->backend_attempts()[1].type_acceptance, KernelTypeAcceptance::maybe);
  EXPECT_EQ(captured_error->backend_attempts()[1].runtime_result, KernelAttempt::unsupported_instance);
  ASSERT_TRUE(captured_error->source_location().has_value());
  EXPECT_GT(captured_error->source_location()->line(), 0);
#if UNI20_HAS_STACKTRACE
  EXPECT_TRUE(captured_error->stacktrace().has_value());
#endif

  auto const report = diagnostic_report(*captured_error);
  EXPECT_TRUE(report.title().empty());
  ASSERT_EQ(report.statuses().size(), 1);
  EXPECT_EQ(report.statuses()[0].first, uni20::presentation::semantic_glyph::failure);
  EXPECT_EQ(report.statuses()[0].second, "Kernel dispatch failed for 'test_dispatch'");
  ASSERT_EQ(report.tables().size(), 1);
  EXPECT_EQ(report.tables()[0].title(), "No available backend accepted this runtime instance");

  auto const diagnostic = tracer::format_diagnostic(*captured_error);
  auto const rendered_diagnostic =
      uni20::presentation::render_plain(diagnostic, tracer::get_formatting_options().presentation_policy());
  EXPECT_NE(rendered_diagnostic.find("unsupported runtime instance"), std::string::npos);
  EXPECT_NE(rendered_diagnostic.find("Source location:"), std::string::npos);
#if UNI20_HAS_STACKTRACE
  EXPECT_NE(rendered_diagnostic.find("Stacktrace:"), std::string::npos);
#endif
}

TEST(LinalgGemmDispatchTest, FailureReportDistinguishesProviderDeclines)
{
  int argument = 0;
  using namespace uni20::linalg;
  auto backends = backend_list{DecliningBackend{KernelAttempt::api_version_too_old},
                               DecliningBackend{KernelAttempt::failed_correctness_probe},
                               DecliningBackend{KernelAttempt::unsupported_layout},
                               DecliningBackend{KernelAttempt::incompatible_devices}};
  auto& options = tracer::get_formatting_options();
  bool const previous = options.errors_abort();
  options.set_errors_abort(false);
  std::optional<KernelDispatchError> captured;
  try
  {
    dispatch_kernel(backends, test_dispatch_op{}, argument);
  }
  catch (KernelDispatchError const& error)
  {
    captured = error;
  }
  options.set_errors_abort(previous);
  ASSERT_TRUE(captured);
  auto const& attempts = captured->backend_attempts();
  ASSERT_EQ(attempts.size(), 4U);
  EXPECT_EQ(attempts[0].api_version_requirement, "test routine requires API 2, configured API 1");
  for (std::size_t i = 1; i < attempts.size(); ++i)
    EXPECT_TRUE(attempts[i].api_version_requirement.empty());
  auto report = diagnostic_report(*captured);
  auto text = uni20::presentation::render_plain(report, options.presentation_policy());
  EXPECT_NE(text.find("provider API version too old"), std::string::npos);
  EXPECT_NE(text.find("test routine requires API 2, configured API 1"), std::string::npos);
  EXPECT_NE(text.find("provider routine failed correctness probe"), std::string::npos);
  EXPECT_NE(text.find("unsupported layout"), std::string::npos);
  EXPECT_NE(text.find("incompatible devices"), std::string::npos);
}

TEST(LinalgGemmDispatchDeathTest, CheckedDispatchRendersStructuredBackendReport)
{
  GTEST_FLAG_SET(death_test_style, "fast");
  int argument = 0;
  auto backends = backend_list{TryKernelOnlyBackend{}, DecliningBackend{}};

  tracer::get_formatting_options().set_errors_abort(true);
  EXPECT_DEATH(uni20::linalg::dispatch_kernel(backends, test_dispatch_op{}, argument),
               "Kernel dispatch failed for 'test_dispatch'");
}

TEST(LinalgGemmDispatchTest, DecliningBackendPreservesStableArgumentForFallback)
{
  int accepting_backend_observed_value = 0;
  MoveObservable argument(42);
  auto backends =
      backend_list{PreservingDecliningBackend{}, ObservingBackend{.observed_value = &accepting_backend_observed_value}};

  EXPECT_TRUE(uni20::linalg::try_dispatch_kernel(backends, test_dispatch_op{}, std::move(argument)));
  EXPECT_EQ(accepting_backend_observed_value, 42);
  EXPECT_EQ(argument.value, 42);
}

TEST(LinalgGemmDispatchDeathTest, BackendWithTotalTypeAcceptanceMustNotDecline)
{
  GTEST_FLAG_SET(death_test_style, "fast");
  int argument = 0;

  EXPECT_DEATH(uni20::linalg::try_dispatch_kernel(IncorrectTotalBackend{}, test_dispatch_op{}, argument),
               "kernel_attempt_succeeded");
}

TEST(LinalgGemmDispatchTest, ForcedBlasBackendRunsRepresentableTensorViews)
{
  uni20::DenseMatrix<double> a(2, 3);
  uni20::DenseMatrix<double> b(3, 2);
  uni20::DenseMatrix<double> c(2, 2);

  EXPECT_EQ(probe_normalized_gemm(backend_list{BlasBackend{}}, c, 1.0, a, b, 0.0), KernelTypeAcceptance::maybe);
  EXPECT_EQ(probe_normalized_gemm(backend_list{TryKernelOnlyBackend{}}, c, 1.0, a, b, 0.0), KernelTypeAcceptance::no);
  EXPECT_EQ(probe_normalized_gemm(backend_list{BlasBackend{}, CpuReferenceBackend{}}, c, 1.0, a, b, 0.0),
            KernelTypeAcceptance::yes);

  fill_matrix(a, {1.0, 2.0, 3.0, 4.0, 5.0, 6.0});
  fill_matrix(b, {7.0, 8.0, 9.0, 10.0, 11.0, 12.0});

  EXPECT_TRUE(try_normalized_gemm(BlasBackend{}, c, 1.0, a, b, 0.0));

  EXPECT_DOUBLE_EQ((c[0, 0]), 58.0);
  EXPECT_DOUBLE_EQ((c[0, 1]), 64.0);
  EXPECT_DOUBLE_EQ((c[1, 0]), 139.0);
  EXPECT_DOUBLE_EQ((c[1, 1]), 154.0);
}

template <class S> void check_general_stride_gemm()
{
  using namespace uni20;
  using mapping = layout_stride::mapping<extents_2d>;
  mapping am(extents_2d{3, 4}, std::array<index_type, 2>{11, 2});
  mapping bm(extents_2d{4, 2}, std::array<index_type, 2>{3, 14});
  mapping cm(extents_2d{3, 2}, std::array<index_type, 2>{7, 2});
  std::vector<S> av(am.required_span_size()), bv(bm.required_span_size()), cv(cm.required_span_size(), S(19));
  mdspan<S, extents_2d, layout_stride> a(av.data(), am), c(cv.data(), cm);
  mdspan<S const, extents_2d, layout_stride> b(bv.data(), bm);
  for (int i = 0; i < 3; ++i)
    for (int k = 0; k < 4; ++k)
    {
      a[i, k] = S(3 * i - k);
      if constexpr (is_complex_v<S>) a[i, k] += S(0, k + 1);
    }
  for (int k = 0; k < 4; ++k)
    for (int j = 0; j < 2; ++j)
      bv[bm(k, j)] = S(2 * k + j);
  auto lhs = uni20::conj(a);
  auto expected = cv;
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 2; ++j)
    {
      S value = -c[i, j];
      for (int k = 0; k < 4; ++k)
        value += S(2) * lhs[i, k] * b[k, j];
      expected[cm(i, j)] = value;
    }
  auto attempt = try_kernel(BlasBackend{}, uni20::linalg::gemm_op{}, c, S(2), lhs, b, S(-1));
#if UNI20_HAS_BLIS_GEMM
  EXPECT_EQ(attempt, KernelAttempt::success);
#else
  EXPECT_EQ(attempt, KernelAttempt::unsupported_layout);
  EXPECT_TRUE(std::ranges::all_of(cv, [](S x) { return x == S(19); }));
  EXPECT_EQ(try_kernel(CpuReferenceBackend{}, uni20::linalg::gemm_op{}, c, S(2), lhs, b, S(-1)),
            KernelAttempt::success);
#endif
  EXPECT_EQ(cv, expected);

  DenseMatrix<S> resized(1, 1);
  auto assigned = try_kernel(BlasBackend{}, uni20::linalg::assign_product_op{}, resized, S(2), lhs, b);
#if UNI20_HAS_BLIS_GEMM
  ASSERT_EQ(assigned, KernelAttempt::success);
  ASSERT_EQ(resized.rows(), 3);
  ASSERT_EQ(resized.cols(), 2);
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 2; ++j)
      EXPECT_EQ((resized[i, j]), expected[cm(i, j)] + S(19));
#else
  EXPECT_EQ(assigned, KernelAttempt::unsupported_layout);
  EXPECT_EQ(resized.rows(), 1);
  EXPECT_EQ(resized.cols(), 1);
#endif
}

TEST(LinalgGemmDispatchTest, GeneralStrideInputsAndOutputPreservePadding)
{
  check_general_stride_gemm<float>();
  check_general_stride_gemm<double>();
  check_general_stride_gemm<uni20::cfloat>();
  check_general_stride_gemm<uni20::cdouble>();
}

#if !UNI20_HAS_BLIS_GEMM
TEST(LinalgGemmDispatchTest, ForcedBlasBackendDeclinesUnsupportedStrideBeforeSideEffects)
{
  using strided_matrix = uni20::StridedTensor<double, 2>;
  strided_matrix a(strided_matrix::extents_type{2, 2}, std::array<uni20::index_type, 2>{2, 5});
  uni20::DenseMatrix<double> b(2, 2);
  uni20::DenseMatrix<double> c(2, 2);

  fill_matrix(a, {1.0, 2.0, 3.0, 4.0});
  fill_matrix(b, {5.0, 6.0, 7.0, 8.0});
  fill_matrix(c, {-7.0, -7.0, -7.0, -7.0});

  EXPECT_FALSE(try_normalized_gemm(BlasBackend{}, c, 1.0, a, b, 0.0));

  bool const previous_errors_abort = tracer::get_formatting_options().errors_abort();
  tracer::get_formatting_options().set_errors_abort(false);
  std::optional<uni20::linalg::KernelDispatchError> captured_error;
  try
  {
    dispatch_normalized_gemm(BlasBackend{}, c, 1.0, a, b, 0.0);
    ADD_FAILURE() << "direct BLAS dispatch should have declined the unsupported layout";
  }
  catch (uni20::linalg::KernelDispatchError const& error)
  {
    captured_error = error;
  }
  tracer::get_formatting_options().set_errors_abort(previous_errors_abort);

  ASSERT_TRUE(captured_error.has_value());
  ASSERT_EQ(captured_error->backend_attempts().size(), 1);
  EXPECT_EQ(captured_error->backend_attempts()[0].runtime_result, KernelAttempt::unsupported_layout);

  EXPECT_DOUBLE_EQ((c[0, 0]), -7.0);
  EXPECT_DOUBLE_EQ((c[0, 1]), -7.0);
  EXPECT_DOUBLE_EQ((c[1, 0]), -7.0);
  EXPECT_DOUBLE_EQ((c[1, 1]), -7.0);
}

#endif

TEST(LinalgGemmDispatchTest, BackendListHandlesGeneralStride)
{
  using strided_matrix = uni20::StridedTensor<double, 2>;
  strided_matrix a(strided_matrix::extents_type{2, 2}, std::array<uni20::index_type, 2>{2, 5});
  uni20::DenseMatrix<double> b(2, 2);
  uni20::DenseMatrix<double> c(2, 2);

  fill_matrix(a, {1.0, 2.0, 3.0, 4.0});
  fill_matrix(b, {5.0, 6.0, 7.0, 8.0});

  auto selector = backend_list{BlasBackend{}, CpuReferenceBackend{}};
  EXPECT_TRUE(try_normalized_gemm(selector, c, 1.0, a, b, 0.0));

  EXPECT_DOUBLE_EQ((c[0, 0]), 19.0);
  EXPECT_DOUBLE_EQ((c[0, 1]), 22.0);
  EXPECT_DOUBLE_EQ((c[1, 0]), 43.0);
  EXPECT_DOUBLE_EQ((c[1, 1]), 50.0);
}

TEST(LinalgGemmDispatchTest, BackendListFallsThroughForAccessorOnlyReadableInput)
{
  std::vector<double> a_storage(4);
  left_mdspan<double> a_raw(a_storage.data(), 2, 2);
  ValueTransformMatrixView<double> a(a_storage.data(), 2, 2);
  uni20::DenseMatrix<double> b(2, 2);
  uni20::DenseMatrix<double> c(2, 2);

  EXPECT_EQ(probe_normalized_gemm(backend_list{BlasBackend{}}, c, 1.0, a, b, 0.0), KernelTypeAcceptance::no);
  EXPECT_EQ(probe_normalized_gemm(backend_list{CpuReferenceBackend{}}, c, 1.0, a, b, 0.0), KernelTypeAcceptance::yes);

  fill_matrix(a_raw, {1.0, 2.0, 3.0, 4.0});
  fill_matrix(b, {1.0, 0.0, 0.0, 1.0});

  auto selector = backend_list{BlasBackend{}, CpuReferenceBackend{}};
  EXPECT_TRUE(try_normalized_gemm(selector, c, 1.0, a, b, 0.0));

  EXPECT_DOUBLE_EQ((c[0, 0]), 2.0);
  EXPECT_DOUBLE_EQ((c[0, 1]), 4.0);
  EXPECT_DOUBLE_EQ((c[1, 0]), 6.0);
  EXPECT_DOUBLE_EQ((c[1, 1]), 8.0);
}

TEST(LinalgGemmDispatchTest, CpuReferenceDoesNotReadOutputWhenBetaIsZero)
{
  uni20::DenseMatrix<double> a(1, 1);
  uni20::DenseMatrix<double> b(1, 1);
  uni20::DenseMatrix<double> c(1, 1);
  a[0, 0] = 3.0;
  b[0, 0] = 4.0;
  c[0, 0] = std::numeric_limits<double>::quiet_NaN();

  EXPECT_TRUE(try_normalized_gemm(CpuReferenceBackend{}, c, 1.0, a, b, 0.0));
  EXPECT_DOUBLE_EQ((c[0, 0]), 12.0);
}

TEST(LinalgGemmDispatchTest, CpuReferenceAppliesBetaForZeroInnerExtent)
{
  uni20::DenseMatrix<double> a(2, 0);
  uni20::DenseMatrix<double> b(0, 2);
  uni20::DenseMatrix<double> c(2, 2);

  fill_matrix(c, {1.0, 2.0, 3.0, 4.0});
  EXPECT_TRUE(try_normalized_gemm(CpuReferenceBackend{}, c, std::numeric_limits<double>::infinity(), a, b, 3.0));
  EXPECT_DOUBLE_EQ((c[0, 0]), 3.0);
  EXPECT_DOUBLE_EQ((c[0, 1]), 6.0);
  EXPECT_DOUBLE_EQ((c[1, 0]), 9.0);
  EXPECT_DOUBLE_EQ((c[1, 1]), 12.0);

  fill_matrix(c, {std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::quiet_NaN(),
                  std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::quiet_NaN()});
  EXPECT_TRUE(try_normalized_gemm(CpuReferenceBackend{}, c, std::numeric_limits<double>::infinity(), a, b, 0.0));
  EXPECT_DOUBLE_EQ((c[0, 0]), 0.0);
  EXPECT_DOUBLE_EQ((c[0, 1]), 0.0);
  EXPECT_DOUBLE_EQ((c[1, 0]), 0.0);
  EXPECT_DOUBLE_EQ((c[1, 1]), 0.0);
}

TEST(LinalgGemmDispatchTest, BlasDeclineFallsThroughForZeroInnerExtent)
{
  uni20::DenseMatrix<double> a(2, 0);
  uni20::DenseMatrix<double> b(0, 2);
  uni20::DenseMatrix<double> c(2, 2);
  fill_matrix(c, {1.0, 2.0, 3.0, 4.0});

  auto selector = backend_list{BlasBackend{}, CpuReferenceBackend{}};
  EXPECT_TRUE(try_normalized_gemm(selector, c, 1.0, a, b, 2.0));
  EXPECT_DOUBLE_EQ((c[0, 0]), 2.0);
  EXPECT_DOUBLE_EQ((c[0, 1]), 4.0);
  EXPECT_DOUBLE_EQ((c[1, 0]), 6.0);
  EXPECT_DOUBLE_EQ((c[1, 1]), 8.0);
}

TEST(LinalgGemmDispatchTest, CpuReferenceAcceptsNonStridedAddressableViews)
{
  std::vector<double> a_storage(4);
  std::vector<double> b_storage(4);
  std::vector<double> c_storage(4);

  NonStridedMatrixView<double> a(a_storage.data(), 2, 2);
  NonStridedMatrixView<double> b(b_storage.data(), 2, 2);
  NonStridedMatrixView<double> c(c_storage.data(), 2, 2);

  EXPECT_EQ(probe_normalized_gemm(backend_list{BlasBackend{}}, c, 1.0, a, b, 0.0), KernelTypeAcceptance::no);
  EXPECT_EQ(probe_normalized_gemm(backend_list{CpuReferenceBackend{}}, c, 1.0, a, b, 0.0), KernelTypeAcceptance::yes);

  fill_matrix(a, {1.0, 2.0, 3.0, 4.0});
  fill_matrix(b, {5.0, 6.0, 7.0, 8.0});

  auto selector = backend_list{BlasBackend{}, CpuReferenceBackend{}};
  EXPECT_TRUE(try_normalized_gemm(selector, c, 1.0, a, b, 0.0));

  EXPECT_DOUBLE_EQ((c[0, 0]), 19.0);
  EXPECT_DOUBLE_EQ((c[0, 1]), 22.0);
  EXPECT_DOUBLE_EQ((c[1, 0]), 43.0);
  EXPECT_DOUBLE_EQ((c[1, 1]), 50.0);
}

TEST(LinalgGemmDispatchTest, TensorOperandsUseStorageDefaultSelector)
{
  using tensor_type = uni20::Tensor<double, 2>;
  using tensor_extents = typename tensor_type::extents_type;

  tensor_type a(tensor_extents{2, 3});
  tensor_type b(tensor_extents{3, 2});
  tensor_type c(tensor_extents{2, 2});

  fill_matrix(a, {1.0, 2.0, 3.0, 4.0, 5.0, 6.0});
  fill_matrix(b, {7.0, 8.0, 9.0, 10.0, 11.0, 12.0});

  uni20::linalg::gemm(c, 1.0, a, b, 0.0);

  EXPECT_DOUBLE_EQ((c[0, 0]), 58.0);
  EXPECT_DOUBLE_EQ((c[0, 1]), 64.0);
  EXPECT_DOUBLE_EQ((c[1, 0]), 139.0);
  EXPECT_DOUBLE_EQ((c[1, 1]), 154.0);
}

TEST(LinalgGemmDispatchTest, TensorOperandsAcceptExplicitSelectorOverride)
{
  using tensor_type = uni20::Tensor<double, 2>;
  using tensor_extents = typename tensor_type::extents_type;

  tensor_type a(tensor_extents{2, 2});
  tensor_type b(tensor_extents{2, 2});
  tensor_type c(tensor_extents{2, 2});

  fill_matrix(a, {1.0, 2.0, 3.0, 4.0});
  fill_matrix(b, {5.0, 6.0, 7.0, 8.0});

  uni20::linalg::gemm(CpuReferenceBackend{}, c, 1.0, a, b, 0.0);

  EXPECT_DOUBLE_EQ((c[0, 0]), 19.0);
  EXPECT_DOUBLE_EQ((c[0, 1]), 22.0);
  EXPECT_DOUBLE_EQ((c[1, 0]), 43.0);
  EXPECT_DOUBLE_EQ((c[1, 1]), 50.0);
}

TEST(LinalgGemmDispatchTest, CpuReferenceAcquiresHostTensorAccess)
{
  using host_gemm_test::AccessCounts;
  using host_gemm_test::DeferredMatrix;
  using tensor_type = DeferredMatrix::tensor_type;

  tensor_type a(2, 2);
  tensor_type b(2, 2);
  tensor_type c(2, 2);
  AccessCounts a_access;
  AccessCounts b_access;
  AccessCounts c_access;
  DeferredMatrix deferred_a(a, a_access);
  DeferredMatrix deferred_b(b, b_access);
  DeferredMatrix deferred_c(c, c_access);

  fill_matrix(a, {1.0, 2.0, 3.0, 4.0});
  fill_matrix(b, {5.0, 6.0, 7.0, 8.0});

  uni20::linalg::gemm(CpuReferenceBackend{}, deferred_c, 1.0, deferred_a, deferred_b, 0.0);

  EXPECT_EQ(a_access.reads, 1);
  EXPECT_EQ(a_access.writes, 0);
  EXPECT_EQ(b_access.reads, 1);
  EXPECT_EQ(b_access.writes, 0);
  EXPECT_EQ(c_access.reads, 0);
  EXPECT_EQ(c_access.writes, 1);
  EXPECT_DOUBLE_EQ((c[0, 0]), 19.0);
  EXPECT_DOUBLE_EQ((c[0, 1]), 22.0);
  EXPECT_DOUBLE_EQ((c[1, 0]), 43.0);
  EXPECT_DOUBLE_EQ((c[1, 1]), 50.0);
}

TEST(LinalgGemmDispatchTest, BlasAssignProductDeclineDoesNotAcquireInputAccess)
{
  using host_gemm_test::AccessCounts;
  using host_gemm_test::DeferredMatrix;
  using tensor_type = DeferredMatrix::tensor_type;

  tensor_type lhs(2, 0);
  tensor_type rhs(0, 2);
  tensor_type output(1, 1);
  AccessCounts lhs_access;
  AccessCounts rhs_access;
  DeferredMatrix deferred_lhs(lhs, lhs_access);
  DeferredMatrix deferred_rhs(rhs, rhs_access);
  auto lhs_descriptor = uni20::mdspec_of(std::as_const(deferred_lhs));
  auto rhs_descriptor = uni20::mdspec_of(std::as_const(deferred_rhs));

  EXPECT_EQ(uni20::linalg::try_kernel(BlasBackend{}, uni20::linalg::assign_product_op{}, output, 1.0, lhs_descriptor,
                                      rhs_descriptor),
            KernelAttempt::unsupported_instance);
  EXPECT_EQ(lhs_access.reads, 0);
  EXPECT_EQ(rhs_access.reads, 0);
}

TEST(LinalgGemmDispatchTest, BlasAssignProductAcquiresInputsOnceAfterSuccessfulProbe)
{
  using host_gemm_test::AccessCounts;
  using host_gemm_test::DeferredMatrix;
  using tensor_type = DeferredMatrix::tensor_type;

  tensor_type lhs(2, 2);
  tensor_type rhs(2, 2);
  tensor_type output(1, 1);
  AccessCounts lhs_access;
  AccessCounts rhs_access;
  DeferredMatrix deferred_lhs(lhs, lhs_access);
  DeferredMatrix deferred_rhs(rhs, rhs_access);
  fill_matrix(lhs, {1.0, 2.0, 3.0, 4.0});
  fill_matrix(rhs, {5.0, 6.0, 7.0, 8.0});
  auto lhs_descriptor = uni20::mdspec_of(std::as_const(deferred_lhs));
  auto rhs_descriptor = uni20::mdspec_of(std::as_const(deferred_rhs));

  EXPECT_EQ(uni20::linalg::try_kernel(BlasBackend{}, uni20::linalg::assign_product_op{}, output, 1.0, lhs_descriptor,
                                      rhs_descriptor),
            KernelAttempt::success);
  EXPECT_EQ(lhs_access.reads, 1);
  EXPECT_EQ(rhs_access.reads, 1);
  EXPECT_EQ(output.rows(), 2);
  EXPECT_EQ(output.cols(), 2);
  EXPECT_DOUBLE_EQ((output[0, 0]), 19.0);
  EXPECT_DOUBLE_EQ((output[0, 1]), 22.0);
  EXPECT_DOUBLE_EQ((output[1, 0]), 43.0);
  EXPECT_DOUBLE_EQ((output[1, 1]), 50.0);
}

TEST(LinalgGemmDispatchTest, TensorOperandsUseGlobalStoragePolicyOverride)
{
  using selector_customization_test::Backend;
  using selector_customization_test::TensorAdapter;

  std::vector<double> a_storage(4);
  std::vector<double> b_storage(4);
  std::vector<double> c_storage(4);
  TensorAdapter a{left_mdspan<double>(a_storage.data(), 2, 2)};
  TensorAdapter b{left_mdspan<double>(b_storage.data(), 2, 2)};
  TensorAdapter c{left_mdspan<double>(c_storage.data(), 2, 2)};
  selector_customization_test::backend_was_called = false;

  fill_matrix(a.span, {1.0, 2.0, 3.0, 4.0});
  fill_matrix(b.span, {5.0, 6.0, 7.0, 8.0});

  uni20::linalg::gemm(c, 1.0, a, b, 0.0);

  EXPECT_TRUE(selector_customization_test::backend_was_called);
  EXPECT_DOUBLE_EQ((c.span[0, 0]), 19.0);
  EXPECT_DOUBLE_EQ((c.span[0, 1]), 22.0);
  EXPECT_DOUBLE_EQ((c.span[1, 0]), 43.0);
  EXPECT_DOUBLE_EQ((c.span[1, 1]), 50.0);
}

// The contracted axis belongs to the inputs. A narrow output index type must not bound it (#170).
TEST(LinalgGemmDispatchTest, CpuReferenceContractsBeyondTheOutputIndexRange)
{
  using narrow_output = uni20::BasicTensor<double, uni20::dextents<std::int16_t, 2>>;
  using lhs_type = uni20::Tensor<double, 2, uni20::HostStorage, uni20::ColumnMajor>;
  using rhs_type = uni20::Tensor<double, 2, uni20::HostStorage, uni20::RowMajor>;
  for (uni20::index_type const inner : {uni20::index_type{32767}, uni20::index_type{32768}})
  {
    lhs_type lhs(lhs_type::extents_type{1, inner});
    rhs_type rhs(rhs_type::extents_type{inner, 1});
    for (uni20::index_type k = 0; k < inner; ++k)
    {
      lhs[0, k] = 1.0;
      rhs[k, 0] = 1.0;
    }
    narrow_output output(narrow_output::extents_type{1, 1});

    uni20::linalg::gemm(uni20::linalg::CpuReferenceBackend{}, output, 1.0, lhs, rhs, 0.0);
    EXPECT_DOUBLE_EQ((output[0, 0]), static_cast<double>(inner)) << "contracted extent " << inner;
  }
}

TEST(LayoutRepairGemm, MixedOperandsRoundBeforeMultiplicationAndShareTheOutputTypeBudget)
{
  using namespace uni20;
  using namespace uni20::linalg;
  using Repair = LayoutRepair<BlasBackend>;
  constexpr index_type n = 8;
  DenseMatrix<double> a(n, n), b(n, n);
  DenseMatrix<float> out(n, n);
  // The full double dot product would leave a residual of 2^-25.
  a[0, 0] = 1. + 0x1p-25;
  a[0, 1] = -1.;
  b[0, 0] = b[1, 0] = 1.;
  a[1, 1] = 2.;
  out[0, 0] = 7.f;
  auto cs = out.mdspan();
  auto as = std::as_const(a).mdspan();
  auto bs = std::as_const(b).mdspan();
  constexpr std::size_t bytes = n * n * sizeof(float);
  std::vector<KernelOperandTransfer> transfers;
  EXPECT_EQ(try_kernel_with_transfers(Repair{.scratch_limit_bytes = 2 * bytes - 1}, gemm_op{}, &transfers, cs, 1.f, as,
                                      bs, 0.f),
            KernelAttempt::scratch_limit_exceeded);
  EXPECT_TRUE(transfers.empty());
  EXPECT_EQ((out[0, 0]), 7.f);
  ASSERT_EQ(
      try_kernel_with_transfers(Repair{.scratch_limit_bytes = 2 * bytes}, gemm_op{}, &transfers, cs, 1.f, as, bs, 0.f),
      KernelAttempt::success);
  ASSERT_EQ(transfers.size(), 2u);
  EXPECT_EQ(transfers[0].operand, "A");
  EXPECT_EQ(transfers[1].operand, "B");
  for (auto const& t : transfers)
  {
    EXPECT_EQ(t.bytes, bytes);
    EXPECT_TRUE(t.gathered);
    EXPECT_FALSE(t.scattered);
  }
  EXPECT_EQ((out[0, 0]), 0.f);
  EXPECT_EQ((out[1, 0]), 2.f);
  add_product(Repair{}, out, a, b, 3);
  EXPECT_EQ((out[1, 0]), 8.f);

  dispatch_diagnostics::event event;
  dispatch_diagnostics::scoped_sink sink([&](auto const& e) { event = e; });
  out[0, 0] = numeric_limits<float>::quiet_NaN();
  gemm(out, 1, a, b, 0);
  EXPECT_EQ((out[0, 0]), 0.f);
#if UNI20_ENABLE_DISPATCH_DIAGNOSTICS
  EXPECT_EQ(event.selected_backend(), "layout_repair_blas");
#endif
  a[0, 0] = numeric_limits<double>::quiet_NaN();
  gemm(out, 0, a, b, 3);
  EXPECT_EQ((out[0, 0]), 0.f);
  EXPECT_EQ((out[1, 0]), 6.f);
}

TEST(LayoutRepairGemm, MarkedInputUsesWiderScratchAndDirectContraction)
{
  using namespace uni20;
  using namespace uni20::linalg;
  using Repair = LayoutRepair<BlasBackend>;
  constexpr index_type n = 8;
  DenseMatrix<double> a(n, n), out(n, n);
  DenseMatrix<float> b(n, n);
  a[2, 1] = 1. + 0x1p-25;
  b[1, 3] = 2.f;
  auto cs = out.mdspan();
  auto as = std::as_const(a).mdspan();
  auto bs = std::as_const(b).mdspan();
  constexpr std::size_t bytes = n * n * sizeof(double);
  EXPECT_EQ(try_kernel(Repair{.scratch_limit_bytes = bytes - 1}, gemm_op{}, cs, 1., as, bs, 0.),
            KernelAttempt::scratch_limit_exceeded);
  constexpr std::array<std::pair<std::size_t, std::size_t>, 1> axes{{{1, 0}}};
  auto const repair = Repair{.scratch_limit_bytes = bytes};
  contract(DirectGemmContractionBackend{repair}, out, 1, a, assume_exact(b), axes, 0);
  EXPECT_EQ((out[2, 3]), 2. + 0x1p-24);
  a[3, 0] = 5.;
  gemm(repair, out, 2, assume_exact(b), a, 1);
  EXPECT_EQ((out[1, 0]), 20.);
  EXPECT_EQ((out[2, 3]), 2. + 0x1p-24);
}

TEST(LayoutRepairGemm, ConversionReadsConjugatedValuesOnce)
{
  using namespace uni20;
  using namespace uni20::linalg;
  DenseMatrix<cdouble> a(8, 8);
  DenseMatrix<cfloat> b(8, 8), out(8, 8);
  a[0, 2] = cdouble(2., 3.);
  b[2, 1] = cfloat(1.f, 2.f);
  gemm(LayoutRepair<BlasBackend>{}, out, 1, uni20::conj(a), b, 0);
  EXPECT_EQ((out[0, 1]), cfloat(8.f, 1.f));
}

TEST(LayoutRepairGemm, SmallMixedProductsKeepTheReferencePath)
{
  using namespace uni20;
  using namespace uni20::linalg;
  DenseMatrix<double> a(4, 4), b(4, 4);
  DenseMatrix<float> out(4, 4);
  a[0, 1] = 2.;
  b[1, 2] = -3.;
  auto cs = out.mdspan();
  auto as = std::as_const(a).mdspan();
  auto bs = std::as_const(b).mdspan();
  EXPECT_EQ(try_kernel(LayoutRepair<BlasBackend>{}, gemm_op{}, cs, 1.f, as, bs, 0.f),
            KernelAttempt::unsupported_instance);
  gemm(out, 1, a, b, 0);
  EXPECT_EQ((out[0, 2]), -6.f);
}

TEST(LayoutRepairGemm, GeneratedIdentityFallsBackToCpuReference)
{
  using namespace uni20;
  using namespace uni20::linalg;
  DenseMatrix<double> input(2, 2), output(2, 2);
  input[0, 1] = 2.;
  input[1, 0] = -3.;
  dispatch_diagnostics::event event;
  dispatch_diagnostics::scoped_sink sink([&](auto const& e) { event = e; });
  gemm(output, 1., eye<double>(2, 2), input, 0.);
#if UNI20_ENABLE_DISPATCH_DIAGNOSTICS
  EXPECT_EQ(event.selected_backend(), "cpu_reference");
#endif
  EXPECT_TRUE(std::ranges::equal(output.storage(), input.storage()));
}

TEST(LayoutRepairGemm, RecordsOutputTransfersWhenBetaAliasesOutput)
{
  using namespace uni20;
  using namespace uni20::linalg;
  constexpr index_type n = 8;
  DenseMatrix<double> a(n, n), b(n, n);
  StridedTensor<double, 2> c(extents_2d{n, n}, {2, 17});
  std::ranges::fill(a.storage(), 1.);
  std::ranges::fill(b.storage(), -0.125);
  auto as = mdspec_of(std::as_const(a));
  auto bs = mdspec_of(std::as_const(b));
  auto cs = mdspec_of(c);
  dispatch_diagnostics::event event;
  dispatch_diagnostics::scoped_sink sink([&](auto const& e) { event = e; });
  for (double initial : {0., 1.})
  {
    SCOPED_TRACE(initial);
    c[0, 0] = initial;
    dispatch_kernel(LayoutRepair<BlasBackend>{}, gemm_op{}, cs, 1., as, bs, c[0, 0]);
    ASSERT_EQ((c[0, 0]), initial - 1.);
#if UNI20_ENABLE_DISPATCH_DIAGNOSTICS
    ASSERT_EQ(event.selected_backend(), "layout_repair_blas");
    auto const& transfers = event.backend_attempts.front().operand_transfers;
    ASSERT_EQ(transfers.size(), 1u);
    EXPECT_EQ(transfers.front().operand, "C");
    EXPECT_EQ(transfers.front().gathered, initial != 0.);
    EXPECT_TRUE(transfers.front().scattered);
#endif
  }
}

TEST(LayoutRepairGemm, CopiesOnlySelectedOperandsAndPreservesPadding)
{
  using namespace uni20;
  using namespace uni20::linalg;
  constexpr index_type n = 12;
  constexpr double canary = -1234;
  for (unsigned mask = 0; mask != 8; ++mask)
    for (double beta : {0., -1.})
    {
      SCOPED_TRACE(::testing::Message() << "mask " << mask << " beta " << beta);
      auto matrix = [&](unsigned bit) {
        index_type stride = (mask & bit) ? 2 : 1;
        StridedTensor<double, 2> value(extents_2d{n, n}, {stride, stride * n + 1});
        std::ranges::fill(value.storage(), canary);
        return value;
      };
      auto a = matrix(1), b = matrix(2), c = matrix(4);
      auto expected = c;
      for (index_type j = 0; j < n; ++j)
        for (index_type i = 0; i < n; ++i)
        {
          a[i, j] = i - 2 * j;
          b[i, j] = 3 * i + j;
          c[i, j] = beta ? i + j : std::numeric_limits<double>::quiet_NaN();
          expected[i, j] = beta * (i + j);
        }
      for (index_type j = 0; j < n; ++j)
        for (index_type i = 0; i < n; ++i)
          for (index_type k = 0; k < n; ++k)
            expected[i, j] += 2 * a[i, k] * b[k, j];
      dispatch_diagnostics::event event;
      dispatch_diagnostics::scoped_sink sink([&](auto const& e) { event = e; });
      // Exercise the repair directly even on BLIS builds, whose native strided GEMM has priority.
      if (mask)
        gemm(LayoutRepair<BlasBackend>{}, c, 2., a, b, beta);
      else
        gemm(c, 2., a, b, beta);
      EXPECT_TRUE(std::ranges::equal(c.storage(), expected.storage()));
#if UNI20_ENABLE_DISPATCH_DIAGNOSTICS
      ASSERT_EQ(event.selected_backend(), mask ? "layout_repair_blas" : "blas");
      std::size_t count = 0;
      for (auto const& attempt : event.backend_attempts)
      {
        if (!mask && attempt.backend == "layout_repair_blas")
        {
          EXPECT_FALSE(attempt.runtime_result);
        }
        for (auto const& transfer : attempt.operand_transfers)
        {
          unsigned bit = transfer.operand == "A" ? 1 : transfer.operand == "B" ? 2 : 4;
          EXPECT_TRUE(mask & bit);
          EXPECT_EQ(transfer.bytes, n * n * sizeof(double));
          EXPECT_EQ(transfer.gathered, bit != 4 || beta != 0);
          EXPECT_EQ(transfer.scattered, bit == 4);
          count |= bit;
        }
      }
      EXPECT_EQ(count, mask);
#endif
    }
}

#if UNI20_ENABLE_DISPATCH_DIAGNOSTICS
TEST(LayoutRepairGemm, DefaultOrderAndMeasuredFloor)
{
  using namespace uni20;
  using namespace uni20::linalg;
  for (index_type n : {7, 8, 11, 12})
  {
    StridedTensor<double, 2> a(extents_2d{n, n}, {2, 2 * n});
    DenseMatrix<double> b(n, n), c(n, n);
    dispatch_diagnostics::event event;
    dispatch_diagnostics::scoped_sink sink([&](auto const& e) { event = e; });
    gemm(c, 1., a, b, 0.);
    EXPECT_EQ(event.selected_backend(), UNI20_HAS_BLIS_GEMM ? "blas" : n < 8 ? "cpu_reference" : "layout_repair_blas");
    auto output = a;
    gemm(output, 1., a, a, 1.);
    EXPECT_EQ(event.selected_backend(), UNI20_HAS_BLIS_GEMM ? "blas" : n < 12 ? "cpu_reference" : "layout_repair_blas");
  }
}
#endif

TEST(LayoutRepairGemm, RefusedScratchDoesNotAcquireOrModifyOperands)
{
  using namespace uni20;
  using namespace uni20::linalg;
  constexpr index_type n = 12;
  DenseMatrix<double> a(n, n), c(n, n);
  host_gemm_test::AccessCounts counts;
  host_gemm_test::DeferredMatrix output(c, counts);
  StridedTensor<double, 2> b(extents_2d{n, n}, {2, 2 * n});
  auto cs = output.mdspec();
  auto as = std::as_const(a).mdspan();
  auto bs = std::as_const(b).mdspan();
  EXPECT_EQ(try_kernel(LayoutRepair<BlasBackend>{.scratch_limit_bytes = n * n * sizeof(double) - 1}, gemm_op{}, cs, 1.,
                       as, bs, 0.),
            KernelAttempt::scratch_limit_exceeded);
  EXPECT_EQ(counts.writes, 0);
  EXPECT_EQ(try_kernel(LayoutRepair<BlasBackend>{}, gemm_op{}, cs, 0., as, bs, 0.),
            KernelAttempt::unsupported_instance);
  EXPECT_EQ(counts.writes, 0);
}

TEST(LayoutRepairGemm, CompactInputsUseTheFinalTransformOfEachOperand)
{
  using namespace uni20;
  using namespace uni20::linalg;
  using S = uni20::complex<double>;
  constexpr index_type m = 8, k = 9, n = 10;
  DenseMatrix<S> a(m, k), b(k, n), column(m, n);
  DenseMatrix<S, layout_right> row(m, n), row_b(k, n);
  for (index_type i = 0; i < m; ++i)
    for (index_type j = 0; j < k; ++j)
      a[i, j] = S(i + 1, j - 2);
  for (index_type i = 0; i < k; ++i)
    for (index_type j = 0; j < n; ++j)
      row_b[i, j] = b[i, j] = S(j - 1, i + 2);

  auto check = [&](auto& c, auto const& lhs, auto const& rhs, std::string_view staged) {
    for (S beta : {S{}, S{-1, 2}})
    {
      SCOPED_TRACE(::testing::Message() << "staged " << staged << " beta " << beta);
      std::ranges::fill(c.storage(), beta == S{} ? S{numeric_limits<double>::quiet_NaN()} : S{1, 2});
      auto expected = c;
      gemm(CpuReferenceBackend{}, expected, S{2, 1}, lhs, rhs, beta);
      dispatch_diagnostics::event event;
      dispatch_diagnostics::scoped_sink sink([&](auto const& e) { event = e; });
      if (staged.empty())
        gemm(c, S{2, 1}, lhs, rhs, beta);
      else
        gemm(LayoutRepair<BlasBackend>{.use_native_conjugation = false}, c, S{2, 1}, lhs, rhs, beta);
      EXPECT_TRUE(std::ranges::equal(c.storage(), expected.storage()));
#if UNI20_ENABLE_DISPATCH_DIAGNOSTICS
      ASSERT_EQ(event.selected_backend(), staged.empty() ? "blas" : "layout_repair_blas");
      if (staged.empty()) continue;
      auto const& transfers = event.backend_attempts.front().operand_transfers;
      ASSERT_EQ(transfers.size(), staged.size());
      for (std::size_t i = 0; i < staged.size(); ++i)
      {
        EXPECT_EQ(transfers[i].operand, staged.substr(i, 1));
        EXPECT_EQ(transfers[i].bytes, (staged[i] == 'A' ? m * k : k * n) * sizeof(S));
        EXPECT_TRUE(transfers[i].gathered);
        EXPECT_FALSE(transfers[i].scattered);
      }
#endif
    }
  };
  check(column, conj(a), b, "A");
  check(column, a, conj(b), "B");
  check(column, conj(a), conj(b), "AB");
  check(column, conj(a), conj(row_b), "A");
  check(row, conj(a), conj(row_b), "B");
  check(row, conj(a), conj(b), "");
}

TEST(LayoutRepairGemm, ChargesBothStrideAndConjugationBeforeCopy)
{
  using namespace uni20;
  using namespace uni20::linalg;
  using S = uni20::complex<double>;
  constexpr index_type n = 12;
  StridedTensor<S, 2> a(extents_2d{n, n}, {2, 2 * n});
  DenseMatrix<S> b(n, n), c(n, n);
  for (index_type i = 0; i < n; ++i)
  {
    a[i, i] = S(2, 3);
    b[i, i] = S(1, -1);
    c[i, i] = S(7, 0);
  }
  auto ca = uni20::conj(a.mdspan());
  auto cb = uni20::conj(b.mdspan());
  auto cs = c.mdspan();
  auto bs = std::as_const(b).mdspan();
  constexpr std::size_t bytes = n * n * sizeof(S);
  using Repair = LayoutRepair<BlasBackend>;
  EXPECT_EQ(try_kernel(Repair{.scratch_limit_bytes = 2 * bytes - 1, .use_native_conjugation = false}, gemm_op{}, cs,
                       S(1), ca, cb, S(0)),
            KernelAttempt::scratch_limit_exceeded);
  EXPECT_EQ((c[0, 0]), S(7, 0));
  ASSERT_EQ(try_kernel(Repair{.scratch_limit_bytes = 2 * bytes, .use_native_conjugation = false}, gemm_op{}, cs, S(1),
                       ca, cb, S(0)),
            KernelAttempt::success);
  EXPECT_EQ((c[0, 0]), S(5, -1));
  // With native R, only the strided input needs scratch.
  auto const attempt = try_kernel(Repair{.scratch_limit_bytes = bytes}, gemm_op{}, cs, S(1), ca, cb, S(1));
  EXPECT_EQ(attempt, UNI20_HAS_ZGEMM_CONJ_NO_TRANS ? KernelAttempt::success : KernelAttempt::scratch_limit_exceeded);
  EXPECT_EQ((c[0, 0]), UNI20_HAS_ZGEMM_CONJ_NO_TRANS ? S(10, -2) : S(5, -1));
  // The staged A gathers its logical conjugate once. B stays direct.
  ASSERT_EQ(try_kernel(Repair{.scratch_limit_bytes = bytes}, gemm_op{}, cs, S(1), ca, bs, S(0)),
            KernelAttempt::success);
  EXPECT_EQ((c[0, 0]), S(-1, -5));
}
