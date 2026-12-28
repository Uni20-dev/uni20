#include <uni20/core/types.hpp>
#include <uni20/linalg/ops/contract.hpp>
#include <uni20/tensor/conjugate.hpp>
#include <uni20/tensor/mdspec_tensor_view.hpp>
#include <uni20/tensor/tensor.hpp>

#include <gtest/gtest.h>

#include "deferred_host_tensor.hpp"
#include "hotrg_middle_contraction_case.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <numeric>
#include <optional>
#include <string_view>
#include <utility>
#include <vector>

namespace
{

using uni20::linalg::BlasBackend;
using uni20::linalg::CpuReferenceBackend;
using direct_blas_backend = uni20::linalg::DirectGemmContractionBackend<BlasBackend>;
using looped_blas_backend = uni20::linalg::LoopedGemmContractionBackend<BlasBackend>;
using host_backends = uni20::linalg::backend_list<direct_blas_backend, looped_blas_backend, CpuReferenceBackend>;

struct ShiftedScalarLayout
{
    template <class Extents> struct mapping : uni20::layout_right::mapping<Extents>
    {
        using layout_type = ShiftedScalarLayout;
        constexpr int operator()() const noexcept { return 1; }
        constexpr int required_span_size() const noexcept { return 2; }
        static constexpr bool is_always_exhaustive() noexcept { return false; }
        static constexpr bool is_exhaustive() noexcept { return false; }
    };
};

TEST(BlasTensorContractionTest, ShiftedScalarUsesItsMappedElement)
{
  using shape = uni20::extents<int>;
  using span = uni20::mdspan<double const, shape, ShiftedScalarLayout>;
  double data[]{-1.0, 9.0};
  span shifted{data, span::mapping_type{}};
  uni20::MdspecTensorView<span, span, uni20::HostStorage> lhs{shifted, shifted};
  uni20::ScalarTensor<double> rhs;
  uni20::ScalarTensor<double> out;
  rhs[] = 2.0;
  std::array<std::pair<std::size_t, std::size_t>, 0> axes{};
  uni20::linalg::contract(out, 1.0, lhs, rhs, axes, 0.0);
  EXPECT_DOUBLE_EQ(out[], 18.0);
}

struct OffsetPolicyWithoutAccess
{
    using element_type = double const;
    using data_handle_type = element_type*;

    explicit OffsetPolicyWithoutAccess(uni20::default_accessor<element_type> const&) {}
};

struct ReadAccessor : uni20::default_accessor<double const>
{
    using offset_policy = OffsetPolicyWithoutAccess;
};

struct MappingOffset
{
    int value;

    MappingOffset(int value_) : value(value_) {}
    MappingOffset(std::ptrdiff_t) = delete;
};

struct ReadAccessorWithIntOffset : uni20::default_accessor<double const>
{
    using offset_type = MappingOffset;

    reference access(data_handle_type data, offset_type offset) const { return data[offset.value]; }
    data_handle_type offset(data_handle_type data, offset_type offset) const { return data + offset.value; }
};

[[maybe_unused, nodiscard]] auto selected_backend(std::vector<uni20::linalg::dispatch_diagnostics::event> const& events,
                                    std::string_view operation) -> std::optional<std::string_view>
{
  for (auto const& event : events)
  {
    if (event.operation == operation && event.selected_backend()) return *event.selected_backend();
  }
  return std::nullopt;
}

[[maybe_unused, nodiscard]] auto operation_count(std::vector<uni20::linalg::dispatch_diagnostics::event> const& events,
                                   std::string_view operation) -> std::size_t
{
  return static_cast<std::size_t>(
      std::ranges::count(events, operation, &uni20::linalg::dispatch_diagnostics::event::operation));
}

TEST(BlasTensorContractionTest, DirectProjectionUsesTheStandaloneGemmRepairPolicy)
{
  using namespace uni20;
  namespace la = uni20::linalg;
  using S = uni20::complex<double>;
  std::array<std::pair<std::size_t, std::size_t>, 1> const axes{{{1, 0}}};
  for (index_type n : {7, 8})
  {
    SCOPED_TRACE(n);
    auto check = [&]<class T>(auto const& a, auto const& b, DenseMatrix<T>& c,
                              [[maybe_unused]] std::string_view backend) {
      auto expected = c;
      la::gemm(CpuReferenceBackend{}, expected, T{1}, a, b, T{});
      std::vector<la::dispatch_diagnostics::event> events;
      la::dispatch_diagnostics::scoped_sink sink([&](auto const& e) { events.push_back(e); });
      la::gemm(c, T{1}, a, b, T{});
      EXPECT_TRUE(std::ranges::equal(c.storage(), expected.storage()));
#if UNI20_ENABLE_DISPATCH_DIAGNOSTICS
      EXPECT_EQ(selected_backend(events, "gemm"), backend);
#endif
      events.clear();
      std::ranges::fill(c.storage(), T{7});
      la::contract(c, T{1}, a, b, axes, T{});
      EXPECT_TRUE(std::ranges::equal(c.storage(), expected.storage()));
#if UNI20_ENABLE_DISPATCH_DIAGNOSTICS
      EXPECT_EQ(selected_backend(events, "contract"), "direct_gemm_contraction");
      EXPECT_EQ(selected_backend(events, "gemm"), backend);
#endif
    };
    auto const fallback = n < 8 ? "cpu_reference" : "layout_repair_blas";
    DenseMatrix<S> a(n, n), b(n, n), c(n, n);
    std::ranges::fill(a.storage(), S{2, 3});
    std::ranges::fill(b.storage(), S{1, -1});
    check(conj(a), b, c, UNI20_HAS_ZGEMM_CONJ_NO_TRANS ? "blas" : fallback);
    DenseMatrix<double> x(n, n), y(n, n);
    StridedTensor<double, 2> strided(dextents<index_type, 2>{n, n}, {2, 2 * n});
    std::ranges::fill(strided.storage(), 2.);
    std::ranges::fill(x.storage(), 1.);
    check(strided, x, y, UNI20_HAS_BLIS_GEMM ? "blas" : fallback);
    check(conj(x), x, y, "blas");
  }
}

template <class BackendSelector, class OutputTensor, class LhsTensor, class RhsTensor, std::size_t ContractedRank>
[[nodiscard]] bool
try_normalized_contract(BackendSelector&& selector, OutputTensor& output, uni20::tensor_element_t<OutputTensor> alpha,
                        LhsTensor const& lhs, RhsTensor const& rhs,
                        std::array<std::pair<std::size_t, std::size_t>, ContractedRank> const& requested_axes,
                        uni20::tensor_element_t<OutputTensor> beta)
{
  constexpr std::size_t lhs_rank = uni20::tensor_mdspec_t<LhsTensor>::rank();
  constexpr std::size_t rhs_rank = uni20::tensor_mdspec_t<RhsTensor>::rank();
  auto operation = uni20::linalg::contract_op<lhs_rank, rhs_rank, ContractedRank>{
      .axes = uni20::linalg::make_contraction_axes<lhs_rank, rhs_rank>(requested_axes)};
  auto output_descriptor = uni20::mdspec_of(output);
  auto lhs_descriptor = uni20::mdspec_of(lhs);
  auto rhs_descriptor = uni20::mdspec_of(rhs);
  return uni20::linalg::try_dispatch_kernel(std::forward<BackendSelector>(selector), std::move(operation),
                                            output_descriptor, alpha, lhs_descriptor, rhs_descriptor, beta);
}

} // namespace

template <> inline constexpr bool uni20::enable_accessor_in_domain<ReadAccessor, uni20::host_access_domain> = true;
template <>
inline constexpr bool uni20::enable_accessor_in_domain<ReadAccessorWithIntOffset, uni20::host_access_domain> = true;

TEST(BlasTensorContractionTest, DefaultSelectorUsesDirectBackendAndOneBlasGemm)
{
  namespace diagnostics = uni20::linalg::dispatch_diagnostics;
  std::vector<diagnostics::event> events;
  diagnostics::scoped_sink capture([&](diagnostics::event const& event) { events.push_back(event); });
  uni20::RowMajorTensor<double, 3> lhs(2, 3, 4);
  uni20::RowMajorTensor<double, 2> rhs(4, 5);
  uni20::RowMajorTensor<double, 3> output(2, 3, 5);

  for (uni20::index_type i = 0; i < 2; ++i)
    for (uni20::index_type j = 0; j < 3; ++j)
      for (uni20::index_type k = 0; k < 4; ++k)
        lhs[i, j, k] = static_cast<double>(1 + 13 * i + 4 * j + k);
  for (uni20::index_type k = 0; k < 4; ++k)
    for (uni20::index_type n = 0; n < 5; ++n)
      rhs[k, n] = static_cast<double>(2 + 5 * k + n);
  for (uni20::index_type i = 0; i < 2; ++i)
    for (uni20::index_type j = 0; j < 3; ++j)
      for (uni20::index_type n = 0; n < 5; ++n)
        output[i, j, n] = 3.0;

  std::array<std::pair<std::size_t, std::size_t>, 1> const axes{{{2, 0}}};
  uni20::linalg::contract(output, 2.0, lhs, rhs, axes, 0.5);

  for (uni20::index_type i = 0; i < 2; ++i)
  {
    for (uni20::index_type j = 0; j < 3; ++j)
    {
      for (uni20::index_type n = 0; n < 5; ++n)
      {
        double expected = 1.5;
        for (uni20::index_type k = 0; k < 4; ++k)
          expected += 2.0 * lhs[i, j, k] * rhs[k, n];
        EXPECT_DOUBLE_EQ((output[i, j, n]), expected);
      }
    }
  }

#if UNI20_ENABLE_DISPATCH_DIAGNOSTICS
  ASSERT_EQ(events.size(), 2);
  EXPECT_EQ(selected_backend(events, "contract"), "direct_gemm_contraction");
  EXPECT_EQ(selected_backend(events, "gemm"), "blas");
#endif
}

TEST(BlasTensorContractionTest, PreservesSupportedConjugatingAccessorSemantics)
{
  using scalar_type = uni20::complex<double>;
  uni20::RowMajorTensor<scalar_type, 2> lhs(2, 3);
  uni20::RowMajorTensor<scalar_type, 2> rhs(3, 2);
  uni20::ColumnMajorTensor<scalar_type, 2> output(2, 2);
  for (uni20::index_type i = 0; i < 2; ++i)
    for (uni20::index_type k = 0; k < 3; ++k)
      lhs[i, k] = scalar_type{static_cast<double>(1 + i + k), static_cast<double>(2 * i - k)};
  for (uni20::index_type k = 0; k < 3; ++k)
    for (uni20::index_type n = 0; n < 2; ++n)
      rhs[k, n] = scalar_type{static_cast<double>(2 + k), static_cast<double>(n - k)};
  auto conjugated_lhs = uni20::conj(lhs);

  std::array<std::pair<std::size_t, std::size_t>, 1> const axes{{{1, 0}}};
  uni20::linalg::contract(direct_blas_backend{BlasBackend{}}, output, scalar_type{1.0}, conjugated_lhs, rhs, axes,
                          scalar_type{});

  for (uni20::index_type i = 0; i < 2; ++i)
  {
    for (uni20::index_type n = 0; n < 2; ++n)
    {
      scalar_type expected{};
      for (uni20::index_type k = 0; k < 3; ++k)
        expected += uni20::conj(lhs[i, k]) * rhs[k, n];
      EXPECT_EQ((output[i, n]), expected);
    }
  }
}

TEST(BlasTensorContractionTest, SupportsFloatAndComplexFloatScalars)
{
  auto run = []<class Scalar>() {
    uni20::RowMajorTensor<Scalar, 2> lhs(2, 2);
    uni20::RowMajorTensor<Scalar, 2> rhs(2, 2);
    uni20::RowMajorTensor<Scalar, 2> output(2, 2);
    lhs[0, 0] = Scalar{1};
    lhs[0, 1] = Scalar{2};
    lhs[1, 0] = Scalar{3};
    lhs[1, 1] = Scalar{4};
    rhs[0, 0] = Scalar{1};
    rhs[0, 1] = Scalar{};
    rhs[1, 0] = Scalar{};
    rhs[1, 1] = Scalar{1};
    std::array<std::pair<std::size_t, std::size_t>, 1> const axes{{{1, 0}}};

    uni20::linalg::contract(direct_blas_backend{BlasBackend{}}, output, Scalar{1}, lhs, rhs, axes, Scalar{});

    EXPECT_EQ((output[0, 0]), Scalar{1});
    EXPECT_EQ((output[0, 1]), Scalar{2});
    EXPECT_EQ((output[1, 0]), Scalar{3});
    EXPECT_EQ((output[1, 1]), Scalar{4});
  };

  run.template operator()<float>();
  run.template operator()<uni20::complex<float>>();
}

TEST(BlasTensorContractionTest, AcquiresDeferredHostDescriptors)
{
  uni20::test::DeferredHostTensor<double, 2> lhs(2, 3);
  uni20::test::DeferredHostTensor<double, 2> rhs(3, 2);
  uni20::test::DeferredHostTensor<double, 2> output(2, 2);
  lhs.storage() = {1.0, 4.0, 2.0, 5.0, 3.0, 6.0};
  rhs.storage() = {7.0, 9.0, 11.0, 8.0, 10.0, 12.0};

  std::array<std::pair<std::size_t, std::size_t>, 1> const axes{{{1, 0}}};
  uni20::linalg::contract(direct_blas_backend{BlasBackend{}}, output, 1.0, lhs, rhs, axes, 0.0);

  EXPECT_EQ(output.storage(), (std::vector<double>{58.0, 139.0, 64.0, 154.0}));
}

TEST(BlasTensorContractionTest, HandlesLogicalUnitKDimensionForOuterProducts)
{
  uni20::Tensor<double, 1> lhs(2);
  uni20::Tensor<double, 1> rhs(3);
  uni20::Tensor<double, 2> outer(2, 3);
  lhs[0] = 2.0;
  lhs[1] = -1.0;
  rhs[0] = 3.0;
  rhs[1] = 4.0;
  rhs[2] = -2.0;
  std::array<std::pair<std::size_t, std::size_t>, 0> const no_axes{};

  uni20::linalg::contract(direct_blas_backend{BlasBackend{}}, outer, 1.0, lhs, rhs, no_axes, 0.0);

  EXPECT_DOUBLE_EQ((outer[0, 0]), 6.0);
  EXPECT_DOUBLE_EQ((outer[0, 1]), 8.0);
  EXPECT_DOUBLE_EQ((outer[0, 2]), -4.0);
  EXPECT_DOUBLE_EQ((outer[1, 0]), -3.0);
  EXPECT_DOUBLE_EQ((outer[1, 1]), -4.0);
  EXPECT_DOUBLE_EQ((outer[1, 2]), 2.0);
}

TEST(BlasTensorContractionTest, HandlesLogicalUnitMDimensionWhenLhsIsFullyContracted)
{
  uni20::Tensor<double, 1> lhs(3);
  uni20::RowMajorTensor<double, 2> rhs(3, 2);
  uni20::Tensor<double, 1> output(2);
  lhs[0] = 2.0;
  lhs[1] = -1.0;
  lhs[2] = 3.0;
  rhs[0, 0] = 1.0;
  rhs[0, 1] = 4.0;
  rhs[1, 0] = 2.0;
  rhs[1, 1] = -2.0;
  rhs[2, 0] = 5.0;
  rhs[2, 1] = 1.0;
  std::array<std::pair<std::size_t, std::size_t>, 1> const axes{{{0, 0}}};

  uni20::linalg::contract(direct_blas_backend{BlasBackend{}}, output, 1.0, lhs, rhs, axes, 0.0);

  EXPECT_DOUBLE_EQ(output[0], 15.0);
  EXPECT_DOUBLE_EQ(output[1], 13.0);
}

TEST(BlasTensorContractionTest, ProjectsFullContractionToOneByOneGemm)
{
  uni20::Tensor<double, 1> lhs(3);
  uni20::Tensor<double, 1> rhs(3);
  uni20::ScalarTensor<double> output;
  lhs[0] = 2.0;
  lhs[1] = -1.0;
  lhs[2] = 3.0;
  rhs[0] = 4.0;
  rhs[1] = 5.0;
  rhs[2] = -2.0;
  output[] = 7.0;
  std::array<std::pair<std::size_t, std::size_t>, 1> const axes{{{0, 0}}};

  uni20::linalg::contract(direct_blas_backend{BlasBackend{}}, output, 2.0, lhs, rhs, axes, 0.5);

  EXPECT_DOUBLE_EQ(output[], -2.5);
}

TEST(BlasTensorContractionTest, ZeroContractedExtentFallsThroughWithoutLosingBetaUpdate)
{
  namespace diagnostics = uni20::linalg::dispatch_diagnostics;
  std::vector<diagnostics::event> events;
  diagnostics::scoped_sink capture([&](diagnostics::event const& event) { events.push_back(event); });
  uni20::Tensor<double, 2> lhs(2, 0);
  uni20::Tensor<double, 2> rhs(0, 3);
  uni20::Tensor<double, 2> output(2, 3);
  for (uni20::index_type row = 0; row < 2; ++row)
    for (uni20::index_type column = 0; column < 3; ++column)
      output[row, column] = 7.0;
  std::array<std::pair<std::size_t, std::size_t>, 1> const axes{{{1, 0}}};

  uni20::linalg::contract(
      host_backends{direct_blas_backend{BlasBackend{}}, looped_blas_backend{BlasBackend{}}, CpuReferenceBackend{}},
      output, 3.0, lhs, rhs, axes, 2.0);

  for (uni20::index_type row = 0; row < 2; ++row)
    for (uni20::index_type column = 0; column < 3; ++column)
      EXPECT_DOUBLE_EQ((output[row, column]), 14.0);
#if UNI20_ENABLE_DISPATCH_DIAGNOSTICS
  ASSERT_EQ(events.size(), 1);
  EXPECT_EQ(selected_backend(events, "contract"), "cpu_reference");
#endif
}

TEST(BlasTensorContractionTest, NonmergeableGroupDeclinesWithoutModifyingOutput)
{
  using strided_tensor = uni20::StridedTensor<double, 3>;
  strided_tensor lhs(strided_tensor::extents_type{2, 2, 3}, std::array<uni20::index_type, 3>{10, 3, 1});
  uni20::RowMajorTensor<double, 2> rhs(3, 4);
  uni20::RowMajorTensor<double, 3> output(2, 2, 4);
  for (uni20::index_type i = 0; i < 2; ++i)
    for (uni20::index_type j = 0; j < 2; ++j)
      for (uni20::index_type k = 0; k < 3; ++k)
        lhs[i, j, k] = static_cast<double>(1 + 7 * i + 3 * j + k);
  for (uni20::index_type k = 0; k < 3; ++k)
    for (uni20::index_type n = 0; n < 4; ++n)
      rhs[k, n] = static_cast<double>(2 + 4 * k + n);
  for (uni20::index_type i = 0; i < 2; ++i)
    for (uni20::index_type j = 0; j < 2; ++j)
      for (uni20::index_type n = 0; n < 4; ++n)
        output[i, j, n] = -7.0;

  std::array<std::pair<std::size_t, std::size_t>, 1> const axes{{{2, 0}}};
  EXPECT_FALSE(try_normalized_contract(direct_blas_backend{BlasBackend{}}, output, 1.0, lhs, rhs, axes, 0.0));
  for (uni20::index_type i = 0; i < 2; ++i)
    for (uni20::index_type j = 0; j < 2; ++j)
      for (uni20::index_type n = 0; n < 4; ++n)
        EXPECT_DOUBLE_EQ((output[i, j, n]), -7.0);
}

TEST(BlasTensorContractionTest, LoopedProjectionUsesTheSourceMappingOffsetAndResultPolicy)
{
  auto check = []<class Accessor>(std::string_view expected_backend) {
    using shape = uni20::dextents<int, 3>;
    using span_type = uni20::mdspan<double const, shape, uni20::layout_stride, Accessor>;
    std::array<double, 9> const values{1, 2, 3, 4, 0, 5, 6, 7, 8};
    span_type lhs_span{values.data(), typename span_type::mapping_type{shape{2, 2, 2}, {5, 2, 1}}, Accessor{}};
    uni20::MdspecTensorView<span_type, span_type, uni20::HostStorage> lhs{lhs_span, lhs_span};
    uni20::RowMajorTensor<double, 2> rhs(2, 2);
    uni20::RowMajorTensor<double, 3> output(2, 2, 2);
    rhs[0, 0] = 2;
    rhs[1, 1] = 3;
    auto const axes = uni20::linalg::make_contraction_axes<3, 2>(
        std::array<std::pair<std::size_t, std::size_t>, 1>{{{2, 0}}});
    ASSERT_TRUE(uni20::linalg::try_make_looped_contraction_gemm_plan(output.mdspan(), lhs_span, rhs.mdspan(), axes));

    namespace diagnostics = uni20::linalg::dispatch_diagnostics;
    std::vector<diagnostics::event> events;
    diagnostics::scoped_sink capture([&](diagnostics::event const& event) { events.push_back(event); });
    uni20::linalg::contract(output, 1.0, lhs, rhs, axes, 0.0);

    std::array<double, 8> const expected{2, 6, 6, 12, 10, 18, 14, 24};
    for (std::size_t i = 0; i != expected.size(); ++i)
      EXPECT_EQ(output.data()[i], expected[i]);
#if UNI20_ENABLE_DISPATCH_DIAGNOSTICS
    EXPECT_EQ(selected_backend(events, "contract"), expected_backend);
#endif
  };
  check.template operator()<ReadAccessor>("cpu_reference");
  check.template operator()<ReadAccessorWithIntOffset>("looped_gemm_contraction");
}

TEST(BlasTensorContractionTest, SingletonAxisDoesNotForceLoopedContraction)
{
  namespace diagnostics = uni20::linalg::dispatch_diagnostics;
  std::vector<diagnostics::event> events;
  diagnostics::scoped_sink capture([&](diagnostics::event const& event) { events.push_back(event); });
  using strided_tensor = uni20::StridedTensor<double, 3>;
  strided_tensor lhs(strided_tensor::extents_type{2, 1, 3}, std::array<uni20::index_type, 3>{3, 101, 1});
  uni20::RowMajorTensor<double, 2> rhs(3, 2);
  uni20::RowMajorTensor<double, 3> output(2, 1, 2);

  for (uni20::index_type i = 0; i < 2; ++i)
    for (uni20::index_type k = 0; k < 3; ++k)
      lhs[i, 0, k] = static_cast<double>(1 + 3 * i + k);
  for (uni20::index_type k = 0; k < 3; ++k)
    for (uni20::index_type n = 0; n < 2; ++n)
      rhs[k, n] = static_cast<double>(2 + 2 * k + n);

  std::array<std::pair<std::size_t, std::size_t>, 1> const axes{{{2, 0}}};
  uni20::linalg::contract(output, 1.0, lhs, rhs, axes, 0.0);

  for (uni20::index_type i = 0; i < 2; ++i)
    for (uni20::index_type n = 0; n < 2; ++n)
    {
      double expected = 0.0;
      for (uni20::index_type k = 0; k < 3; ++k)
        expected += lhs[i, 0, k] * rhs[k, n];
      EXPECT_DOUBLE_EQ((output[i, 0, n]), expected);
    }

#if UNI20_ENABLE_DISPATCH_DIAGNOSTICS
  ASSERT_EQ(events.size(), 2);
  EXPECT_EQ(selected_backend(events, "contract"), "direct_gemm_contraction");
  EXPECT_EQ(selected_backend(events, "gemm"), "blas");
#endif
}

TEST(BlasTensorContractionTest, TinyLoopedConjugatesUseThePerProductCrossover)
{
  using namespace uni20;
  namespace la = uni20::linalg;
  using S = cdouble;
  using Repair = la::LayoutRepair<BlasBackend>;
  constexpr index_type p = 64;
  auto const axes = la::make_contraction_axes<3, 2>(std::array{std::pair<std::size_t, std::size_t>{1, 0}});
  auto const defaults = la::select_backend_for_storage<HostStorage>(la::contract_op<3, 2, 1>{.axes = axes});
  auto const repair = Repair{.use_gemm_crossover = false, .use_native_conjugation = false};
  auto const portable = la::LoopedGemmContractionBackend{la::backend_list{repair, CpuReferenceBackend{}}};
  struct Shape
  {
      index_type m, n, k;
      bool reference_with_r, reference_with_copy;
  };
  // 5 x 6 x 2 and 10 x 6 x 2 have short dot products and many output
  // elements. 2 x 2 x 16 has the same MAC count as order 4 but only four outputs.
  constexpr Shape cases[] = {{2, 2, 2, true, true},   {3, 3, 3, true, true},  {4, 4, 4, false, true},
                             {5, 5, 5, false, false}, {5, 6, 2, false, true}, {10, 6, 2, false, false},
                             {2, 2, 16, true, true}};
  for (auto [m, n, k, reference_with_r, reference_with_copy] : cases)
  {
    SCOPED_TRACE(::testing::Message() << m << " x " << n << " x " << k);
    Tensor<S, 3> a(m, k, p);
    DenseMatrix<S> b(k, n);
    for (index_type r = 0; r < p; ++r)
      for (index_type j = 0; j < k; ++j)
        for (index_type i = 0; i < m; ++i)
          a[i, j, r] = S(r + i, j - i);
    std::ranges::fill(b.storage(), S{2, -1});
    auto check = [&](auto const& selector, auto const& lhs, auto const& rhs, [[maybe_unused]] bool reference,
                     [[maybe_unused]] bool direct) {
      Tensor<S, 3> c(m, lhs.extent(2), n);
      std::ranges::fill(c.storage(), S{1, -2});
      auto expected = c;
      la::contract(CpuReferenceBackend{}, expected, S{1}, lhs, rhs, axes, S{2});
      std::vector<la::dispatch_diagnostics::event> events;
      la::dispatch_diagnostics::scoped_sink capture([&](auto const& e) { events.push_back(e); });
      la::contract(selector, c, S{1}, lhs, rhs, axes, S{2});
      EXPECT_TRUE(std::ranges::equal(c.storage(), expected.storage()));
#if UNI20_ENABLE_DISPATCH_DIAGNOSTICS
      EXPECT_EQ(selected_backend(events, "contract"), "looped_gemm_contraction");
      EXPECT_EQ(selected_backend(events, "gemm_batch"), direct ? "blas" : "portable_gemm_batch");
      EXPECT_EQ(operation_count(events, "gemm"), reference ? p : 0);
      if (reference)
      {
        EXPECT_EQ(selected_backend(events, "gemm"), "cpu_reference");
      }
#endif
    };
    bool const native = UNI20_HAS_ZGEMM_CONJ_NO_TRANS;
    check(defaults, conj(a), b, native ? reference_with_r : reference_with_copy, native && !reference_with_r);
    check(portable, conj(a), b, reference_with_copy, false);
    if (m != 2 || n != 2 || k != 2) continue;

    // A provider-only request still runs. A transposed B needs only portable C.
    check(la::LoopedGemmContractionBackend{repair}, conj(a), b, false, false);
    if constexpr (UNI20_HAS_ZGEMM_CONJ_NO_TRANS) check(looped_blas_backend{BlasBackend{}}, conj(a), b, false, true);
    RowMajorTensor<S, 2> row(n, n);
    std::ranges::fill(row.storage(), S{1, 2});
    check(defaults, a, conj(row), false, true);

    // B needs stride repair. Keep either choice of free axis below both cutoffs.
    Tensor<S, 3> small(n, n, 3);
    std::ranges::fill(small.storage(), S{2, -1});
    StridedTensor<S, 2> strided(dextents<index_type, 2>{n, n}, {2, 2 * n});
    std::ranges::fill(strided.storage(), S{1, 2});
    check(defaults, conj(small), strided, false, false);
  }
}

TEST(BlasTensorContractionTest, ResidualMGroupUsesLoopedGemm)
{
  namespace diagnostics = uni20::linalg::dispatch_diagnostics;
  std::vector<diagnostics::event> events;
  diagnostics::scoped_sink capture([&](diagnostics::event const& event) { events.push_back(event); });
  using strided_tensor = uni20::StridedTensor<double, 3>;
  strided_tensor lhs(strided_tensor::extents_type{2, 2, 3}, std::array<uni20::index_type, 3>{10, 3, 1});
  uni20::RowMajorTensor<double, 2> rhs(3, 2);
  uni20::RowMajorTensor<double, 3> output(2, 2, 2);
  for (uni20::index_type i = 0; i < 2; ++i)
    for (uni20::index_type j = 0; j < 2; ++j)
      for (uni20::index_type k = 0; k < 3; ++k)
        lhs[i, j, k] = static_cast<double>(1 + 7 * i + 3 * j + k);
  for (uni20::index_type k = 0; k < 3; ++k)
    for (uni20::index_type n = 0; n < 2; ++n)
      rhs[k, n] = static_cast<double>(2 + 2 * k + n);

  std::array<std::pair<std::size_t, std::size_t>, 1> const axes{{{2, 0}}};
  uni20::linalg::contract(output, 1.0, lhs, rhs, axes, 0.0);

  for (uni20::index_type i = 0; i < 2; ++i)
  {
    for (uni20::index_type j = 0; j < 2; ++j)
    {
      for (uni20::index_type n = 0; n < 2; ++n)
      {
        double expected = 0.0;
        for (uni20::index_type k = 0; k < 3; ++k)
          expected += lhs[i, j, k] * rhs[k, n];
        EXPECT_DOUBLE_EQ((output[i, j, n]), expected);
      }
    }
  }

#if UNI20_ENABLE_DISPATCH_DIAGNOSTICS
  ASSERT_EQ(events.size(), 2);
  EXPECT_EQ(selected_backend(events, "contract"), "looped_gemm_contraction");
  EXPECT_EQ(selected_backend(events, "gemm_batch"), "blas");
#endif
}

TEST(BlasTensorContractionTest, ResidualNGroupUsesOriginalBetaForEverySlice)
{
  namespace diagnostics = uni20::linalg::dispatch_diagnostics;
  std::vector<diagnostics::event> events;
  diagnostics::scoped_sink capture([&](diagnostics::event const& event) { events.push_back(event); });
  uni20::RowMajorTensor<double, 2> lhs(2, 3);
  using strided_tensor = uni20::StridedTensor<double, 3>;
  strided_tensor rhs(strided_tensor::extents_type{3, 2, 2}, std::array<uni20::index_type, 3>{1, 10, 3});
  uni20::RowMajorTensor<double, 3> output(2, 2, 2);

  for (uni20::index_type i = 0; i < 2; ++i)
    for (uni20::index_type k = 0; k < 3; ++k)
      lhs[i, k] = static_cast<double>(1 + 3 * i + k);
  for (uni20::index_type k = 0; k < 3; ++k)
    for (uni20::index_type j = 0; j < 2; ++j)
      for (uni20::index_type n = 0; n < 2; ++n)
        rhs[k, j, n] = static_cast<double>(2 + k + 3 * j + n);
  for (uni20::index_type i = 0; i < 2; ++i)
    for (uni20::index_type j = 0; j < 2; ++j)
      for (uni20::index_type n = 0; n < 2; ++n)
        output[i, j, n] = 5.0;

  std::array<std::pair<std::size_t, std::size_t>, 1> const axes{{{1, 0}}};
  uni20::linalg::contract(output, 2.0, lhs, rhs, axes, 0.5);

  for (uni20::index_type i = 0; i < 2; ++i)
  {
    for (uni20::index_type j = 0; j < 2; ++j)
    {
      for (uni20::index_type n = 0; n < 2; ++n)
      {
        double expected = 2.5;
        for (uni20::index_type k = 0; k < 3; ++k)
          expected += 2.0 * lhs[i, k] * rhs[k, j, n];
        EXPECT_DOUBLE_EQ((output[i, j, n]), expected);
      }
    }
  }

#if UNI20_ENABLE_DISPATCH_DIAGNOSTICS
  ASSERT_EQ(events.size(), 2);
  EXPECT_EQ(selected_backend(events, "contract"), "looped_gemm_contraction");
  EXPECT_EQ(selected_backend(events, "gemm_batch"), "blas");
#endif
}

TEST(BlasTensorContractionTest, LoopedGemmOffsetsDeferredHostDescriptors)
{
  using extents_type = uni20::dextents<uni20::index_type, 3>;
  using lhs_mapping_type = uni20::layout_stride::mapping<extents_type>;
  using output_mapping_type = uni20::layout_right::mapping<extents_type>;
  using matrix_extents_type = uni20::dextents<uni20::index_type, 2>;
  using matrix_mapping_type = uni20::layout_right::mapping<matrix_extents_type>;
  using mutable_descriptor = uni20::test::HostStorageDescriptor<std::vector<double>>;
  using const_descriptor = uni20::test::HostStorageDescriptor<std::vector<double> const>;
  using output_mdspec =
      uni20::mdspec<double, extents_type, uni20::layout_right, uni20::default_accessor<double>, mutable_descriptor>;
  using lhs_mdspec = uni20::mdspec<double const, extents_type, uni20::layout_stride,
                                   uni20::default_accessor<double const>, const_descriptor>;
  using rhs_mdspec = uni20::mdspec<double const, matrix_extents_type, uni20::layout_right,
                                   uni20::default_accessor<double const>, const_descriptor>;

  std::vector<double> lhs_storage(16);
  std::vector<double> rhs_storage(12);
  std::vector<double> output_storage(16, -3.0);
  auto const lhs_mapping = lhs_mapping_type{extents_type{2, 2, 3}, std::array<uni20::index_type, 3>{10, 3, 1}};
  auto const output_mapping = output_mapping_type{extents_type{2, 2, 2}};
  auto const rhs_mapping = matrix_mapping_type{matrix_extents_type{3, 2}};
  uni20::mdspan<double, extents_type, uni20::layout_stride> lhs_values(lhs_storage.data(), lhs_mapping);
  uni20::mdspan<double, matrix_extents_type, uni20::layout_right> rhs_values(rhs_storage.data(), rhs_mapping);
  uni20::mdspan<double, extents_type, uni20::layout_right> output_values(output_storage.data(), output_mapping);
  for (uni20::index_type i = 0; i < 2; ++i)
    for (uni20::index_type j = 0; j < 2; ++j)
      for (uni20::index_type k = 0; k < 3; ++k)
        lhs_values[i, j, k] = static_cast<double>(1 + 7 * i + 3 * j + k);
  for (uni20::index_type k = 0; k < 3; ++k)
    for (uni20::index_type n = 0; n < 2; ++n)
      rhs_values[k, n] = static_cast<double>(2 + 2 * k + n);

  output_mdspec output{mutable_descriptor{&output_storage}, output_mapping, uni20::default_accessor<double>{}};
  lhs_mdspec lhs{const_descriptor{&lhs_storage}, lhs_mapping, uni20::default_accessor<double const>{}};
  rhs_mdspec rhs{const_descriptor{&rhs_storage}, rhs_mapping, uni20::default_accessor<double const>{}};
  auto const axes =
      uni20::linalg::make_contraction_axes<3, 2>(std::array<std::pair<std::size_t, std::size_t>, 1>{{{2, 0}}});
  auto operation = uni20::linalg::contract_op<3, 2, 1>{.axes = axes};
  EXPECT_TRUE(
      uni20::linalg::try_dispatch_kernel(looped_blas_backend{BlasBackend{}}, operation, output, 1.0, lhs, rhs, 0.0));

  for (uni20::index_type i = 0; i < 2; ++i)
    for (uni20::index_type j = 0; j < 2; ++j)
      for (uni20::index_type n = 0; n < 2; ++n)
      {
        double expected = 0.0;
        for (uni20::index_type k = 0; k < 3; ++k)
          expected += lhs_values[i, j, k] * rhs_values[k, n];
        EXPECT_DOUBLE_EQ((output_values[i, j, n]), expected);
      }
}

TEST(BlasTensorContractionTest, LoopedPlanPreservesAvailableLeadingDimensionProjection)
{
  using tensor = uni20::StridedTensor<double, 3>;
  tensor lhs(tensor::extents_type{2, 5, 3}, std::array<uni20::index_type, 3>{1, 9, 2});
  tensor output(tensor::extents_type{2, 5, 4}, std::array<uni20::index_type, 3>{1, 4, 21});
  uni20::DenseMatrix<double> rhs(3, 4);
  auto axes = uni20::linalg::make_contraction_axes<3, 2>(std::array{std::pair<std::size_t, std::size_t>{2, 0}});
  auto plan = uni20::linalg::try_make_looped_contraction_gemm_plan(output.mdspan(), lhs.mdspan(), rhs.mdspan(), axes);
  ASSERT_TRUE(plan);
  EXPECT_EQ(plan->gemm.lhs.strides, (std::array<uni20::index_type, 2>{1, 2}));
  EXPECT_EQ(plan->batch.count, 5U);
}

TEST(BlasTensorContractionTest, HotrgMiddleAtBond64PlansOneBatchWithoutStorage)
{
  // Deferred descriptors without backing storage make this a metadata-only test.
  auto column_major = []<class... D>(D... dimensions) {
    using Shape = uni20::dextents<uni20::index_type, sizeof...(D)>;
    using Spec = uni20::mdspec<double, Shape, uni20::layout_left, uni20::default_accessor<double>,
                               uni20::test::HostStorageDescriptor<std::vector<double>>>;
    return Spec{{}, typename Spec::mapping_type{Shape{dimensions...}}, {}};
  };
  auto lhs = column_major(64, 64, 64, 64, 64);
  auto rhs = column_major(64, 64, 64, 64);
  auto out = column_major(64, 64, 64, 64, 64);
  auto axes = uni20::linalg::make_contraction_axes<5, 4>(uni20::test::HotrgMiddleContractionCase::axes);
  auto plan = uni20::linalg::try_make_looped_contraction_gemm_plan(out, lhs, rhs, axes);
  ASSERT_TRUE(plan);
  EXPECT_EQ(plan->batch_count, 1);
  EXPECT_EQ(plan->batch.count, 64);
  EXPECT_EQ(plan->batch.lhs_stride, 16777216);
  EXPECT_EQ(plan->batch.rhs_stride, 0);
  EXPECT_EQ(plan->batch.output_stride, 4096);
  EXPECT_EQ(plan->gemm.output.strides[1], 262144);
  EXPECT_EQ(plan->gemm.output.extents, (std::array<uni20::index_type, 2>{4096, 4096}));
  EXPECT_EQ(plan->gemm.lhs.extents[1], 4096);

  // Splitting k across two adjacent free axes keeps a single regular batch.
  auto split_lhs = column_major(64, 64, 64, 64, 8, 8);
  auto split_out = column_major(64, 64, 8, 8, 64, 64);
  auto split_axes = uni20::linalg::make_contraction_axes<6, 4>(uni20::test::HotrgMiddleContractionCase::axes);
  auto split_plan = uni20::linalg::try_make_looped_contraction_gemm_plan(split_out, split_lhs, rhs, split_axes);
  ASSERT_TRUE(split_plan);
  EXPECT_EQ(split_plan->batch_count, 1);
  EXPECT_EQ(split_plan->batch.count, 64);
  EXPECT_EQ(split_plan->batch.output_stride, plan->batch.output_stride);
  EXPECT_EQ(split_plan->batch.lhs_stride, plan->batch.lhs_stride);
}

TEST(BlasTensorContractionTest, HotrgMiddleBatchAgreesWithReference)
{
  uni20::test::HotrgMiddleContractionCase data;
  namespace diagnostics = uni20::linalg::dispatch_diagnostics;
  std::vector<diagnostics::event> events;
  diagnostics::scoped_sink capture([&](auto const& event) { events.push_back(event); });
  uni20::linalg::contract(data.output, 2., data.lhs, data.rhs, data.axes, 3.);
  for (uni20::index_type i = 0; i < data.output.size(); ++i)
    EXPECT_EQ(data.output.data()[i], data.expected.data()[i]) << "output element " << i;
#if UNI20_ENABLE_DISPATCH_DIAGNOSTICS
  EXPECT_EQ(operation_count(events, "gemm_batch"), 1);
  EXPECT_EQ(selected_backend(events, "gemm_batch"), "blas");
#endif
}

TEST(BlasTensorContractionTest, ResidualGroupsOnBothSidesSubmitDisjointBatches)
{
  using Tensor = uni20::StridedTensor<double, 3>;
  Tensor lhs(Tensor::extents_type{2, 3, 4}, std::array<uni20::index_type, 3>{18, 5, 1});
  Tensor rhs(Tensor::extents_type{4, 5, 2}, std::array<uni20::index_type, 3>{1, 11, 5});
  uni20::RowMajorTensor<double, 4> output(2, 3, 5, 2), expected(2, 3, 5, 2);
  for (int i = 0; i < 2; ++i)
    for (int j = 0; j < 3; ++j)
      for (int k = 0; k < 4; ++k)
        lhs[i, j, k] = 1 + 17 * i + 5 * j + k;
  for (int k = 0; k < 4; ++k)
    for (int x = 0; x < 5; ++x)
      for (int y = 0; y < 2; ++y)
        rhs[k, x, y] = 1 + 3 * k + 7 * x - y;
  std::iota(output.data(), output.data() + output.size(), 1.0);
  std::copy_n(output.data(), output.size(), expected.data());
  auto axes = uni20::linalg::make_contraction_axes<3, 3>(std::array<std::pair<std::size_t, std::size_t>, 1>{{{2, 0}}});
  uni20::linalg::contract(CpuReferenceBackend{}, expected, 2., lhs, rhs, axes, 3.);
  namespace diagnostics = uni20::linalg::dispatch_diagnostics;
  std::vector<diagnostics::event> events;
  diagnostics::scoped_sink capture([&](auto const& event) { events.push_back(event); });
  uni20::linalg::contract(output, 2., lhs, rhs, axes, 3.);
#if UNI20_ENABLE_DISPATCH_DIAGNOSTICS
  EXPECT_EQ(operation_count(events, "gemm_batch"), 2);
  EXPECT_EQ(selected_backend(events, "gemm_batch"), "blas");
#endif
  for (uni20::index_type i = 0; i < output.size(); ++i)
    EXPECT_EQ(output.data()[i], expected.data()[i]) << "output element " << i;
}

namespace
{
struct FirstBatchOnly
{
    static constexpr std::string_view name = "first_batch_only";
    int* calls;
};

template <class... Args> consteval auto kernel_accepts_types(FirstBatchOnly, uni20::linalg::gemm_batch_op, Args&&...)
{
  return uni20::linalg::kernel_types_maybe;
}

template <class C, class... Args>
auto try_kernel(FirstBatchOnly backend, uni20::linalg::gemm_batch_op, C& output, Args&&...)
{
  if (++*backend.calls > 1) return uni20::linalg::KernelAttempt::unsupported_instance;
  output[0, 0] = 7.;
  return uni20::linalg::KernelAttempt::success;
}
} // namespace

TEST(BlasTensorContractionTest, LaterBatchDeclineCannotReplayTheContraction)
{
  using namespace uni20::linalg;
  using Tensor = uni20::StridedTensor<double, 3>;
  Tensor lhs(Tensor::extents_type{2, 3, 4}, std::array<uni20::index_type, 3>{18, 5, 1});
  Tensor rhs(Tensor::extents_type{4, 5, 2}, std::array<uni20::index_type, 3>{1, 11, 5});
  uni20::RowMajorTensor<double, 4> out(2, 3, 5, 2);
  int calls = 0;
  auto backends = backend_list{LoopedGemmContractionBackend{FirstBatchOnly{&calls}}, CpuReferenceBackend{}};
  std::array<std::pair<std::size_t, std::size_t>, 1> axes{{{2, 0}}};
  auto& options = tracer::get_formatting_options();
  bool const abort = options.errors_abort();
  options.set_errors_abort(false);
  EXPECT_THROW(contract(backends, out, 1., lhs, rhs, axes, 0.), KernelDispatchError);
  options.set_errors_abort(abort);
  EXPECT_EQ(calls, 2);
  EXPECT_EQ(out.data()[0], 7.);
}
