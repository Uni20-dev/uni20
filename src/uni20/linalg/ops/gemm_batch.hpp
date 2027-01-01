#pragma once

/**
 * \file gemm_batch.hpp
 * \ingroup linalg
 * \brief Uniform strided batches of fixed-output matrix products.
 */

#include <uni20/linalg/ops/gemm.hpp>

#include <concepts>
#include <tuple>
#include <utility>

#if UNI20_BACKEND_BLAS
#include <uni20/linalg/backends/blas/gemm_batch.hpp>
#endif
#if UNI20_HAS_MPLAPACK_FLOAT80 || UNI20_HAS_MPLAPACK_MPREAL
#include <uni20/linalg/blas/mdspan_access.hpp>
#endif
#if UNI20_BACKEND_CUBLAS
#include <uni20/linalg/backends/cublas/gemm_batch.hpp>
#endif

namespace uni20::linalg
{
/// \brief Execute a uniform batch through a single backend's ordinary GEMM operation.
template <KernelBackend Backend> struct PortableGemmBatchBackend
{
    static constexpr std::string_view name = "portable_gemm_batch";
    Backend gemm_backend;
};

namespace detail::gemm_batch
{
template <MdspanLike M>
  requires requires(M const& s, std::size_t n) {
    requires std::integral<typename M::offset_type>;
    requires uni20::detail::MappingAccessor<typename M::accessor_type::offset_policy, typename M::mapping_type>;
    {
      s.accessor().offset(s.data_handle(), n)
    } -> std::convertible_to<typename M::accessor_type::offset_policy::data_handle_type>;
    requires std::constructible_from<typename M::accessor_type::offset_policy, typename M::accessor_type const&>;
  }
auto slice(M const& s, std::size_t offset)
{
  using Accessor = typename M::accessor_type::offset_policy;
  using Slice = mdspan<typename Accessor::element_type, typename M::extents_type, typename M::layout_type, Accessor>;
  return Slice{s.accessor().offset(s.data_handle(), offset), s.mapping(), Accessor{s.accessor()}};
}

template <MdspecLike M>
  requires(!MdspanLike<M>) && requires(M const& s, std::size_t n) { s.data_descriptor().offset_by(n); }
auto slice(M const& s, std::size_t offset)
{
  auto descriptor = s.data_descriptor().offset_by(offset);
  using Slice = mdspec<typename M::element_type, typename M::extents_type, typename M::layout_type,
                       typename M::accessor_type, decltype(descriptor)>;
  return Slice{std::move(descriptor), s.mapping(), s.accessor()};
}

template <class Backend> inline constexpr bool blas_backend = std::same_as<Backend, BlasBackend>;
#if UNI20_BACKEND_BLAS
template <> inline constexpr bool blas_backend<detail::blas_backend::UniformBlasBackend> = true;
#endif

template <class M> using slice_t = decltype(slice(std::declval<M const&>(), std::size_t{}));

#if UNI20_HAS_MPLAPACK_FLOAT80 || UNI20_HAS_MPREAL
// Only immediate host slices with known accessors can run in parallel.
// A task owns an entire product and never waits for inner tiles.
template <class C, class A, class B, class Multiply>
bool try_whole_products(gemm_batch_op const& op, C& output, A& lhs, B& rhs, bool runtime, Multiply multiply)
{
  double const work = static_cast<double>(output.extent(0)) * output.extent(1) * lhs.extent(1);
  if (op.count <= 1 || op.count * work < blas::detail::extended_gemm_threshold) return false;
  auto product = [&](std::size_t i) {
    auto c = slice(output, i * op.output_stride);
    auto a = slice(lhs, i * op.lhs_stride);
    auto b = slice(rhs, i * op.rhs_stride);
    multiply(c, a, b);
  };
  return blas::detail::try_extended_batch(op.count, work, runtime, std::cref(product));
}
#endif
} // namespace detail::gemm_batch

template <class Backend, MutableRankedMdspecLike<2> C, Scalar S, RankedMdspecLike<2> A, RankedMdspecLike<2> B,
          class... P>
consteval auto kernel_accepts_types(PortableGemmBatchBackend<Backend> const&, gemm_batch_op const&, C&, S const&, A&,
                                    B&, S const&, P...)
{
  // Mixed conversion is costed for one GEMM. Looped contractions can reuse a slice
  // across many products and bypass the standalone GEMM crossover.
  if constexpr (std::same_as<Backend, LayoutRepair<BlasBackend>> &&
                (!std::same_as<typename A::value_type, S> || !std::same_as<typename B::value_type, S>))
    return kernel_types_no;
  else if constexpr (requires(Backend const& backend, detail::gemm_batch::slice_t<C>& c,
                              detail::gemm_batch::slice_t<A>& a, detail::gemm_batch::slice_t<B>& b, S s,
                              P... precision) { try_dispatch_kernel(backend, gemm_op{}, c, s, a, b, s, precision...); })
    return kernel_types_maybe;
  else
    return kernel_types_no;
}

template <class Backend, class C, class S, class A, class B, class... P>
KernelAttempt try_kernel(PortableGemmBatchBackend<Backend> const& backend, gemm_batch_op const& op, C& output, S alpha,
                         A& lhs, B& rhs, S beta, P... precision)
{
#if UNI20_BACKEND_BLAS
  // Deferred guards can expose a different mapping on each acquisition.
  if constexpr (detail::gemm_batch::blas_backend<Backend> && sizeof...(P) == 0 &&
                detail::backend_type_acceptance<BlasBackend, gemm_batch_op, C&, S, A&, B&, S>() !=
                    KernelTypeAcceptance::no)
    return detail::blas_backend::try_batch<true>(backend.gemm_backend, op, output, alpha, lhs, rhs, beta);
#endif
  if (op.count == 0) return KernelAttempt::success;
  CHECK_EQUAL(lhs.extent(1), rhs.extent(0));
  CHECK_EQUAL(output.extent(0), lhs.extent(0));
  CHECK_EQUAL(output.extent(1), rhs.extent(1));
  if (output.extent(0) == 0 || output.extent(1) == 0) return KernelAttempt::success;
  bool const empty_inputs = lhs.extent(1) == 0;
#if UNI20_HAS_MPREAL
  if constexpr (std::same_as<Backend, CpuTilingBackend> && cpu::detail::MpfrScalar<S> && sizeof...(P) == 1 &&
                RankedStridedMdspanLike<C, 2> && RankedStridedMdspanLike<A, 2> && RankedStridedMdspanLike<B, 2> &&
                detail::backend_type_acceptance<CpuTilingBackend, gemm_op, C&, S, A&, B&, S, P...>() !=
                    KernelTypeAcceptance::no)
  {
    if ((precision.is_exact() || ...) || !output.mapping().is_unique()) return KernelAttempt::unsupported_instance;
    auto direct = [&](auto& c, auto& a, auto& b) {
      detail::mpfr_product<false>(c, alpha, cpu::detail::product_operand<S>(a), cpu::detail::product_operand<S>(b),
                                  beta, precision...);
    };
    if (detail::gemm_batch::try_whole_products(op, output, lhs, rhs, true, direct)) return KernelAttempt::success;
  }
#endif
#if UNI20_HAS_MPLAPACK_FLOAT80 || UNI20_HAS_MPLAPACK_MPREAL
  if constexpr (detail::gemm_batch::blas_backend<Backend> && !BlasScalar<S> && RankedStridedMdspanLike<C, 2> &&
                RankedStridedMdspanLike<A, 2> && RankedStridedMdspanLike<B, 2> &&
                is_default_accessor_v<typename C::accessor_type> &&
                blas::detail::is_blas_direct_read_accessor_v<typename A::accessor_type> &&
                blas::detail::is_blas_direct_read_accessor_v<typename B::accessor_type> &&
                detail::backend_type_acceptance<BlasBackend, gemm_op, C&, S, A&, B&, S, P...>() !=
                    KernelTypeAcceptance::no)
  {
    if ((precision.is_exact() || ...)) return KernelAttempt::unsupported_instance;
    auto packed = [&](auto& c, auto& a, auto& b) { packed_detail::gemm(c, alpha, a, b, beta, nullptr, precision...); };
    if (detail::gemm_batch::try_whole_products(op, output, lhs, rhs, sizeof...(P) != 0, packed))
      return KernelAttempt::success;
  }
#endif
  for (std::size_t i = 0; i < op.count; ++i)
  {
    auto c = detail::gemm_batch::slice(output, i * op.output_stride);
    auto a = detail::gemm_batch::slice(lhs, empty_inputs ? 0 : i * op.lhs_stride);
    auto b = detail::gemm_batch::slice(rhs, empty_inputs ? 0 : i * op.rhs_stride);
    if (i == 0)
    {
      if (!try_dispatch_kernel(backend.gemm_backend, gemm_op{}, c, alpha, a, b, beta, precision...))
        return KernelAttempt::unsupported_instance;
    }
    else
      dispatch_kernel(backend.gemm_backend, gemm_op{}, c, alpha, a, b, beta, precision...);
  }
  return KernelAttempt::success;
}

namespace detail::gemm_batch
{
// Retain the caller's backend values for both native batches and ordinary GEMM fallbacks.
template <class NativeSelector, class GemmSelector>
auto make_selector(NativeSelector native_selector, GemmSelector gemm_selector)
{
  auto native = normalize_backend_selector(std::move(native_selector));
  auto gemms = normalize_backend_selector(std::move(gemm_selector));
  return std::apply(
      [&](auto... batch) {
        return std::apply(
            [&](auto... gemm) {
              return backend_list{std::move(batch)..., PortableGemmBatchBackend{std::move(gemm)}...};
            },
            std::move(gemms.entries));
      },
      std::move(native.entries));
}
} // namespace detail::gemm_batch

/// \brief Try whole-batch backends first, then the selected GEMM backends one batch at a time.
template <class Storage> struct backend_selector_default<gemm_batch_op, Storage>
{
    template <class Selector> static auto select(gemm_batch_op const&, Selector selector)
    {
      return detail::gemm_batch::make_selector(std::move(selector), select_backend_for_storage<Storage>(gemm_op{}));
    }
};
} // namespace uni20::linalg
