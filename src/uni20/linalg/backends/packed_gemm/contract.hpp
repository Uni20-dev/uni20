#pragma once

#include <uni20/linalg/backends/cpu/tiled_permutation.hpp>
#include <uni20/linalg/backends/packed_gemm/plan.hpp>
#include <uni20/linalg/ops/gemm.hpp>
#if UNI20_HAS_MPLAPACK_MPREAL
#include <uni20/linalg/backends/packed_gemm/mpfr_scratch.hpp>
#endif
#include <uni20/tensor/copy_into.hpp>
#include <uni20/tensor/tensor.hpp>
#include <uni20/tensor/transform.hpp>

#if UNI20_BACKEND_CUBLAS
#include <uni20/linalg/backends/cublas/gemm.hpp>
#endif
#include <utility>

namespace uni20::linalg
{

/// \brief Pack selected operands for one provider GEMM, subject to a per-call workspace limit.
/// \details The GEMM provider must support a non-executing metadata probe.
///          A declined probe or scratch limit leaves dispatch free to try the next contraction.
/// \tparam ConjugatedOnly Restrict packing to the fallback for conjugated inputs after cuTENSOR.
template <KernelBackend GemmBackend, bool ConjugatedOnly = false> struct PackedGemmContractionBackend
{
    static constexpr std::string_view name = "packed_gemm_contraction";
    GemmBackend gemm_backend;
    std::size_t max_scratch_bytes = 256ULL * 1024 * 1024;
};

namespace detail::packed_contraction
{

template <typename Accessor> struct HostInput : std::bool_constant<is_default_accessor_v<Accessor>>
{};
template <typename A> struct HostInput<conjugated_accessor<A>> : std::bool_constant<is_default_accessor_v<A>>
{};

template <class S>
inline constexpr bool wide_scalar =
#if UNI20_HAS_MPLAPACK_FLOAT80
    std::same_as<S, float80> || std::same_as<S, complex<float80>> ||
#endif
#if UNI20_HAS_MPLAPACK_FLOAT128
    std::same_as<S, float128> || std::same_as<S, complex<float128>> ||
#endif
    has_runtime_precision_v<S>;

#if UNI20_BACKEND_BLAS
template <class S, class C, class A, class B> auto packed_gemm_probe(BlasBackend, S, C& c, A& a, B& b)
{
  if constexpr (BlasScalar<S>)
    return blas::probe_gemm<S>(c, a, b);
  else
    // The binary80 and finite MPFR adapters accept every logical host layout.
    // Their GEMM type probe has already accepted these matrix descriptors.
    return KernelAttempt::success;
}
#endif
#if UNI20_BACKEND_CUBLAS
template <class S, class C, class A, class B> auto packed_gemm_probe(CublasBackend, S, C& c, A& a, B& b)
{
  return cublas_backend::prepare_gemm<S>(c, a, b).attempt;
}
#endif

// The result uses the scratch tensor's plain accessor. Direct projection is
// only valid for raw operands. Semantic inputs are always copied first.
template <class Plain, class Source, class Extents>
auto remap(Source const& src, Extents shape, std::array<index_type, Extents::rank()> strides)
{
  using E = typename Plain::element_type;
  using Accessor = typename Plain::accessor_type;
  auto mapping = layout_stride::mapping<Extents>{shape, strides};
  if constexpr (MdspanLike<Plain>)
    return mdspan<E, Extents, layout_stride, Accessor>{src.data_handle(), mapping, Accessor{}};
  else
    return mdspec<E, Extents, layout_stride, Accessor, typename Plain::data_descriptor_type>{src.data_descriptor(),
                                                                                             mapping, Accessor{}};
}

template <class Plain, class Source, std::size_t R> auto matrix(Source const& source, OperandPlan<R> const& plan)
{
  return remap<Plain>(source, dextents<index_type, 2>{plan.matrix.extents}, plan.matrix.strides);
}

template <class Storage, class Output, class Input> void copy(Output& out, Input& in)
{
  auto selector = uni20::linalg::select_backend_for_storage<Storage>(copy_op{});
  dispatch_kernel(selector, copy_op{}, out, in);
}

template <class Workspace, class Source, std::size_t R>
auto logical_workspace(Workspace& workspace, Source const& source, OperandPlan<R> const& plan)
{
  auto flat = workspace->mdspec();
  return remap<decltype(flat)>(flat, dextents<index_type, R>{source.extents()}, plan.scratch_strides);
}

template <class Provider, class C, class S, class A, class B, class... PrecisionArgs> consteval bool eligible()
{
  constexpr bool host_only = std::same_as<Provider, BlasBackend> && (std::same_as<S, float> || wide_scalar<S>);
  constexpr bool cuda_conjugated_float = std::same_as<Provider, CublasBackend> && std::same_as<S, cfloat> &&
                                         (mdspan_needs_conjugation_v<A> || mdspan_needs_conjugation_v<B>);
  if constexpr (sizeof...(PrecisionArgs) != (has_runtime_precision_v<S> ? 1 : 0) ||
                !(std::same_as<PrecisionArgs, Precision> && ...) ||
                !(host_only || cuda_conjugated_float || std::same_as<S, double> || std::same_as<S, complex<double>>) ||
                !(std::same_as<S, typename C::value_type> && std::same_as<S, typename A::value_type> &&
                  std::same_as<S, typename B::value_type>))
    return false;
  else if constexpr (DefaultAccessorMdspanLike<C> && MdspanLike<A> && MdspanLike<B> &&
                     HostInput<typename A::accessor_type>::value && HostInput<typename B::accessor_type>::value)
  {
    using Out = mdspan<S, dextents<index_type, 2>, layout_stride>;
    using In = mdspan<S const, dextents<index_type, 2>, layout_stride>;
    return !std::same_as<Provider, CublasBackend> && requires(Provider p, Out c, In a, PrecisionArgs... precision) {
      { packed_gemm_probe(p, S{}, c, a, a) } -> std::same_as<KernelAttempt>;
      try_dispatch_kernel(p, gemm_op{}, c, S{}, a, a, S{}, precision...);
    };
  }
#if UNI20_BACKEND_CUBLAS
  else if constexpr (std::same_as<Provider, CublasBackend> && cuda_reference::is_raw_mutable_cuda_mdspec<C> &&
                     cuda_reference::is_supported_cuda_mdspan<A> && cuda_reference::is_supported_cuda_mdspan<B>)
    return std::max({C::rank(), A::rank(), B::rank()}) <= cuda_reference::elementwise_copy_maximum_rank;
#endif
  else
    return false;
}

template <class Storage, class Provider, bool ConjugatedOnly, class C, class S, class A, class B, class Axes>
KernelAttempt execute(PackedGemmContractionBackend<Provider, ConjugatedOnly> const& backend, C& c, S alpha, A& a, B& b,
                      S beta, Axes const& axes, auto... precision)
{
  if ((precision.is_exact() || ...)) return KernelAttempt::unsupported_instance;
  // Decline empty reductions before reading alpha, which may be unset.
  if (!supported_mapping(c) || !supported_mapping(a) || !supported_mapping(b)) return KernelAttempt::unsupported_layout;
  if (alpha == S{}) return KernelAttempt::unsupported_instance;

#if UNI20_BACKEND_CUBLAS
  if constexpr (std::same_as<Storage, CudaStorage>)
  {
    auto device = c.data_descriptor().buffer().device();
    if (a.data_descriptor().buffer().device() != device || b.data_descriptor().buffer().device() != device)
      return KernelAttempt::incompatible_devices;
  }
#endif
  auto plan = [&] {
    auto const limit = backend.max_scratch_bytes / sizeof(S);
#if UNI20_HAS_MPLAPACK_MPREAL
    if constexpr (has_runtime_precision_v<S>)
      return choose_plan(c, a, b, axes, limit, mpfr_scratch_limit(a, b, backend.max_scratch_bytes, precision...));
    else
#endif
      return choose_plan(c, a, b, axes, limit, [](auto const&) { return true; });
  }();
  if (!plan) return KernelAttempt::scratch_limit_exceeded;
  auto const [m, n] = plan->output.matrix.extents;
  auto const k = plan->lhs.matrix.extents[1];
  // sizeof(S) >= 4, hence four times the admitted scratch count is representable.
  auto required = std::max(minimum_macs, minimum_macs_per_packed_element * plan->elements);
  // The native work thresholds do not model the cost of wide arithmetic.
  if (!wide_scalar<S> && std::size_t(m) < ceil_div(ceil_div(required, k), n))
  {
    // With several independent K strides neither a direct product nor a batch over
    // free axes can run. Use one packed GEMM even for narrow real blocks.
    if constexpr (std::same_as<Provider, BlasBackend> && (std::same_as<S, float> || std::same_as<S, double>) &&
                  Axes::contracted_rank > 1)
    {
      if (make_contraction_stride_groups(c, a, b, axes).k.size() <= 1) return KernelAttempt::unsupported_shape;
    }
    else
      return KernelAttempt::unsupported_shape;
  }

  using Buffer = Tensor<S, 1, Storage>;
  using Read = decltype(std::declval<Buffer const&>().mdspec());
  using Write = decltype(std::declval<Buffer&>().mdspec());
  // Each input or output already covers its compact prospective matrix. Borrow
  // its descriptor for the metadata probe, before allocating or submitting any
  // work. These prospective views must never be used to read or write values.
  auto ma = matrix<Read>(a, plan->lhs);
  auto mb = matrix<Read>(b, plan->rhs);
  auto mc = matrix<Write>(c, plan->output);
  auto attempt = packed_gemm_probe(backend.gemm_backend, S{}, mc, ma, mb);
  if (attempt != KernelAttempt::success) return attempt;

  auto allocate = [&](std::size_t count) -> std::optional<Buffer> {
    if (count == 0) return {};
    typename Buffer::extents_type shape{static_cast<index_type>(count)};
#if UNI20_BACKEND_CUBLAS
    if constexpr (std::same_as<Storage, CudaStorage>)
      return std::optional<Buffer>{std::in_place, uninitialized, c.data_descriptor().buffer().resources(), shape};
    else
#endif
      return std::optional<Buffer>{std::in_place, uninitialized, shape};
  };
  // Unset slots without a fixed precision retain the source value's own
  // precision on copy. The provider rounds the inputs when it packs for GEMM.
  auto left = allocate(plan->lhs.elements);
  auto right = allocate(plan->share ? 0 : plan->rhs.elements);
  auto output = allocate(plan->output.elements);
  if (left) ma = matrix<Read>(std::as_const(*left).mdspec(), plan->lhs);
  if (plan->rhs.elements) mb = matrix<Read>(std::as_const(*(plan->share ? left : right)).mdspec(), plan->rhs);
  if (output) mc = matrix<Write>(output->mdspec(), plan->output);
  if (left)
  {
    auto dst = logical_workspace(left, a, plan->lhs);
    copy<Storage>(dst, a);
  }
  if (right)
  {
    auto dst = logical_workspace(right, b, plan->rhs);
    copy<Storage>(dst, b);
  }
  dispatch_kernel(backend.gemm_backend, gemm_op{}, mc, alpha, ma, mb, output ? S{} : beta, precision...);
  if (output)
  {
    auto src = logical_workspace(std::as_const(output), c, plan->output);
    if (beta == S{})
      copy<Storage>(c, src);
    else
    {
      auto op = [&] {
        if constexpr (has_runtime_precision_v<S>)
        {
          auto const p = Precision(precision...);
          auto factor = beta.at(p);
          bool const unit_beta = factor == S{1};
          return transform_inplace_op{[p, factor = std::move(factor), unit_beta](S const& old, S const& value) {
            if (unit_beta) return value + old.at(p);
            return value + factor * old.at(p);
          }};
        }
        else
          return transform_inplace_op{axpby<S>{S{1}, beta}};
      }();
      // Keep a short scatter on the caller. Scheduling a batch for every small
      // accumulation costs more than the strided add itself.
      using Override = backend_selector_override<decltype(op), Storage>;
      if constexpr (std::same_as<Storage, HostStorage> && !requires { Override::select(op); })
      {
        if (plan->output.elements < tiled_detail::parallel_copy_threshold / sizeof(S))
        {
          dispatch_kernel(CpuReferenceBackend{}, op, c, src);
          return KernelAttempt::success;
        }
      }
      dispatch_kernel(uni20::linalg::select_backend_for_storage<Storage>(op), op, c, src);
    }
  }
  return KernelAttempt::success;
}

} // namespace detail::packed_contraction

template <class Provider, bool ConjugatedOnly, std::size_t L, std::size_t R, std::size_t K,
          MutableRankedStridedMdspecLike<L + R - 2 * K> C, class S, RankedStridedMdspecLike<L> A,
          RankedStridedMdspecLike<R> B, class... PrecisionArgs>
consteval auto kernel_accepts_types(PackedGemmContractionBackend<Provider, ConjugatedOnly> const&,
                                    contract_op<L, R, K> const&, C&, S const&, A&, B&, S const&, PrecisionArgs...)
{
  if constexpr (ConjugatedOnly && !mdspan_needs_conjugation_v<A> && !mdspan_needs_conjugation_v<B>)
    return kernel_types_no;
  else if constexpr (detail::packed_contraction::eligible<Provider, C, S, A, B, PrecisionArgs...>())
    return kernel_types_maybe;
  else
    return kernel_types_no;
}

template <class Provider, bool ConjugatedOnly, std::size_t L, std::size_t R, std::size_t K, class C, class S, class A,
          class B>
KernelAttempt try_kernel(PackedGemmContractionBackend<Provider, ConjugatedOnly> const& backend,
                         contract_op<L, R, K> const& operation, C& c, S alpha, A& a, B& b, S beta, auto... precision)
{
#if UNI20_BACKEND_CUBLAS
  if constexpr (cuda::BufferMdspec<C>)
    return detail::packed_contraction::execute<CudaStorage>(backend, c, alpha, a, b, beta, operation.axes,
                                                            precision...);
  else
#endif
    return detail::packed_contraction::execute<HostStorage>(backend, c, alpha, a, b, beta, operation.axes,
                                                            precision...);
}

} // namespace uni20::linalg
