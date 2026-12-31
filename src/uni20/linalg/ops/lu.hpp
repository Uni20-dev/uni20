#pragma once

/**
 * \file lu.hpp
 * \brief Owning reusable LU factors and solves through operation dispatch.
 */

#include <uni20/config.hpp>
#if UNI20_BACKEND_CUSOLVER
#include <uni20/linalg/backends/cusolver/lu.hpp>
#endif
#include <uni20/linalg/backends/cpu/lu.hpp>
#include <uni20/linalg/backends/lapack/lu.hpp>
#if UNI20_HAS_MPLAPACK_FLOAT80
#include <uni20/linalg/backends/lapack/lu_binary80.hpp>
#endif
#include <optional>
#include <span>
#include <uni20/linalg/detail/operand_precision.hpp>
#include <uni20/linalg/precision.hpp>
#include <uni20/tensor/copy.hpp>
#include <uni20/tensor/precision.hpp>
#include <uni20/tensor/precision_source.hpp>
#include <uni20/tensor/tensor.hpp>
#include <vector>

namespace uni20::linalg
{
namespace detail
{
struct LuFactorAccess;
template <class Storage> struct LuPivots;
template <> struct LuPivots<HostStorage>
{
    using type = std::vector<std::size_t>;
    static auto descriptor(type& v) { return std::span(v); }
    static auto descriptor(type const& v) { return std::span(v); }
};
#if UNI20_BACKEND_CUDA
template <> struct LuPivots<CudaStorage>
{
    using type = CudaTensor<std::int64_t, 1>;
    static auto descriptor(type& v) { return mdspec_of(v); }
    static auto descriptor(type const& v) { return mdspec_of(v); }
};
#endif
} // namespace detail

/// \brief Immutable owning packed factors satisfying P A = L U.
/// \details Created only by successful factorization. P applies the stored row
///          swaps in elimination order; the unit diagonal of L is implicit.
///          Host factors have value semantics. CUDA factors are move-only. A moved-from object supports destruction and
///          reassignment; other operations require an intact factorization.
///          Factor storage cannot overlap a solve's writable RHS.
template <RealOrComplex S, class Storage = HostStorage> class LuFactorization {
    using Matrix = Tensor<S, 2, Storage, ColumnMajor>;
    using Pivots = typename detail::LuPivots<Storage>::type;

  public:
    using value_type = S;
    /// \brief Matrix order, including zero for a successfully factored empty matrix.
    std::size_t order() const noexcept { return std::size_t(factors_.extent(0)); }
    /// \brief Read-only packed L/U matrix, valid while this object retains its storage.
    Matrix const& packed() const& noexcept { return factors_; }
    /// \brief Zero-based swap sequence; at step k exchange rows k and pivots[k].
    std::span<std::size_t const> pivots() const& noexcept
      requires std::same_as<Storage, HostStorage>
    {
      return pivots_;
    }
#if UNI20_BACKEND_CUDA
    /// \brief Copy the device pivot sequence to the host and convert to zero-based row swaps.
    std::vector<std::size_t> pivots_host() const
      requires std::same_as<Storage, CudaStorage>
    {
      auto host = to_host(pivots_);
      std::vector<std::size_t> result(this->order());
      for (std::size_t i = 0; i < result.size(); ++i)
        result[i] = static_cast<std::size_t>(host[i] - 1);
      return result;
    }
#endif
    /// \brief Finite working precision used for these factors and subsequent solves.
    Precision precision() const { return precision_of(factors_); }
    /// \brief Original norms at factor precision, absent only when capture was disabled.
    std::optional<LuNorms<make_real_t<S>>> const& norms() const& noexcept { return norms_; }

  private:
    friend struct detail::LuFactorAccess;
    LuFactorization(Matrix&& factors, Pivots&& pivots, std::optional<LuNorms<make_real_t<S>>>&& norms)
        : factors_(std::move(factors)), pivots_(std::move(pivots)), norms_(std::move(norms))
    {}
    Matrix factors_;
    Pivots pivots_;
    std::optional<LuNorms<make_real_t<S>>> norms_;
};

/// \brief Completed factorization attempt; factor is present exactly on success.
template <RealOrComplex S, class Storage = HostStorage> struct LuFactorizationResult
{
    SolveInfo info;
    std::optional<LuFactorization<S, Storage>> factor;
};

namespace detail
{
struct LuFactorAccess
{
    template <class S, class Storage>
    static auto make(Tensor<S, 2, Storage, ColumnMajor>&& factors, typename LuPivots<Storage>::type&& pivots,
                     std::optional<LuNorms<make_real_t<S>>>&& norms)
    {
      return LuFactorization<S, Storage>(std::move(factors), std::move(pivots), std::move(norms));
    }

    template <class S, class Storage> static auto pivots(LuFactorization<S, Storage> const& factor)
    {
      return LuPivots<Storage>::descriptor(factor.pivots_);
    }
};

template <KernelBackendSelector Backend, RankedTensorView<2> A>
auto lu_factor_impl(Backend&& backend, A const& a, LuOptions<make_real_t<tensor_element_t<A>>> const& options,
                    Precision p)
{
  using S = tensor_element_t<A>;
  ERROR_IF(a.extent(0) != a.extent(1), "LU requires a square matrix");
  SolveOptions<make_real_t<S>> pivot_options{options.relative_pivot_tolerance};
  detail::require_solve_options(pivot_options);
  require_precision<S>(p);
  (void)p.bit_count();
  auto work = make_tensor<ColumnMajor>(a);
  using Storage = tensor_storage_policy_t<decltype(work)>;
  auto pivots = [&] {
#if UNI20_BACKEND_CUDA
    if constexpr (std::same_as<Storage, CudaStorage>)
      return CudaTensor<std::int64_t, 1>(uninitialized, work.storage().resources(), a.extent(0));
    else
#endif
      return std::vector<std::size_t>(std::size_t(a.extent(0)));
  }();
  LuFactorizationResult<S, Storage> result{.info = {}, .factor = {}};
  std::optional<LuNorms<make_real_t<S>>> norms;
  if (options.retain_norms) norms.emplace();
  auto descriptor = mdspec_of(work);
  auto pv = LuPivots<Storage>::descriptor(pivots);
  uni20::detail::declare_output_precision(work, p, uni20::OutputValues::Workspace);
  dispatch_at_precision<S>(std::forward<Backend>(backend), lu_factor_op{}, p, descriptor, pv, norms ? &*norms : nullptr,
                           result.info, pivot_options);
  if (result.info.succeeded())
    result.factor = LuFactorAccess::make(std::move(work), std::move(pivots), std::move(norms));
  return result;
}
inline void require_lu_success(SolveInfo const& info)
{
  ERROR_IF(!info.succeeded(), "LU operation failed", static_cast<int>(info.status));
}
} // namespace detail

/// \brief Factor at explicit finite precision, preserving input values and defaults.
/// \details Conversion occurs in the backend. Exact inputs require this finite
///          override. Numerical failures return diagnostics with no factor.
template <KernelBackendSelector Backend, RankedTensorView<2> A>
  requires RealOrComplex<tensor_element_t<A>>
[[nodiscard]] auto lu_factor_with_info(Backend&& backend, A const& a, Precision p,
                                       LuOptions<make_real_t<tensor_element_t<A>>> const& options = {})
{
  return detail::lu_factor_impl(std::forward<Backend>(backend), a, options, p);
}

/// \brief Factor at native precision or the input tensor's finite precision.
/// \details Preserves the logical input, including accessor transformations, in
///          owned column-major work on the input device or host. Shape, options and dispatch errors are
///          ordinary errors; numerical outcomes are returned in SolveInfo.
template <KernelBackendSelector Backend, RankedTensorView<2> A>
  requires RealOrComplex<tensor_element_t<A>>
[[nodiscard]] auto lu_factor_with_info(Backend&& backend, A const& a,
                                       LuOptions<make_real_t<tensor_element_t<A>>> const& options = {})
{
  return detail::lu_factor_impl(std::forward<Backend>(backend), a, options, precision_of(a));
}

/// \brief Factor with the default backend for the materialized workspace.
template <RankedTensorView<2> A>
  requires RealOrComplex<tensor_element_t<A>>
[[nodiscard]] auto lu_factor_with_info(A const& a, LuOptions<make_real_t<tensor_element_t<A>>> const& options = {})
{
  auto backend = select_backend_for<uni20::detail::materialized_tensor_t<ColumnMajor, A>>(lu_factor_op{});
  return lu_factor_with_info(backend, a, options);
}

/// \brief Factor at explicit precision with the storage-selected backend.
template <RankedTensorView<2> A>
  requires RealOrComplex<tensor_element_t<A>>
[[nodiscard]] auto lu_factor_with_info(A const& a, Precision p,
                                       LuOptions<make_real_t<tensor_element_t<A>>> const& options = {})
{
  auto backend = select_backend_for<uni20::detail::materialized_tensor_t<ColumnMajor, A>>(lu_factor_op{});
  return lu_factor_with_info(backend, a, p, options);
}

/// \brief Return completed owning factors; numerical failure uses the terminal error policy.
template <class... Args>
  requires requires(Args&&... args) { lu_factor_with_info(std::forward<Args>(args)...); }
[[nodiscard]] auto lu_factor(Args&&... args)
{
  auto result = lu_factor_with_info(std::forward<Args>(args)...);
  detail::require_lu_success(result.info);
  return std::move(*result.factor);
}

namespace detail
{
template <class B> void require_lu_rhs_precision(B const& b, Precision p)
{
  if (b.extent(0) == 0 || b.extent(1) == 0) return;
  auto check = [p](Precision input) {
    require_operand_precision(
        input, p, "LU right-hand side",
        "Compute the right-hand side at factor precision or convert it explicitly with at_precision.");
  };
  if (auto declared = uni20::detail::descriptor_precision_source(b).default_precision_if_set())
    check(*declared);
  else if constexpr (HostReadableMdspec<tensor_mdspec_t<B>>)
  {
    // An unlabelled RHS can hold values of different precisions. Inspect logical
    // elements before converting the workspace, including when it is a view.
    auto descriptor = mdspec_of(b);
    auto access = acquire_host_read_access_sync(descriptor);
    auto rhs = access.mdspan();
    for (index_type j = 0; j < b.extent(1); ++j)
      for (index_type i = 0; i < b.extent(0); ++i)
      {
        tensor_element_t<B> const& value = rhs[i, j];
        if (value.initialized()) check(precision_of(value));
      }
  }
}

template <KernelBackendSelector Backend, RealOrComplex S, class Storage, MutableRankedTensorView<2> B>
  requires std::same_as<S, tensor_element_t<B>>
[[nodiscard]] SolveInfo apply_lu_solve(lu_solve_op op, Backend&& backend, LuFactorization<S, Storage> const& factor,
                                       B&& b)
{
  ERROR_IF(factor.order() != std::size_t(b.extent(0)), "LU solve RHS row count mismatch");
  auto ad = mdspec_of(factor.packed());
  auto bd = mdspec_of(b);
  SolveInfo info;
  auto p = factor.precision();
  if constexpr (has_runtime_precision_v<S>) require_lu_rhs_precision(b, p);
  auto pv = detail::LuFactorAccess::pivots(factor);
  uni20::detail::declare_output_precision(b, p, uni20::OutputValues::Workspace);
  detail::dispatch_at_precision<S>(std::forward<Backend>(backend), op, p, ad, pv, bd, info);
  return info;
}

} // namespace detail

/// \brief Solve in an existing RHS workspace, preserving the factors on every outcome.
/// \details A nonempty solve rejects a runtime RHS with fewer bits than the factors before
///          changing it. Otherwise an owning RHS takes factor precision before dispatch,
///          including for empty solves and numerical failures. An RHS whose
///          finite values would not stay finite at that precision is left as it was, and the
///          status reports the failure. An RHS that is a view must already have the factors'
///          precision. Nonfinite input preserves the RHS values; later numerical failure may
///          change them. Empty solves do not inspect values.
/// \throws std::invalid_argument If a nonempty RHS would require raising precision or a
///                               view has a different declared precision.
/// \pre RHS storage does not overlap factor storage.
template <KernelBackendSelector Backend, RealOrComplex S, class Storage, MutableRankedTensorView<2> B>
  requires std::same_as<S, tensor_element_t<B>>
[[nodiscard]] SolveInfo lu_solve_inplace_with_info(Backend&& backend, LuFactorization<S, Storage> const& factor, B&& b)
{
  return detail::apply_lu_solve(lu_solve_op{}, std::forward<Backend>(backend), factor, b);
}

/// \brief Solve in place using the factors' and RHS storage-selected backends.
template <RealOrComplex S, class Storage, MutableRankedTensorView<2> B>
  requires std::same_as<S, tensor_element_t<B>>
[[nodiscard]] SolveInfo lu_solve_inplace_with_info(LuFactorization<S, Storage> const& factor, B&& b)
{
  auto backend = select_backend(lu_solve_op{}, factor.packed(), b);
  return lu_solve_inplace_with_info(backend, factor, std::forward<B>(b));
}

/// \brief Strict solve in an existing RHS workspace; numerical failure is terminal.
template <class... Args>
  requires requires(Args&&... args) { lu_solve_inplace_with_info(std::forward<Args>(args)...); }
void lu_solve_inplace(Args&&... args)
{
  detail::require_lu_success(lu_solve_inplace_with_info(std::forward<Args>(args)...));
}

/// \brief Preserve the RHS and return an owning column-major solution at factor precision.
template <KernelBackendSelector Backend, RealOrComplex S, class Storage, RankedTensorView<2> B>
  requires std::same_as<S, tensor_element_t<B>>
[[nodiscard]] auto lu_solve(Backend&& backend, LuFactorization<S, Storage> const& factor, B const& b)
{
  auto result = [&] {
    if constexpr (uni20::detail::AssumedExactTensor<B>)
      return uni20::detail::materialize_stored<ColumnMajorTensor<S, 2>>(b, factor.precision());
    else
      return uni20::make_tensor<ColumnMajor>(b);
  }();
  lu_solve_inplace(std::forward<Backend>(backend), factor, result);
  return result;
}

/// \brief Preserve the RHS and solve with the storage-selected backend.
template <RealOrComplex S, class Storage, RankedTensorView<2> B>
  requires std::same_as<S, tensor_element_t<B>>
[[nodiscard]] auto lu_solve(LuFactorization<S, Storage> const& factor, B const& b)
{
  auto backend =
      select_backend_for<Tensor<S, 2, Storage, ColumnMajor>, uni20::detail::materialized_tensor_t<ColumnMajor, B>>(
          lu_solve_op{});
  return lu_solve(backend, factor, b);
}
} // namespace uni20::linalg
