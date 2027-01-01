#pragma once

/**
 * \file matrix_product.hpp
 * \ingroup linalg
 * \brief Tensor-level matrix product update and overwrite operations.
 */

#include <uni20/common/trace.hpp>
#include <uni20/linalg/matrix_product_shape.hpp>
#include <uni20/linalg/ops/gemm.hpp>
#include <uni20/mdspan/mdspan.hpp>
#include <uni20/tensor/output.hpp>

#include <concepts>
#include <memory>
#include <type_traits>
#include <utility>

namespace uni20::linalg
{
namespace detail
{
template <class OutputTensor, class InputTensor>
[[nodiscard]] constexpr bool is_obvious_tensor_alias(OutputTensor& output, InputTensor const& input) noexcept
{
  if constexpr (std::same_as<std::remove_cvref_t<OutputTensor>, std::remove_cvref_t<InputTensor>>)
  {
    return static_cast<void const*>(std::addressof(output)) == static_cast<void const*>(std::addressof(input));
  }
  return false;
}

template <uni20::MutableRankedTensorView<2> OutputTensor, uni20::RankedTensorView<2> LhsTensor,
          uni20::RankedTensorView<2> RhsTensor>
void validate_matrix_product_aliasing(OutputTensor& output, LhsTensor const& lhs, RhsTensor const& rhs)
{
  ERROR_IF(is_obvious_tensor_alias(output, lhs) || is_obvious_tensor_alias(output, rhs),
           "matrix product output must not alias an input tensor");
}

// Runtime products prepare the output here and dispatch GEMM. Fixed types
// delegate output preparation to the assign_product kernel.
template <class Output>
using assign_product_dispatch_op =
    std::conditional_t<has_runtime_precision_v<tensor_element_t<Output>>, gemm_op, assign_product_op>;

// A pending async output and a synchronous destination need the same checks
// before allocation. Resolve all inputs, including a coefficient that could
// refer to the old output, before calling prepare_output.
template <class Selector, class Output, class A, class B, class Alpha>
void assign_runtime_product(Selector&& selector, Output& output, A const& a, B const& b, Alpha const& alpha,
                            Precision p)
{
  using S = tensor_element_t<A>;
  auto shape = matrix_product_shape(a, b);
  uni20::detail::require_stored_precision<A, B>(p);
  uni20::detail::require_tensor_precision(a, p, "left operand");
  uni20::detail::require_tensor_precision(b, p, "right operand");
  auto coefficient = product_coefficient<S>(alpha, p);
  require_coefficient_precision(coefficient, p, "assign_product alpha");
  auto ad = uni20::detail::operand_at_precision(a, p);
  auto bd = uni20::detail::operand_at_precision(b, p);
  auto& result = prepare_output(output, shape, p);
  auto out = mdspec_of(result);
  dispatch_at_precision<S>(std::forward<Selector>(selector), gemm_op{}, p, out, coefficient, ad, bd, S{});
}
} // namespace detail

/// \brief Overwrite a resizable or already-compatible output with alpha * a * b.
/// \details An omitted precision infers participating tensor defaults. An explicit
///          precision must match fixed result types; runtime values convert in the kernel.
///          An input below the operation precision is rejected before resizing.
/// \pre Output storage does not overlap either input.
template <KernelBackendSelector Selector, MutableRankedTensorView<2> Output, RankedTensorView<2> A,
          RankedTensorView<2> B, class Alpha>
  requires detail::CompatibleMatrixProductTensors<Output, A, B> && ProductScalar<Alpha, tensor_element_t<Output>>
void assign_product(Selector&& selector, Output&& output, A const& a, B const& b, Alpha const& alpha,
                    std::optional<Precision> requested = {})
{
  using S = tensor_element_t<Output>;
  detail::validate_matrix_product_aliasing(output, a, b);
  auto p = detail::product_precision<S>(a, b, requested);
  require_precision<S>(p);
  if constexpr (has_runtime_precision_v<S>)
    detail::assign_runtime_product(std::forward<Selector>(selector), output, a, b, alpha, p);
  else
  {
    auto ad = uni20::detail::operand_mdspec(a);
    auto bd = uni20::detail::operand_mdspec(b);
    dispatch_kernel(std::forward<Selector>(selector), assign_product_op{}, output,
                    detail::product_coefficient<S>(alpha, p), ad, bd);
  }
}

/// \brief Apply assign_product using the storage-selected backend.
template <MutableRankedTensorView<2> Output, RankedTensorView<2> A, RankedTensorView<2> B, class Alpha>
  requires detail::CompatibleMatrixProductTensors<Output, A, B> && ProductScalar<Alpha, tensor_element_t<Output>>
void assign_product(Output&& output, A const& a, B const& b, Alpha const& alpha, std::optional<Precision> p = {})
{
  auto selector = select_backend(detail::assign_product_dispatch_op<Output>{}, output, a, b);
  assign_product(std::move(selector), std::forward<Output>(output), a, b, alpha, p);
}

/// \brief Apply assign_product with an exact unit coefficient and optional precision.
template <KernelBackendSelector Selector, MutableRankedTensorView<2> Output, RankedTensorView<2> A,
          RankedTensorView<2> B>
  requires detail::CompatibleMatrixProductTensors<Output, A, B>
void assign_product(Selector&& selector, Output&& output, A const& a, B const& b, std::optional<Precision> p = {})
{
  assign_product(std::forward<Selector>(selector), std::forward<Output>(output), a, b, tensor_element_t<Output>{1}, p);
}

/// \brief Apply unit-coefficient assign_product using storage-selected backends.
template <MutableRankedTensorView<2> Output, RankedTensorView<2> A, RankedTensorView<2> B>
  requires detail::CompatibleMatrixProductTensors<Output, A, B>
void assign_product(Output&& output, A const& a, B const& b, std::optional<Precision> p = {})
{
  assign_product(std::forward<Output>(output), a, b, tensor_element_t<Output>{1}, p);
}

/// \brief Accumulate alpha * a * b into an existing fixed-shape output.
/// \details An omitted precision infers participating tensor defaults. An explicit
///          precision must match fixed result types; runtime values convert in the kernel.
/// \pre Output storage does not overlap either input.
template <KernelBackendSelector Selector, MutableRankedTensorView<2> Output, RankedTensorView<2> A,
          RankedTensorView<2> B, class Alpha>
  requires detail::CompatibleMatrixProductTensors<Output, A, B> && ProductScalar<Alpha, tensor_element_t<Output>>
void add_product(Selector&& selector, Output&& output, A const& a, B const& b, Alpha const& alpha,
                 std::optional<Precision> requested = {})
{
  using S = tensor_element_t<Output>;
  detail::validate_matrix_product_aliasing(output, a, b);
  require_output(output, detail::matrix_product_shape(a, b));
  gemm(std::forward<Selector>(selector), std::forward<Output>(output), alpha, a, b, S{1}, requested);
}

/// \brief Apply add_product using the storage-selected backend.
template <MutableRankedTensorView<2> Output, RankedTensorView<2> A, RankedTensorView<2> B, class Alpha>
  requires detail::CompatibleMatrixProductTensors<Output, A, B> && ProductScalar<Alpha, tensor_element_t<Output>>
void add_product(Output&& output, A const& a, B const& b, Alpha const& alpha, std::optional<Precision> p = {})
{
  add_product(select_backend(gemm_op{}, output, a, b), std::forward<Output>(output), a, b, alpha, p);
}

/// \brief Apply add_product with an exact unit coefficient and optional precision.
template <KernelBackendSelector Selector, MutableRankedTensorView<2> Output, RankedTensorView<2> A,
          RankedTensorView<2> B>
  requires detail::CompatibleMatrixProductTensors<Output, A, B>
void add_product(Selector&& selector, Output&& output, A const& a, B const& b, std::optional<Precision> p = {})
{
  add_product(std::forward<Selector>(selector), std::forward<Output>(output), a, b, tensor_element_t<Output>{1}, p);
}

/// \brief Apply unit-coefficient add_product using storage-selected backends.
template <MutableRankedTensorView<2> Output, RankedTensorView<2> A, RankedTensorView<2> B>
  requires detail::CompatibleMatrixProductTensors<Output, A, B>
void add_product(Output&& output, A const& a, B const& b, std::optional<Precision> p = {})
{
  add_product(select_backend(gemm_op{}, output, a, b), std::forward<Output>(output), a, b, tensor_element_t<Output>{1},
              p);
}

} // namespace uni20::linalg
