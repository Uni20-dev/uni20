#pragma once

/**
 * \file gemm.hpp
 * \ingroup linalg
 * \brief Direct mdspan GEMM wrappers over the configured BLAS provider.
 */

#include <uni20/backend/blas/backend_blas.hpp>
#include <uni20/common/trace.hpp>
#include <uni20/core/scalar_concepts.hpp>
#include <uni20/linalg/blas/gemm_tiles.hpp>
#include <uni20/linalg/blas/mdspan_matrix.hpp>
#include <uni20/linalg/kernel_attempt.hpp>

#include <concepts>
#include <functional>
#include <type_traits>

namespace uni20::linalg::blas
{

namespace detail
{
template <class Mdspan, class Scalar>
concept readable_blas_mdspec_for =
    blas_readable_mdspec<Mdspan, 2> && std::same_as<std::remove_cv_t<typename Mdspan::element_type>, Scalar>;

template <class Mdspan, class Scalar>
concept writable_blas_mdspec_for =
    blas_writable_mdspec<Mdspan, 2> && std::same_as<std::remove_cv_t<typename Mdspan::element_type>, Scalar>;

template <class Mdspan, class Scalar>
concept readable_blas_mdspan_for =
    blas_readable_mdspan<Mdspan, 2> && std::same_as<std::remove_cv_t<typename Mdspan::element_type>, Scalar> &&
    std::convertible_to<typename Mdspan::data_handle_type, Scalar const*>;

template <class Mdspan, class Scalar>
concept writable_blas_mdspan_for =
    blas_writable_mdspan<Mdspan, 2> && std::same_as<std::remove_cv_t<typename Mdspan::element_type>, Scalar> &&
    std::convertible_to<typename Mdspan::data_handle_type, Scalar*>;

template <class Scalar, class Handle>
constexpr auto with_transform(BlasReadableMatrix<Scalar, Handle> matrix,
                              MatrixTransform transform) -> BlasReadableMatrix<Scalar, Handle>
{
  matrix.transform = compose(transform, matrix.transform);
  return matrix;
}

template <uni20::BlasScalar Scalar> struct GemmPlan
{
    BlasWritableMatrix<Scalar, Scalar*> output{};
    BlasReadableMatrix<Scalar, Scalar const*> lhs{};
    BlasReadableMatrix<Scalar, Scalar const*> rhs{};
    bool has_work = false;
    bool swapped_inputs = false; // Row-major output computes the transposed product.
};

template <uni20::BlasScalar Scalar> struct GemmPreparation
{
    KernelAttempt attempt = KernelAttempt::unsupported_instance;
    GemmPlan<Scalar> plan{};
};

struct GemmMetadataPreparation
{
    KernelAttempt attempt = KernelAttempt::unsupported_instance;
    MdspanMatrixMetadata output{};
    MdspanMatrixMetadata lhs{};
    MdspanMatrixMetadata rhs{};
    bool has_work = false;
};

// The numerical probes cover only the two host Fortran GEMM entry points.
template <class Scalar>
inline constexpr bool gemm_has_conj_no_trans = (std::same_as<Scalar, cfloat> && UNI20_HAS_CGEMM_CONJ_NO_TRANS) ||
                                               (std::same_as<Scalar, cdouble> && UNI20_HAS_ZGEMM_CONJ_NO_TRANS);

// Evaluate each logical input before swapping A and B for a transposed result.
// Repair needs to know which original operand would require conjugation alone.
template <uni20::BlasScalar Scalar>
constexpr bool gemm_input_supported(MdspanMatrixMetadata const& output, MdspanMatrixMetadata const& input,
                                    bool use_native_conjugation = true)
{
  auto transform = compose(storage_transform(output), storage_transform(input));
  if (input.needs_conjugation) transform = compose(MatrixTransform::conjugate, transform);
  if (transform == MatrixTransform::conjugate && use_native_conjugation && gemm_has_conj_no_trans<Scalar>) return true;
  return blas_trans_char_is_supported<Scalar>(transform);
}

template <uni20::BlasScalar Scalar>
auto check_gemm_layouts(std::optional<MdspanMatrixMetadata> const& output_metadata,
                        std::optional<MdspanMatrixMetadata> const& lhs_metadata,
                        std::optional<MdspanMatrixMetadata> const& rhs_metadata) -> GemmMetadataPreparation
{
  if (!output_metadata || !lhs_metadata || !rhs_metadata)
  {
    return {.attempt = KernelAttempt::unsupported_layout};
  }

  if (output_metadata->needs_conjugation || !gemm_input_supported<Scalar>(*output_metadata, *lhs_metadata) ||
      !gemm_input_supported<Scalar>(*output_metadata, *rhs_metadata))
  {
    return {.attempt = KernelAttempt::unsupported_transform};
  }

  return {.attempt = KernelAttempt::success,
          .output = *output_metadata,
          .lhs = *lhs_metadata,
          .rhs = *rhs_metadata,
          .has_work = true};
}

template <uni20::BlasScalar Scalar, class OutputMdspan, class LhsMdspan, class RhsMdspan>
  requires writable_blas_mdspec_for<std::remove_cvref_t<OutputMdspan>, Scalar> &&
               readable_blas_mdspec_for<std::remove_cvref_t<LhsMdspan>, Scalar> &&
               readable_blas_mdspec_for<std::remove_cvref_t<RhsMdspan>, Scalar>
auto prepare_gemm_metadata(OutputMdspan&& output, LhsMdspan&& lhs, RhsMdspan&& rhs) -> GemmMetadataPreparation
{
  CHECK_EQUAL(lhs.extent(1), rhs.extent(0));
  CHECK_EQUAL(output.extent(0), lhs.extent(0));
  CHECK_EQUAL(output.extent(1), rhs.extent(1));

  if (output.extent(0) == 0 || output.extent(1) == 0)
  {
    return {.attempt = KernelAttempt::success};
  }
  if (lhs.extent(1) == 0)
  {
    return {.attempt = KernelAttempt::unsupported_instance};
  }

  return check_gemm_layouts<Scalar>(try_mdspan_matrix_metadata(output), try_mdspan_matrix_metadata(lhs),
                                    try_mdspan_matrix_metadata(rhs));
}

template <uni20::BlasScalar Scalar>
GemmPlan<Scalar> bind_gemm(GemmMetadataPreparation const& metadata, Scalar* output, Scalar const* lhs,
                           Scalar const* rhs)
{
  auto stage = []<class Pointer>(Pointer data, MdspanMatrixMetadata const& m) {
    return MdspanMatrixStage<Scalar, Pointer>{
        data, m.extent0, m.extent1, m.nonunit_stride, m.unit_stride_axis, m.needs_conjugation};
  };
  auto output_stage = stage(output, metadata.output);
  auto lhs_stage = stage(lhs, metadata.lhs);
  auto rhs_stage = stage(rhs, metadata.rhs);
  auto const output_matrix = blas_writable_matrix(output_stage);
  if (metadata.output.unit_stride_axis == 0)
  {
    auto const lhs_matrix = blas_readable_matrix(lhs_stage);
    auto const rhs_matrix = blas_readable_matrix(rhs_stage);
    return {.output = output_matrix, .lhs = lhs_matrix, .rhs = rhs_matrix, .has_work = true};
  }

  auto const lhs_matrix = with_transform(blas_readable_matrix(rhs_stage), MatrixTransform::transpose);
  auto const rhs_matrix = with_transform(blas_readable_matrix(lhs_stage), MatrixTransform::transpose);
  return {.output = output_matrix, .lhs = lhs_matrix, .rhs = rhs_matrix, .has_work = true, .swapped_inputs = true};
}

template <uni20::BlasScalar Scalar, class OutputMdspan, class LhsMdspan, class RhsMdspan>
  requires writable_blas_mdspan_for<std::remove_cvref_t<OutputMdspan>, Scalar> &&
           readable_blas_mdspan_for<std::remove_cvref_t<LhsMdspan>, Scalar> &&
           readable_blas_mdspan_for<std::remove_cvref_t<RhsMdspan>, Scalar>
auto prepare_gemm(OutputMdspan&& output, LhsMdspan&& lhs, RhsMdspan&& rhs)
{
  using preparation_type = GemmPreparation<Scalar>;
  auto metadata = prepare_gemm_metadata<Scalar>(output, lhs, rhs);
  if (!kernel_attempt_succeeded(metadata.attempt) || !metadata.has_work)
  {
    return preparation_type{.attempt = metadata.attempt};
  }

  return preparation_type{.attempt = KernelAttempt::success,
                          .plan =
                              bind_gemm<Scalar>(metadata, output.data_handle(), lhs.data_handle(), rhs.data_handle())};
}

template <class S>
inline constexpr bool native_gemm =
    uni20::detail::has_builtin_blas_real_backend_v<S> || uni20::detail::has_builtin_blas_complex_backend_v<S>;

inline constexpr double native_gemm_threshold = 16 * 1024 * 1024;
template <class S>
inline constexpr double gemm_parallel_threshold = native_gemm<S> ? native_gemm_threshold : extended_gemm_threshold;

// The callback borrows the lowered operands until the synchronous batch
// returns. Origins are element indices, possibly wider than the BLAS ABI.
using GemmTileCall = std::function<void(std::size_t, std::size_t, blas_int, blas_int)>;
void execute_large_gemm(blas_int m, blas_int n, GemmTileCall const& call);

template <class Scalar, class Call> void for_each_gemm_tile(blas_int m, blas_int n, blas_int k, Call const& call)
{
  // Estimate in floating point so the product cannot overflow a BLAS integer.
  if (static_cast<double>(m) * n * k < gemm_parallel_threshold<Scalar>) return call(0, 0, m, n);
  if constexpr (native_gemm<Scalar>)
    execute_large_gemm(m, n, std::cref(call));
  else
    execute_extended_gemm(m, n, std::cref(call));
}

template <uni20::BlasScalar Scalar>
void execute_whole_gemm(GemmPlan<Scalar> const& plan, Scalar alpha, Scalar beta,
                        ::uni20::blas::CallOptions options = {})
{
  auto const& [output, lhs, rhs, has_work, swapped_inputs] = plan;
  ::uni20::blas::gemm(blas_trans_char<Scalar>(lhs.transform), blas_trans_char<Scalar>(rhs.transform), output.rows,
                      output.cols, transformed_cols(lhs.rows, lhs.cols, lhs.transform), alpha, lhs.data,
                      lhs.leading_dimension, rhs.data, rhs.leading_dimension, beta, output.data,
                      output.leading_dimension, options);
}

template <uni20::BlasScalar Scalar>
void execute_gemm(GemmPlan<Scalar> const& plan, Scalar alpha, Scalar beta, ::uni20::blas::CallOptions options = {})
{
  if (!plan.has_work) return;
  if (options.exclusive_arena) return execute_whole_gemm(plan, alpha, beta, options);
  auto const& [output, lhs, rhs, has_work, swapped_inputs] = plan;
  auto const k = transformed_cols(lhs.rows, lhs.cols, lhs.transform);
  // The plan has already transposed row-major output. Move along rows of
  // op(A) and columns of op(B), keeping the full K and the original pitches.
  for_each_gemm_tile<Scalar>(output.rows, output.cols, k, [&](std::size_t i, std::size_t j, blas_int m, blas_int n) {
    auto tile = plan;
    tile.lhs.data += i * (swaps_axes(lhs.transform) ? lhs.leading_dimension : 1);
    tile.rhs.data += j * (swaps_axes(rhs.transform) ? 1 : rhs.leading_dimension);
    tile.output.data += i + j * output.leading_dimension;
    tile.output.rows = m;
    tile.output.cols = n;
    execute_whole_gemm(tile, alpha, beta, options);
  });
}

} // namespace detail

/// \brief Probe direct no-copy BLAS GEMM without invoking the provider.
/// \details This performs the same instance, layout, and transform checks as
///          `try_gemm` using normalized descriptor metadata. It does not acquire
///          data handles or read or write matrix elements.
/// \return `success`, `unsupported_instance`, `unsupported_layout`, or
///         `unsupported_transform`.
template <uni20::BlasScalar Scalar, class OutputMdspan, class LhsMdspan, class RhsMdspan>
  requires detail::writable_blas_mdspec_for<std::remove_cvref_t<OutputMdspan>, Scalar> &&
           detail::readable_blas_mdspec_for<std::remove_cvref_t<LhsMdspan>, Scalar> &&
           detail::readable_blas_mdspec_for<std::remove_cvref_t<RhsMdspan>, Scalar>
KernelAttempt probe_gemm(OutputMdspan&& output, LhsMdspan&& lhs, RhsMdspan&& rhs)
{
  return detail::prepare_gemm_metadata<Scalar>(std::forward<OutputMdspan>(output), std::forward<LhsMdspan>(lhs),
                                               std::forward<RhsMdspan>(rhs))
      .attempt;
}

/// \brief Try a direct no-copy BLAS GEMM from mdspan-like operands.
/// \return `success`, `unsupported_instance`, `unsupported_layout`, or
///         `unsupported_transform`.
template <uni20::BlasScalar Scalar, class OutputMdspan, class LhsMdspan, class RhsMdspan>
  requires detail::writable_blas_mdspan_for<std::remove_cvref_t<OutputMdspan>, Scalar> &&
           detail::readable_blas_mdspan_for<std::remove_cvref_t<LhsMdspan>, Scalar> &&
           detail::readable_blas_mdspan_for<std::remove_cvref_t<RhsMdspan>, Scalar>
KernelAttempt try_gemm(OutputMdspan&& output, Scalar alpha, LhsMdspan&& lhs, RhsMdspan&& rhs, Scalar beta,
                       ::uni20::blas::CallOptions options = {})
{
  auto preparation = detail::prepare_gemm<Scalar>(std::forward<OutputMdspan>(output), std::forward<LhsMdspan>(lhs),
                                                  std::forward<RhsMdspan>(rhs));
  if (!kernel_attempt_succeeded(preparation.attempt)) return preparation.attempt;

  detail::execute_gemm(preparation.plan, alpha, beta, options);
  return KernelAttempt::success;
}

/// \brief Direct no-copy BLAS GEMM from mdspan-like operands.
template <uni20::BlasScalar Scalar, class OutputMdspan, class LhsMdspan, class RhsMdspan>
  requires detail::writable_blas_mdspan_for<std::remove_cvref_t<OutputMdspan>, Scalar> &&
           detail::readable_blas_mdspan_for<std::remove_cvref_t<LhsMdspan>, Scalar> &&
           detail::readable_blas_mdspan_for<std::remove_cvref_t<RhsMdspan>, Scalar>
void gemm(OutputMdspan&& output, Scalar alpha, LhsMdspan&& lhs, RhsMdspan&& rhs, Scalar beta,
          ::uni20::blas::CallOptions options = {})
{
  CHECK(kernel_attempt_succeeded(try_gemm(output, alpha, lhs, rhs, beta, options)));
}

} // namespace uni20::linalg::blas
