#pragma once

/**
 * \file operation_tags.hpp
 * \ingroup linalg
 * \brief Backend-independent operation values used with normalized kernel operands.
 */

#include <uni20/core/types.hpp>
#include <uni20/linalg/contraction_axes.hpp>
#include <uni20/linalg/matrix_kinds.hpp>
#include <uni20/linalg/reduction_axes.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <string_view>
#include <type_traits>

namespace uni20::linalg
{

/// \brief Preserving full-column-rank least squares with fixed solution and diagnostic outputs.
struct least_squares_op
{
    static constexpr std::string_view name = "least_squares";
};

/// \brief Preserving minimum-norm SVD least squares with explicit rank diagnostics.
struct svd_least_squares_op
{
    static constexpr std::string_view name = "svd_least_squares";
};

/// \brief Accessor-respecting element copy operation tag.
struct copy_op
{
    static constexpr std::string_view name = "copy";
};

/// \brief Accessor-respecting in-place scalar conjugation operation tag.
struct conjugate_inplace_op
{
    static constexpr std::string_view name = "conjugate_inplace";
};

/// \brief Callable-carrying elementwise overwrite operation.
/// \details The function is invoked as a const object. Backends may specialize
///          on its concrete type while preserving one generic front-end API.
///          Input elements are passed to the function as values.
template <class Function> struct transform_op
{
    static constexpr std::string_view name = "transform";
    [[no_unique_address]] Function function;
};

/// \brief Deduce an overwrite operation that owns a decayed callable value.
template <class Function> transform_op(Function) -> transform_op<std::decay_t<Function>>;

/// \brief Callable-carrying elementwise update operation.
/// \details The old output value is passed by value as the callable's first
///          argument. The output remains one read/write operand rather than a
///          duplicated input.
template <class Function> struct transform_inplace_op
{
    static constexpr std::string_view name = "transform_inplace";
    [[no_unique_address]] Function function;
};

/// \brief Deduce an update operation that owns a decayed callable value.
template <class Function> transform_inplace_op(Function) -> transform_inplace_op<std::decay_t<Function>>;

/// \brief Replaceable-output dense matrix product operation tag.
/// \details Computes `output = alpha * lhs * rhs`. The old output value is not
///          an operand, and an output type that supports replacement may change
///          its shape or storage during backend attempts. A declining backend
///          may leave the output provisionally prepared for a later backend.
struct assign_product_op
{
    static constexpr std::string_view name = "assign_product";
};

/// \brief Fixed-output dense matrix multiplication operation tag.
/// \details Computes `output = alpha * lhs * rhs + beta * output`. The output is
///          an existing operand whose storage is never rebound by this operation,
///          even when `beta` is numerically zero.
struct gemm_op
{
    static constexpr std::string_view name = "gemm";
};

/// \brief Uniform independent matrix products described by their first rank-two operands.
/// \details Strides are forward distances in elements between successive matrix origins.
///          A zero input stride shares that operand. Output element sets must be disjoint
///          from each other and all inputs. Padding between columns may hold other slices.
/// \pre Each accessed slice lies within its allocation and its offset is representable.
struct gemm_batch_op
{
    static constexpr std::string_view name = "gemm_batch";

    std::size_t count;
    std::size_t lhs_stride;
    std::size_t rhs_stride;
    std::size_t output_stride;
};

/// \brief Dense matrix-vector multiplication operation tag.
struct gemv_op
{
    static constexpr std::string_view name = "gemv";
};

/// \brief Fixed-output pairwise tensor contraction operation.
/// \details Computes `output = alpha * contract(lhs, rhs) + beta * output`.
///          The output is an existing operand whose storage is not replaced.
template <std::size_t LhsRank, std::size_t RhsRank, std::size_t ContractedRank> struct contract_op
{
    static constexpr std::string_view name = "contract";
    ContractionAxes<LhsRank, RhsRank, ContractedRank> axes;
};

/// \brief Conjugate-linear-left tensor inner-product operation tag.
struct inner_product_op
{
    static constexpr std::string_view name = "inner_product";
};

/// \brief Euclidean tensor norm operation tag.
struct norm_op
{
    static constexpr std::string_view name = "norm";
};

/// \brief Dense rank-two matrix norm operation tag.
/// \details Complex one, infinity, and maximum-absolute-value norms use the
///          mathematical complex magnitude. A provider backend whose complex
///          convention differs must decline those operation instances.
struct matrix_norm_op
{
    static constexpr std::string_view name = "matrix_norm";
    MatrixNorm kind;
};

/// \brief Reciprocal condition estimate from successful packed LU and an original matrix norm.
struct lu_rcond_op
{
    static constexpr std::string_view name = "lu_rcond";
    MatrixNorm norm = MatrixNorm::One;
};

/// \brief Destructive dense general linear-system solve operation tag.
/// \details Backends overwrite coefficient and right-hand-side work matrices
///          while solving `coefficients * solution = right_hand_sides`.
///          Kernel arguments are `(coefficients, right_hand_sides, SolveInfo&,
///          SolveOptions<Real> const&)`, with Real matching the scalar's real
///          type. Numerical failures write diagnostics and return dispatch
///          success; a dispatch decline preserves all three output arguments.
struct linear_solve_op
{
    static constexpr std::string_view name = "linear_solve";
};

/// \brief Fixed-output packed LU factorization with zero-based row-swap pivots.
/// \details Arguments are (matrix, pivots, nullable LuNorms<Real>*, SolveInfo&,
///          SolveOptions<Real> const&), then precision for runtime scalars.
///          Numerical failure writes SolveInfo and completes dispatch; declines
///          preserve the matrix, pivots, norms and diagnostics.
struct lu_factor_op
{
    static constexpr std::string_view name = "lu_factor";
};

/// \brief Solve using read-only packed LU factors, overwriting an existing RHS.
struct lu_solve_op
{
    static constexpr std::string_view name = "lu_solve";
    /// \brief Solve with the conjugate transpose of the original matrix.
    bool adjoint = false;
};

/// \brief Reduced dense real QR factorization operation tag.
/// \details Backends overwrite an input work matrix and return `Q` with shape
///          `m x min(m,n)` and `R` with shape `min(m,n) x n`.
struct qr_op
{
    static constexpr std::string_view name = "qr";
};

/// \brief Mode labels for the two factors of a dense tensor decomposition.
template <std::size_t L, std::size_t R> struct TensorDecompositionModes
{
    std::array<std::int32_t, L + 1> left;
    std::array<std::int32_t, R + 1> right;
};

/// \brief Reduced QR over an ordered partition of the input axes.
template <std::size_t L, std::size_t R> struct tensor_qr_op
{
    static constexpr std::string_view name = "tensor_qr";
    TensorDecompositionModes<L, R> modes;
};

/// \brief Exact reduced SVD over an ordered partition of the input axes.
template <std::size_t L, std::size_t R> struct tensor_svd_op
{
    static constexpr std::string_view name = "tensor_svd";
    TensorDecompositionModes<L, R> modes;
};

/// \brief Right-multiply a matrix in place by a diagonal specified as a vector.
struct scale_columns_op
{
    static constexpr std::string_view name = "scale_columns";
};

/// \brief Overwrite a tall matrix with the thin Householder Q factor.
struct orthonormal_basis_op
{
    static constexpr std::string_view name = "orthonormal_basis";
};

/// \brief Reduced dense real LQ factorization operation tag.
/// \details Backends overwrite an input work matrix and return `L` with shape
///          `m x min(m,n)` and `Q` with shape `min(m,n) x n`.
struct lq_op
{
    static constexpr std::string_view name = "lq";
};

/// \brief Full signed maximum reduction for real elements.
struct maximum_op
{
    static constexpr std::string_view name = "maximum";
};

/// \brief Sum reduction over one or more fixed-rank input axes.
/// \details The diagnostic name remains the user-facing operation name while
///          the C++ type makes its reduction role explicit.
template <std::size_t InputRank, std::size_t ReducedRank> struct sum_reduction_op
{
    static constexpr std::string_view name = "sum";
    ReductionAxes<InputRank, ReducedRank> axes;
};

/// \brief Dense matrix exponential operation tag.
struct matrix_exponential_op
{
    static constexpr std::string_view name = "matrix_exponential";
};

/// \brief Structured dense matrix initialization operation tag.
struct matrix_set_op
{
    static constexpr std::string_view name = "matrix_set";
    MatrixRegion region = MatrixRegion::All;
};

/// \brief Triangle of a symmetric or Hermitian matrix supplied to an operation.
enum class MatrixTriangle
{
  Upper,
  Lower
};

/// \brief Algorithm choice for a complete dense eigensystem.
enum class EighDriver
{
  Default,
  DivideAndConquer
};

/// \brief Options for a dense symmetric or Hermitian eigensystem.
struct SelfAdjointEighOptions
{
    bool compute_vectors = true;
    MatrixTriangle triangle = MatrixTriangle::Upper;
    EighDriver driver = EighDriver::Default;
};

/// \brief Dense symmetric or Hermitian eigensystem operation tag.
struct self_adjoint_eigh_op
{
    static constexpr std::string_view name = "self_adjoint_eigh";
    bool compute_vectors = true;
    MatrixTriangle triangle = MatrixTriangle::Upper;
    EighDriver driver = EighDriver::Default;
};

/// \brief Zero-based half-open index range in an ascending eigenspectrum.
struct EigenvalueIndexRange
{
    uni20::index_type first;
    uni20::index_type last;
};

/// \brief Selected dense eigenpairs with separate compact value and vector outputs.
struct selected_self_adjoint_eigh_op
{
    static constexpr std::string_view name = "selected_self_adjoint_eigh";
    EigenvalueIndexRange indices;
    MatrixTriangle triangle = MatrixTriangle::Upper;
};

/// \brief Extent policy for one side of an exact singular value decomposition.
enum class SvdVectorExtent
{
  Reduced,
  Full
};

/// \brief Algorithm choice for a dense SVD.
/// \details No backend runs every driver. `Jacobi` is cuSOLVER `gesvdj` and runs on CUDA matrices only.
///          A call whose driver the selected backend does not run is refused:
///          - A host matrix refuses a driver that it does not run with `SvdDriverDispatchError` at dispatch.
///          - A CUDA matrix refuses `DivideAndConquer` with `std::invalid_argument`.
///          - A nonempty CUDA matrix refuses `Jacobi` with `SvdDriverDispatchError` when a `Full` factor would have
///            more vectors than the reduced one.
///
///          `Jacobi` raises `JacobiNotConvergedError` at its sweep limit.
enum class SvdDriver
{
  Default,
  DivideAndConquer,
  Jacobi
};

/// \brief Return the enumerator name of an SVD driver, as written in `SvdDriver`.
[[nodiscard]] constexpr std::string_view svd_driver_name(SvdDriver driver) noexcept
{
  switch (driver)
  {
    case SvdDriver::Default:
      return "Default";
    case SvdDriver::DivideAndConquer:
      return "DivideAndConquer";
    case SvdDriver::Jacobi:
      return "Jacobi";
  }
  return "unknown";
}

/// \brief Output shape and algorithm options for an exact singular value decomposition.
struct SvdOptions
{
    SvdVectorExtent left = SvdVectorExtent::Reduced;
    SvdVectorExtent right = SvdVectorExtent::Reduced;
    SvdDriver driver = SvdDriver::Default;
};

/// \brief Input allocation overwritten by a singular-vector factor.
enum class SvdOverwrite
{
  None,
  Left,
  Right
};

/// \brief Exact dense singular-values-only operation tag.
struct singular_values_op
{
    static constexpr std::string_view name = "singular_values";
};

/// \brief Exact dense left singular-vector operation tag.
struct svd_left_op
{
    static constexpr std::string_view name = "svd_left";
    SvdVectorExtent left = SvdVectorExtent::Reduced;
    bool overwrite_input = false;
    SvdDriver driver = SvdDriver::Default;
};

/// \brief Exact dense right singular-vector operation tag.
struct svd_right_op
{
    static constexpr std::string_view name = "svd_right";
    SvdVectorExtent right = SvdVectorExtent::Reduced;
    bool overwrite_input = false;
    SvdDriver driver = SvdDriver::Default;
};

/// \brief Exact dense singular value decomposition operation tag.
struct svd_op
{
    static constexpr std::string_view name = "svd";
    SvdVectorExtent left = SvdVectorExtent::Reduced;
    SvdVectorExtent right = SvdVectorExtent::Reduced;
    SvdOverwrite overwrite = SvdOverwrite::None;
    SvdDriver driver = SvdDriver::Default;
    /// The caller can rebuild the destroyed input and retry a nonconverged solve.
    bool recover_nonconvergence = false;
};

/// \brief Symmetric tridiagonal eigensystem operation tag.
struct symmetric_tridiagonal_eigen_op
{
    static constexpr std::string_view name = "symmetric_tridiagonal_eigen";
    bool compute_vectors = true;
};

/// \brief Dense nonsymmetric eigensystem operation tag.
struct nonsymmetric_eigen_op
{
    static constexpr std::string_view name = "nonsymmetric_eigen";
    bool compute_right_vectors = true;
};

/// \brief Dense Schur decomposition operation tag.
struct schur_op
{
    static constexpr std::string_view name = "schur";
    bool compute_vectors = true;
};

/// \brief Schur decomposition of an already upper-Hessenberg real matrix.
struct hessenberg_schur_op
{
    static constexpr std::string_view name = "hessenberg_schur";
    bool compute_vectors = true;
};

/// \brief Move one Schur block or entry to a requested position.
struct schur_reorder_op
{
    static constexpr std::string_view name = "reorder_schur";
    std::size_t from = 0;
    std::size_t to = 0;
    bool update_vectors = true;
};

} // namespace uni20::linalg
