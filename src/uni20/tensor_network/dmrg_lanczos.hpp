/**
 * \file dmrg_lanczos.hpp
 * \ingroup tensor_network
 * \brief Defines the lightweight fixed-step Lanczos solve used by finite DMRG.
 */

#pragma once

#include <uni20/core/math.hpp>
#include <uni20/core/numeric_limits.hpp>
#include <uni20/core/scalar_concepts.hpp>
#include <uni20/krylov/dense_subspace.hpp>
#include <uni20/krylov/matrix_free.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace uni20::tensor_network
{

/// \brief Numerical policy for one lightweight DMRG local Lanczos solve.
/// \details The solve performs at most the requested number of effective-Hamiltonian
///          applications and returns the smallest Ritz vector without applying a
///          convergence criterion or restarting the Krylov basis.
/// \tparam Real Real component type of the local wavefunction scalar.
template <uni20::Real Real> struct DmrgLanczosOptions
{
    /// \brief Maximum number of effective-Hamiltonian applications per local update.
    std::size_t matvec_iterations = 4;
};

/// \brief Approximate local ground state produced by fixed-step DMRG Lanczos.
/// \tparam Real Real component type of the local wavefunction scalar.
/// \tparam Vector Opaque local wavefunction type.
template <uni20::Real Real, class Vector> struct DmrgLanczosResult
{
    /// \brief Smallest Ritz value of the final projected problem.
    Real energy;
    /// \brief Final three-term-recurrence Ritz residual estimate.
    Real residual_bound;
    /// \brief Smallest Ritz vector reconstructed in the original vector space.
    Vector vector;
    /// \brief Number of completed Lanczos projection steps.
    int iteration_count;
    /// \brief Number of effective-Hamiltonian applications.
    int matvec_count;
    /// \brief Upper bound in exact arithmetic on the relative distance of the Ritz vector to the
    ///        span of the initial vector. Uses only the projected coefficients.
    Real initial_span_distance_bound;
};

namespace detail
{

template <uni20::Real Real> auto dmrg_lanczos_breakdown(Real beta, Real scale) -> bool
{
  return beta <= Real{10} * uni20::numeric_limits<Real>::epsilon(beta) * scale;
}

} // namespace detail

/// \brief Perform a lightweight fixed-step Lanczos local ground-state update.
/// \details This is the DMRG local optimization policy, not a general
///          convergence-seeking eigensolver. It uses the Hermitian three-term
///          recurrence without full reorthogonalization, solves one small real
///          tridiagonal projected problem, and always returns its smallest Ritz
///          pair. Numerical breakdown may stop before the requested
///          number of matvecs. The basis is limited by the problem dimension.
/// \throws std::invalid_argument If the problem, initial vector, or iteration count is invalid.
/// \throws std::runtime_error If a complex projection has a non-negligible imaginary diagonal.
/// \tparam Scalar Real or complex local wavefunction scalar with LAPACK coverage.
/// \tparam Vector Opaque local wavefunction type.
/// \tparam Ops Matrix-free vector and effective-Hamiltonian operations.
/// \param ops Matrix-free operations for the fixed local problem.
/// \param initial Current two-site wavefunction used as the starting vector.
/// \param options Fixed local work policy.
/// \param p Working precision of the vectors and local operator.
/// \return Approximate smallest Ritz pair and local-work diagnostics.
template <krylov::LanczosScalar Scalar, class Vector, krylov::KrylovMatrixFreeOperator<Vector, Scalar> Ops>
[[nodiscard]] auto dmrg_lanczos_ground_state(Ops& ops, Vector const& initial,
                                             DmrgLanczosOptions<uni20::make_real_t<Scalar>> const& options = {},
                                             Precision p = native_precision<Scalar>())
    -> DmrgLanczosResult<uni20::make_real_t<Scalar>, Vector>
{
  using Real = uni20::make_real_t<Scalar>;
  require_precision<Scalar>(p);
  (void)p.bit_count();

  if (options.matvec_iterations == 0)
    throw std::invalid_argument("DMRG Lanczos requires at least one matvec iteration");
  std::size_t const problem_dimension = krylov::validate_matrix_free_dimensions(ops, initial, "DMRG Lanczos");
  std::size_t const basis_limit = std::min(problem_dimension, options.matvec_iterations);

  std::vector<Vector> basis;
  std::vector<Real> diagonal;
  std::vector<Real> subdiagonal;
  basis.reserve(basis_limit);
  diagonal.reserve(basis_limit);
  subdiagonal.reserve(basis_limit - 1);

  Vector start = ops.allocate_like(initial);
  krylov::detail::copy_lanczos_start<Scalar>(ops, start, initial, p);
  Real const start_norm = scalar_at_precision<Real>(krylov::norm_or_inner_product<Scalar>(ops, start), p);
  if (!(start_norm > Real{}) || !uni20::isfinite(start_norm))
    throw std::invalid_argument("DMRG Lanczos initial vector must have a finite nonzero norm");
  krylov::detail::normalize<Scalar>(ops, start, start_norm);
  basis.push_back(std::move(start));

  // A later Lanczos direction can nearly cancel the large terms seen
  // earlier. Their rounding errors still enter the projected diagonal.
  Real projection_scale{};
  Real largest_imaginary{};
  Real final_residual_norm{};
  int matvec_count = 0;
  for (std::size_t step = 0; step < basis_limit; ++step)
  {
    Vector residual = ops.allocate_like(basis[step]);
    ops.matvec(residual, basis[step]);
    ++matvec_count;

    Real const previous_beta = step == 0 ? Real{} : subdiagonal[step - 1];
    if (step > 0) ops.axpy(residual, -static_cast<Scalar>(previous_beta), basis[step - 1]);

    if constexpr (uni20::Complex<Scalar>)
    {
      Real const local = scalar_at_precision<Real>(krylov::norm_or_inner_product<Scalar>(ops, residual), p);
      if (!uni20::isfinite(local)) throw std::runtime_error("DMRG Lanczos produced a non-finite action norm");
      projection_scale = std::max(projection_scale, local);
    }
    Scalar const entry = scalar_at_precision<Scalar>(ops.inner_product(basis[step], residual), p);
    if constexpr (uni20::Complex<Scalar>)
      largest_imaginary = std::max(largest_imaginary, uni20::math::abs(uni20::math::imag(entry)));
    Real const alpha = uni20::real(entry);
    diagonal.push_back(alpha);
    ops.axpy(residual, -static_cast<Scalar>(alpha), basis[step]);

    Real const beta = scalar_at_precision<Real>(krylov::norm_or_inner_product<Scalar>(ops, residual), p);
    if (!uni20::isfinite(beta)) throw std::runtime_error("DMRG Lanczos produced a non-finite residual norm");
    final_residual_norm = beta;
    projection_scale = std::max({projection_scale, uni20::math::abs(alpha), beta});
    if (step + 1 == basis_limit || detail::dmrg_lanczos_breakdown(beta, projection_scale)) break;

    krylov::detail::normalize<Scalar>(ops, residual, beta);
    subdiagonal.push_back(beta);
    basis.push_back(std::move(residual));
  }

  if constexpr (uni20::Complex<Scalar>)
  {
    // Hq can be pure rounding noise at a zero mode. Only a later
    // product may reveal the scale, and a one-step solve has none.
    Real const tolerance = Real{100} * uni20::numeric_limits<Real>::epsilon(p) * std::max(Real{1}, projection_scale);
    if (largest_imaginary > tolerance) throw std::runtime_error("DMRG Lanczos received a non-real projected diagonal");
  }

  auto projected = krylov::symmetric_tridiagonal_eigensystem(std::move(diagonal), std::move(subdiagonal), true, p);
  Real const final_coefficient = projected.eigenvectors[basis.size() - 1, 0];

  Vector vector = ops.allocate_like(initial);
  ops.copy(vector, basis.front());
  ops.scal(vector, static_cast<Scalar>(projected.eigenvectors[0, 0]));
  Real correction = scalar_at_precision<Real>(0, p);
  for (std::size_t row = 1; row < basis.size(); ++row)
  {
    Real const coefficient = projected.eigenvectors[row, 0];
    ops.axpy(vector, static_cast<Scalar>(coefficient), basis[row]);
    correction += uni20::math::abs(coefficient);
  }

  // Each basis vector has unit norm. The triangle inequalities bound the
  // correction and the Ritz norm even if orthogonality has been lost.
  Real const norm_lower_bound = uni20::math::abs(projected.eigenvectors[0, 0]) - correction;

  return {.energy = projected.eigenvalues.front(),
          .residual_bound = final_residual_norm * uni20::math::abs(final_coefficient),
          .vector = std::move(vector),
          .iteration_count = static_cast<int>(basis.size()),
          .matvec_count = matvec_count,
          .initial_span_distance_bound =
              correction < norm_lower_bound ? correction / norm_lower_bound : scalar_at_precision<Real>(1, p)};
}

} // namespace uni20::tensor_network
