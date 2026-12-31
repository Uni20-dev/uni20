#pragma once

/**
 * \file geev_input.hpp
 * \ingroup linalg
 * \brief Common input check for native and packed host nonsymmetric eigenproblems.
 */

#include <uni20/backend/lapack/lapack_error.hpp>
#include <uni20/common/trace.hpp>
#include <uni20/core/math.hpp>
#include <uni20/core/types.hpp>

namespace uni20::linalg::lapack_detail
{
// Nonfinite entries can trigger a provider argument error or destroy
// the conjugate-pair structure needed to unpack real eigenvectors.
template <class Matrix> void check_geev_input(Matrix const& matrix)
{
  for (uni20::index_type j = 0; j < matrix.extent(1); ++j)
    for (uni20::index_type i = 0; i < matrix.extent(0); ++i)
      if (!uni20::isfinite(matrix[i, j]))
        tracer::raise(lapack::LapackError("geev", -4, "input matrix contains a nonfinite value"));
}
} // namespace uni20::linalg::lapack_detail
