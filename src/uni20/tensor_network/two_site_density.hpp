/**
 * \file two_site_density.hpp
 * \ingroup tensor_network
 * \brief Directional density matrices and projection of a two-site DMRG center.
 */

#pragma once

#include <uni20/linalg/ops/gemm.hpp>
#include <uni20/linalg/ops/self_adjoint_eigh.hpp>
#include <uni20/symmetry/block_tensor_eigh.hpp>
#include <uni20/tensor/allocate_like.hpp>
#include <uni20/tensor_network/two_site_split.hpp>

#include <algorithm>
#include <cstddef>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace uni20::tensor_network::detail
{
// Form the reduced density matrix on the side that must become isometric.
// Selection divides by the total squared norm of the computed spectrum.
template <class Matrix> auto density_basis(Matrix const& center, MpsSweepDirection direction, Precision p)
{
  using S = tensor_element_t<Matrix>;
  using R = make_real_t<S>;
  bool const left = direction == MpsSweepDirection::left_to_right;
  auto const d = center.extent(left ? 0 : 1);
  auto basis = make_tensor_like(uninitialized, center, p, d, d);
  auto transpose = permute<1, 0>(center);
  auto const one = scalar_at_precision<S>(1, p);
  auto const zero = scalar_at_precision<S>(0, p);
  if (left)
    linalg::gemm(basis, one, center, uni20::conj(transpose), zero, p);
  else
    linalg::gemm(basis, one, uni20::conj(transpose), center, zero, p);

  auto values = [&] {
    if constexpr (ImmediateTensorView<Matrix>)
    {
      Tensor<R, 1> eigenvalues(uninitialized, d, p);
      constexpr auto driver = LapackScalar<S> ? linalg::EighDriver::DivideAndConquer : linalg::EighDriver::Default;
      linalg::self_adjoint_eigh(eigenvalues, basis, {.driver = driver}, p);
      return eigenvalues;
    }
#if UNI20_BACKEND_CUSOLVER
    else
    {
      auto& resources = mdspec_of(basis).data_descriptor().buffer().resources();
      CudaTensor<R, 1> eigenvalues(uninitialized, resources, d);
      linalg::self_adjoint_eigh(eigenvalues, basis, {}, p);
      return to_host(eigenvalues);
    }
#endif
  }();

  // A rectangular center has min(m,n) paired states. Discard the
  // dimensional excess even when rounding has given it a small positive value.
  auto const rank = std::min(center.extent(0), center.extent(1));
  std::vector<R> schmidt_values;
  schmidt_values.reserve(static_cast<std::size_t>(rank));
  auto const zero_eigenvalue = scalar_at_precision<R>(0, p);
  for (index_type j = 0; j < rank; ++j)
  {
    R const lambda = values[d - 1 - j];
    if (!uni20::isfinite(lambda)) throw std::runtime_error("nonfinite two-site density eigenvalue");
    schmidt_values.push_back(math::sqrt(std::max(lambda, zero_eigenvalue)));
  }
  return std::pair{std::move(basis), std::move(schmidt_values)};
}

// Global selection keeps a prefix in each sector. Reverse only those columns
// of the ascending eigensystem, then contract with the original center. This
// also covers retained zero singular values without division by sigma.
template <class Matrix>
void project_density_sector(Matrix& center, Matrix& basis, MpsSweepDirection direction, index_type k, Precision p)
{
  using S = tensor_element_t<Matrix>;
  bool const left = direction == MpsSweepDirection::left_to_right;
  auto const d = basis.extent(0);
  auto iso = make_tensor_like(uninitialized, basis, p, left ? d : k, left ? k : d);
  if constexpr (ImmediateTensorView<Matrix>)
  {
    for (index_type j = 0; j < k; ++j)
      for (index_type i = 0; i < d; ++i)
      {
        if (left)
          iso[i, j] = basis[i, d - 1 - j];
        else
          iso[j, i] = uni20::conj(basis[i, d - 1 - j]);
      }
  }
#if UNI20_BACKEND_CUSOLVER
  else
  {
    using uni20::detail::reversed_eigenpairs;
    auto const offset = static_cast<std::size_t>((d - k) * d);
    auto const identity = linalg::scale{make_real_t<S>{1}};
    if (left)
      assign_transform(iso, identity, reversed_eigenpairs<2>(basis, offset, {d, k}, {1, -d}));
    else
    {
      assign_transform(iso, identity, reversed_eigenpairs<2>(basis, offset, {k, d}, {-d, 1}));
      if constexpr (Complex<S>) conjugate_inplace(iso);
    }
  }
#endif

  auto rest = make_tensor_like(uninitialized, center, p, left ? k : center.extent(0), left ? center.extent(1) : k);
  auto transpose = permute<1, 0>(iso);
  auto const one = scalar_at_precision<S>(1, p);
  auto const zero = scalar_at_precision<S>(0, p);
  if (left)
    linalg::gemm(rest, one, uni20::conj(transpose), center, zero, p);
  else
    linalg::gemm(rest, one, center, uni20::conj(transpose), zero, p);
  basis = std::move(iso);
  center = std::move(rest);
}

template <class Output, class Matrix>
void copy_density_fragment(Output& output, Matrix const& matrix, std::size_t row, std::size_t column)
{
  if constexpr (ImmediateTensorView<Matrix>)
  {
    for (index_type j = 0; j < output.extent(1); ++j)
      for (index_type i = 0; i < output.extent(0); ++i)
        output[i, j] = matrix[row + i, column + j];
  }
#if UNI20_BACKEND_CUSOLVER
  else
  {
    auto const rows = static_cast<std::size_t>(matrix.extent(0));
    auto fragment = uni20::detail::make_const_cuda_strided_view<2>(
        matrix, {static_cast<std::size_t>(output.extent(0)), static_cast<std::size_t>(output.extent(1))}, {1, rows},
        row + column * rows);
    uni20::copy(output, fragment);
  }
#endif
}

// A bond-local decomposition borrows the repartitioned boundary. Selection
// reads only its spectrum. Only an accepted solve projects and scatters sites.
template <class Source> struct TwoSiteDensity
{
    using scalar_type = block_tensor_value_t<Source>;
    using real_type = make_real_t<scalar_type>;
    using category_type = block_tensor_category_t<Source>;
    using codomain_type = block_tensor_codomain_t<Source>;
    using domain_type = block_tensor_domain_t<Source>;
    using storage_type = typename block_tensor_type_t<Source>::storage_policy;
    using matrix_type = Tensor<scalar_type, 2, typename storage_type::leaf_storage_policy>;
    using input_type =
        typename decltype(uni20::detail::svd_sector_inputs(std::declval<Source const&>(), {}))::value_type;
    using state_type = BlockSvdState<real_type, category_type>;

    struct Sector
    {
        symmetry::QNum charge;
        decltype(input_type::domain.fragments) domain_fragments;
        decltype(input_type::codomain.fragments) codomain_fragments;
        matrix_type center;
        matrix_type basis;
        std::vector<real_type> schmidt_values;
    };

    Source const& source;
    std::vector<Sector> results;
    std::vector<state_type> states = {};

    auto symmetry() const { return source.symmetry(); }
    decltype(auto) codomain() const { return source.codomain(); }
    decltype(auto) domain() const { return source.domain(); }
    Precision working_precision() const { return precision_of(source); }
    decltype(auto) allocation_context() const
      requires(!ImmediateBlockTensorView<Source>)
    {
      return source.allocation_context();
    }
    auto sectors() const -> std::span<Sector const> { return results; }
    auto spectrum() const -> std::span<state_type const> { return states; }
};

template <class Source, class Inputs, class Measurements, class Event>
auto decompose_density(Source const& source, Inputs& inputs, MpsSweepDirection direction, Measurements& measurements,
                       Event batch_event)
{
  using Density = TwoSiteDensity<Source>;
  auto const p = precision_of(source);
  auto solve = [&](std::size_t i) {
    auto& [domain, codomain] = inputs[i];
    auto matrix = [&] {
      if constexpr (ImmediateBlockTensorView<Source>)
        return uni20::detail::assemble_host_sector(source, codomain, domain, p).first;
#if UNI20_BACKEND_CUSOLVER
      else
      {
        std::vector<typename block_tensor_type_t<Source>::key_type> keys;
        return uni20::detail::assemble_cuda_sector(source.allocation_context(), source, domain, codomain, keys);
      }
#endif
    }();
    auto [basis, schmidt_values] = density_basis(matrix, direction, p);
    return typename Density::Sector{.charge = domain.charge,
                                    .domain_fragments = std::move(domain.fragments),
                                    .codomain_fragments = std::move(codomain.fragments),
                                    .center = std::move(matrix),
                                    .basis = std::move(basis),
                                    .schmidt_values = std::move(schmidt_values)};
  };
  using Policy = typename Density::storage_type::block_execution_policy;
  Density density{source, uni20::detail::factorize_matrix_sectors(Policy{}, inputs, measurements, batch_event, solve)};
  for (auto const& sector : density.sectors())
    for (std::size_t j = 0; j < sector.schmidt_values.size(); ++j)
      density.states.push_back(
          {.id = {.sector = sector.charge, .index = j}, .singular_value = sector.schmidt_values[j]});
  uni20::detail::sort_svd_spectrum(density.states);
  return density;
}

template <SparseBlockStorage OutputStorage, class Source>
auto materialize_density_split(TwoSiteDensity<Source>&& density,
                               BlockSvdSelection<typename TwoSiteDensity<Source>::real_type> const& selection,
                               MpsSweepDirection direction, std::string bond_label)
{
  if (selection.state_ids().empty()) throw std::invalid_argument("two-site MPS split requires a retained state");
  auto plan =
      uni20::detail::make_sector_selection_plan(density, selection.state_ids(), std::move(bond_label),
                                                [](auto const& sector) { return sector.schmidt_values.size(); });
  auto const p = density.working_precision();
  using Policy = typename TwoSiteDensity<Source>::storage_type::block_execution_policy;
  uni20::detail::execute_sector_batch(Policy{}, density.results.size(), [&](std::size_t i) {
    auto const k = static_cast<index_type>(plan.sector_indices[i].size());
    auto& sector = density.results[i];
    if (k != 0) project_density_sector(sector.center, sector.basis, direction, k, p);
  });

  bool const left = direction == MpsSweepDirection::left_to_right;
  auto first = uni20::detail::make_sector_columns(
      density, plan, [&](auto& output, auto const& sector, auto const& fragment, auto const&) {
        copy_density_fragment(output, left ? sector.basis : sector.center, fragment.sector_offset, 0);
      });
  auto second = uni20::detail::make_sector_rows(
      density, plan, [&](auto& output, auto const& sector, auto const& fragment, auto const&) {
        copy_density_fragment(output, left ? sector.center : sector.basis, 0, fragment.sector_offset);
      });
  auto values = uni20::detail::make_host_sector_diagonal(
      density, plan, [](auto const& sector, std::size_t index) { return sector.schmidt_values[index]; });
  return make_two_site_split<OutputStorage>(first, second, std::move(values), selection.truncation(), direction);
}
} // namespace uni20::tensor_network::detail
