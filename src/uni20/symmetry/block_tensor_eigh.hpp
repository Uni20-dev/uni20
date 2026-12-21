/**
 * \file block_tensor_eigh.hpp
 * \ingroup symmetry
 * \brief Staged eigendecomposition of self-adjoint bosonic Abelian block tensors.
 */
#pragma once

#include <uni20/core/math.hpp>
#include <uni20/linalg/ops/self_adjoint_eigh.hpp>
#include <uni20/symmetry/block_sector_matrix.hpp>
#include <uni20/symmetry/block_tensor_precision.hpp>

#include <algorithm>
#include <cstddef>
#include <numeric>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace uni20
{
/// \brief Rank eigenstates by decreasing signed value or decreasing absolute value.
enum class BlockEighOrder
{
  Algebraic,
  Modulus
};

/// \brief Options for the eigensystems computed before global selection.
struct BlockEighOptions
{
    BlockEighOrder order = BlockEighOrder::Algebraic;
    std::optional<std::size_t> leading = {}; ///< Maximum candidates per sector. Omit for the complete spectrum.
    linalg::MatrixTriangle triangle = linalg::MatrixTriangle::Upper;
    linalg::EighDriver driver = linalg::EighDriver::Default;
};

/// \brief A charge and a zero-based rank within that charge in the requested order.
struct BlockEighStateId
{
    symmetry::QNum sector;
    std::size_t index;

    auto operator==(BlockEighStateId const&) const -> bool = default;
};

/// \brief A signed eigenvalue and its sector-local identity.
template <Real R> struct BlockEighState
{
    using category_type = symmetry::BosonicAbelian;
    BlockEighStateId id;
    R eigenvalue;
};

namespace detail
{
template <RealOrComplex S, bool Selected> consteval bool has_host_sector_eigh()
{
  using matrix = DenseMatrix<S>;
  using values = Tensor<make_real_t<S>, 1>;
  using a = decltype(mdspec_of(std::declval<matrix&>()));
  using w = decltype(mdspec_of(std::declval<values&>()));
  using namespace linalg;
  if constexpr (Selected)
  {
    using selector = decltype(select_backend_for_storage<HostStorage>(selected_self_adjoint_eigh_op{}));
    if constexpr (has_runtime_precision_v<S>)
      return probe_dispatch_kernel_types<selector, selected_self_adjoint_eigh_op, w&, a&, a&, Precision>() !=
             KernelTypeAcceptance::no;
    else
      return probe_dispatch_kernel_types<selector, selected_self_adjoint_eigh_op, w&, a&, a&>() !=
             KernelTypeAcceptance::no;
  }
  else
  {
    using selector = decltype(linalg::detail::select_self_adjoint_eigh_backend<matrix>(MatrixTriangle::Upper));
    if constexpr (has_runtime_precision_v<S>)
      return probe_dispatch_kernel_types<selector, self_adjoint_eigh_op, w&, a&, Precision>() !=
             KernelTypeAcceptance::no;
    else
      return probe_dispatch_kernel_types<selector, self_adjoint_eigh_op, w&, a&>() != KernelTypeAcceptance::no;
  }
}

template <class T>
concept HostBlockEighSource =
    BosonicAbelianBlockTensor<T> && ImmediateBlockTensorView<T> &&
    std::same_as<typename block_tensor_codomain_t<T>::tuple_type, typename block_tensor_domain_t<T>::tuple_type> &&
    RealOrComplex<block_tensor_value_t<T>> && has_host_sector_eigh<block_tensor_value_t<T>, false>();

// Break modulus ties algebraically, so +x precedes -x for x > 0.
template <Real R> bool eigenvalue_precedes(R const& a, R const& b, BlockEighOrder order)
{
  if (order == BlockEighOrder::Modulus && math::abs(a) != math::abs(b)) return math::abs(a) > math::abs(b);
  return a > b;
}
} // namespace detail

/// \brief Owning sector results and globally ranked candidates for repeated selections.
template <detail::HostBlockEighSource Source> class BlockEighDecomposition {
  public:
    using category_type = block_tensor_category_t<Source>;
    using scalar_type = block_tensor_value_t<Source>;
    using real_type = make_real_t<scalar_type>;
    using matrix_type = DenseMatrix<scalar_type>;
    using codomain_type = block_tensor_codomain_t<Source>;
    using domain_type = block_tensor_domain_t<Source>;
    using block_execution_policy = typename block_tensor_type_t<Source>::storage_policy::block_execution_policy;
    using source_key_type = typename block_tensor_type_t<Source>::key_type;
    using shape = detail::BoundaryBlockShape<codomain_type>;
    using fragment_type = detail::SectorFragment<shape::key_coordinate_count, shape::dense_block_order>;

    /// \brief Provider eigenpairs in ascending order, with ranked candidates mapped to provider columns.
    struct Sector
    {
        symmetry::QNum charge;
        std::vector<fragment_type> codomain_fragments;
        std::vector<source_key_type> stored_source_keys;
        Tensor<real_type, 1> eigenvalues;
        matrix_type eigenvectors;
        std::vector<std::size_t> columns;
        bool used_selected_range;
    };

    explicit BlockEighDecomposition(Source const& tensor, BlockEighOptions options)
        : symmetry_(tensor.symmetry()), codomain_(tensor.codomain()), domain_(tensor.domain()), options_(options),
          precision_(precision_of(tensor))
    {
      if (codomain_.spaces() != domain_.spaces())
        throw std::invalid_argument("block_eigh requires equal ordered codomain and domain spaces");

      // A single enumeration on both sides makes grouping a change of basis by similarity.
      auto groups = detail::group_sector_fragments(detail::make_sector_fragments(symmetry_, codomain_));
      std::vector<std::size_t> order(groups.size());
      std::iota(order.begin(), order.end(), std::size_t{0});
      std::ranges::stable_sort(order,
                               [&](auto i, auto j) { return groups[i].flattened_extent > groups[j].flattened_extent; });
      sectors_.resize(groups.size());
      detail::execute_sector_batch(block_execution_policy{}, order.size(), [&](std::size_t task) {
        auto const i = order[task];
        auto& group = groups[i];
        auto [matrix, stored] = detail::assemble_host_sector(tensor, group, group, precision_);
        auto const n = group.flattened_extent;
        auto const count = std::min(n, options.leading.value_or(n));
        auto& sector = sectors_[i];
        sector.charge = group.charge;
        sector.codomain_fragments = std::move(group.fragments);
        sector.stored_source_keys = std::move(stored);
        sector.used_selected_range = false;
        if (count == 0)
        {
          sector.eigenvalues = Tensor<real_type, 1>(0, precision_);
          sector.eigenvectors = matrix_type(n, 0, precision_);
          return;
        }

        if constexpr (detail::has_host_sector_eigh<scalar_type, true>())
        {
          if (count < n && options.order == BlockEighOrder::Algebraic && options.driver == linalg::EighDriver::Default)
          {
            linalg::EigenvalueIndexRange const range{static_cast<index_type>(n - count), static_cast<index_type>(n)};
            auto result = linalg::eigh(matrix, range, options.triangle, precision_);
            sector.eigenvalues = std::move(result.eigenvalues);
            sector.eigenvectors = std::move(result.eigenvectors);
            sector.used_selected_range = true;
          }
        }
        if (!sector.used_selected_range)
        {
          // The assembled matrix is private work storage. Reuse it for the full set of columns.
          linalg::self_adjoint_eigh(sector.eigenvalues, matrix,
                                    {.triangle = options.triangle, .driver = options.driver}, precision_);
          sector.eigenvectors = std::move(matrix);
        }
        sector.columns.resize(sector.eigenvalues.extent(0));
        std::iota(sector.columns.rbegin(), sector.columns.rend(), std::size_t{0});
        if (options.order == BlockEighOrder::Modulus)
          std::ranges::stable_sort(sector.columns, [&](auto a, auto b) {
            return detail::eigenvalue_precedes(sector.eigenvalues[a], sector.eigenvalues[b], options.order);
          });
        sector.columns.resize(count);
      });

      for (auto const& sector : sectors_)
        for (std::size_t i = 0; i < sector.columns.size(); ++i)
          spectrum_.push_back({{sector.charge, i}, sector.eigenvalues[sector.columns[i]]});
      std::ranges::sort(spectrum_, [&](auto const& a, auto const& b) {
        if (a.eigenvalue != b.eigenvalue) return detail::eigenvalue_precedes(a.eigenvalue, b.eigenvalue, options.order);
        if (a.id.sector != b.id.sector) return a.id.sector.raw_code() < b.id.sector.raw_code();
        return a.id.index < b.id.index;
      });
    }

    [[nodiscard]] auto symmetry() const noexcept -> symmetry::Symmetry { return symmetry_; }
    [[nodiscard]] auto codomain() const noexcept -> codomain_type const& { return codomain_; }
    [[nodiscard]] auto domain() const noexcept -> domain_type const& { return domain_; }
    [[nodiscard]] auto working_precision() const noexcept -> Precision { return precision_; }
    [[nodiscard]] auto options() const noexcept -> BlockEighOptions { return options_; }
    [[nodiscard]] auto sectors() const noexcept -> std::span<Sector const> { return sectors_; }
    [[nodiscard]] auto spectrum() const noexcept -> std::span<BlockEighState<real_type> const> { return spectrum_; }

  private:
    symmetry::Symmetry symmetry_;
    codomain_type codomain_;
    domain_type domain_;
    BlockEighOptions options_;
    Precision precision_;
    std::vector<Sector> sectors_;
    std::vector<BlockEighState<real_type>> spectrum_;
};

/// \brief Factorize a host self-adjoint map by charge, retaining at most \c leading candidates per sector.
/// \pre The selected triangle defines a self-adjoint matrix in each sector.
/// \throws std::invalid_argument If the ordered boundary spaces differ.
template <detail::HostBlockEighSource Source>
[[nodiscard]] auto block_eigh(Source const& tensor, BlockEighOptions options = {})
{
  return BlockEighDecomposition<Source>(tensor, options);
}

/// \brief Selected sector-local ranks in global spectrum order.
class BlockEighSelection {
  public:
    explicit BlockEighSelection(std::vector<BlockEighStateId> ids) : ids_(std::move(ids)) {}
    [[nodiscard]] auto state_ids() const noexcept -> std::span<BlockEighStateId const> { return ids_; }

  private:
    std::vector<BlockEighStateId> ids_;
};

/// \brief Validate an arbitrary set of state identities, including per-charge selections.
template <Real R>
[[nodiscard]] auto make_eigh_selection(std::span<BlockEighState<R> const> spectrum,
                                       std::span<BlockEighStateId const> requested)
{
  return BlockEighSelection(detail::canonical_sector_selection(spectrum, requested).first);
}

/// \brief Select the first \c count candidates globally, or the entire spectrum if omitted.
template <Real R>
[[nodiscard]] auto select_eigh_states(std::span<BlockEighState<R> const> spectrum,
                                      std::optional<std::size_t> count = {})
{
  std::vector<BlockEighStateId> ids;
  for (auto const& state : spectrum.first(std::min(spectrum.size(), count.value_or(spectrum.size()))))
    ids.push_back(state.id);
  return BlockEighSelection(std::move(ids));
}

/// \brief Name the shared bond of the isometry and diagonal eigenvalue tensor.
struct BlockEighMaterializationOptions
{
    std::string bond_label = {};
};

/// \brief Selected isometry from the bond to the original codomain and signed diagonal on that bond.
template <class Vectors, class Values> struct BlockEighMaterialization
{
    Vectors eigenvectors;
    Values eigenvalues;
};

/// \brief Split just the chosen columns and their signed eigenvalues into blocks.
template <detail::HostBlockEighSource Source>
[[nodiscard]] auto materialize_eigh(BlockEighDecomposition<Source> const& decomposition,
                                    BlockEighSelection const& selection, BlockEighMaterializationOptions options = {})
{
  auto plan = detail::make_sector_selection_plan(decomposition, selection.state_ids(), std::move(options.bond_label),
                                                 [](auto const& sector) { return sector.columns.size(); });
  auto vectors = detail::make_sector_columns(
      decomposition, plan, [](auto& output, auto const& sector, auto const& fragment, auto const& indices) {
        detail::write_host_sector_columns(output, fragment, indices,
                                          [&](index_type row, std::size_t index) -> auto const& {
                                            return sector.eigenvectors[row, sector.columns[index]];
                                          });
      });
  auto values = detail::make_sector_diagonal(decomposition, plan, [](auto const& sector, std::size_t index) {
    return sector.eigenvalues[sector.columns[index]];
  });
  return BlockEighMaterialization<decltype(vectors), decltype(values)>{std::move(vectors), std::move(values)};
}
} // namespace uni20
