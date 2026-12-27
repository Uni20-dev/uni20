/**
 * \file block_tensor_eigh.hpp
 * \ingroup symmetry
 * \brief Staged host and CUDA eigendecompositions of self-adjoint block tensors with unique fusion.
 */
#pragma once

#include <uni20/core/math.hpp>
#include <uni20/linalg/ops/self_adjoint_eigh.hpp>
#include <uni20/linalg/ops/spectral_clusters.hpp>
#include <uni20/symmetry/block_sector_matrix.hpp>
#include <uni20/symmetry/block_tensor_precision.hpp>
#if UNI20_BACKEND_CUSOLVER
#include <uni20/symmetry/block_tensor_svd.hpp>
#endif

#include <algorithm>
#include <array>
#include <cstddef>
#include <memory>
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
template <Real R> struct BlockEighOptions
{
    BlockEighOrder order = BlockEighOrder::Algebraic;
    /// \brief Candidate budget per sector before completing the global cluster. Not available with a gap window.
    std::optional<std::size_t> leading = {};
    linalg::MatrixTriangle triangle = linalg::MatrixTriangle::Upper;
    linalg::EighDriver driver = linalg::EighDriver::Default;
    linalg::ClusterPolicy<R> clusters = {};
};

/// \brief A charge and a zero-based rank within that charge in the requested order.
struct BlockEighStateId
{
    symmetry::QNum sector;
    std::size_t index;

    auto operator==(BlockEighStateId const&) const -> bool = default;
};

/// \brief A signed eigenvalue and its sector-local identity.
template <Real R, class CategoryType = symmetry::BosonicAbelian> struct BlockEighState
{
    using category_type = CategoryType;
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
    PlanarBlockTensor<T> && ImmediateBlockTensorView<T> &&
    std::same_as<typename block_tensor_codomain_t<T>::tuple_type, typename block_tensor_domain_t<T>::tuple_type> &&
    RealOrComplex<block_tensor_value_t<T>> && has_host_sector_eigh<block_tensor_value_t<T>, false>();

#if UNI20_BACKEND_CUSOLVER
template <class T>
concept CudaBlockEighSource =
    CudaSectorSource<T> &&
    std::same_as<typename block_tensor_codomain_t<T>::tuple_type, typename block_tensor_domain_t<T>::tuple_type>;
#else
template <class T>
concept CudaBlockEighSource = false;
#endif

template <class T>
concept BlockEighSource = HostBlockEighSource<T> || CudaBlockEighSource<T>;

// Where a decomposition keeps the eigenvectors of its sectors.
template <class Source> struct BlockEighVectorStorage
{
    using matrix_type = DenseMatrix<block_tensor_value_t<Source>>;
    explicit BlockEighVectorStorage(Source const&) {}
    auto empty() const -> matrix_type { return {}; }
};

#if UNI20_BACKEND_CUSOLVER
template <CudaBlockEighSource Source> struct BlockEighVectorStorage<Source>
{
    using matrix_type = CudaMatrix<block_tensor_value_t<Source>>;
    explicit BlockEighVectorStorage(Source const& tensor) : resources(std::addressof(tensor.allocation_context())) {}
    auto empty() const -> matrix_type { return matrix_type(uninitialized, *resources, 0, 0); }
    cuda::DeviceResources* resources;
};

// The ascending eigenvalues go to the host for ranking. The vectors stay on the device.
template <class Sector, class Source, class Group, class R>
void solve_cuda_eigh_sector(Sector& sector, Source const& tensor, Group const& group, std::size_t count,
                            BlockEighOptions<R> const& options, Precision precision)
{
  auto& resources = tensor.allocation_context();
  auto matrix = assemble_cuda_sector(resources, tensor, group, group, sector.stored_source_keys);
  auto const n = matrix.extent(0), k = static_cast<index_type>(count);
  if (k == 0 || (k < n && options.order == BlockEighOrder::Algebraic))
  {
    auto result = linalg::eigh(matrix, linalg::EigenvalueIndexRange{n - k, n}, options.triangle, precision);
    sector.eigenvalues = to_host(result.eigenvalues);
    sector.eigenvectors = std::move(result.eigenvectors);
    sector.used_selected_range = k > 0;
    return;
  }
  CudaTensor<R, 1> values(uninitialized, resources, n);
  linalg::self_adjoint_eigh(values, matrix, {.triangle = options.triangle}, precision);
  sector.eigenvalues = to_host(values);
  sector.eigenvectors = std::move(matrix);
  sector.used_selected_range = false;
}

// Leading ranks count down through the ascending provider columns. Copy each run of consecutive columns once,
// in either direction.
template <class Output, class Sector, class Fragment>
void write_cuda_eigenvectors(Output& output, Sector const& sector, Fragment const& fragment,
                             std::span<std::size_t const> ranks)
{
  using R = make_real_t<tensor_element_t<Output>>;
  auto const rows = fragment.flattened_extent;
  auto const target_spec = mdspec_of(output);
  auto const source_spec = mdspec_of(sector.eigenvectors);
  std::array const target_strides{static_cast<std::size_t>(target_spec.stride(0)),
                                  static_cast<std::size_t>(target_spec.stride(1))};
  auto const row_stride = static_cast<index_type>(source_spec.stride(0));
  auto const column_stride = static_cast<index_type>(source_spec.stride(1));
  auto column = [&](std::size_t i) { return static_cast<index_type>(sector.columns[ranks[i]]); };
  for (std::size_t first = 0; first < ranks.size();)
  {
    std::size_t end = first + 1;
    index_type const step = end < ranks.size() && column(end) < column(first) ? -1 : 1;
    while (end < ranks.size() && column(end) == column(end - 1) + step)
      ++end;
    auto target = make_cuda_strided_view<2>(output, {rows, end - first}, target_strides, first * target_strides[1]);
    // A signed layout addresses a run in either direction from its lowest column.
    auto const lowest = std::min(column(first), column(end - 1));
    auto const offset = static_cast<index_type>(fragment.sector_offset) * row_stride + lowest * column_stride;
    assign_transform(target, linalg::scale{R{1}},
                     reversed_eigenpairs<2>(sector.eigenvectors, static_cast<std::size_t>(offset),
                                            {static_cast<index_type>(rows), static_cast<index_type>(end - first)},
                                            {row_stride, step * column_stride}));
    first = end;
  }
}
#endif

// Break modulus ties algebraically, so +x precedes -x for x > 0.
template <Real R> bool eigenvalue_precedes(R const& a, R const& b, BlockEighOrder order)
{
  if (order == BlockEighOrder::Modulus && math::abs(a) != math::abs(b)) return math::abs(a) > math::abs(b);
  return a > b;
}
} // namespace detail

/// \brief Owning sector results and globally ranked candidates for repeated selections.
template <detail::BlockEighSource Source> class BlockEighDecomposition {
  public:
    using category_type = block_tensor_category_t<Source>;
    using scalar_type = block_tensor_value_t<Source>;
    using real_type = make_real_t<scalar_type>;
    using matrix_type = typename detail::BlockEighVectorStorage<Source>::matrix_type;
    using codomain_type = block_tensor_codomain_t<Source>;
    using domain_type = block_tensor_domain_t<Source>;
    using block_execution_policy = typename block_tensor_type_t<Source>::storage_policy::block_execution_policy;
    using source_key_type = typename block_tensor_type_t<Source>::key_type;
    using shape = detail::BoundaryBlockShape<codomain_type>;
    using fragment_type = detail::SectorFragment<shape::key_coordinate_count, shape::dense_block_order>;

    /// \brief Provider eigenpairs in ascending order, with ranked candidates mapped to provider columns.
    /// \details The eigenvalues are on the host. The eigenvectors use the storage of the source.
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

    explicit BlockEighDecomposition(Source const& tensor, BlockEighOptions<real_type> settings)
        : symmetry_(tensor.symmetry()), codomain_(tensor.codomain()), domain_(tensor.domain()),
          options_(std::move(settings)), precision_(precision_of(tensor)), vector_storage_(tensor)
    {
      auto const& options = options_;
      linalg::detail::validate_cluster_policy(options.clusters);
      if (options.leading && options.clusters.gap_window > 0)
        throw std::invalid_argument("block_eigh needs the complete spectrum for a gap window, so leave leading unset");
      if (codomain_.spaces() != domain_.spaces())
        throw std::invalid_argument("block_eigh requires equal ordered codomain and domain spaces");
      if (detail::CudaBlockEighSource<Source> && options.driver != linalg::EighDriver::Default)
        throw std::invalid_argument("CUDA block_eigh supports only EighDriver::Default");

      // A single enumeration on both sides makes grouping a change of basis by similarity.
      auto groups = detail::group_sector_fragments(detail::make_sector_fragments(symmetry_, codomain_));
      std::vector<std::size_t> order(groups.size());
      std::iota(order.begin(), order.end(), std::size_t{0});
      std::ranges::stable_sort(order,
                               [&](auto i, auto j) { return groups[i].flattened_extent > groups[j].flattened_extent; });
      sectors_.reserve(groups.size());
      for (auto const& group : groups)
        sectors_.push_back({group.charge, {}, {}, {}, vector_storage_.empty(), {}, false});
      auto const limit = options.leading.value_or(uni20::numeric_limits<std::size_t>::max());
      bool const probe = options.leading && limit && options.clusters.mode != linalg::ClusterMode::Split;
      auto solve = [&](std::size_t i, std::size_t count) {
        auto& group = groups[i];
        auto& sector = sectors_[i];
#if UNI20_BACKEND_CUSOLVER
        if constexpr (detail::CudaBlockEighSource<Source>)
          detail::solve_cuda_eigh_sector(sector, tensor, group, count, options, precision_);
        else
#endif
        {
          auto [matrix, stored] = detail::assemble_host_sector(tensor, group, group, precision_);
          auto const n = group.flattened_extent;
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
            if (count < n && options.order == BlockEighOrder::Algebraic &&
                options.driver == linalg::EighDriver::Default)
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
        }
        sector.columns.resize(sector.eigenvalues.extent(0));
        std::iota(sector.columns.rbegin(), sector.columns.rend(), std::size_t{0});
        if (options.order == BlockEighOrder::Modulus)
          std::ranges::stable_sort(sector.columns, [&](auto a, auto b) {
            return detail::eigenvalue_precedes(sector.eigenvalues[a], sector.eigenvalues[b], options.order);
          });
        // A full solve already has every column. Keep them available until the global cut is known.
        if (!probe) sector.columns.resize(count);
      };

      // Probe one extra rank per sector. The value at the global cut can come from any
      // charge, so decide which probes to extend only after the global merge.
      detail::execute_sector_batch(block_execution_policy{}, order.size(), [&](std::size_t task) {
        auto const i = order[task];
        auto const n = groups[i].flattened_extent;
        solve(i, limit < n ? limit + (probe ? 1 : 0) : n);
      });
      this->rank_candidates();
      if (probe)
      {
        // Drop needs the same evidence as Keep. It moves the final cut, never a local one.
        auto clusters = options.clusters;
        clusters.mode = linalg::ClusterMode::Keep;
        std::vector<std::size_t> needed(groups.size());
        std::size_t end;
        for (;;)
        {
          end = this->prefix_size(limit, clusters);
          std::ranges::fill(needed, limit);
          for (auto const& state : this->spectrum().first(end))
          {
            if (state.id.index < limit) continue;
            // group_sector_fragments stores sectors in canonical charge order.
            auto const sector = std::ranges::lower_bound(sectors_, state.id.sector, {}, &Sector::charge);
            needed[sector - sectors_.begin()] = state.id.index + 1;
          }
          bool extended = false;
          for (auto i : order)
          {
            auto const n = groups[i].flattened_extent;
            auto const count = sectors_[i].columns.size();
            if (needed[i] < count || count == n) continue;
            solve(i, count + std::min(count, n - count));
            extended = true;
          }
          if (!extended) break;
          this->rank_candidates();
        }
        for (auto i : order)
          sectors_[i].columns.resize(std::min(needed[i], sectors_[i].columns.size()));
        // The gap at end is already resolved. After trimming, a different neighbour
        // can round to the other side of the tolerance, so stop later scans here.
        prefix_limit_ = end;
        auto const unused = std::remove_if(spectrum_.begin() + end, spectrum_.end(),
                                           [limit](auto const& state) { return state.id.index >= limit; });
        spectrum_.erase(unused, spectrum_.end());
      }
      for (auto i : order)
        sectors_[i].codomain_fragments = std::move(groups[i].fragments);
    }

    /// \brief Size of the global prefix after resolving the boundary in the decomposition's order.
    [[nodiscard]] std::size_t prefix_size(std::size_t count) const
    {
      if (options_.leading && count > *options_.leading)
        throw std::invalid_argument("select_eigh_states count exceeds the leading rank requested from block_eigh");
      return this->prefix_size(count, options_.clusters);
    }

  private:
    [[nodiscard]] std::size_t prefix_size(std::size_t count, linalg::ClusterPolicy<real_type> const& clusters) const
    {
      auto const size = std::min(spectrum_.size(), prefix_limit_);
      return linalg::detail::clustered_rank(
          size, std::min(count, size),
          [&](std::size_t i) -> real_type {
            auto const& value = spectrum_[i].eigenvalue;
            return options_.order == BlockEighOrder::Modulus ? math::abs(value) : value;
          },
          clusters);
    }

    void rank_candidates()
    {
      spectrum_.clear();
      for (auto const& sector : sectors_)
        for (std::size_t i = 0; i < sector.columns.size(); ++i)
          spectrum_.push_back({{sector.charge, i}, sector.eigenvalues[sector.columns[i]]});
      std::ranges::sort(spectrum_, [&](auto const& a, auto const& b) {
        if (a.eigenvalue != b.eigenvalue)
          return detail::eigenvalue_precedes(a.eigenvalue, b.eigenvalue, options_.order);
        if (auto const order = a.id.sector <=> b.id.sector; order != 0) return order < 0;
        return a.id.index < b.id.index;
      });
    }

  public:
    [[nodiscard]] auto symmetry() const noexcept -> symmetry::Symmetry { return symmetry_; }
    [[nodiscard]] auto codomain() const noexcept -> codomain_type const& { return codomain_; }
    [[nodiscard]] auto domain() const noexcept -> domain_type const& { return domain_; }
    [[nodiscard]] auto working_precision() const noexcept -> Precision { return precision_; }
    [[nodiscard]] auto options() const noexcept -> BlockEighOptions<real_type> const& { return options_; }
    /// \brief Device resources that own the sector eigenvectors and the materialized isometry.
    [[nodiscard]] auto& allocation_context() const noexcept
      requires detail::CudaBlockEighSource<Source>
    {
      return *vector_storage_.resources;
    }
    [[nodiscard]] auto sectors() const noexcept -> std::span<Sector const> { return sectors_; }
    [[nodiscard]] auto spectrum() const noexcept -> std::span<BlockEighState<real_type, category_type> const>
    {
      return spectrum_;
    }

  private:
    symmetry::Symmetry symmetry_;
    codomain_type codomain_;
    domain_type domain_;
    BlockEighOptions<real_type> options_;
    Precision precision_;
    std::vector<Sector> sectors_;
    std::vector<BlockEighState<real_type, category_type>> spectrum_;
    std::size_t prefix_limit_ = uni20::numeric_limits<std::size_t>::max();
    [[no_unique_address]] detail::BlockEighVectorStorage<Source> vector_storage_;
};

/// \brief Factorize a self-adjoint map by charge, completing the cluster crossing the global leading rank.
/// \details A packed CUDA map is solved by cuSOLVER. Its sector eigenvectors stay on the device and only the
///          eigenvalues are copied to the host.
/// \pre The selected triangle defines a self-adjoint matrix in each sector.
/// \throws std::invalid_argument If the ordered boundary spaces differ, if both `leading` and a gap window are set,
///         or for any driver other than `Default` on a CUDA map.
template <detail::BlockEighSource Source>
[[nodiscard]] auto block_eigh(Source const& tensor,
                              BlockEighOptions<make_real_t<block_tensor_value_t<Source>>> options = {})
{
  return BlockEighDecomposition<Source>(tensor, std::move(options));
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
template <Real R, symmetry::UniqueFusionCategory CategoryType>
[[nodiscard]] auto make_eigh_selection(std::span<BlockEighState<R, CategoryType> const> spectrum,
                                       std::span<BlockEighStateId const> requested)
{
  return BlockEighSelection(detail::canonical_sector_selection(spectrum, requested).first);
}

/// \brief Apply the decomposition's ordering and cluster policy globally, or take all candidates if count is omitted.
template <detail::BlockEighSource Source>
[[nodiscard]] auto select_eigh_states(BlockEighDecomposition<Source> const& decomposition,
                                      std::optional<std::size_t> count = {})
{
  auto const spectrum = decomposition.spectrum();
  auto const rank = count ? decomposition.prefix_size(*count) : spectrum.size();
  std::vector<BlockEighStateId> ids;
  for (auto const& state : spectrum.first(rank))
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
/// \details The eigenvectors of a CUDA map stay in its device resources. The eigenvalues are always a host diagonal.
template <detail::BlockEighSource Source>
[[nodiscard]] auto materialize_eigh(BlockEighDecomposition<Source> const& decomposition,
                                    BlockEighSelection const& selection, BlockEighMaterializationOptions options = {})
{
  auto plan = detail::make_sector_selection_plan(decomposition, selection.state_ids(), std::move(options.bond_label),
                                                 [](auto const& sector) { return sector.columns.size(); });
  auto vectors = detail::make_sector_columns(
      decomposition, plan, [](auto& output, auto const& sector, auto const& fragment, auto const& indices) {
#if UNI20_BACKEND_CUSOLVER
        if constexpr (detail::CudaBlockEighSource<Source>)
          detail::write_cuda_eigenvectors(output, sector, fragment, indices);
        else
#endif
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
