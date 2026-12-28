/**
 * \file block_tensor_eigh.hpp
 * \ingroup symmetry
 * \brief Host and CUDA eigendecompositions of self-adjoint block tensors with unique fusion.
 */
#pragma once

#include <uni20/core/math.hpp>
#include <uni20/linalg/backends/cpu/detail/compensated_sum.hpp>
#include <uni20/linalg/ops/self_adjoint_eigh.hpp>
#include <uni20/linalg/ops/spectral_clusters.hpp>
#include <uni20/symmetry/block_sector_matrix.hpp>
#include <uni20/symmetry/block_tensor_precision.hpp>
#if UNI20_BACKEND_CUSOLVER
#include <uni20/symmetry/block_tensor_svd.hpp>
#include <uni20/tensor/allocate_like.hpp>
#include <uni20/tensor/copy.hpp>
#include <uni20/tensor/diagonal.hpp>
#include <uni20/tensor/reductions.hpp>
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

template <HostBlockEighSource Source>
auto host_truncated_eigh(Source const& input, BlockEighOptions<make_real_t<block_tensor_value_t<Source>>> settings,
                         std::size_t limit);

// Only CUDA sectors need a second copy of the eigenvalues for the diagonal map.
template <class Source> struct BlockEighStorage
{
    using matrix_type = DenseMatrix<block_tensor_value_t<Source>>;
    struct device_values_type
    {};
    explicit BlockEighStorage(Source const&) {}
    auto empty_values() const -> device_values_type { return {}; }
    auto empty() const -> matrix_type { return {}; }
};

#if UNI20_BACKEND_CUSOLVER
template <CudaBlockEighSource Source> struct BlockEighStorage<Source>
{
    using matrix_type = CudaMatrix<block_tensor_value_t<Source>>;
    using device_values_type = CudaTensor<make_real_t<block_tensor_value_t<Source>>, 1>;
    auto empty_values() const -> device_values_type { return device_values_type(uninitialized, *resources, 0); }
    explicit BlockEighStorage(Source const& tensor) : resources(std::addressof(tensor.allocation_context())) {}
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
    sector.device_eigenvalues = std::move(result.eigenvalues);
    sector.eigenvalues = to_host(sector.device_eigenvalues);
    sector.eigenvectors = std::move(result.eigenvectors);
    sector.used_selected_range = k > 0;
    return;
  }
  sector.device_eigenvalues = CudaTensor<R, 1>(uninitialized, resources, n);
  linalg::self_adjoint_eigh(sector.device_eigenvalues, matrix, {.triangle = options.triangle}, precision);
  sector.eigenvalues = to_host(sector.device_eigenvalues);
  sector.eigenvectors = std::move(matrix);
  sector.used_selected_range = false;
}

// Values and vectors follow the same consecutive runs through the ascending provider columns.
template <class Sector, class Write>
void for_each_eigenpair_run(Sector const& sector, std::span<std::size_t const> ranks, Write write)
{
  auto column = [&](std::size_t i) { return static_cast<index_type>(sector.columns[ranks[i]]); };
  for (std::size_t first = 0; first < ranks.size();)
  {
    std::size_t end = first + 1;
    index_type const step = end < ranks.size() && column(end) < column(first) ? -1 : 1;
    while (end < ranks.size() && column(end) == column(end - 1) + step)
      ++end;
    // A signed layout addresses a run in either direction from its lowest column.
    auto const lowest = std::min(column(first), column(end - 1));
    write(first, end - first, lowest, step);
    first = end;
  }
}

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
  for_each_eigenpair_run(sector, ranks, [&](std::size_t first, std::size_t count, index_type lowest, index_type step) {
    auto target = make_cuda_strided_view<2>(output, {rows, count}, target_strides, first * target_strides[1]);
    auto const offset = static_cast<index_type>(fragment.sector_offset) * row_stride + lowest * column_stride;
    assign_transform(target, linalg::scale{R{1}},
                     reversed_eigenpairs<2>(sector.eigenvectors, static_cast<std::size_t>(offset),
                                            {static_cast<index_type>(rows), static_cast<index_type>(count)},
                                            {row_stride, step * column_stride}));
  });
}

template <class Output, class Sector>
void write_cuda_eigenvalues(Output& output, Sector const& sector, std::span<std::size_t const> ranks)
{
  using R = tensor_element_t<Output>;
  for_each_eigenpair_run(sector, ranks, [&](std::size_t first, std::size_t count, index_type lowest, index_type step) {
    auto target = make_cuda_strided_view<1>(output, {count}, {1}, first);
    assign_transform(target, linalg::scale{R{1}},
                     reversed_eigenpairs<1>(sector.device_eigenvalues, static_cast<std::size_t>(lowest),
                                            {static_cast<index_type>(count)}, {step}));
  });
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
    using matrix_type = typename detail::BlockEighStorage<Source>::matrix_type;
    using codomain_type = block_tensor_codomain_t<Source>;
    using domain_type = block_tensor_domain_t<Source>;
    using block_execution_policy = typename block_tensor_type_t<Source>::storage_policy::block_execution_policy;
    using source_key_type = typename block_tensor_type_t<Source>::key_type;
    using shape = detail::BoundaryBlockShape<codomain_type>;
    using fragment_type = detail::SectorFragment<shape::key_coordinate_count, shape::dense_block_order>;

    /// \brief Provider eigenpairs in ascending order, with ranked candidates mapped to provider columns.
    /// \details CUDA sectors keep both arrays on the device and a copy of the eigenvalues on the host.
    struct Sector
    {
        symmetry::QNum charge;
        std::vector<fragment_type> codomain_fragments;
        std::vector<source_key_type> stored_source_keys;
        Tensor<real_type, 1> eigenvalues;
        matrix_type eigenvectors;
        std::vector<std::size_t> columns;
        bool used_selected_range;
        [[no_unique_address]] typename detail::BlockEighStorage<Source>::device_values_type device_eigenvalues;
    };

    explicit BlockEighDecomposition(Source const& tensor, BlockEighOptions<real_type> settings)
        : BlockEighDecomposition(tensor, std::move(settings), Unsolved{})
    {
      auto const& options = options_;
      // A single enumeration on both sides makes grouping a change of basis by similarity.
      auto groups = detail::group_sector_fragments(detail::make_sector_fragments(symmetry_, codomain_));
      auto order = this->prepare_sectors(groups);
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
        this->rank_sector(sector);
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
    template <detail::HostBlockEighSource A>
    friend auto detail::host_truncated_eigh(A const&, BlockEighOptions<make_real_t<block_tensor_value_t<A>>>,
                                            std::size_t);
    struct Unsolved
    {};
    BlockEighDecomposition(Source const& tensor, BlockEighOptions<real_type> settings, Unsolved)
        : symmetry_(tensor.symmetry()), codomain_(tensor.codomain()), domain_(tensor.domain()),
          options_(std::move(settings)), precision_(precision_of(tensor)), storage_(tensor)
    {
      auto const& options = options_;
      linalg::detail::validate_cluster_policy(options.clusters);
      if (options.leading && options.clusters.gap_window > 0)
        throw std::invalid_argument("block_eigh needs the complete spectrum for a gap window, so leave leading unset");
      if (codomain_.spaces() != domain_.spaces())
        throw std::invalid_argument("block_eigh requires equal ordered codomain and domain spaces");
      if (detail::CudaBlockEighSource<Source> && options.driver != linalg::EighDriver::Default)
        throw std::invalid_argument("CUDA block_eigh supports only EighDriver::Default");
    }

    auto prepare_sectors(auto const& groups)
    {
      std::vector<std::size_t> order(groups.size());
      std::iota(order.begin(), order.end(), std::size_t{0});
      std::ranges::stable_sort(order,
                               [&](auto i, auto j) { return groups[i].flattened_extent > groups[j].flattened_extent; });
      sectors_.reserve(groups.size());
      for (auto const& group : groups)
        sectors_.push_back({group.charge, {}, {}, {}, storage_.empty(), {}, false, storage_.empty_values()});
      return order;
    }

    void rank_sector(Sector& sector)
    {
      sector.columns.resize(sector.eigenvalues.extent(0));
      std::iota(sector.columns.rbegin(), sector.columns.rend(), std::size_t{0});
      if (options_.order == BlockEighOrder::Modulus)
        std::ranges::stable_sort(sector.columns, [&](auto a, auto b) {
          return detail::eigenvalue_precedes(sector.eigenvalues[a], sector.eigenvalues[b], options_.order);
        });
    }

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
      return *storage_.resources;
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
    [[no_unique_address]] detail::BlockEighStorage<Source> storage_;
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

namespace detail
{
template <BlockEighSource Source>
auto make_eigenvectors(BlockEighDecomposition<Source> const& decomposition, SectorSelectionPlan const& plan)
{
  return make_sector_columns(decomposition, plan,
                             [](auto& output, auto const& sector, auto const& fragment, auto const& indices) {
#if UNI20_BACKEND_CUSOLVER
                               if constexpr (detail::CudaBlockEighSource<Source>)
                                 detail::write_cuda_eigenvectors(output, sector, fragment, indices);
                               else
#endif
                                 detail::write_host_sector_columns(
                                     output, fragment, indices, [&](index_type row, std::size_t index) -> auto const& {
                                       return sector.eigenvectors[row, sector.columns[index]];
                                     });
                             });
}

template <class Decomposition>
auto host_eigenvalues(Decomposition const& decomposition, SectorSelectionPlan const& plan)
{
  return make_host_sector_diagonal(decomposition, plan, [](auto const& sector, std::size_t index) {
    return sector.eigenvalues[sector.columns[index]];
  });
}

template <BlockEighSource Source>
auto eigh_factors(BlockEighDecomposition<Source> const& decomposition, SectorSelectionPlan const& plan)
{
  auto values = [&] {
#if UNI20_BACKEND_CUSOLVER
    if constexpr (CudaBlockEighSource<Source>)
      return make_sector_diagonal<CudaStorage>(decomposition, plan,
                                               [](auto& diagonal, auto const& sector, auto const& ranks) {
                                                 write_cuda_eigenvalues(diagonal, sector, ranks);
                                               });
    else
#endif
      return host_eigenvalues(decomposition, plan);
  }();
  return linalg::SelfAdjointEighResult{std::move(values), make_eigenvectors(decomposition, plan)};
}

template <class Decomposition>
auto eigh_plan(Decomposition const& decomposition, BlockEighSelection const& selection, std::string label = {})
{
  return make_sector_selection_plan(decomposition, selection.state_ids(), std::move(label),
                                    [](auto const& sector) { return sector.columns.size(); });
}
} // namespace detail

/// \brief Split just the chosen columns and their signed eigenvalues into blocks.
/// \details The eigenvectors of a CUDA map stay in its device resources. The eigenvalues are always a host diagonal.
template <detail::BlockEighSource Source>
[[nodiscard]] auto materialize_eigh(BlockEighDecomposition<Source> const& decomposition,
                                    BlockEighSelection const& selection, BlockEighMaterializationOptions options = {})
{
  auto plan = detail::eigh_plan(decomposition, selection, std::move(options.bond_label));
  auto vectors = detail::make_eigenvectors(decomposition, plan);
  auto values = detail::host_eigenvalues(decomposition, plan);
  return BlockEighMaterialization<decltype(vectors), decltype(values)>{std::move(vectors), std::move(values)};
}

namespace linalg
{
/// \brief Solver options shared by the complete and truncated eigendecompositions of a block map.
struct BlockEighSolverOptions
{
    BlockEighOrder order = BlockEighOrder::Algebraic;
    MatrixTriangle triangle = MatrixTriangle::Upper;
    EighDriver driver = EighDriver::Default;
};

/// \brief Global target rank and treatment of a cluster crossing the cut.
template <Real R> struct EighTruncationPolicy
{
    std::size_t maximum_retained_extent = uni20::numeric_limits<std::size_t>::max();
    ClusterPolicy<R> clusters = {};
};

/// \brief Rank before and after the cut, relative discarded weight and signed change due to clustering.
template <Real R> struct EighTruncationInfo
{
    std::size_t available_rank;
    std::size_t retained_rank;
    /// \brief Discarded trace fraction in algebraic order or squared norm fraction in modulus order.
    /// \details For a nonempty proper cut in algebraic order, an eigenvalue below the negative rounding
    ///          tolerance gives NaN. A partial CUDA solve tests the remaining trace for uncomputed values.
    R discarded_weight;
    std::ptrdiff_t cluster_adjustment;
};

/// \brief Owning diagonal and isometry on the source device, followed by host statistics.
template <class Values, class Vectors, class Info> struct TruncatedEighResult
{
    Values eigenvalues;
    Vectors eigenvectors;
    Info truncation;
};
} // namespace linalg

namespace detail
{
#if UNI20_BACKEND_CUSOLVER
template <class Vector, class R> R scaled_cuda_trace(Vector const& diagonal, R scale)
{
  using Scalar = tensor_element_t<Vector>;
  using Accessor = typename decltype(mdspec_of(diagonal))::accessor_type;
  if constexpr (!std::same_as<Accessor, cuda::CudaPointerAccessor<Scalar const>>)
  {
    // The reduction reads raw entries. Resolve a conjugating view on its own device first.
    return scaled_cuda_trace(make_tensor(diagonal), scale);
  }
  else
  {
    auto const n = diagonal.extent(0);
    if (scale <= numeric_limits<R>::max() / static_cast<R>(n)) return uni20::real(sum_host(diagonal)) / scale;

    // The eigenvalues can be representable even when their trace is not.
    auto work = make_tensor_like(uninitialized, diagonal, n);
    R const unit = math::sqrt(scale);
    assign_transform(work, linalg::scale{R{1} / unit}, diagonal);
    return uni20::real(sum_host(work)) / (scale / unit);
  }
}

// Only CUDA can omit eigenvalues. Reduce its diagonal fragments on the source device.
template <CudaBlockEighSource Source, class Sector, class R, class Sum>
void add_eigh_trace(Source const& input, Sector const& sector, R const& scale, Sum& sum)
{
  auto const keys = input.stored_keys();
  for (auto const& fragment : sector.codomain_fragments)
  {
    block_tensor_key_t<Source> const key{concatenate_coordinates(fragment.coordinates, fragment.coordinates)};
    auto const found = std::ranges::lower_bound(keys, key);
    if (found == keys.end() || *found != key || fragment.flattened_extent == 0) continue;
    auto block = input.block_by_ordinal(static_cast<std::size_t>(found - keys.begin()));
    auto diagonal = [&] {
      if constexpr (ColumnMajorSectorBlock<decltype(block)>)
      {
        auto const n = fragment.flattened_extent;
        auto matrix = sector_matrix_view(block, n, n);
        return diagonal_view<0, 1>(matrix);
      }
      else
        return diagonal_view<0, 1>(block);
    }();
    sum.add(scaled_cuda_trace(diagonal, scale));
  }
}
#endif

template <BlockEighSource Source>
auto eigh_statistics([[maybe_unused]] Source const& input, BlockEighDecomposition<Source> const& decomposition,
                     [[maybe_unused]] SectorSelectionPlan const& plan, std::size_t limit, std::size_t retained)
{
  using R = typename BlockEighDecomposition<Source>::real_type;
  using Sum = linalg::backends::cpu::detail::CompensatedRealSum<R>;
  auto const p = decomposition.working_precision();
  auto const zero = scalar_at_precision<R>(0, p);
  bool const modulus = decomposition.options().order == BlockEighOrder::Modulus;

  // The provider arrays are ascending and include probes trimmed from the ranked candidates.
  // Their endpoints give the largest computed magnitude across the whole map.
  R magnitude = zero;
  for (auto const& sector : decomposition.sectors())
  {
    auto const& values = sector.eigenvalues;
    auto const count = values.extent(0);
    if (count == 0) continue;
    magnitude = std::max({magnitude, math::abs(values[0]), math::abs(values[count - 1])});
  }
  R const scale = magnitude == zero ? scalar_at_precision<R>(1, p) : magnitude;
  Sum total, discarded;
  bool negative = false;
  std::size_t available = 0;
  if constexpr (HostBlockEighSource<Source>)
  {
    // Every host eigenvalue is available. Sum the discarded part directly
    // from the small end of the global ranking, even for a rank-zero cut.
    auto const spectrum = decomposition.spectrum();
    available = spectrum.size();
    for (std::size_t j = available; j > 0; --j)
    {
      R const ratio = spectrum[j - 1].eigenvalue / scale;
      R const weight = modulus ? ratio * ratio : ratio;
      total.add(weight);
      if (j > retained) discarded.add(weight);
    }
    if (!modulus)
      for (auto const& sector : decomposition.sectors())
      {
        auto const n = sector.eigenvalues.extent(0);
        R const relative = 8 * numeric_limits<R>::epsilon(p) * scalar_at_precision<R>(n, p);
        if (n && sector.eigenvalues[0] < -relative * magnitude) negative = true;
      }
  }
#if UNI20_BACKEND_CUSOLVER
  else
  {
    for (std::size_t i = 0; i < decomposition.sectors().size(); ++i)
    {
      auto const& sector = decomposition.sectors()[i];
      auto const n = static_cast<std::size_t>(sector.eigenvectors.extent(0));
      auto const computed = static_cast<std::size_t>(sector.eigenvalues.extent(0));
      auto const kept = plan.sector_indices[i].size();
      available += n;

      // A global prefix is a prefix in every charge. Include unused probes, even when the
      // public candidate list has been trimmed. Only a partial solve needs a trace difference.
      Sum omitted;
      if (computed < n) add_eigh_trace(input, sector, scale, omitted);
      for (std::size_t j = 0; j < computed; ++j)
      {
        auto const column = modulus ? sector.columns[j] : computed - 1 - j;
        R const ratio = sector.eigenvalues[column] / scale;
        R const weight = modulus ? ratio * ratio : ratio;
        total.add(weight);
        if (j >= kept) discarded.add(weight);
        if (computed < n) omitted.add(-weight);
      }
      if (computed < n)
      {
        total.add(omitted.value());
        discarded.add(omitted.value());
      }
      if (!modulus && computed != 0)
      {
        // Allow 8 n eps M for Gram formation, diagonalization and trace subtraction.
        // n is this sector's dimension and M covers all sectors. The remaining trace is already scaled.
        auto const& least = sector.eigenvalues[0];
        R const relative = 8 * numeric_limits<R>::epsilon(p) * scalar_at_precision<R>(n, p);
        if (least < -relative * magnitude || (computed < n && omitted.value() < -relative * (magnitude / scale)))
          negative = true;
      }
    }
  }
#endif
  R weight = zero;
  if (retained == 0)
  {
    if (negative || total.value() != zero) weight = scalar_at_precision<R>(1, p);
  }
  else if (retained < available && negative)
  {
    if constexpr (has_runtime_precision_v<R>)
      weight = R("nan", p);
    else
      weight = numeric_limits<R>::quiet_NaN();
  }
  else if (retained < available && total.value() != zero)
    weight = std::max(zero, discarded.value()) / total.value();
  auto const target = std::min(available, limit);
  return linalg::EighTruncationInfo<R>{.available_rank = available,
                                       .retained_rank = retained,
                                       .discarded_weight = weight,
                                       .cluster_adjustment =
                                           static_cast<std::ptrdiff_t>(retained) - static_cast<std::ptrdiff_t>(target)};
}

// The reduced triangles live in the private sector work matrices until
// selection. Only the final factors escape this operation.
template <HostBlockEighSource Source>
auto host_truncated_eigh(Source const& input, BlockEighOptions<make_real_t<block_tensor_value_t<Source>>> settings,
                         std::size_t limit)
{
  using D = BlockEighDecomposition<Source>;
  using S = typename D::scalar_type;
  using R = typename D::real_type;
  using namespace linalg::lapack_detail;
  D d(input, std::move(settings), typename D::Unsolved{});
  auto groups = group_sector_fragments(make_sector_fragments(d.symmetry_, d.codomain_));
  auto order = d.prepare_sectors(groups);
  std::vector<EighReduction<S>> reductions(groups.size());
  auto const uplo = lapack_triangle(d.options_.triangle);
  execute_sector_batch(typename D::block_execution_policy{}, order.size(), [&](std::size_t task) {
    auto const i = order[task];
    auto& group = groups[i];
    auto& sector = d.sectors_[i];
    auto [matrix, keys] = assemble_host_sector(input, group, group, d.precision_);
    auto const n = group.flattened_extent;
    sector.stored_source_keys = std::move(keys);
    sector.codomain_fragments = std::move(group.fragments);
    sector.eigenvalues = Tensor<R, 1>(uninitialized, n);
    sector.eigenvectors = std::move(matrix);
    if (n == 0) return;
    auto a = linalg::blas::try_lapack_writable_matrix(sector.eigenvectors.mdspan());
    if (!a) throw std::length_error("block eigensolver dimensions exceed LAPACK integer range");
    if (auto const workspace = try_selected_eigh_plan(n))
    {
      reduce_eigh(*a, uplo, sector.eigenvalues.data(), reductions[i], *workspace);
      sector.used_selected_range = true;
    }
    else
    {
      // SYEV/HEEV use linear workspace and overwrite the original triangle with the full basis.
      finite_eigh_triangle_norm(*a, uplo);
      linalg::self_adjoint_eigh(sector.eigenvalues, sector.eigenvectors, {.triangle = d.options_.triangle},
                                d.precision_);
    }
    d.rank_sector(sector);
  });
  d.rank_candidates();
  auto selection = select_eigh_states(d, limit);
  auto plan = eigh_plan(d, selection);
  auto info = eigh_statistics(input, d, plan, limit, selection.state_ids().size());
  auto values = host_eigenvalues(d, plan);

  execute_sector_batch(typename D::block_execution_policy{}, order.size(), [&](std::size_t task) {
    auto const i = order[task];
    auto& sector = d.sectors_[i];
    if (!sector.used_selected_range) return;
    auto const& indices = plan.sector_indices[i];
    auto matrix = std::move(sector.eigenvectors);
    auto state = std::move(reductions[i]);
    if (indices.empty()) return;
    // Store the retained vectors in rank order. In modulus order they can
    // come from both ends of the ascending provider spectrum.
    sector.eigenvectors = DenseMatrix<S>(uninitialized, matrix.extent(0), indices.size());
    auto a = linalg::blas::try_lapack_writable_matrix(matrix.mdspan());
    auto z = linalg::blas::try_lapack_writable_matrix(sector.eigenvectors.mdspan());
    transform_eigh(*a, uplo, state, *z, [&](std::size_t j) { return sector.columns[indices[j]]; });
  });
  // Transformed columns follow local rank. Full bases remain in ascending provider order.
  auto vectors =
      make_sector_columns(d, plan, [](auto& output, auto const& sector, auto const& fragment, auto const& indices) {
        write_host_sector_columns(output, fragment, indices, [&](index_type row, std::size_t rank) -> auto const& {
          return sector.eigenvectors[row, sector.used_selected_range ? rank : sector.columns[rank]];
        });
      });
  return linalg::TruncatedEighResult{std::move(values), std::move(vectors), std::move(info)};
}
} // namespace detail

namespace linalg
{
/// \brief Decompose a self-adjoint block map into a signed real diagonal and an isometry on the source device.
/// \pre The chosen triangle defines a self-adjoint map on equal ordered boundary spaces.
/// \return Eigenvalues first, followed by eigenvectors in matching order within each charge.
template <uni20::detail::BlockEighSource Source>
[[nodiscard]] auto eigh(Source const& input, BlockEighSolverOptions options = {})
{
  auto decomposition =
      block_eigh(input, {.order = options.order, .triangle = options.triangle, .driver = options.driver});
  auto plan = uni20::detail::eigh_plan(decomposition, select_eigh_states(decomposition));
  return uni20::detail::eigh_factors(decomposition, plan);
}

/// \brief Keep a global prefix of the block eigensystem, resolving clusters across charges.
/// \details Algebraic order is for positive semidefinite maps and measures discarded trace. Use modulus
///          order for signed spectra to measure discarded squared norm. A zero map has zero discarded weight.
///          For a nonempty proper cut, algebraic order reports NaN for a negative eigenvalue beyond
///          roundoff. The host sums the entire discarded spectrum from the small end. A partial CUDA
///          solve uses the remaining sector trace, where positive terms can mask a negative one.
/// \return Signed real diagonal, matching isometry and truncation statistics.
template <uni20::detail::BlockEighSource Source>
[[nodiscard]] auto truncated_eigh(Source const& input,
                                  EighTruncationPolicy<make_real_t<block_tensor_value_t<Source>>> policy = {},
                                  BlockEighSolverOptions options = {})
{
  auto const limit = policy.maximum_retained_extent;
  std::optional<std::size_t> leading;
  if constexpr (uni20::detail::HostBlockEighSource<Source>)
  {
    using R = make_real_t<block_tensor_value_t<Source>>;
    if constexpr (std::same_as<R, float> || std::same_as<R, double>)
      if (options.driver == EighDriver::Default && limit != uni20::numeric_limits<std::size_t>::max())
        return uni20::detail::host_truncated_eigh(
            input, {.order = options.order, .triangle = options.triangle, .clusters = std::move(policy.clusters)},
            limit);
  }
  else if (options.order == BlockEighOrder::Algebraic && policy.clusters.gap_window == 0 &&
           limit != uni20::numeric_limits<std::size_t>::max())
  {
    leading = limit;
    if (limit == 0)
    {
      // Trace alone cannot distinguish the zero map from a nonzero traceless map.
      // One leading eigenvalue per sector suffices, without cluster lookahead.
      leading = 1;
      policy.clusters.mode = ClusterMode::Split;
    }
  }
  auto decomposition = block_eigh(input, {.order = options.order,
                                          .leading = leading,
                                          .triangle = options.triangle,
                                          .driver = options.driver,
                                          .clusters = std::move(policy.clusters)});
  auto const selection = select_eigh_states(decomposition, limit);
  auto plan = uni20::detail::eigh_plan(decomposition, selection);
  auto info = uni20::detail::eigh_statistics(input, decomposition, plan, limit, selection.state_ids().size());
  auto [values, vectors] = uni20::detail::eigh_factors(decomposition, plan);
  return TruncatedEighResult{std::move(values), std::move(vectors), std::move(info)};
}
} // namespace linalg
} // namespace uni20
