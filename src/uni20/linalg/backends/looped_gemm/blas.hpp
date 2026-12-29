#pragma once

/**
 * \file blas.hpp
 * \brief One host batch over all free-index tuples of a looped contraction.
 */

#include <uni20/config.hpp>
#if UNI20_BACKEND_BLAS
#include <uni20/linalg/contraction_strides.hpp>
#include <uni20/linalg/ops/gemm_batch.hpp>

#include <algorithm>
#include <array>
#include <functional>
#include <span>
#include <vector>

namespace uni20::linalg::detail::looped_gemm_contraction_backend
{

// The contraction planner has proved the complete output mapping unique.
// A standalone gemm_batch_op does not carry this guarantee.
struct Schedule
{
    std::span<extent_strides<3> const> outer;
    std::size_t products;
    std::size_t participants;
    std::size_t groups = std::min(products, participants);
    bool submitted = false;

    static std::size_t concurrency();

    // Repair can reduce the range count after the scheduler has been queried.
    [[nodiscard]] bool tile_entries() const { return groups < participants; }

    template <class S, std::size_t Rank> static Schedule make(LoopedContractionGemmPlan<Rank> const& plan)
    {
      auto const products = plan.batch_count * plan.batch.count;
      auto const& [m, n] = plan.gemm.output.extents;
      auto const k = plan.gemm.lhs.extents[1];
      double const work = static_cast<double>(products) * m * n * k;
      auto const participants = products > 1 && work >= blas::detail::gemm_parallel_threshold<S> ? concurrency() : 1;
      return {{plan.outer.data(), plan.outer.size()}, products, participants};
    }

    // Offsets are in output, lhs, rhs order. Each range owns its scratch.
    // The two flags indicate changes of input matrix within that range.
    using Product = std::function<void(std::size_t, std::array<index_type, 3> const&, bool, bool)>;
    void run(gemm_batch_op batch, std::size_t reuse, Product const& product);
};

// Keep explicit provider-only requests and selectors with other providers in order.
template <class S, class... Entries> consteval int conjugation_crossover(backend_list<Entries...> const&)
{
  constexpr bool reference = (std::same_as<Entries, CpuReferenceBackend> || ...);
  constexpr bool direct = (std::same_as<Entries, blas_backend::UniformBlasBackend> || ...);
  constexpr bool repair = (std::same_as<Entries, LayoutRepair<BlasBackend>> || ...);
  constexpr bool builtin =
      ((std::same_as<Entries, LapackBackend> || std::same_as<Entries, CpuTilingBackend> ||
        std::same_as<Entries, CpuReferenceBackend> || std::same_as<Entries, LayoutRepair<BlasBackend>> ||
        std::same_as<Entries, blas_backend::UniformBlasBackend>) &&
       ...);
  if (!blas::detail::native_gemm<S> || !builtin || !reference || (!direct && !repair)) return 0;
  // OpenBLAS 0.3.26, one thread on polaron, 64 complex products. Native R
  // first beat indexed GEMM at order 4 and a conjugating gather plus GEMM at 5.
  return direct && blas::detail::gemm_has_conj_no_trans<S> ? 4 : 5;
}

template <class S, class C, class A, class B>
bool small_conjugate_product(int crossover, C const& c, A const& a, B const& b)
{
  // The indexed loop also pays per output element. Charging two extra terms
  // per dot product improved the choice for short reductions on polaron and ryzen.
  double const work = static_cast<double>(c.extent(0)) * c.extent(1) * (a.extent(1) + 2.0);
  if (work >= crossover * crossover * (crossover + 2)) return false;
  auto const output = blas::try_mdspan_matrix_metadata(c);
  auto const lhs = blas::try_mdspan_matrix_metadata(a);
  auto const rhs = blas::try_mdspan_matrix_metadata(b);
  // Preserve the strided path and any conjugations that lower to a portable C.
  return output && lhs && rhs &&
         (!blas::detail::gemm_input_supported<S>(*output, *lhs, false) ||
          !blas::detail::gemm_input_supported<S>(*output, *rhs, false));
}

// Keep the provider's position and eligibility in the first batch dispatch.
// Only a successful whole-loop submission consumes the remaining tuples.
template <class Backend> struct Scheduled : Backend
{
    Schedule& schedule;
};

template <class Backend> auto scheduled(Backend entry, Schedule& schedule)
{
  using Blas = blas_backend::UniformBlasBackend;
  if constexpr (std::same_as<Backend, Blas>
#if UNI20_HAS_BLIS_GEMM
                || std::same_as<Backend, PortableGemmBatchBackend<Blas>>
#endif
                || std::same_as<Backend, PortableGemmBatchBackend<LayoutRepair<BlasBackend>>>)
    return Scheduled<Backend>{entry, schedule};
  else
    return entry;
}

template <class C, class S, class A, class B>
KernelAttempt try_kernel(Scheduled<blas_backend::UniformBlasBackend> backend, gemm_batch_op batch, C& c, S alpha, A& a,
                         B& b, S beta)
{
  backend.layout = blas::detail::prepare_gemm_metadata<S>(c, a, b);
  if (backend.schedule.groups == 1)
    return blas_backend::submit_batch<false>(*backend.layout, batch, c, alpha, a, b, beta);
  if (!backend.layout->has_work) return backend.layout->attempt;
  backend.schedule.run(batch, 0, [&](std::size_t, auto const& offsets, bool, bool) {
    auto entry = blas::detail::bind_gemm<S>(*backend.layout, c.data_handle() + offsets[0], a.data_handle() + offsets[1],
                                            b.data_handle() + offsets[2]);
    if (backend.schedule.tile_entries())
      blas::detail::execute_gemm(entry, alpha, beta);
    else
      blas::detail::execute_whole_gemm(entry, alpha, beta);
  });
  return KernelAttempt::success;
}

#if UNI20_HAS_BLIS_GEMM
template <class C, class S, class A, class B>
KernelAttempt try_kernel(Scheduled<PortableGemmBatchBackend<blas_backend::UniformBlasBackend>> backend,
                         gemm_batch_op batch, C& c, S alpha, A& a, B& b, S beta)
{
  auto& layout = backend.gemm_backend.layout;
  if (!layout) layout = blas::detail::prepare_gemm_metadata<S>(c, a, b);
  if (backend.schedule.groups == 1) return blas_backend::submit_batch<true>(*layout, batch, c, alpha, a, b, beta);
  return blas_backend::try_strided_gemm<S>(layout->attempt, c, a, b, [&](auto cs, auto as, auto bs) {
    backend.schedule.run(batch, 0, [&](std::size_t, auto const& offsets, bool, bool) {
      blas_backend::execute_strided_gemm<S>(mdspan_needs_conjugation_v<A>, mdspan_needs_conjugation_v<B>, cs,
                                            c.data_handle() + offsets[0], alpha, as, a.data_handle() + offsets[1], bs,
                                            b.data_handle() + offsets[2], beta, backend.schedule.tile_entries());
    });
  });
}
#endif

using ScheduledRepair = Scheduled<PortableGemmBatchBackend<LayoutRepair<BlasBackend>>>;

template <class C, class S, class A, class B>
KernelAttempt try_kernel_with_transfers(ScheduledRepair const& backend, gemm_batch_op const& batch,
                                        std::vector<KernelOperandTransfer>* transfers, C& c, S alpha, A& a, B& b,
                                        S beta)
{
  auto& schedule = backend.schedule;
  auto const repair = backend.gemm_backend;
  return blas_backend::with_gemm_repair(
      repair, transfers, c, alpha, a, b, beta, [&](blas_backend::GemmRepair const& plan) {
        schedule.groups = std::min(schedule.groups, repair.scratch_limit_bytes / plan.bytes);
        std::vector<blas_backend::GemmScratch<C, A, B>> scratch;
        scratch.reserve(schedule.groups);
        for (std::size_t i = 0; i < schedule.groups; ++i)
          scratch.emplace_back(c, a, b, plan);

        std::size_t const reuse = plan.lhs.gather ? 1 : plan.rhs.gather ? 2 : 0;
        schedule.run(batch, reuse, [&](std::size_t group, auto const& offsets, bool new_a, bool new_b) {
          scratch[group].execute(plan, gemm_batch::slice(c, offsets[0]), alpha, gemm_batch::slice(a, offsets[1]),
                                 gemm_batch::slice(b, offsets[2]), beta,
                                 {.gather_lhs = new_a, .gather_rhs = new_b, .tile = schedule.tile_entries()});
        });
      });
}

template <class C, class S, class A, class B>
KernelAttempt try_kernel(ScheduledRepair const& backend, gemm_batch_op const& batch, C& c, S alpha, A& a, B& b, S beta)
{
  return try_kernel_with_transfers(backend, batch, nullptr, c, alpha, a, b, beta);
}
} // namespace uni20::linalg::detail::looped_gemm_contraction_backend

#endif // UNI20_BACKEND_BLAS
