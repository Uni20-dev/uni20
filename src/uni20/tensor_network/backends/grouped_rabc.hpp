#pragma once

/**
 * \file grouped_rabc.hpp
 * \ingroup tensor_network
 * \brief Compile independent waves of a right-first contraction into cuBLAS grouped GEMMs.
 */

#include <uni20/config.hpp>

#if UNI20_BACKEND_CUBLAS
#include <uni20/backend/cublas/gemm_grouped_batch.hpp>
#include <uni20/backend/cuda/stream_allocation.hpp>
#include <uni20/storage/cuda_storage.hpp>
#include <uni20/tensor/cuda_access.hpp>

#include <algorithm>
#include <concepts>
#include <cstddef>
#include <span>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

namespace uni20::tensor_network::detail
{

template <class S> class GroupedRabc;

template <cublas::GroupedGemmScalar S> class GroupedRabc<S> {
    using group_type = cublas::GemmGroup<S>;

    // Only ordinals survive preparation. A moved environment and a fresh
    // Krylov vector can both have different storage on the next application.
    std::vector<cublas::GroupedGemm<S>> waves_;
    std::vector<std::size_t> order_;
    std::vector<S const*> pointers_;

    // Packed blocks can share a ledger. Acquire each buffer once and hold
    // the write guard for every intermediate across both phases.
    struct Bindings
    {
        cuda::DeviceResources& resources;
        cuda::Stream const& stream;
        std::vector<cuda::ReadAccess<S>> reads = {};
        std::vector<cuda::WriteAccess<S>> writes = {};
        std::unordered_map<cuda::CudaBuffer<S> const*, S const*> inputs = {};
        std::unordered_map<cuda::CudaBuffer<S> const*, S*> outputs = {};

        template <bool Write, class Block> auto bind(Block&& block) -> std::conditional_t<Write, S*, S const*>
        {
          auto spec = mdspec_of(block);
          using spec_type = decltype(spec);
          using T = typename spec_type::element_type;
          if constexpr (std::same_as<typename spec_type::accessor_type, cuda::CudaPointerAccessor<T>> &&
                        std::same_as<std::remove_const_t<T>, S> &&
                        std::same_as<std::remove_cvref_t<decltype(spec.data_descriptor())>, cuda::CudaBufferView<T>> &&
                        requires { spec.mapping().stride(0); })
          {
            auto const& mapping = spec.mapping();
            if (!mapping.is_strided() || (spec.extent(0) > 1 && mapping.stride(0) != 1) ||
                (spec.extent(1) > 1 && mapping.stride(1) != spec.extent(0)))
              return nullptr;
            auto view = spec.data_descriptor();
            auto& buffer = view.buffer();
            if (&buffer.resources() != &resources) return nullptr;
            uni20::detail::validate_cuda_descriptor_range(spec);
            if constexpr (Write)
            {
              if (inputs.contains(&buffer)) return nullptr;
              auto [it, inserted] = outputs.try_emplace(&buffer);
              if (inserted) it->second = writes.emplace_back(buffer.write_synchronized_with(stream)).data();
              return it->second + view.element_offset();
            }
            else
            {
              if (outputs.contains(&buffer)) return nullptr;
              auto [it, inserted] = inputs.try_emplace(&buffer);
              if (inserted) it->second = reads.emplace_back(buffer.read_synchronized_with(stream)).data();
              return it->second + view.element_offset();
            }
          }
          else
            return nullptr;
        }

        void complete()
        {
          cuda::AccessCompletion completion(stream);
          for (auto& access : reads)
            completion.release(access);
          for (auto& access : writes)
            completion.release(access);
        }
    };

  public:
    template <class Groups, class Terms, class A, class B, class C>
    void prepare(Groups const& groups, Terms const& terms, std::span<std::size_t const> offsets, A const& a, B const& b,
                 C const& c)
    {
      // Four independent first products were sufficient to amortize the
      // pointer upload even at the ends of a spin-chain sweep.
      if (groups.size() < 4 || !std::in_range<int>(groups.size()) || !std::in_range<int>(terms.size())) return;
      std::vector<group_type> jobs;
      jobs.reserve(groups.size());
      order_.reserve(terms.size());
      auto append = [&](auto rows, auto cols, auto inner, bool transpose, S alpha, S beta) {
        if (rows <= 0 || cols <= 0 || inner <= 0 || !std::in_range<int>(rows) || !std::in_range<int>(cols) ||
            !std::in_range<int>(inner))
          return false;
        auto const m = static_cast<int>(rows), n = static_cast<int>(cols), k = static_cast<int>(inner);
        jobs.push_back(
            {CUBLAS_OP_N, transpose ? CUBLAS_OP_T : CUBLAS_OP_N, m, n, k, m, transpose ? n : k, m, alpha, beta});
        return true;
      };

      // Every B C^T is independent. Each subsequent wave contains at most
      // one A (B C^T) update per output, in the original accumulation order.
      for (auto const& g : groups)
      {
        auto const& lhs = b.block_by_ordinal(g.b_ordinal);
        if (!append(lhs.extent(0), c.block_by_ordinal(g.c_ordinal).extent(0), lhs.extent(1), true, S{1}, S{})) return;
      }
      waves_.emplace_back(jobs);
      std::vector<std::vector<std::size_t>> by_depth;
      for (std::size_t r = 0; r + 1 < offsets.size(); ++r)
      {
        auto const length = offsets[r + 1] - offsets[r];
        if (length == 0) return;
        if (by_depth.size() < length) by_depth.resize(length);
        for (std::size_t j = 0; j < length; ++j)
          by_depth[j].push_back(offsets[r] + j);
      }
      for (auto const& wave : by_depth)
      {
        jobs.clear();
        for (auto i : wave)
        {
          auto const& t = terms[i];
          auto const& lhs = a.block_by_ordinal(t.a_ordinal);
          if (!append(lhs.extent(0), c.block_by_ordinal(t.c_ordinal).extent(0), lhs.extent(1), false, t.coefficient,
                      i == offsets[t.r_ordinal] ? S{} : S{1}))
            return;
          order_.push_back(i);
        }
        waves_.emplace_back(jobs);
      }
      pointers_.resize(3 * (groups.size() + terms.size()));
    }

    template <class Groups, class Terms, class Products, class Output, class A, class B, class C>
    bool try_apply(Groups const& groups, Terms const& terms, Products& products, Output& output, A const& a, B const& b,
                   C const& c)
    {
      if (pointers_.empty()) return false;
      auto& resources = mdspec_of(products.front()).data_descriptor().buffer().resources();
      if (!resources.device().capabilities().memory_pools_supported) return false;
      cuda::ScopedDevice guard(resources.device().ordinal());
      auto execution = cublas::execution_pool(resources).acquire();
      auto const& stream = execution.stream();
      Bindings bindings{resources, stream};
      auto const count = groups.size() + terms.size();
      auto lhs = pointers_.data();
      auto rhs = lhs + count;
      auto dst = rhs + count;
      for (std::size_t i = 0; i < groups.size(); ++i)
      {
        auto const& g = groups[i];
        lhs[i] = bindings.template bind<false>(b.block_by_ordinal(g.b_ordinal));
        rhs[i] = bindings.template bind<false>(c.block_by_ordinal(g.c_ordinal));
        dst[i] = bindings.template bind<true>(products[i]);
        if (!lhs[i] || !rhs[i] || !dst[i]) return false;
      }
      auto j = groups.size();
      for (auto i : order_)
      {
        auto const& t = terms[i];
        lhs[j] = bindings.template bind<false>(a.block_by_ordinal(t.a_ordinal));
        rhs[j] = dst[t.first_product];
        dst[j] = bindings.template bind<true>(output.block_by_ordinal(t.r_ordinal));
        if (!lhs[j] || !dst[j]) return false;
        ++j;
      }

      cuda::StreamAllocation<S*> table(stream, pointers_.size(), true);
      cuda::check(cudaMemcpyAsync(table.data(), pointers_.data(), pointers_.size() * sizeof(S*), cudaMemcpyHostToDevice,
                                  stream.native_handle()),
                  "upload grouped GEMM pointers", stream.device());
      // Wait for the pointer upload before the next call can rebind the
      // host table. This also waits for the producers queued by the guards.
      // The GEMMs below can still run after this call returns.
      stream.synchronize();
      std::size_t offset = 0;
      for (auto const& wave : waves_)
      {
        auto ptr = table.data() + offset;
        wave.submit(execution, ptr, ptr + count, ptr + 2 * count);
        offset += wave.size();
      }
      bindings.complete();
      return true;
    }
};

} // namespace uni20::tensor_network::detail
#endif
