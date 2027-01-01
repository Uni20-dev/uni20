#pragma once

/**
 * \file gemm_grouped_batch.hpp
 * \ingroup backend_cublas
 * \brief Prepared host parameters for cuBLAS batches of independent, differently shaped GEMMs.
 */

#include <uni20/backend/cublas/gemm.hpp>
#include <uni20/config.hpp>

#include <concepts>
#include <cstddef>
#include <span>
#include <utility>
#include <vector>

namespace uni20::cublas
{

/// \brief Availability of the typed grouped GEMM entry point in the configured provider.
template <class S>
concept GroupedGemmScalar = (std::same_as<S, float> && bool(UNI20_CUBLAS_HAS_SGEMM_GROUPED_BATCHED)) ||
                            (std::same_as<S, double> && bool(UNI20_CUBLAS_HAS_DGEMM_GROUPED_BATCHED));

/// \brief Column-major GEMMs that share all parameters except their three matrix pointers.
template <GroupedGemmScalar S> struct GemmGroup
{
    cublasOperation_t transa;
    cublasOperation_t transb;
    int m;
    int n;
    int k;
    int lda;
    int ldb;
    int ldc;
    S alpha;
    S beta;
    int count = 1;
};

/// \brief Reusable cuBLAS group descriptors. Pointer tables are bound only at submission.
template <GroupedGemmScalar S> class GroupedGemm {
  public:
    explicit GroupedGemm(std::span<GemmGroup<S> const> groups)
    {
      CHECK(std::in_range<int>(groups.size()), groups.size());
      for (auto const& g : groups)
      {
        CHECK(g.count > 0 && g.m > 0 && g.n > 0 && g.k > 0, g.count, g.m, g.n, g.k);
        CHECK(g.lda >= (g.transa == CUBLAS_OP_N ? g.m : g.k) && g.ldb >= (g.transb == CUBLAS_OP_N ? g.k : g.n) &&
                  g.ldc >= g.m,
              g.lda, g.ldb, g.ldc);
        transa_.push_back(g.transa);
        transb_.push_back(g.transb);
        m_.push_back(g.m);
        n_.push_back(g.n);
        k_.push_back(g.k);
        lda_.push_back(g.lda);
        ldb_.push_back(g.ldb);
        ldc_.push_back(g.ldc);
        alpha_.push_back(g.alpha);
        beta_.push_back(g.beta);
        sizes_.push_back(g.count);
        count_ += g.count;
      }
    }

    /// \brief Number of pointers required in each device array.
    [[nodiscard]] std::size_t size() const noexcept { return count_; }

    /// \brief Enqueue the independent products on the leased stream.
    /// \pre The device arrays enumerate each group's matrices consecutively in group order.
    ///      Outputs are disjoint and do not overlap inputs. Arrays, matrices and their CUDA
    ///      access guards must cover all uses on the stream.
    void submit(ExecutionLease& execution, S const* const* a, S const* const* b, S* const* c) const
    {
      if (sizes_.empty()) return;
      auto const routine = [] {
#if UNI20_CUBLAS_HAS_SGEMM_GROUPED_BATCHED
        if constexpr (std::same_as<S, float>) return &cublasSgemmGroupedBatched;
#endif
#if UNI20_CUBLAS_HAS_DGEMM_GROUPED_BATCHED
        if constexpr (std::same_as<S, double>) return &cublasDgemmGroupedBatched;
#endif
      }();
      auto handle = execution.handle().native_handle();
      auto const groups = static_cast<int>(sizes_.size());
      UNI20_EXTERNAL_API_CALL(CUBLAS, cublasGemmGroupedBatched, groups, count_);
      auto const status =
          routine(handle, transa_.data(), transb_.data(), m_.data(), n_.data(), k_.data(), alpha_.data(), a,
                  lda_.data(), b, ldb_.data(), beta_.data(), c, ldc_.data(), groups, sizes_.data());
      check(status, "cublasGemmGroupedBatched", execution.stream().device());
    }

  private:
    std::vector<cublasOperation_t> transa_, transb_;
    std::vector<int> m_, n_, k_, lda_, ldb_, ldc_, sizes_;
    std::vector<S> alpha_, beta_;
    std::size_t count_ = 0;
};

} // namespace uni20::cublas
