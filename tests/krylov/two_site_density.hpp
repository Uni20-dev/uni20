#pragma once

#include "../numerics/scalar_precision_context.hpp"
#include <uni20/tensor_network/two_site_dmrg.hpp>

#include <gtest/gtest.h>

#include <random>
#include <utility>
#include <vector>

namespace uni20::test
{
// Use the same centers on the CPU and GPU. Download only the two installed
// sites for independent reconstruction and isometry checks.
template <class P, class Leaf = HostStorage> struct DensityCase
{
    using S = typename P::scalar_type;
    using R = typename P::real_type;
    using Direction = tensor_network::MpsSweepDirection;
    using Method = tensor_network::DmrgTruncationMethod;
    using Options = tensor_network::TwoSiteDmrgOptions<R>;
    using Event = tensor_network::TwoSiteDmrgPerformanceEvent;
    using Center =
        tensor_network::TwoSiteCenter<S, BlockSpace, LocalSpace, LocalSpace, BlockSpace, PackedCompleteBlockStorage<>>;

    symmetry::Symmetry sym{"N:U(1)"};
    symmetry::QNum q0 = symmetry::QNum::identity(sym);
    symmetry::QNum q1 = symmetry::make_qnum(sym, {{"N", 1}});
    symmetry::QNum q2 = symmetry::make_qnum(sym, {{"N", 2}});

    auto solve(Center const& input, Direction direction, Options const& options,
               R const& distance_bound = P::real(1)) const
    {
      using namespace tensor_network;
      using Storage = PackedSparseBlockStorage<Leaf>;
      using CenterStorage = PackedCompleteBlockStorage<Leaf>;
      using Mps = FiniteMps<S, BlockSpace, LocalSpace, Storage>;
      using Site = MpsSite<S, BlockSpace, LocalSpace, BlockSpace>;
      auto const& out = input.codomain();
      BlockSpace bond(sym, {{q0, 1}}, "old-bond");
      Site a(sym, Codomain{out.template space<0>(), out.template space<1>()}, Domain{bond}, {}, P::precision());
      Site b(sym, Codomain{bond, out.template space<2>()}, input.domain(), {}, P::precision());
      std::vector<typename Mps::site_type> sites;
      sites.push_back(tensor_network::detail::materialize_local_block_tensor<Storage, false>(a));
      sites.push_back(tensor_network::detail::materialize_local_block_tensor<Storage, false>(b));
      Mps mps(std::move(sites));
      auto center = tensor_network::detail::materialize_local_block_tensor<CenterStorage, true>(input);
      auto driver = tensor_network::detail::dmrg_svd_driver<CenterStorage, S>(options.svd_driver);
      TwoSiteDmrgPerformanceMeasurements stats;
      auto [installed, method] =
          tensor_network::detail::truncate_dmrg_bond(mps, 0, center, distance_bound, direction, options, driver, stats);
      EXPECT_EQ(stats[Event::factor_materialization].count, 1);
      EXPECT_EQ(method, stats[Event::block_svd].count ? Method::Svd : Method::Eigensolver);
      EXPECT_EQ(mps.revision(0), 1);
      EXPECT_EQ(mps.revision(1), 1);
      EXPECT_EQ(mps.site(0).domain().template space<0>().label(), "old-bond");
      if constexpr (!std::same_as<Leaf, HostStorage>)
      {
        EXPECT_EQ(&mps.site(0).allocation_context(), &center.allocation_context());
        EXPECT_EQ(&mps.site(1).allocation_context(), &center.allocation_context());
      }
      auto first =
          tensor_network::detail::materialize_local_block_tensor<PackedSparseBlockStorage<>, false>(mps.site(0));
      auto second =
          tensor_network::detail::materialize_local_block_tensor<PackedSparseBlockStorage<>, false>(mps.site(1));
      auto projected = contract_adjacent<1, PackedCompleteBlockStorage<>>(first, second);
      struct Result
      {
          decltype(first) isometry;
          decltype(projected) reconstruction;
          decltype(installed) bond;
          std::size_t svds;
          std::size_t densities;
      };
      return Result{direction == Direction::left_to_right ? std::move(first) : std::move(second), std::move(projected),
                    std::move(installed), stats[Event::block_svd].count, stats[Event::block_density].count};
    }

    void check_isometry(auto const& site, Direction direction) const
    {
      bool const left = direction == Direction::left_to_right;
      auto const& bond = left ? site.domain().template space<0>() : site.codomain().template space<0>();
      for (std::size_t q = 0; q < bond.size(); ++q)
        for (std::size_t i = 0; i < bond[q].dim; ++i)
          for (std::size_t j = 0; j < bond[q].dim; ++j)
          {
            S dot = P::scalar(0);
            for (auto const& key : site.stored_keys())
            {
              if (key.coordinate(left ? 2 : 0) != q) continue;
              auto block = site.block(key);
              for (index_type k = 0; k < block.extent(left ? 0 : 1); ++k)
                dot += left ? uni20::conj(block[k, i]) * block[k, j] : block[i, k] * uni20::conj(block[j, k]);
            }
            EXPECT_LT(math::abs(dot - P::scalar(i == j)), P::real(256) * P::epsilon());
          }
    }

    void rectangular() const
    {
      // Three charges give 2x1, 3x4 and 1x3 sectors. The middle sector
      // joins multiple fragments on both boundaries.
      BlockSpace a(sym, {{q0, 2}, {q1, 1}}), b(sym, {{q1, 1}, {q2, 3}});
      LocalSpace physical(sym, {q0, q1});
      Center input(sym, Codomain{a, physical, physical}, Domain{b}, P::precision());
      std::minstd_rand generator(622);
      auto sample = [&] { return static_cast<int>(generator() % 31) - 15; };
      for (auto const& key : input.stored_keys())
      {
        auto block = input.block(key);
        for (index_type j = 0; j < block.extent(1); ++j)
          for (index_type i = 0; i < block.extent(0); ++i)
          {
            int const re = sample();
            block[i, j] = P::scalar(re, sample()) / P::real(64);
          }
      }
      for (auto direction : {Direction::left_to_right, Direction::right_to_left})
      {
        Options options;
        options.truncation.maximum_retained_extent = 3;
        options.truncation_method = Method::Svd;
        auto reference = this->solve(input, direction, options);
        options.truncation_method = Method::Eigensolver;
        auto result = this->solve(input, direction, options);
        EXPECT_EQ(reference.svds, 1);
        EXPECT_EQ(reference.densities, 0);
        EXPECT_EQ(result.svds, 0);
        EXPECT_EQ(result.densities, 1);
        EXPECT_EQ(result.bond.truncation.available_rank, 5);
        EXPECT_EQ(result.bond.truncation.retained_rank, 3);
        EXPECT_EQ(result.bond.singular_values.domain(), reference.bond.singular_values.domain());
        EXPECT_EQ(result.bond.truncation.retained_rank, reference.bond.truncation.retained_rank);
        R const tolerance = P::real(512) * P::epsilon();
        P::expect_precision(result.bond.truncation.discarded_weight);
        EXPECT_GT(result.bond.truncation.discarded_weight, tolerance);
        EXPECT_LT(math::abs(result.bond.truncation.discarded_weight - reference.bond.truncation.discarded_weight),
                  tolerance);
        this->check_isometry(result.isometry, direction);
        uni20::axpy(result.reconstruction, P::scalar(-1), reference.reconstruction);
        EXPECT_LT(uni20::norm_host(result.reconstruction), tolerance);
      }
    }

    auto diagonal(R const& second, R const& third) const
    {
      BlockSpace edge(sym, {{q0, 3}});
      LocalSpace physical(sym, {q0});
      Center input(sym, Codomain{edge, physical, physical}, Domain{edge}, P::precision());
      auto block = input.block_by_ordinal(0);
      block[0, 0] = P::scalar(1);
      block[1, 1] = P::scalar(second, P::real(0));
      block[2, 2] = P::scalar(third, P::real(0));
      return input;
    }

    void rank_deficient() const
    {
      auto input = this->diagonal(P::real(0), P::real(0));
      Options options;
      options.truncation_method = Method::Eigensolver;
      options.truncation.maximum_retained_extent = 2;
      options.truncation.clusters.mode = linalg::ClusterMode::Split;
      for (auto direction : {Direction::left_to_right, Direction::right_to_left})
      {
        auto result = this->solve(input, direction, options);
        EXPECT_EQ(result.bond.truncation.retained_rank, 2);
        EXPECT_EQ(result.bond.truncation.discarded_weight, P::real(0));
        EXPECT_EQ(result.bond.singular_values.diagonal_values_by_ordinal(0)[1], P::real(0));
        this->check_isometry(result.isometry, direction);
        uni20::axpy(result.reconstruction, P::scalar(-1), input);
        EXPECT_LT(uni20::norm_host(result.reconstruction), P::real(64) * P::epsilon());
      }
    }
};
} // namespace uni20::test
