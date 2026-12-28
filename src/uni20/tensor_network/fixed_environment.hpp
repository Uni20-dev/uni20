/**
 * \file fixed_environment.hpp
 * \ingroup tensor_network
 * \brief Combine private environment contributions for a fixed local Hamiltonian.
 */
#pragma once

#include <uni20/core/numeric_limits.hpp>
#include <uni20/symmetry/block_tensor_mapped_view.hpp>
#include <uni20/symmetry/block_tensor_precision.hpp>
#include <uni20/tensor/allocate_like.hpp>
#include <uni20/tensor/transform.hpp>
#include <uni20/tensor_network/rabc_contraction.hpp>

#include <algorithm>
#include <array>
#include <map>
#include <optional>
#include <span>
#include <vector>

namespace uni20::tensor_network::detail
{

// Extra ordinals are local to the bound schedule. No synthetic quantum numbers
// or MPO channels enter the logical keys. Resolve views on demand so moving the
// operation cannot leave descriptors borrowing a previous owner's precision.
template <class Environment> struct FixedEnvironment
{
    using block_type = block_tensor_const_block_t<Environment>;
    using scalar_type = block_tensor_value_t<Environment>;
    using storage_type = typename Environment::storage_policy::leaf_storage_policy;
    using matrix_type = ColumnMajorTensor<scalar_type, 2, storage_type>;
    // Transformed accessors can require a different view type from a materialized sum.
    static constexpr bool can_combine =
        std::same_as<block_type,
                     decltype(uni20::detail::make_read_only_block_view(std::declval<matrix_type const&>()))>;

    Environment original;
    std::vector<matrix_type> sums = {};

    auto block_by_ordinal(std::size_t ordinal) const
    {
      if constexpr (can_combine)
      {
        auto const count = original.stored_block_count();
        if (ordinal >= count)
        {
          auto const& sum = sums[ordinal - count];
          auto spec = mdspec_of(sum);
          return block_type{spec, spec, uni20::detail::descriptor_precision_source(sum), sum.backend_selector()};
        }
      }
      return original.block_by_ordinal(ordinal);
    }
};

template <bool Left, class Environment, class S>
void combine_private_blocks(FixedEnvironment<Environment>& env, std::vector<BoundRabcTerm<S>>& terms, Precision p)
{
  using term_type = BoundRabcTerm<S>;
  constexpr auto block = Left ? &term_type::a_ordinal : &term_type::c_ordinal;
  constexpr auto partner = Left ? &term_type::c_ordinal : &term_type::a_ordinal;
  auto product = [](term_type const& t) { return std::pair{Left ? t.r_ordinal : t.b_ordinal, t.*block}; };
  auto labels = [](term_type const& t) { return std::array{t.r_ordinal, t.b_ordinal, t.*partner}; };

  // A shared (R,A) or (B,C) must keep its respective product. Collect
  // single-use terms by the other labels, which fix both bond sectors.
  std::ranges::sort(terms, {}, product);
  std::vector<term_type> result, candidates;
  result.reserve(terms.size());
  candidates.reserve(terms.size());
  for (std::size_t first = 0; first < terms.size();)
  {
    auto last = first + 1;
    while (last < terms.size() && product(terms[last]) == product(terms[first]))
      ++last;
    auto& target = last == first + 1 ? candidates : result;
    for (; first < last; ++first)
      target.push_back(std::move(terms[first]));
  }
  std::ranges::sort(candidates, {}, [&](auto const& t) { return std::pair{labels(t), t.*block}; });

  // Equal sums can recur for different center blocks. Compare the ordered
  // original weights exactly, without picking a coefficient to divide by.
  using group = std::span<term_type const>;
  struct SavedSum
  {
      group inputs;
      std::size_t ordinal;
  };
  std::multimap<std::size_t, SavedSum> known;
  for (group rest(candidates); !rest.empty();)
  {
    auto const& first = rest.front();
    auto end = std::ranges::find_if(rest, [&](auto const& t) { return labels(t) != labels(first); });
    group inputs(rest.begin(), end);
    rest = rest.subspan(inputs.size());
    // A finite weight cannot be folded into an exact matrix. Leave the
    // entire group for the ordinary contraction to scale at application.
    if constexpr (has_runtime_precision_v<S>)
    {
      if (p.is_exact() &&
          std::ranges::any_of(inputs, [](auto const& term) { return !uni20::is_exact(term.coefficient); }))
      {
        result.insert(result.end(), inputs.begin(), inputs.end());
        continue;
      }
    }
    auto& t = result.emplace_back(first);
    if (inputs.size() == 1) continue;
    auto const [begin, last] = known.equal_range(first.*block);
    auto found = std::find_if(begin, last, [&](auto const& entry) {
      return std::ranges::equal(inputs, entry.second.inputs, [&](auto const& x, auto const& y) {
        return x.*block == y.*block && x.coefficient == y.coefficient;
      });
    });
    if (found == last)
    {
      auto const x = env.original.block_by_ordinal(first.*block);
      auto& sum = env.sums.emplace_back(make_tensor_like(uninitialized, x, p, x.extent(0), x.extent(1)));
      uni20::assign_transform(sum, linalg::scale{scalar_at_precision<S>(first.coefficient, p)}, x);
      for (auto const& input : inputs.subspan(1))
        uni20::transform_inplace(sum, linalg::add_scaled{scalar_at_precision<S>(input.coefficient, p)},
                                 env.original.block_by_ordinal(input.*block));
      found = known.emplace(first.*block, SavedSum{inputs, env.original.stored_block_count() + env.sums.size() - 1});
    }
    t.*block = found->second.ordinal;
    t.coefficient = S{1};
  }
  terms = std::move(result);
}

template <class Center, class Plan, class Left, class Right>
auto prepare_fixed_environments(Center const& prototype, Plan const& plan, FixedEnvironment<Left>& a,
                                FixedEnvironment<Right>& c)
{
  auto terms = bind_rabc_operands(prototype, plan, a.original, prototype, c.original);
  if constexpr (FixedEnvironment<Left>::can_combine && FixedEnvironment<Right>::can_combine)
  {
    auto const p = uni20::detail::block_operation_precision<block_tensor_value_t<Center>>(std::nullopt, prototype,
                                                                                          a.original, c.original);
    combine_private_blocks<false>(c, terms, p);
    combine_private_blocks<true>(a, terms, p);
  }
  return RightFirstRabcSchedule(linalg::select_backend(rabc_contract_op{}, prototype), prototype, std::move(terms), a,
                                prototype, c);
}

} // namespace uni20::tensor_network::detail
