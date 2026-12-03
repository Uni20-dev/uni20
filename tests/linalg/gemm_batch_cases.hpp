#pragma once

#include <uni20/linalg/ops/gemm_batch.hpp>

#include <algorithm>
#include <array>
#include <vector>

namespace uni20::test::gemm_batch
{
using Extents = dextents<index_type, 2>;
using Mapping = layout_stride::mapping<Extents>;
using linalg::gemm_batch_op;

struct Case
{
    char const* name;
    gemm_batch_op batch;
    index_type m, n, k;
    index_type ldc;
    bool row_major = false;
    double beta = 3;

    Mapping output() const { return this->matrix(m, n, ldc); }
    Mapping lhs() const { return this->matrix(m, k, std::max<index_type>(1, row_major ? k : m)); }
    Mapping rhs() const { return this->matrix(k, n, std::max<index_type>(1, row_major ? n : k)); }

  private:
    Mapping matrix(index_type rows, index_type cols, index_type ld) const
    {
      return Mapping{Extents{rows, cols},
                     row_major ? std::array<index_type, 2>{ld, 1} : std::array<index_type, 2>{1, ld}};
    }
};

inline constexpr Case packed_above_crossover{"packed above MKL crossover", {8, 99, 110, 90}, 9, 10, 11, 9};

inline constexpr Case cases[] = {
    {"packed", {3, 6, 12, 8}, 2, 4, 3, 2},
    {"row-major packed", {3, 6, 12, 8}, 2, 4, 3, 4, true},
    packed_above_crossover,
    {"row-major packed above MKL crossover", {8, 99, 110, 90}, 9, 10, 11, 10, true},
    {"single matrix", {1, 0, 0, 0}, 2, 4, 3, 2},
    {"shared lhs", {3, 0, 12, 8}, 2, 4, 3, 2},
    {"row-major shared rhs", {3, 6, 0, 8}, 2, 4, 3, 4, true},
    {"HOTRG", {8, 81, 0, 9}, 9, 9, 9, 72},
    {"interleaved output", {8, 81, 81, 9}, 9, 9, 9, 72},
    {"padded output", {2, 6, 12, 20}, 2, 4, 3, 5, false, 0},
    {"empty batch", {0, 6, 12, 8}, 2, 4, 3, 2},
    {"zero inner", {3, 9, 7, 8}, 2, 4, 0, 2},
};

template <class S> std::vector<S> values(Mapping const& map, std::size_t count, std::size_t stride, int seed)
{
  if (!map.required_span_size()) return {};
  std::size_t size = map.required_span_size() + (count ? count - 1 : 0) * stride;
  std::vector<S> data(size);
  for (std::size_t i = 0; i < size; ++i)
  {
    int real = static_cast<int>((i * 7 + seed) % 19) - 9;
    if constexpr (uni20::is_complex_v<S>)
    {
      using R = typename S::value_type;
      data[i] = S{R(real), R(static_cast<int>((i + seed) % 5) - 2)};
    }
    else
      data[i] = S(real);
  }
  return data;
}

template <class S> auto span(S* data, Mapping const& map, std::size_t offset = 0)
{
  return mdspan<S, Extents, layout_stride>{offset ? data + offset : data, map};
}

// Independent ordinary GEMMs provide an oracle for the entire backing allocation,
// including gaps between output matrices.
template <class S> auto expected(Case const& test, std::vector<S> const& a, std::vector<S> const& b, std::vector<S> c)
{
  for (std::size_t i = 0; i < test.batch.count; ++i)
  {
    auto lhs = span(a.data(), test.lhs(), test.k ? i * test.batch.lhs_stride : 0);
    auto rhs = span(b.data(), test.rhs(), test.k ? i * test.batch.rhs_stride : 0);
    auto out = span(c.data(), test.output(), i * test.batch.output_stride);
    linalg::dispatch_kernel(linalg::CpuReferenceBackend{}, linalg::gemm_op{}, out, S(-2), lhs, rhs, S(test.beta));
  }
  return c;
}
} // namespace uni20::test::gemm_batch
