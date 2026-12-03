#pragma once

#include <uni20/linalg/ops/contract.hpp>
#include <uni20/tensor/tensor.hpp>

#include <algorithm>
#include <array>
#include <numeric>

namespace uni20::test
{
// Column-major ursbk,sbqd -> urkqd. Different initial output elements
// expose skipped slices, repeated beta updates and incorrect batch offsets.
struct HotrgMiddleContractionCase
{
    static constexpr int n = 3;
    static constexpr std::array<std::pair<std::size_t, std::size_t>, 2> axes{{{2, 0}, {3, 1}}};
    ColumnMajorTensor<double, 5> lhs{n, n, n, n, n};
    ColumnMajorTensor<double, 4> rhs{n, n, n, n};
    ColumnMajorTensor<double, 5> output{n, n, n, n, n};
    ColumnMajorTensor<double, 5> expected{n, n, n, n, n};

    HotrgMiddleContractionCase()
    {
      std::iota(lhs.data(), lhs.data() + lhs.size(), -12.0);
      std::iota(rhs.data(), rhs.data() + rhs.size(), -9.0);
      std::iota(output.data(), output.data() + output.size(), 1.0);
      std::copy_n(output.data(), output.size(), expected.data());
      linalg::contract(linalg::CpuReferenceBackend{}, expected, 2., lhs, rhs, axes, 3.);
    }
};
} // namespace uni20::test
