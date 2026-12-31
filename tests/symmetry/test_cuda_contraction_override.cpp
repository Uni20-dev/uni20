#include <uni20/symmetry/block_tensor_contract.hpp>
#include <uni20/symmetry/block_tensor_transfer.hpp>

#include <gtest/gtest.h>

// Keep this specialization in a separate executable. Even a worklist
// eligible for one packed product must use the user's per-block selector.
using Operation = uni20::linalg::contract_op<2, 2, 1>;
template <> struct uni20::linalg::backend_selector_override<Operation, uni20::CudaStorage>
{
    static inline int calls = 0;
    static auto select(Operation const&)
    {
      ++calls;
      return uni20::linalg::CudaReferenceBackend{};
    }
};

TEST(CudaBlockContractionOverride, SelectsEveryProduct)
{
  using namespace uni20;
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess || !count) GTEST_SKIP() << "CUDA device unavailable";
  auto runtime =
      uni20::cuda::initialize({.device_ordinals = {0}, .streams_per_device = 2, .contraction_pack_bytes = 4096});
  symmetry::Symmetry sym{"N:U(1)"};
  auto const q = symmetry::QNum::identity(sym);
  LocalSpace labels(sym, {q, q, q, q, q});
  BlockSpace bond(sym, {{q, 1}});
  using Matrix = BlockTensor<double, Codomain<LocalSpace, BlockSpace>, Domain<LocalSpace, BlockSpace>,
                             PackedCompleteBlockStorage<>>;
  Matrix host(sym, Codomain{labels, bond}, Domain{labels, bond});
  for (auto key : host.stored_keys())
    host.block(key)[0, 0] = 1.;
  auto a = to_device(host, runtime.device_resources(0));
  using Override = linalg::backend_selector_override<Operation, CudaStorage>;
  Override::calls = 0;
  auto result = to_host(contract_adjacent<2>(a, a));
  EXPECT_EQ(Override::calls, 125);
  ASSERT_EQ(result.stored_block_count(), 25u);
  for (auto key : result.stored_keys())
    EXPECT_EQ((result.block(key)[0, 0]), 5.);
}
