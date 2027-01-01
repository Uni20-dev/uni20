#include "../numerics/scalar_precision_context.hpp"
#include <uni20/linalg/ops/contract.hpp>
#include <uni20/tensor/conjugate.hpp>
#include <uni20/tensor/permute.hpp>

#include <algorithm>
#include <array>
#include <utility>

namespace
{
using namespace uni20;
using namespace uni20::linalg;
using uni20::test::ScalarPrecisionContext;
using Pair = std::pair<std::size_t, std::size_t>;
using Shape = dextents<index_type, 4>;

TEST(PackedContractionCoverage, WideHostGemm)
{
  testing::Test::RecordProperty("real_complex_fp80",
                                UNI20_BACKEND_BLAS && UNI20_HAS_MPLAPACK_FLOAT80 ? "supported" : "unavailable");
#if UNI20_HAS_FLOAT128
  testing::Test::RecordProperty("real_complex_fp128",
                                UNI20_BACKEND_BLAS && BlasScalar<float128> ? "supported" : "unavailable");
#else
  testing::Test::RecordProperty("real_complex_fp128", "unavailable");
#endif
  testing::Test::RecordProperty("mpfr_mpc_53_113_256",
                                UNI20_BACKEND_BLAS && UNI20_HAS_MPLAPACK_MPREAL ? "supported" : "unavailable");
}

#if UNI20_BACKEND_BLAS
// 64 multiply-accumulates, below the native size threshold. Crossed K axes
// require packing. Interleaving the free axes also requires an output scatter.
template <class C> void crossed()
{
  using S = typename C::scalar_type;
  auto const p = C::precision();
  Shape shape(2, 2, 2, 2);
  Tensor<S, 4> a(shape, p), b(shape, p), out(uninitialized, shape, p);
  auto dst = permute<0, 2, 1, 3>(out);
  auto const axes = std::array<Pair, 2>{{{2, 1}, {3, 0}}};
  auto packed = PackedGemmContractionBackend{BlasBackend{}};
  for (int i = 0; i < 16; ++i)
  {
    a.data()[i] = C::scalar(C::real(1 + i % 3) + C::gap(), C::real(i % 2));
    b.data()[i] = C::scalar(1 + i % 4, i % 3 - 1);
  }
  auto const alpha = C::scalar(2, -1);
  for (int scale : {0, 3})
  {
    auto const old = C::scalar(-1, 2);
    if (scale) std::fill_n(out.data(), 16, old);
    auto const beta = [&] {
      if constexpr (C::runtime)
        return S(scale, Precision::bits(320));
      else
        return C::scalar(scale);
    }();
    int products = 0, packs = 0;
    {
      dispatch_diagnostics::scoped_sink capture([&](auto const& event) {
        if (event.operation == "gemm" && event.selected_backend() == BlasBackend::name) ++products;
        if (event.operation == "contract" && event.selected_backend() == packed.name) ++packs;
      });
      if (scale)
        contract(packed, dst, alpha, conj(a), b, axes, beta, p);
      else
        contract(dst, alpha, conj(a), b, axes, beta, p);
    }
    // An explicit packed selector still requests the provider for real MPFR.
    bool const use_provider = scale != 0 || !(C::runtime && !C::is_complex);
    EXPECT_EQ(products, UNI20_ENABLE_DISPATCH_DIAGNOSTICS && use_provider ? 1 : 0);
    EXPECT_EQ(packs, UNI20_ENABLE_DISPATCH_DIAGNOSTICS && use_provider ? 1 : 0);
    for (int i = 0; i < 2; ++i)
      for (int j = 0; j < 2; ++j)
        for (int x = 0; x < 2; ++x)
          for (int y = 0; y < 2; ++y)
          {
            auto sum = C::scalar(0);
            for (int k = 0; k < 2; ++k)
              for (int l = 0; l < 2; ++l)
                sum += uni20::conj(a[i, j, k, l]) * b[l, k, x, y];
            auto const expected = alpha * sum + C::scalar(scale) * old;
            EXPECT_TRUE((dst[i, j, x, y] == expected));
            C::expect_precision(dst[i, j, x, y]);
          }
  }
}

#if UNI20_HAS_MPLAPACK_FLOAT80
TEST(PackedContractionPrecision, Binary80)
{
  crossed<ScalarPrecisionContext<float80, false>>();
  crossed<ScalarPrecisionContext<float80, true>>();
}
#endif
#if UNI20_HAS_MPLAPACK_FLOAT128 && defined(MPLAPACK_BINARY128_MODE) &&                                                 \
    MPLAPACK_BINARY128_MODE != MPLAPACK_BINARY128_MODE_LDBL
TEST(PackedContractionPrecision, Binary128)
{
  crossed<ScalarPrecisionContext<float128, false>>();
  crossed<ScalarPrecisionContext<float128, true>>();
}
#endif
#if UNI20_HAS_MPLAPACK_MPREAL
TEST(PackedContractionPrecision, UnitBetaScattersWithoutScalingTheOldOutput)
{
  using C = ScalarPrecisionContext<mpreal, true, 128>;
  using S = C::scalar_type;
  auto const p = C::precision();
  auto const inf = numeric_limits<mpreal>::infinity(p);
  Shape shape(2, 2, 2, 2);
  Tensor<S, 4> a(shape, p), b(shape, p), out(shape, p);
  auto dst = permute<0, 2, 1, 3>(out);
  a[0, 1, 0, 1] = C::scalar(2);
  b[1, 0, 0, 0] = C::scalar(1);
  dst[0, 1, 0, 0] = C::scalar(C::real(5), inf);
  constexpr std::array<Pair, 2> axes{{{2, 1}, {3, 0}}};
  contract(PackedGemmContractionBackend{BlasBackend{}}, dst, 1, a, b, axes, 1, p);
  EXPECT_EQ((dst[0, 1, 0, 0]), C::scalar(C::real(7), inf));
  C::expect_precision(dst[0, 1, 0, 0]);
}

TEST(PackedContractionPrecision, Runtime)
{
  crossed<ScalarPrecisionContext<mpreal, false, 53>>();
  crossed<ScalarPrecisionContext<mpreal, true, 53>>();
  crossed<ScalarPrecisionContext<mpreal, false, 113>>();
  crossed<ScalarPrecisionContext<mpreal, true, 113>>();
  crossed<ScalarPrecisionContext<mpreal, false, 256>>();
  crossed<ScalarPrecisionContext<mpreal, true, 256>>();
}

// Both inputs use the same interleaved strides and share a single pack.
// The output has its own pack at p, even with beta zero.
template <class S> void shared_budget()
{
  Shape shape(2, 2, 2, 2);
  auto const p = Precision::bits(113), low = Precision::bits(128), high = Precision::bits(320);
  auto const op = contract_op<4, 4, 2>{make_contraction_axes<4, 4>(std::array<Pair, 2>{{{1, 1}, {3, 3}}})};
  Tensor<S, 4> a(uninitialized, shape), out(uninitialized, shape, p);
  auto input = std::as_const(a).mdspec();
  auto dst = permute<0, 2, 1, 3>(out);
  auto output = dst.mdspec();
  auto packed = PackedGemmContractionBackend{BlasBackend{}};
  auto run = [&](S alpha, Precision precision) {
    return try_kernel(packed, op, output, alpha, input, input, S{}, precision);
  };
  EXPECT_EQ(run(S{0}, p), KernelAttempt::unsupported_instance);
  EXPECT_EQ(run(S{1}, Precision::exact()), KernelAttempt::unsupported_instance);
  EXPECT_FALSE(out.data()[0].initialized());

  // Undeclared input with two finite precisions and one exact rational.
  for (int i = 0; i < 15; ++i)
    a.data()[i] = S{1}.at(i < 8 ? low : high);
  a.data()[15] = S{exact_rational("1/3")};
  auto const components = Complex<S> ? 2u : 1u;
  auto const finite =
      components * (8 * mpfr_custom_get_size(128) + 7 * mpfr_custom_get_size(320) + 16 * mpfr_custom_get_size(113));
  // 1/3 occupies two limbs, the imaginary component 0/1 adds one.
  auto const exact = (Complex<S> ? 3u : 2u) * sizeof(mp_limb_t);
  auto const bytes = 32 * sizeof(S) + finite + exact;
  int copies = 0;
  dispatch_diagnostics::scoped_sink capture([&](auto const& event) {
    if (event.operation == "copy") ++copies;
  });
  packed.max_scratch_bytes = bytes - 1;
  EXPECT_EQ(run(S{1}, p), KernelAttempt::scratch_limit_exceeded);
  EXPECT_EQ(copies, 0);
  EXPECT_FALSE(out.data()[0].initialized());
  packed.max_scratch_bytes = bytes;
  EXPECT_EQ(run(S{1}, p), KernelAttempt::success);
  EXPECT_EQ(copies, UNI20_ENABLE_DISPATCH_DIAGNOSTICS ? 2 : 0);
  S const third = S{exact_rational("1/3")}.at(p);
  EXPECT_EQ((dst[0, 0, 0, 0]), S{4});
  EXPECT_EQ((dst[1, 1, 1, 1]), S{3} + third * third);
  EXPECT_EQ((dst[1, 1, 1, 1].precision()), p);
  EXPECT_EQ(a.data()[0].precision(), low);
  EXPECT_EQ(a.data()[8].precision(), high);
  EXPECT_TRUE(a.data()[15].is_exact());
}

TEST(PackedContractionPrecision, SharedInputAndStridedOutputIncludeScalarStorage)
{
  shared_budget<mpreal>();
  shared_budget<complex<mpreal>>();
}

TEST(PackedContractionPrecision, LargerLowPrecisionPackCanFitWhenTheSmallerPackExceedsTheLimit)
{
  using S = mpreal;
  auto const p = Precision::bits(113);
  Tensor<S, 3> a(dextents<index_type, 3>{2, 2, 2}, Precision::bits(2048));
  Tensor<S, 3> b(dextents<index_type, 3>{2, 2, 3}, Precision::bits(128));
  std::fill_n(a.data(), 8, S{2});
  std::fill_n(b.data(), 12, S{3});
  DenseMatrix<S> out(2, 3, p);
  auto const axes = std::array<Pair, 2>{{{1, 1}, {2, 0}}};
  auto const limit = 12 * (sizeof(S) + mpfr_custom_get_size(128));
  auto packed = PackedGemmContractionBackend{BlasBackend{}, limit};
  contract(packed, out, S{1}, a, b, axes, S{}, p);
  EXPECT_EQ((out[1, 2]), S{24});
  EXPECT_EQ((out[1, 2].precision()), p);
}
#endif
#endif
} // namespace
