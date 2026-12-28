// dense_tensors.hpp -- the dense tensor types and helpers that the models of this directory share.
//
// Here are the rank-3 and rank-4 tensor types and a vertex tensor with its logarithmic scale; the
// places where a step's tensors live, host and CUDA, and the timers of a step; regrouping, scaling
// and the trace on a torus; and the transfer matrix of a coarse tensor, its scaling dimensions and
// Onsager's free energy.  dense_hotrg.hpp, dense_trg.hpp and the model modules use it.
//
// A site tensor is stored as T[ym, xm, xp, yp] = [u, l, r, d], named by the face each leg sits on:
// ym is up, xm left, xp right and yp down.
#pragma once

#include <uni20/config.hpp>
#include <uni20/core/math.hpp>
#include <uni20/tensor/copy.hpp>
#include <uni20/tensor/permute.hpp>
#include <uni20/tensor/tensor.hpp>

#if UNI20_BACKEND_CUDA && UNI20_BACKEND_CUBLAS && UNI20_BACKEND_CUSOLVER
#define UNI20_EXAMPLE_DENSE_HOTRG_DEVICE 1
#include <uni20/backend/cuda/runtime.hpp>
#include <uni20/linalg/elementwise_functions.hpp>
#include <uni20/storage/cuda_storage.hpp>
#include <uni20/tensor/diagonal.hpp>
#include <uni20/tensor/reductions.hpp>
#include <uni20/tensor/transform.hpp>
#else
#define UNI20_EXAMPLE_DENSE_HOTRG_DEVICE 0
#endif

#include <algorithm>
#include <chrono>
#include <concepts>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace uni20::examples::dense_tensors
{

using idx = uni20::index_type;
using axis_pair = std::pair<std::size_t, std::size_t>;
template <uni20::Real R> using tensor3 = uni20::Tensor<R, 3>;
template <uni20::Real R> using tensor4 = uni20::Tensor<R, 4>;

/// \brief A tensor and the logarithm of the positive scalar multiplying it.
/// \details The physical vertex is exp(log_scale) * tensor; the exponential is never formed.
template <uni20::Real R> struct scaled_tensor
{
    tensor4<R> tensor;
    R log_scale;
};

// Where a run's time goes, accumulated over every call since the program started: the GEMM
// contractions, the regroupings (strided copies that materialize a permuted view), and the cut of
// the gram (its decomposition, and on a device the selection of the kept vectors).
struct seconds_spent
{
    double contract = 0.0, regroup = 0.0, cut = 0.0;
};

inline seconds_spent& spent()
{
  static seconds_spent totals;
  return totals;
}

// ---------------------------------------------------------------------------------------------
// the places where a step's tensors live
// ---------------------------------------------------------------------------------------------

// Host memory: any real scalar type, at working precision p.
struct host_place
{
    template <uni20::Real R, std::size_t Rank> using tensor = uni20::Tensor<R, Rank>;
    static constexpr char const* name = "host";

    // A tensor whose every element is written before it is read.
    template <uni20::Real R, class... Extents> [[nodiscard]] auto make(uni20::Precision p, Extents... extents) const
    {
      return tensor<R, sizeof...(Extents)>(uni20::uninitialized, static_cast<idx>(extents)..., p);
    }
};

#if UNI20_EXAMPLE_DENSE_HOTRG_DEVICE
// One CUDA device: float or double.  The place of a tensor (`place_of`) is that tensor's device;
// a default-constructed place is the runtime's default device.
struct device_place
{
    template <uni20::Real R, std::size_t Rank> using tensor = uni20::CudaTensor<R, Rank>;
    static constexpr char const* name = "CUDA";

    uni20::cuda::DeviceResources* resources = &uni20::cuda::device_resources();

    template <uni20::Real R, class... Extents> [[nodiscard]] auto make(uni20::Precision, Extents... extents) const
    {
      return tensor<R, sizeof...(Extents)>(uni20::uninitialized, *resources, static_cast<idx>(extents)...);
    }
    template <uni20::Real R, std::size_t Rank> [[nodiscard]] auto upload(uni20::Tensor<R, Rank> const& t) const
    {
      return uni20::to_device(t, *resources);
    }
};
#endif

// Where a tensor lives: the host, or the device that holds its storage.
template <class Tensor> [[nodiscard]] auto place_of([[maybe_unused]] Tensor const& t)
{
#if UNI20_EXAMPLE_DENSE_HOTRG_DEVICE
  if constexpr (std::same_as<uni20::tensor_storage_policy_t<std::remove_cvref_t<Tensor>>, uni20::CudaStorage>)
    return device_place{&uni20::mdspec_of(t).data_descriptor().buffer().resources()};
  else
    return host_place{};
#else
  return host_place{};
#endif
}

template <class Tensor> using place_type = decltype(place_of(std::declval<Tensor const&>()));

// Wait until the work that writes `t` has finished, so that a timer sees it.  Host work has
// finished already.  A CUDA tensor's buffer waits for the submitted operations that involve it,
// and for nothing else submitted to the device.
template <class Tensor> void wait_for([[maybe_unused]] Tensor const& t)
{
#if UNI20_EXAMPLE_DENSE_HOTRG_DEVICE
  if constexpr (std::same_as<uni20::tensor_storage_policy_t<std::remove_cvref_t<Tensor>>, uni20::CudaStorage>)
    uni20::mdspec_of(t).data_descriptor().buffer().synchronize();
#endif
}

namespace detail
{

// Wall time spent in a scope.  A timed scope that queues device work ends with `wait_for` on the
// tensor that work writes; each scope's inputs were waited for by the scope that wrote them.
struct lap
{
    double& slot;
    std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
    explicit lap(double& target) : slot(target) {}
    lap(lap const&) = delete;
    lap& operator=(lap const&) = delete;
    ~lap() { slot += std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count(); }
};

// The tensor with its axes regrouped, as an owning column-major tensor in the same place, at
// working precision p: output axis j is source axis Axis[j].  The copy writes every element.
template <std::size_t... Axis, class Source> [[nodiscard]] auto permuted(Source const& t, uni20::Precision p)
{
  auto const place = place_of(t);
  lap const timer(spent().regroup);
  auto result = place.template make<typename Source::value_type>(p, t.extent(Axis)...);
  uni20::copy(result, uni20::permute<Axis...>(t));
  wait_for(result);
  return result;
}

inline void require(bool ok, char const* what)
{
  if (!ok) throw std::invalid_argument(std::string("dense_tensors: ") + what);
}

template <uni20::Real R> R pi_value(uni20::Precision p)
{
  if constexpr (requires { uni20::pi<R>.at(p); })
    return uni20::pi<R>.at(p);
  else
    return uni20::pi<R>;
}
} // namespace detail

// ---------------------------------------------------------------------------------------------
// small pieces
// ---------------------------------------------------------------------------------------------

template <uni20::Real R> inline void scale(tensor4<R>& t, R factor)
{
  for (auto& value : t.storage())
    value = R(value) * factor;
}

// sum_{i, j} T[i, j, j, i]: the tensor closed on itself in both directions (one block on a torus).
template <uni20::Real R> [[nodiscard]] inline R torus_trace(tensor4<R> const& t)
{
  auto const p = uni20::precision_of(t);
  detail::require(t.extent(0) == t.extent(3) && t.extent(1) == t.extent(2),
                  "torus_trace: opposite faces differ in dimension");
  R sum = uni20::scalar_at_precision<R>(0, p);
  for (idx i = 0; i < t.extent(0); ++i)
    for (idx j = 0; j < t.extent(1); ++j)
      sum += R(t[i, j, j, i]);
  return sum;
}

#if UNI20_EXAMPLE_DENSE_HOTRG_DEVICE
// The same two pieces for a CUDA tensor, which has no element access.
template <uni20::Real R> inline void scale(uni20::CudaTensor<R, 4>& t, R factor)
{
  uni20::transform_inplace(t, uni20::linalg::scale{factor});
}

template <uni20::Real R> [[nodiscard]] inline R torus_trace(uni20::CudaTensor<R, 4> const& t)
{
  detail::require(t.extent(0) == t.extent(3) && t.extent(1) == t.extent(2),
                  "torus_trace: opposite faces differ in dimension");
  return uni20::sum_host(uni20::diagonal_view<0, 3, 1, 2>(t));
}
#endif

// The divide-and-conquer drivers (#205) cover float, double and, when configured, MPLAPACK binary128;
// binary80 and MPFR decline them.
template <uni20::Real R> inline constexpr bool divide_and_conquer_supported = uni20::LapackReal<R>;

// One coarse tensor with its two horizontal legs joined:
//
//              ym
//              |
//          +---+---+
//       +--|   T   |--+
//       |  +---+---+  |
//       |      |      |
//       +--- xp = xm -+
//              yp
//
//      M[ym, yp] = sum over x of T[ym, x, x, yp]
//
// A tensor that spans `rows` lattice rows and `columns` lattice columns makes this the transfer
// matrix of a periodic strip of `columns` sites, advanced by `rows` rows at once: M = V^rows.
// After `k` HOTRG rounds from a vertex tensor, rows = columns = 2^k, so the eigenvalue ratios of
// M are the strip's own ratios raised to the width -- which is what `scaling_dimensions` undoes.
// Ratios are free of every normalization the flow divided out, so reading them needs no
// bookkeeping.
//
// This is a trace of one tensor against itself over a single index.  `contract` does not express
// it -- it joins two operands -- so it is written out; it costs one pass and no extra storage.
template <uni20::Real R> [[nodiscard]] inline uni20::Tensor<R, 2> ring_matrix(tensor4<R> const& t)
{
  auto const p = uni20::precision_of(t);
  idx const mu = t.extent(0), nh = t.extent(1), md = t.extent(3);
  detail::require(t.extent(2) == nh, "ring_matrix: the two horizontal legs differ in dimension");
  uni20::Tensor<R, 2> ring(mu, md, p); // zero-initialized
  for (idx bond = 0; bond < nh; ++bond)
    for (idx down = 0; down < md; ++down)
      for (idx up = 0; up < mu; ++up)
        ring[up, down] += R(t[up, bond, bond, down]);
  return ring;
}

/// \brief Scaling dimensions from a transfer matrix spanning powers of two in each direction.
/// \details The geometric factor uses only the difference of the width and height exponents.
///          Positive eigenvalues above 64 working-precision epsilons of the leading value are retained.
template <uni20::Real R>
[[nodiscard]] std::vector<R> scaling_dimensions(std::vector<R> const& eigenvalues, int log2_columns = 0,
                                                int log2_rows = 0)
{
  detail::require(!eigenvalues.empty() && eigenvalues.front() > 0, "no positive leading eigenvalue");
  detail::require(log2_columns >= 0 && log2_rows >= 0, "negative lattice extent exponent");
  auto const p = uni20::precision_of(eigenvalues.front());
  R const one = uni20::scalar_at_precision<R>(1, p);
  R const floor = 64 * uni20::numeric_limits<R>::epsilon(p);
  R const factor = uni20::math::scalbn(one, log2_columns - log2_rows) / (2 * detail::pi_value<R>(p));
  std::vector<R> out;
  for (R const& value : eigenvalues)
  {
    if (!(value > floor * eigenvalues.front())) break;
    R const gap = value > eigenvalues.front() / 2
                      ? -uni20::math::log1p((value - eigenvalues.front()) / eigenvalues.front())
                      : uni20::math::log(eigenvalues.front()) - uni20::math::log(value);
    out.push_back(gap * factor);
  }
  return out;
}

/// \brief Onsager log Z per site, using bounded exponentials and midpoint quadrature.
/// \details Arithmetic retains K's precision; quadrature discretization is independently controlled by points.
template <uni20::Real R> [[nodiscard]] R onsager_lnz(R const& K, int points = 400000)
{
  detail::require(uni20::isfinite(K) && K > 0 && points > 0, "positive finite K and quadrature count required");
  auto const p = uni20::precision_of(K);
  R const one = uni20::scalar_at_precision<R>(1, p);
  R const e = uni20::math::exp(-2 * K), e2 = e * e;
  R const kappa = std::min(one, R(4 * e * (one - e2) / ((one + e2) * (one + e2))));
  R const complement = (one - kappa) * (one + kappa);
  R const denominator = 2 * (one * points);
  R const spacing = detail::pi_value<R>(p) / denominator;
  R sum = uni20::scalar_at_precision<R>(0, p);
  for (int i = 0; i < points; ++i)
  {
    R const theta = (one * i + one / 2) * spacing;
    R const cosine = uni20::math::cos(theta);
    R const root = uni20::math::sqrt(complement + kappa * kappa * cosine * cosine);
    sum += uni20::math::log1p((root - one) / 2);
  }
  return 2 * K + uni20::math::log1p(e2) + sum / denominator;
}

} // namespace uni20::examples::dense_tensors
