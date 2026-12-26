// xy_model.hpp -- the XY model as a vertex tensor.
//
// The bond energy between neighbouring angles theta, theta' is -J cos(theta - theta'), and
// beta = J / T.  The bond weight exp(beta cos(theta - theta')) has the Fourier coefficients
// I_n(beta), the modified Bessel functions.  The model's initial tensor is the charge-basis U(1)
// block tensor (block_vertex) on the Fourier window -M .. M: each face carries the weight
// sqrt(exp(-beta) I_n(beta)), and the tensor comes with the logarithmic prefactor 2 beta.  The
// angle is continuous, so the model has no finite spin basis; the dense expansion of the block
// vertex is xy_hotrg::dense_vertex in xy_hotrg_dense.hpp.
#pragma once

#include "abelian_hotrg.hpp"
#include "charge_labels.hpp"

#include <uni20/core/math.hpp>
#include <uni20/core/runtime_precision.hpp>

#include <cstddef>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace uni20::examples::xy_model
{

/// \brief The name of the U(1) factor.
inline constexpr char const* charge_name = "N";

/// \brief The charge-basis U(1) block vertex, T : (l, d) <- (u, r), with the Fourier window -M .. M.
/// \details Each face contributes sqrt(exp(-beta) I_n(beta)); conservation requires
///          q_u + q_r = q_l + q_d. The physical vertex is exp(log_prefactor) times the tensor.
/// \throws std::invalid_argument If M is negative, beta is negative, or 2 beta is not finite.
template <uni20::Real R, class Storage = uni20::PackedSparseBlockStorage<>>
[[nodiscard]] abelian_hotrg::scaled_vertex<R, Storage> block_vertex(R const& beta, int M)
{
  if (M < 0) throw std::invalid_argument("xy_model::block_vertex: the Fourier window must be non-negative");
  R const log_prefactor = R(2) * beta;
  if (!(beta >= R(0) && uni20::isfinite(log_prefactor)))
    throw std::invalid_argument("xy_model::block_vertex: beta must be non-negative with a finite vertex log prefactor");
  uni20::symmetry::Symmetry const symmetry{std::string(charge_name) + ":U(1)"};
  std::vector<uni20::BlockSector> sectors;
  for (int n = -M; n <= M; ++n)
    sectors.push_back({uni20::symmetry::make_qnum(symmetry, {{charge_name, n}}), 1});
  uni20::BlockSpace const vertical(symmetry, sectors, "y");
  uni20::BlockSpace const horizontal(symmetry, sectors, "x");

  using Tensor = abelian_hotrg::site_tensor<R, Storage>;
  using Complete = uni20::BlockTensor<R, typename Tensor::codomain_type, typename Tensor::domain_type,
                                      uni20::PackedCompleteBlockStorage<>>;
  auto const domain = uni20::Domain{vertical, horizontal};
  auto const codomain = uni20::Codomain{horizontal, vertical};
  auto const p = uni20::precision_of(beta);
  auto keys = Complete(symmetry, codomain, domain, p).legal_block_keys();
  Tensor t(symmetry, codomain, domain, std::move(keys), p);

  auto const cv = charge_labels::charges_of(vertical), ch = charge_labels::charges_of(horizontal);
  using uni20::math::sqrt;
  std::vector<R> root(static_cast<std::size_t>(M) + 1);
  uni20::math::bessel_i_scaled_sequence(M, beta, root);
  for (R& weight : root)
    weight = sqrt(weight);
  auto root_of = [&](int charge) -> R const& { return root[static_cast<std::size_t>(charge < 0 ? -charge : charge)]; };
  for (auto const& key : t.stored_keys())
  {
    R const element = root_of(cv[key.coordinate(2)]) * root_of(ch[key.coordinate(3)]) * root_of(ch[key.coordinate(0)]) *
                      root_of(cv[key.coordinate(1)]);
    t.block(key)[0, 0, 0, 0] = element;
  }
  return {std::move(t), log_prefactor};
}

} // namespace uni20::examples::xy_model
