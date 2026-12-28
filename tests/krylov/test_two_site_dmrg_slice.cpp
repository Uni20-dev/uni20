#include <uni20/async/debug_scheduler.hpp>
#include <uni20/core/types.hpp>
#include <uni20/krylov/block_tensor_vector.hpp>
#include <uni20/krylov/symmetric_lanczos.hpp>
#include <uni20/symmetry/block_tensor_linear.hpp>
#include <uni20/symmetry/block_tensor_repartition.hpp>
#include <uni20/symmetry/block_tensor_svd.hpp>
#include <uni20/tensor_network/environment.hpp>
#include <uni20/tensor_network/site_types.hpp>
#include <uni20/tensor_network/two_site_effective_hamiltonian.hpp>

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <concepts>
#include <ranges>
#include <stdexcept>
#include <utility>

namespace
{

using Storage = uni20::SeparateSparseBlockStorage<>;
using Center = uni20::tensor_network::TwoSiteCenter<double, uni20::BlockSpace, uni20::LocalSpace, uni20::LocalSpace,
                                                    uni20::BlockSpace, Storage>;
using Hamiltonian = uni20::tensor_network::TwoSiteLocalOperator<double, uni20::LocalSpace, uni20::LocalSpace>;
using Environment =
    uni20::tensor_network::MpoEnvironment<double, uni20::BlockSpace, uni20::Dual<uni20::LocalSpace>, uni20::BlockSpace>;
using Mpo = uni20::tensor_network::MpoSite<double, uni20::LocalSpace, uni20::LocalSpace, uni20::LocalSpace,
                                           uni20::LocalSpace, uni20::PackedSparseBlockStorage<>>;
using CenterKey = typename Center::key_type;
using HamiltonianKey = typename Hamiltonian::key_type;
using EnvironmentKey = typename Environment::key_type;
using MpoKey = typename Mpo::key_type;
using MpsSite = uni20::tensor_network::MpsSite<double, uni20::BlockSpace, uni20::LocalSpace, uni20::BlockSpace>;
using DualAuxiliary = uni20::Dual<uni20::LocalSpace>;
using MpoSite =
    uni20::tensor_network::MpoSite<double, DualAuxiliary, uni20::LocalSpace, uni20::LocalSpace, DualAuxiliary>;
using ScalarEnvironment = uni20::tensor_network::ScalarEnvironment<double>;

static_assert(std::same_as<typename MpsSite::codomain_type, uni20::Codomain<uni20::BlockSpace, uni20::LocalSpace>>);
static_assert(std::same_as<typename MpsSite::domain_type, uni20::Domain<uni20::BlockSpace>>);
static_assert(std::same_as<typename MpoSite::domain_type, uni20::Domain<uni20::LocalSpace, DualAuxiliary>>);
static_assert(std::same_as<typename MpoSite::codomain_type, uni20::Codomain<DualAuxiliary, uni20::LocalSpace>>);
static_assert(ScalarEnvironment::order() == 0);
static_assert(Environment::dense_block_order() == 2);
static_assert(Mpo::dense_block_order() == 0);

auto make_center(uni20::symmetry::Symmetry const& symmetry, uni20::BlockSpace const& left_bond,
                 uni20::LocalSpace const& left_physical, uni20::LocalSpace const& right_physical,
                 uni20::BlockSpace const& right_bond) -> Center
{
  return Center(symmetry, uni20::Codomain{left_bond, left_physical, right_physical}, uni20::Domain{right_bond},
                {CenterKey{{0, 0, 1, 0}}, CenterKey{{0, 1, 0, 0}}});
}

auto make_heisenberg_hamiltonian(uni20::symmetry::Symmetry const& symmetry, uni20::LocalSpace const& left_physical,
                                 uni20::LocalSpace const& right_physical) -> Hamiltonian
{
  HamiltonianKey const up_up{{0, 0, 0, 0}};
  HamiltonianKey const up_down{{0, 1, 0, 1}};
  HamiltonianKey const up_down_to_down_up{{1, 0, 0, 1}};
  HamiltonianKey const down_up_to_up_down{{0, 1, 1, 0}};
  HamiltonianKey const down_up{{1, 0, 1, 0}};
  HamiltonianKey const down_down{{1, 1, 1, 1}};
  Hamiltonian result(symmetry, uni20::Codomain{left_physical, right_physical},
                     uni20::Domain{left_physical, right_physical},
                     {up_up, up_down, up_down_to_down_up, down_up_to_up_down, down_up, down_down});
  result.block(up_up)[] = 0.25;
  result.block(up_down)[] = -0.25;
  result.block(up_down_to_down_up)[] = 0.5;
  result.block(down_up_to_up_down)[] = 0.5;
  result.block(down_up)[] = -0.25;
  result.block(down_down)[] = 0.25;
  return result;
}

TEST(TwoSiteDmrgSlice, LocalOperatorUsesOutputPhysicalIndicesFirst)
{
  using Scalar = uni20::complex<double>;
  using ComplexCenter = uni20::tensor_network::TwoSiteCenter<Scalar, uni20::BlockSpace, uni20::LocalSpace,
                                                             uni20::LocalSpace, uni20::BlockSpace, Storage>;
  using Operator = uni20::tensor_network::TwoSiteLocalOperator<Scalar, uni20::LocalSpace, uni20::LocalSpace>;
  uni20::symmetry::Symmetry const symmetry{"N:U(1)"};
  auto const zero = uni20::symmetry::QNum::identity(symmetry);
  auto const one = uni20::symmetry::make_qnum(symmetry, {{"N", 1}});
  uni20::BlockSpace const left(symmetry, {{zero, 2}}, "left"), right(symmetry, {{one, 3}}, "right");
  uni20::LocalSpace const p(symmetry, {zero, one}, "p"), q(symmetry, {zero, one}, "q");
  CenterKey const pq{{0, 0, 1, 0}}, qp{{0, 1, 0, 0}};
  HamiltonianKey const pq_from_qp{{0, 1, 1, 0}}, qp_from_pq{{1, 0, 0, 1}};
  Operator op(symmetry, uni20::Codomain{p, q}, uni20::Domain{p, q}, {pq_from_qp, qp_from_pq});
  op.block(pq_from_qp)[] = Scalar(2, 3);
  op.block(qp_from_pq)[] = Scalar(2, -3);
  ComplexCenter input(symmetry, uni20::Codomain{left, p, q}, uni20::Domain{right}, {pq, qp});
  ComplexCenter output(symmetry, input.codomain(), input.domain(), {pq, qp});
  for (int i = 0; i < 2; ++i)
    for (int j = 0; j < 3; ++j)
    {
      input.block(pq)[i, j] = Scalar(i + 1, j + 2);
      input.block(qp)[i, j] = Scalar(2 * j + i, -1);
    }
  uni20::tensor_network::LocalTwoSiteEffectiveHamiltonian apply(std::move(op));
  apply(output, input);
  for (int i = 0; i < 2; ++i)
    for (int j = 0; j < 3; ++j)
    {
      EXPECT_EQ((output.block(pq)[i, j]), (Scalar(2, 3) * input.block(qp)[i, j]));
      EXPECT_EQ((output.block(qp)[i, j]), (Scalar(2, -3) * input.block(pq)[i, j]));
    }
}

TEST(TwoSiteDmrgSlice, LocalHeisenbergRejectsCenterMissingTheSpinExchangeBlock)
{
  uni20::symmetry::Symmetry const symmetry{"N:U(1)"};
  auto const q0 = uni20::symmetry::QNum::identity(symmetry);
  auto const q1 = uni20::symmetry::make_qnum(symmetry, {{"N", 1}});
  uni20::BlockSpace const left(symmetry, {{q0, 1}}, "left-boundary");
  uni20::BlockSpace const right(symmetry, {{q1, 1}}, "right-boundary");
  uni20::LocalSpace const first(symmetry, {q0, q1}, "left-physical");
  uni20::LocalSpace const second(symmetry, {q0, q1}, "right-physical");
  CenterKey const key{{0, 0, 1, 0}};
  Center input(symmetry, uni20::Codomain{left, first, second}, uni20::Domain{right}, {key});
  input.block(key)[0, 0] = 1.0;
  Center output = input;
  uni20::tensor_network::LocalTwoSiteEffectiveHamiltonian apply(make_heisenberg_hamiltonian(symmetry, first, second));

  EXPECT_THROW(apply(output, input), std::invalid_argument);
  EXPECT_DOUBLE_EQ((output.block(key)[0, 0]), 1.0);
}

TEST(TwoSiteDmrgSlice, FindsAndFactorizesU1HeisenbergGroundState)
{
  uni20::symmetry::Symmetry const symmetry{"N:U(1)"};
  auto const q0 = uni20::symmetry::QNum::identity(symmetry);
  auto const q1 = uni20::symmetry::make_qnum(symmetry, {{"N", 1}});
  uni20::BlockSpace const left_bond(symmetry, {{q0, 1}}, "left-boundary");
  uni20::BlockSpace const right_bond(symmetry, {{q1, 1}}, "right-boundary");
  uni20::LocalSpace const left_physical(symmetry, {q0, q1}, "left-physical");
  uni20::LocalSpace const right_physical(symmetry, {q0, q1}, "right-physical");

  Center initial = make_center(symmetry, left_bond, left_physical, right_physical, right_bond);
  initial.block(CenterKey{{0, 0, 1, 0}})[0, 0] = 1.0;
  initial.block(CenterKey{{0, 1, 0, 0}})[0, 0] = 0.0;
  Hamiltonian hamiltonian = make_heisenberg_hamiltonian(symmetry, left_physical, right_physical);
  uni20::tensor_network::LocalTwoSiteEffectiveHamiltonian effective_hamiltonian(std::move(hamiltonian));
  using EffectiveHamiltonian = decltype(effective_hamiltonian);
  static_assert(std::invocable<EffectiveHamiltonian&, Center&, Center const&>);

  Center applied = make_center(symmetry, left_bond, left_physical, right_physical, right_bond);
  effective_hamiltonian(applied, initial);
  EXPECT_DOUBLE_EQ((applied.block(CenterKey{{0, 0, 1, 0}})[0, 0]), -0.25);
  EXPECT_DOUBLE_EQ((applied.block(CenterKey{{0, 1, 0, 0}})[0, 0]), 0.5);

  uni20::krylov::BlockTensorMatrixFreeOps ops(initial, std::move(effective_hamiltonian));
  uni20::krylov::SymmetricEigenParams<double> params;
  params.eigenvalue_count = 1;
  params.krylov_dimension = 2;
  params.spectrum = uni20::krylov::SpectrumPart::SmallestAlgebraic;
  params.compute_eigenvectors = true;
  auto eigensystem = uni20::krylov::symmetric_lanczos_standard<double>(ops, initial, params);

  ASSERT_EQ(eigensystem.eigenvalues.size(), 1);
  ASSERT_EQ(eigensystem.eigenvectors.size(), 1);
  EXPECT_NEAR(eigensystem.eigenvalues[0], -0.75, 1.0e-12);
  auto const& ground = eigensystem.eigenvectors[0];
  EXPECT_NEAR(ops.norm(ground), 1.0, 1.0e-12);
  double const up_down = ground.block(CenterKey{{0, 0, 1, 0}})[0, 0];
  double const down_up = ground.block(CenterKey{{0, 1, 0, 0}})[0, 0];
  EXPECT_NEAR(up_down + down_up, 0.0, 1.0e-12);
  EXPECT_NEAR(std::abs(up_down), std::sqrt(0.5), 1.0e-12);

  Center h_ground = ops.allocate_like(ground);
  ops.matvec(h_ground, ground);
  EXPECT_NEAR(ops.inner_product(ground, h_ground), -0.75, 1.0e-12);
  EXPECT_TRUE(std::ranges::equal(ground.stored_keys(), initial.stored_keys()));

  auto matrix_view = uni20::repartition<uni20::MorphismSide::Codomain, uni20::BoundaryEnd::Right>(ground);
  auto decomposition = uni20::block_svd(matrix_view);
  auto selection = uni20::select_svd_states(decomposition.spectrum());
  auto factors = uni20::materialize_svd(decomposition, selection, {.bond_label = "schmidt"});
  ASSERT_EQ(decomposition.spectrum().size(), 2);
  for (auto const& state : decomposition.spectrum())
    EXPECT_NEAR(state.singular_value, std::sqrt(0.5), 1.0e-12);

  auto values_times_right = uni20::contract(factors.singular_values, factors.right_singular_vectors_adjoint);
  auto reconstructed_matrix = uni20::contract(factors.left_singular_vectors, values_times_right);
  auto reconstructed_center =
      uni20::repartition<uni20::MorphismSide::Domain, uni20::BoundaryEnd::Right>(reconstructed_matrix);
  Center reconstruction_error = ops.allocate_like(ground);
  uni20::copy(reconstruction_error, reconstructed_center);
  uni20::axpy(reconstruction_error, -1.0, ground);
  EXPECT_LT(uni20::norm_host(reconstruction_error), 1.0e-12);
  EXPECT_EQ(reconstructed_center.domain(), ground.domain());
  EXPECT_EQ(reconstructed_center.codomain(), ground.codomain());
}

TEST(TwoSiteDmrgSlice, CompilesMpoAndEnvironmentsIntoSparseEffectiveHamiltonianPlan)
{
  uni20::symmetry::Symmetry const symmetry{"N:U(1)"};
  auto const q0 = uni20::symmetry::QNum::identity(symmetry);
  auto const q1 = uni20::symmetry::make_qnum(symmetry, {{"N", 1}});
  auto const qminus1 = uni20::symmetry::make_qnum(symmetry, {{"N", -1}});
  uni20::BlockSpace const left_bond(symmetry, {{q0, 1}}, "left-boundary");
  uni20::BlockSpace const right_bond(symmetry, {{q1, 1}}, "right-boundary");
  uni20::LocalSpace const left_physical(symmetry, {q0, q1}, "left-physical");
  uni20::LocalSpace const right_physical(symmetry, {q0, q1}, "right-physical");
  uni20::LocalSpace const left_auxiliary(symmetry, {q0}, "left-mpo-bond");
  uni20::LocalSpace const middle_auxiliary(symmetry, {q0, q1, qminus1}, "middle-mpo-bond");
  uni20::LocalSpace const right_auxiliary(symmetry, {q0}, "right-mpo-bond");

  Center initial = make_center(symmetry, left_bond, left_physical, right_physical, right_bond);
  initial.block(CenterKey{{0, 0, 1, 0}})[0, 0] = 1.0;
  initial.block(CenterKey{{0, 1, 0, 0}})[0, 0] = 0.0;

  Environment left_environment(symmetry, uni20::Codomain{left_bond, uni20::dual(left_auxiliary)},
                               uni20::Domain{left_bond}, {EnvironmentKey{{0, 0, 0}}});
  Environment right_environment(symmetry, uni20::Codomain{right_bond, uni20::dual(right_auxiliary)},
                                uni20::Domain{right_bond}, {EnvironmentKey{{0, 0, 0}}});
  left_environment.block(EnvironmentKey{{0, 0, 0}})[0, 0] = 1.0;
  right_environment.block(EnvironmentKey{{0, 0, 0}})[0, 0] = 1.0;

  Mpo first_mpo(symmetry, uni20::Codomain{left_auxiliary, left_physical},
                uni20::Domain{left_physical, middle_auxiliary},
                {MpoKey{{0, 0, 0, 0}}, MpoKey{{0, 1, 0, 1}}, MpoKey{{0, 1, 1, 0}}, MpoKey{{0, 0, 1, 2}}});
  first_mpo.block(MpoKey{{0, 0, 0, 0}})[] = 0.5;
  first_mpo.block(MpoKey{{0, 1, 1, 0}})[] = -0.5;
  first_mpo.block(MpoKey{{0, 1, 0, 1}})[] = 0.5;
  first_mpo.block(MpoKey{{0, 0, 1, 2}})[] = 0.5;

  Mpo second_mpo(symmetry, uni20::Codomain{middle_auxiliary, right_physical},
                 uni20::Domain{right_physical, right_auxiliary},
                 {MpoKey{{0, 0, 0, 0}}, MpoKey{{0, 1, 1, 0}}, MpoKey{{1, 0, 1, 0}}, MpoKey{{2, 1, 0, 0}}});
  second_mpo.block(MpoKey{{0, 0, 0, 0}})[] = 0.5;
  second_mpo.block(MpoKey{{0, 1, 1, 0}})[] = -0.5;
  second_mpo.block(MpoKey{{1, 0, 1, 0}})[] = 1.0;
  second_mpo.block(MpoKey{{2, 1, 0, 0}})[] = 1.0;

  Center incomplete(symmetry, uni20::Codomain{left_bond, left_physical, right_physical}, uni20::Domain{right_bond},
                    {CenterKey{{0, 0, 1, 0}}});
  EXPECT_THROW((static_cast<void>(uni20::tensor_network::make_two_site_effective_hamiltonian(
                   incomplete, left_environment, first_mpo, second_mpo, right_environment))),
               std::invalid_argument);

  auto effective_hamiltonian = uni20::tensor_network::make_two_site_effective_hamiltonian(
      initial, left_environment, first_mpo, second_mpo, right_environment);
  EXPECT_EQ(effective_hamiltonian.term_count(), 4);
  EXPECT_EQ(effective_hamiltonian.combined_environment_count(), 0);
  EXPECT_GT(effective_hamiltonian.prepared_intermediate_count(), 0);

  Center applied = make_center(symmetry, left_bond, left_physical, right_physical, right_bond);
#ifndef NDEBUG
  EXPECT_DEATH(effective_hamiltonian(incomplete, initial), "matches_center");
  EXPECT_DEATH(effective_hamiltonian(applied, incomplete), "matches_center");
#endif
  EXPECT_THROW(effective_hamiltonian(initial, initial), std::invalid_argument);
  effective_hamiltonian(applied, initial);
  EXPECT_NEAR((applied.block(CenterKey{{0, 0, 1, 0}})[0, 0]), -0.25, 1.0e-14);
  EXPECT_NEAR((applied.block(CenterKey{{0, 1, 0, 0}})[0, 0]), 0.5, 1.0e-14);

  uni20::krylov::BlockTensorMatrixFreeOps ops(initial, std::move(effective_hamiltonian));
  uni20::krylov::SymmetricEigenParams<double> params;
  params.eigenvalue_count = 1;
  params.krylov_dimension = 2;
  params.spectrum = uni20::krylov::SpectrumPart::SmallestAlgebraic;
  params.compute_eigenvectors = true;
  auto eigensystem = uni20::krylov::symmetric_lanczos_standard<double>(ops, initial, params);
  ASSERT_EQ(eigensystem.eigenvalues.size(), 1);
  EXPECT_NEAR(eigensystem.eigenvalues[0], -0.75, 1.0e-12);
  EXPECT_NEAR(ops.norm(eigensystem.eigenvectors[0]), 1.0, 1.0e-12);
}

TEST(TwoSiteDmrgSlice, SparseMpoPlanPreservesDirectedExchangeCoefficients)
{
  using Scalar = uni20::complex<double>;
  using ComplexCenter = uni20::tensor_network::TwoSiteCenter<Scalar, uni20::BlockSpace, uni20::LocalSpace,
                                                             uni20::LocalSpace, uni20::BlockSpace, Storage>;
  using ComplexMpo = uni20::tensor_network::MpoSite<Scalar, uni20::LocalSpace, uni20::LocalSpace, uni20::LocalSpace,
                                                    uni20::LocalSpace>;
  uni20::symmetry::Symmetry const symmetry{"N:U(1)"};
  auto const zero = uni20::symmetry::QNum::identity(symmetry);
  auto const one = uni20::symmetry::make_qnum(symmetry, {{"N", 1}});
  auto const minus_one = uni20::symmetry::make_qnum(symmetry, {{"N", -1}});
  uni20::BlockSpace const left(symmetry, {{zero, 1}}, "left"), right(symmetry, {{one, 1}}, "right");
  uni20::LocalSpace const p(symmetry, {zero, one}, "p"), q(symmetry, {zero, one}, "q");
  uni20::LocalSpace const edge(symmetry, {zero}, "edge"), middle(symmetry, {one, minus_one}, "middle");

  MpoKey const raise_p{{0, 1, 0, 0}}, lower_p{{0, 0, 1, 1}};
  MpoKey const lower_q{{0, 0, 1, 0}}, raise_q{{1, 1, 0, 0}};
  ComplexMpo first(symmetry, uni20::Codomain{edge, p}, uni20::Domain{p, middle}, {raise_p, lower_p});
  ComplexMpo second(symmetry, uni20::Codomain{middle, q}, uni20::Domain{q, edge}, {lower_q, raise_q});
  first.block(raise_p)[] = Scalar(2, 3);
  first.block(lower_p)[] = Scalar(2, -3);
  second.block(lower_q)[] = 1;
  second.block(raise_q)[] = 1;

  CenterKey const ket01{{0, 0, 1, 0}}, ket10{{0, 1, 0, 0}};
  ComplexCenter input(symmetry, uni20::Codomain{left, p, q}, uni20::Domain{right}, {ket01, ket10});
  ComplexCenter output(symmetry, input.codomain(), input.domain(), {ket01, ket10});
  auto left_env = uni20::tensor_network::make_identity_mpo_environment<Scalar>(left, edge, 0);
  auto right_env = uni20::tensor_network::make_identity_mpo_environment<Scalar>(right, edge, 0);
  auto apply = uni20::tensor_network::make_two_site_effective_hamiltonian(input, left_env, first, second, right_env);

  input.block(ket01)[0, 0] = 1;
  input.block(ket10)[0, 0] = 0;
  apply(output, input);
  EXPECT_EQ((output.block(ket01)[0, 0]), Scalar(0));
  EXPECT_EQ((output.block(ket10)[0, 0]), Scalar(2, 3));

  input.block(ket01)[0, 0] = 0;
  input.block(ket10)[0, 0] = 1;
  apply(output, input);
  EXPECT_EQ((output.block(ket01)[0, 0]), Scalar(2, -3));
  EXPECT_EQ((output.block(ket10)[0, 0]), Scalar(0));
}

TEST(TwoSiteDmrgSlice, AppliesDenseEnvironmentBlocksAsATimesBTimesCTranspose)
{
  uni20::symmetry::Symmetry const symmetry{"N:U(1)"};
  auto const q0 = uni20::symmetry::QNum::identity(symmetry);
  uni20::BlockSpace const left_bond(symmetry, {{q0, 2}}, "left-boundary");
  uni20::BlockSpace const right_bond(symmetry, {{q0, 2}}, "right-boundary");
  uni20::LocalSpace const left_physical(symmetry, {q0}, "left-physical");
  uni20::LocalSpace const right_physical(symmetry, {q0}, "right-physical");
  uni20::LocalSpace const left_auxiliary(symmetry, {q0}, "left-mpo-bond");
  uni20::LocalSpace const middle_auxiliary(symmetry, {q0}, "middle-mpo-bond");
  uni20::LocalSpace const right_auxiliary(symmetry, {q0}, "right-mpo-bond");

  CenterKey const center_key{{0, 0, 0, 0}};
  Center input(symmetry, uni20::Codomain{left_bond, left_physical, right_physical}, uni20::Domain{right_bond},
               {center_key});
  auto input_block = input.block(center_key);
  input_block[0, 0] = 5.0;
  input_block[0, 1] = 6.0;
  input_block[1, 0] = 7.0;
  input_block[1, 1] = 8.0;

  EnvironmentKey const environment_key{{0, 0, 0}};
  Environment left_environment(symmetry, uni20::Codomain{left_bond, uni20::dual(left_auxiliary)},
                               uni20::Domain{left_bond}, {environment_key});
  Environment right_environment(symmetry, uni20::Codomain{right_bond, uni20::dual(right_auxiliary)},
                                uni20::Domain{right_bond}, {environment_key});
  auto left_block = left_environment.block(environment_key);
  left_block[0, 0] = 1.0;
  left_block[0, 1] = 2.0;
  left_block[1, 0] = 3.0;
  left_block[1, 1] = 4.0;
  auto right_block = right_environment.block(environment_key);
  right_block[0, 0] = 9.0;
  right_block[0, 1] = 10.0;
  right_block[1, 0] = 11.0;
  right_block[1, 1] = 12.0;

  MpoKey const mpo_key{{0, 0, 0, 0}};
  Mpo first_mpo(symmetry, uni20::Codomain{left_auxiliary, left_physical},
                uni20::Domain{left_physical, middle_auxiliary}, {mpo_key});
  Mpo second_mpo(symmetry, uni20::Codomain{middle_auxiliary, right_physical},
                 uni20::Domain{right_physical, right_auxiliary}, {mpo_key});
  first_mpo.block(mpo_key)[] = 2.0;
  second_mpo.block(mpo_key)[] = 1.0;

  auto effective_hamiltonian = uni20::tensor_network::make_two_site_effective_hamiltonian(
      input, left_environment, first_mpo, second_mpo, right_environment);
  using ParallelCenter =
      uni20::tensor_network::TwoSiteCenter<double, uni20::BlockSpace, uni20::LocalSpace, uni20::LocalSpace,
                                           uni20::BlockSpace, uni20::ParallelSeparateSparseBlockStorage<>>;
  ParallelCenter output(symmetry, uni20::Codomain{left_bond, left_physical, right_physical}, uni20::Domain{right_bond},
                        {typename ParallelCenter::key_type{{0, 0, 0, 0}}});
  uni20::async::DebugScheduler scheduler;
  uni20::async::ScopedScheduler use_scheduler(&scheduler);
  effective_hamiltonian(output, input);

  auto result = output.block(typename ParallelCenter::key_type{{0, 0, 0, 0}});
  EXPECT_DOUBLE_EQ((result[0, 0]), 782.0);
  EXPECT_DOUBLE_EQ((result[0, 1]), 946.0);
  EXPECT_DOUBLE_EQ((result[1, 0]), 1774.0);
  EXPECT_DOUBLE_EQ((result[1, 1]), 2146.0);

  first_mpo.block(mpo_key)[] = 3.0;
  effective_hamiltonian(output, input);
  EXPECT_DOUBLE_EQ((result[0, 0]), 782.0);
  EXPECT_DOUBLE_EQ((result[0, 1]), 946.0);
  EXPECT_DOUBLE_EQ((result[1, 0]), 1774.0);
  EXPECT_DOUBLE_EQ((result[1, 1]), 2146.0);

  auto recompiled_hamiltonian = uni20::tensor_network::make_two_site_effective_hamiltonian(
      input, left_environment, first_mpo, second_mpo, right_environment);
  recompiled_hamiltonian(output, input);
  EXPECT_DOUBLE_EQ((result[0, 0]), 1173.0);
  EXPECT_DOUBLE_EQ((result[0, 1]), 1419.0);
  EXPECT_DOUBLE_EQ((result[1, 0]), 2661.0);
  EXPECT_DOUBLE_EQ((result[1, 1]), 3219.0);
}

} // namespace
