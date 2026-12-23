#include <uni20/krylov/block_tensor_vector.hpp>
#include <uni20/tensor_network/two_site_dmrg.hpp>

namespace
{
using namespace uni20;
using namespace uni20::symmetry;
using namespace uni20::tensor_network;

using Storage = SeparateSparseBlockStorage<>;
using DefaultCenter = TwoSiteCenter<double, BlockSpace, LocalSpace, LocalSpace, BlockSpace>;
using DefaultSite = MpsSite<double, BlockSpace, LocalSpace, BlockSpace>;
using DefaultMpo = MpoSite<double, LocalSpace, LocalSpace, LocalSpace, LocalSpace>;
using DefaultEnv = MpoEnvironment<double, BlockSpace, Dual<LocalSpace>, BlockSpace>;
using Plan = RabcContractionPlan<double, DefaultCenter::key_type, DefaultEnv::key_type, DefaultCenter::key_type,
                                 DefaultEnv::key_type>;

template <class Cat, bool Enabled> consteval bool check_network_operations()
{
  constexpr bool planar = Cat::fusion == FusionStyle::unique;
  using Center = TwoSiteCenter<double, BlockSpace, LocalSpace, LocalSpace, BlockSpace, Storage, Cat>;
  using Site = MpsSite<double, BlockSpace, LocalSpace, BlockSpace, Storage, Cat>;
  using Mpo = MpoSite<double, LocalSpace, LocalSpace, LocalSpace, LocalSpace, Storage, Cat>;
  using Env = MpoEnvironment<double, BlockSpace, Dual<LocalSpace>, BlockSpace, Storage, Cat>;
  static_assert(requires { typename krylov::BlockTensorVectorOps<Center>; } == planar);
  static_assert(requires { typename krylov::BlockTensorMatrixFreeOps<Center, void (*)(Center&, Center const&)>; } ==
                planar);
  static_assert(requires(krylov::BlockTensorVectorOps<DefaultCenter> const& ops, Center& c) {
    ops.prototype_view(c);
  } == Enabled);
  static_assert(requires(Env& e, DefaultSite& a, DefaultMpo& w) { extend_left_environment(e, a, w); } == Enabled);
  static_assert(requires(DefaultEnv& e, Site& a, DefaultMpo& w) { extend_right_environment(e, a, w); } == Enabled);
  static_assert(requires(DefaultEnv& e, DefaultSite& a, Mpo& w) { extend_left_environment(e, a, w); } == Enabled);
  static_assert(requires(Center& c, Plan& p, DefaultEnv& e, DefaultCenter& b) {
    prepare_rabc_contract(c, p, e, b, e);
  } == Enabled);
  static_assert(requires(DefaultCenter& c, Plan& p, DefaultEnv& e, Center& b) { rabc_contract(c, p, e, b, e); } ==
                Enabled);
  static_assert(requires(Center& c) { decompose_two_site_center(c); } == Enabled);
  if constexpr (planar)
  {
    using Svd = decltype(block_svd(repartition<2>(std::declval<Center&>())));
    static_assert(requires(Svd const& d, BlockSvdSelection<double> const& s) {
      materialize_two_site_mps_split(d, s, MpsSweepDirection::left_to_right);
    } == Enabled);
  }
  static_assert(requires(Center& c, DefaultEnv& e, DefaultMpo& w) {
    make_two_site_effective_hamiltonian(c, e, w, w, e);
  } == Enabled);
  static_assert(requires(DefaultCenter& c, DefaultEnv& e, Mpo& w) {
    make_two_site_effective_hamiltonian(c, e, w, w, e);
  } == Enabled);
  return true;
}

static_assert(check_network_operations<BosonicAbelian, true>());
static_assert(check_network_operations<Category<FusionStyle::unique, BraidingStyle::none>, false>());
static_assert(check_network_operations<Category<FusionStyle::unique, BraidingStyle::fermionic>, false>());
static_assert(check_network_operations<Category<FusionStyle::generic, BraidingStyle::bosonic>, false>());
} // namespace
