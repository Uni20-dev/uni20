#pragma once

#include "../numerics/precision_manifest.hpp"

#include <vector>

namespace uni20::test
{
// Keep the expected domains independent of the production concepts.
enum class KrylovCases
{
  All,
  Real,
  Complex,
  DenseConjugation,
  Refined,
  Fixed,
  FixedReal,
  FixedComplex,
  ExponentialReal,
  ExponentialComplex,
  Projected,
  ProjectedReal,
  ProjectedComplex
};

template <class C> constexpr ProbeCoverage probe_coverage(KrylovCases domain)
{
  if constexpr (!C::available)
    return {"unavailable", "scalar dependency or native format not configured"};
  else
  {
    using enum KrylovCases;
    // #582 fixes binary128 accuracy of the dense exponential used by these cases.
    if (domain == ExponentialReal || domain == ExponentialComplex)
    {
      if (C::kind == PrecisionKind::float128) return {"unsupported", "dense Pade precision pending #582"};
      domain = domain == ExponentialReal ? ProjectedReal : ProjectedComplex;
    }
    if (C::is_complex && (domain == Real || domain == FixedReal || domain == ProjectedReal))
      return {"not_applicable", "real input"};
    if (!C::is_complex && (domain == Complex || domain == FixedComplex || domain == ProjectedComplex))
      return {"not_applicable", "complex input"};
    // #584. The local dotc, gemv and gerc use std::conj, including for
    // MPC. Layout copies allocate without a default precision. Taylor
    // currently requires fixed limits and fixed-precision stepping.
    if (domain == DenseConjugation && C::runtime && C::is_complex)
      return {"unsupported", "local dense conjugation requires std::conj"};
    if (domain == Refined && C::digits() <= 24)
      return {"not_applicable", "outer precision must exceed the float correction precision"};
    if (C::runtime && (domain == Fixed || domain == FixedReal || domain == FixedComplex))
      return {"unsupported", "fixed precision required"};
    if (!C::projected_lapack && (domain == Projected || domain == ProjectedReal || domain == ProjectedComplex))
      return {"unsupported", "requires projected LAPACK"};
    return {};
  }
}

struct KrylovProbe : ProbeDescription
{
    KrylovCases domain;
};

inline std::vector<KrylovProbe>& krylov_probes()
{
  static std::vector<KrylovProbe> probes;
  return probes;
}

inline void declare_precision_probe(KrylovCases domain, char const* suite, char const* name, char const* label)
{
  krylov_probes().push_back({{suite, name, label}, domain});
}

inline void record_krylov_matrix()
{
  auto const& probes = krylov_probes();
  record_precision_matrix(
      probes, [&](std::size_t i) { return probes[i].domain; },
      [](std::string_view name) {
        return !name.starts_with("Numerical") && (name.contains("/Real") || name.contains("/Complex"));
      });
}
} // namespace uni20::test

namespace
{
using uni20::test::expect_equal;
using uni20::test::expect_error_at_most;
using uni20::test::KrylovCases;

template <class C> typename C::real_type quiet_nan()
{
#if UNI20_HAS_MPREAL
  if constexpr (C::runtime)
    return uni20::mpreal("nan", C::precision());
  else
#endif
    return uni20::numeric_limits<typename C::real_type>::quiet_NaN();
}

// A representable power of two whose square overflows in the tested type.
// Both it and its reciprocal are normal.
template <class C> typename C::real_type large_scale()
{
  using std::ldexp;
#if UNI20_HAS_MPREAL
  if constexpr (C::runtime)
    return ldexp(C::real(1), mpfr_get_emax() * 3 / 4);
  else
#endif
    return ldexp(C::real(1), uni20::numeric_limits<typename C::real_type>::max_exponent * 3 / 4);
}
} // namespace
