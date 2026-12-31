#pragma once

#include "precision_cases.hpp"

#include <array>
#include <string_view>

namespace uni20::test
{
enum class PrecisionProbe
{
  LogBarnesGIdentities,
  LogBarnesGReferenceAccuracy,
  ComplexLogGammaIdentities,
  ComplexLogGammaScaledComponents,
  ComplexLogGammaReferenceAccuracy,
  EpsilonAndRetainedIncrement,
  GenericPrecisionQueries,
  GenericPrecisionOperations,
  ReciprocalAccuracyImprovesWithPrecision,
  MathDispatchRetainsWorkingPrecision,
  ElementaryRetainsWorkingPrecision,
  ElementarySmallArguments,
  ElementaryAccuracyImprovesWithPrecision,
  UtilitiesRetainWorkingPrecision,
  FusedArithmeticRoundsOnce,
  UtilitiesBoundarySemantics,
  UtilityAccuracyImprovesWithPrecision,
  StandardSpecialAccuracy,
  StandardProviderIdentities,
  StandardProviderAccuracy,
  MathConstantsAccuracy,
  LogGammaAccuracy,
  BesselAccuracy,
  ModifiedBesselIdentities,
  ModifiedBesselAccuracy,
  MpfrSpecialIdentities,
  MpfrSpecialAccuracy,
  MpfrExtensionsStableArithmetic,
  PiScaledIdentities,
  PiScaledAccuracy,
  PiScaledPortableAccuracy,
  BetaIdentities,
  BetaAccuracy,
  BetaPortableAccuracy,
  AiryIdentities,
  AiryAccuracy,
  UpperGammaIdentities,
  UpperGammaAccuracy,
  ZetaIdentities,
  ZetaAccuracy,
  ExpintIdentities,
  ExpintAccuracy,
  DilogIdentities,
  DilogAccuracy,
  DigammaIdentities,
  DigammaAccuracy,
  FactorialIdentities,
  FactorialAccuracy,
  FiniteQuadratureIdentities,
  FiniteQuadratureAccuracy,
  FiniteQuadratureSampleReuse,
  ThetaConstantIdentities,
  ThetaConstantAccuracy,
  ThetaJetIdentities,
  ThetaJetAccuracy,
  AgmIdentities,
  AgmAccuracy,
  ReciprocalFunctionIdentities,
  ReciprocalFunctionAccuracy,
  CompoundIdentities,
  CompoundAccuracy,
  CompoundPortableAccuracy,
  ExponentialExtensionIdentities,
  ExponentialExtensionAccuracy,
  ExponentialExtensionPortableAccuracy,
  CpuMatrixOneNormRetainsIncrement,
  CpuReductionsRetainIncrement,
  CpuGemmRetainsIncrement,
  ProviderGemmRetainsIncrement,
  CpuSolveResolvesSmallGap,
  ProviderSolveResolvesSmallGap,
  CpuSolvePreservesExtendedExponentRange,
  ProviderSolvePreservesExtendedExponentRange,
  CpuSolveAccuracyImprovesWithPrecision,
  ProviderSolveAccuracyImprovesWithPrecision,
  CpuLuResolvesSmallGap,
  ProviderLuResolvesSmallGap,
  CpuLuAccuracyImprovesWithPrecision,
  ProviderLuAccuracyImprovesWithPrecision,
  CpuLogDeterminantRetainsPrecision,
  ProviderLogDeterminantRetainsPrecision,
  CpuLogDeterminantPreservesExtendedExponentRange,
  ProviderLogDeterminantPreservesExtendedExponentRange,
  CpuLeastSquares,
  ProviderLeastSquares,
  ProviderSvdLeastSquares,
  CpuLuCondition,
  ProviderLuCondition,
  CpuLuRefinement,
  ProviderLuRefinement,
  CpuLuRefinementMixedResidual,
  RandomizedRangeFactors,
  DecompositionFactors,
  DecompositionSpectrum,
  NonfiniteEigenInput,
  DecompositionAccuracyImprovesWithPrecision,
  ProjectedTridiagonalResolvesGap,
  ScaledEigenpairs,
  ProjectedScaleAtBreakdown,
  LanczosResolvesGapAndResidual,
  ArnoldiResolvesGap,
  ExponentialActionRetainsIncrement,
  GmresRotationAndSolve,
  GmresAccuracyImprovesWithPrecision,
  GmresMixedRefinement,
  GmresErrorDiagnostics,
  count
};

struct ProbeDescription
{
    char const* suite;
    char const* name;
    char const* backend;
};

inline constexpr std::array precision_probes{
    ProbeDescription{"NumericalScalar", "LogBarnesGIdentities", "scalar_math"},
    ProbeDescription{"NumericalScalar", "LogBarnesGReferenceAccuracy", "scalar_math"},
    ProbeDescription{"NumericalScalar", "ComplexLogGammaIdentities", "scalar_math"},
    ProbeDescription{"NumericalScalar", "ComplexLogGammaScaledComponents", "scalar_math"},
    ProbeDescription{"NumericalScalar", "ComplexLogGammaReferenceAccuracy", "scalar_math"},
    ProbeDescription{"NumericalScalar", "EpsilonAndRetainedIncrement", "scalar"},
    ProbeDescription{"NumericalScalar", "GenericPrecisionQueries", "scalar"},
    ProbeDescription{"NumericalLinalg", "GenericPrecisionOperations", "default_dispatch"},
    ProbeDescription{"NumericalScalar", "ReciprocalAccuracyImprovesWithPrecision", "scalar"},
    ProbeDescription{"NumericalScalar", "MathDispatchRetainsWorkingPrecision", "scalar_math"},
    ProbeDescription{"NumericalScalar", "ElementaryRetainsWorkingPrecision", "scalar_math"},
    ProbeDescription{"NumericalScalar", "ElementarySmallArguments", "scalar_math"},
    ProbeDescription{"NumericalScalar", "ElementaryAccuracyImprovesWithPrecision", "scalar_math"},
    ProbeDescription{"NumericalScalar", "UtilitiesRetainWorkingPrecision", "scalar_math"},
    ProbeDescription{"NumericalScalar", "FusedArithmeticRoundsOnce", "scalar_math"},
    ProbeDescription{"NumericalScalar", "UtilitiesBoundarySemantics", "scalar_math"},
    ProbeDescription{"NumericalScalar", "UtilityAccuracyImprovesWithPrecision", "scalar_math"},
    ProbeDescription{"NumericalScalar", "StandardSpecialAccuracy", "scalar_math"},
    ProbeDescription{"NumericalScalar", "StandardProviderIdentities", "scalar_math"},
    ProbeDescription{"NumericalScalar", "StandardProviderAccuracy", "scalar_math"},
    ProbeDescription{"NumericalScalar", "MathConstantsAccuracy", "scalar_constants"},
    ProbeDescription{"NumericalScalar", "LogGammaAccuracy", "scalar_math"},
    ProbeDescription{"NumericalScalar", "BesselAccuracy", "scalar_math"},
    ProbeDescription{"NumericalScalar", "ModifiedBesselIdentities", "scalar_math"},
    ProbeDescription{"NumericalScalar", "ModifiedBesselAccuracy", "scalar_math"},
    ProbeDescription{"NumericalScalar", "MpfrSpecialIdentities", "scalar_math"},
    ProbeDescription{"NumericalScalar", "MpfrSpecialAccuracy", "scalar_math"},
    ProbeDescription{"NumericalScalar", "MpfrExtensionsStableArithmetic", "scalar_math"},
    ProbeDescription{"NumericalScalar", "PiScaledIdentities", "scalar_math"},
    ProbeDescription{"NumericalScalar", "PiScaledAccuracy", "scalar_math"},
    ProbeDescription{"NumericalScalar", "PiScaledPortableAccuracy", "portable_native_math"},
    ProbeDescription{"NumericalScalar", "BetaIdentities", "scalar_math"},
    ProbeDescription{"NumericalScalar", "BetaAccuracy", "scalar_math"},
    ProbeDescription{"NumericalScalar", "BetaPortableAccuracy", "portable_native_math"},
    ProbeDescription{"NumericalScalar", "AiryIdentities", "scalar_math"},
    ProbeDescription{"NumericalScalar", "AiryAccuracy", "scalar_math"},
    ProbeDescription{"NumericalScalar", "UpperGammaIdentities", "scalar_math"},
    ProbeDescription{"NumericalScalar", "UpperGammaAccuracy", "scalar_math"},
    ProbeDescription{"NumericalScalar", "ZetaIdentities", "scalar_math"},
    ProbeDescription{"NumericalScalar", "ZetaAccuracy", "scalar_math"},
    ProbeDescription{"NumericalScalar", "ExpintIdentities", "scalar_math"},
    ProbeDescription{"NumericalScalar", "ExpintAccuracy", "scalar_math"},
    ProbeDescription{"NumericalScalar", "DilogIdentities", "scalar_math"},
    ProbeDescription{"NumericalScalar", "DilogAccuracy", "scalar_math"},
    ProbeDescription{"NumericalScalar", "DigammaIdentities", "scalar_math"},
    ProbeDescription{"NumericalScalar", "DigammaAccuracy", "scalar_math"},
    ProbeDescription{"NumericalScalar", "FactorialIdentities", "scalar_math"},
    ProbeDescription{"NumericalScalar", "FactorialAccuracy", "scalar_math"},
    ProbeDescription{"NumericalScalar", "FiniteQuadratureIdentities", "scalar_math"},
    ProbeDescription{"NumericalScalar", "FiniteQuadratureAccuracy", "scalar_math"},
    ProbeDescription{"NumericalScalar", "FiniteQuadratureSampleReuse", "scalar_math"},
    ProbeDescription{"NumericalScalar", "ThetaConstantIdentities", "scalar_math"},
    ProbeDescription{"NumericalScalar", "ThetaConstantAccuracy", "scalar_math"},
    ProbeDescription{"NumericalScalar", "ThetaJetIdentities", "scalar_math"},
    ProbeDescription{"NumericalScalar", "ThetaJetAccuracy", "scalar_math"},
    ProbeDescription{"NumericalScalar", "AgmIdentities", "scalar_math"},
    ProbeDescription{"NumericalScalar", "AgmAccuracy", "scalar_math"},
    ProbeDescription{"NumericalScalar", "ReciprocalFunctionIdentities", "scalar_math"},
    ProbeDescription{"NumericalScalar", "ReciprocalFunctionAccuracy", "scalar_math"},
    ProbeDescription{"NumericalScalar", "CompoundIdentities", "scalar_math"},
    ProbeDescription{"NumericalScalar", "CompoundAccuracy", "scalar_math"},
    ProbeDescription{"NumericalScalar", "CompoundPortableAccuracy", "portable_native_math"},
    ProbeDescription{"NumericalScalar", "ExponentialExtensionIdentities", "scalar_math"},
    ProbeDescription{"NumericalScalar", "ExponentialExtensionAccuracy", "scalar_math"},
    ProbeDescription{"NumericalScalar", "ExponentialExtensionPortableAccuracy", "portable_native_math"},
    ProbeDescription{"NumericalLinalg", "CpuMatrixOneNormRetainsIncrement", "cpu_reference"},
    ProbeDescription{"NumericalLinalg", "CpuReductionsRetainIncrement", "cpu_reference"},
    ProbeDescription{"NumericalLinalg", "CpuGemmRetainsIncrement", "cpu_reference"},
    ProbeDescription{"NumericalLinalg", "ProviderGemmRetainsIncrement", "blas_or_mplapack"},
    ProbeDescription{"NumericalLinalg", "CpuSolveResolvesSmallGap", "cpu_reference"},
    ProbeDescription{"NumericalLinalg", "ProviderSolveResolvesSmallGap", "lapack_or_mplapack"},
    ProbeDescription{"NumericalLinalg", "CpuSolvePreservesExtendedExponentRange", "cpu_reference"},
    ProbeDescription{"NumericalLinalg", "ProviderSolvePreservesExtendedExponentRange", "lapack_or_mplapack"},
    ProbeDescription{"NumericalLinalg", "CpuSolveAccuracyImprovesWithPrecision", "cpu_reference"},
    ProbeDescription{"NumericalLinalg", "ProviderSolveAccuracyImprovesWithPrecision", "lapack_or_mplapack"},
    ProbeDescription{"NumericalLinalg", "CpuLuResolvesSmallGap", "cpu_reference"},
    ProbeDescription{"NumericalLinalg", "ProviderLuResolvesSmallGap", "lapack_or_mplapack"},
    ProbeDescription{"NumericalLinalg", "CpuLuAccuracyImprovesWithPrecision", "cpu_reference"},
    ProbeDescription{"NumericalLinalg", "ProviderLuAccuracyImprovesWithPrecision", "lapack_or_mplapack"},
    ProbeDescription{"NumericalLinalg", "CpuLogDeterminantRetainsPrecision", "cpu_reference"},
    ProbeDescription{"NumericalLinalg", "ProviderLogDeterminantRetainsPrecision", "lapack_or_mplapack"},
    ProbeDescription{"NumericalLinalg", "CpuLogDeterminantPreservesExtendedExponentRange", "cpu_reference"},
    ProbeDescription{"NumericalLinalg", "ProviderLogDeterminantPreservesExtendedExponentRange", "lapack_or_mplapack"},
    ProbeDescription{"NumericalLinalg", "CpuLeastSquares", "cpu_reference"},
    ProbeDescription{"NumericalLinalg", "ProviderLeastSquares", "lapack"},
    ProbeDescription{"NumericalLinalg", "ProviderSvdLeastSquares", "lapack"},
    ProbeDescription{"NumericalLinalg", "CpuLuCondition", "cpu_reference"},
    ProbeDescription{"NumericalLinalg", "ProviderLuCondition", "lapack"},
    ProbeDescription{"NumericalLinalg", "CpuLuRefinement", "cpu_float32_factors"},
    ProbeDescription{"NumericalLinalg", "ProviderLuRefinement", "lapack_float32_factors"},
    ProbeDescription{"NumericalLinalg", "CpuLuRefinementMixedResidual", "cpu_float32_factors"},
    ProbeDescription{"NumericalLinalg", "RandomizedRangeFactors", "host"},
    ProbeDescription{"NumericalLinalg", "DecompositionFactors", "lapack"},
    ProbeDescription{"NumericalLinalg", "DecompositionSpectrum", "lapack"},
    ProbeDescription{"NumericalLinalg", "NonfiniteEigenInput", "lapack"},
    ProbeDescription{"NumericalLinalg", "DecompositionAccuracyImprovesWithPrecision", "lapack"},
    ProbeDescription{"NumericalKrylov", "ProjectedTridiagonalResolvesGap", "projected_lapack"},
    ProbeDescription{"NumericalKrylov", "ScaledEigenpairs", "native_krylov_projected_lapack"},
    ProbeDescription{"NumericalKrylov", "ProjectedScaleAtBreakdown", "native_krylov_projected_lapack"},
    ProbeDescription{"NumericalKrylov", "LanczosResolvesGapAndResidual", "native_krylov_projected_lapack"},
    ProbeDescription{"NumericalKrylov", "ArnoldiResolvesGap", "native_krylov_projected_lapack"},
    ProbeDescription{"NumericalKrylov", "ExponentialActionRetainsIncrement", "native_krylov_projected_lapack"},
    ProbeDescription{"NumericalKrylov", "GmresRotationAndSolve", "native_krylov"},
    ProbeDescription{"NumericalKrylov", "GmresAccuracyImprovesWithPrecision", "native_krylov"},
    ProbeDescription{"NumericalKrylov", "GmresMixedRefinement", "native_krylov_float32_inner"},
    ProbeDescription{"NumericalKrylov", "GmresErrorDiagnostics", "native_krylov"}};
static_assert(precision_probes.size() == static_cast<std::size_t>(PrecisionProbe::count));

struct ProbeCoverage
{
    std::string_view state = "ready";
    std::string_view reason = {};
};

// These are declared expectations, not queries of production kernel concepts.
// Losing a supported implementation must break its probe, not remove the test.
template <class C> constexpr ProbeCoverage probe_coverage(PrecisionProbe probe)
{
  if constexpr (!C::available)
    return {"unavailable", "scalar dependency or native format not configured"};
  else
  {
    using enum PrecisionProbe;
    if (probe == RandomizedRangeFactors && C::is_complex)
      return {"unsupported", "randomized range finders use real sketches"};
    bool const decomposition = probe == RandomizedRangeFactors || probe == ProviderLeastSquares ||
                               probe == ProviderSvdLeastSquares || probe == ProviderLuCondition ||
                               probe == DecompositionFactors || probe == DecompositionSpectrum ||
                               probe == NonfiniteEigenInput || probe == DecompositionAccuracyImprovesWithPrecision;
    if (decomposition)
    {
      if constexpr (C::binary80_provider)
      {
#if !UNI20_HAS_MPLAPACK_FLOAT80
        return {"unavailable", "enable float80 and UNI20_BACKEND_MPLAPACK"};
#elif !UNI20_HAS_MPLAPACK_FLOAT80_COMPLEX
        if constexpr (C::is_complex)
          return {"unsupported", "provider complex division is unsafe with distinct _Float64x"};
#endif
      }
#if !UNI20_HAS_MPLAPACK_MPREAL
      if constexpr (C::runtime) return {"unavailable", "enable mpreal and UNI20_BACKEND_MPLAPACK"};
#endif
#if !UNI20_HAS_MPLAPACK_FLOAT128
      if constexpr (!C::runtime && !C::binary80_provider && !std::same_as<typename C::real_type, float> &&
                    !std::same_as<typename C::real_type, double>)
        return {"unavailable", "enable float128 and UNI20_BACKEND_MPLAPACK for binary128 decompositions"};
#endif
    }
    if (probe == LogBarnesGIdentities || probe == LogBarnesGReferenceAccuracy)
      if constexpr (!C::is_complex) return {"not_applicable", "complex right-half-plane Barnes magnitude API"};
    if (probe == ComplexLogGammaIdentities || probe == ComplexLogGammaScaledComponents ||
        probe == ComplexLogGammaReferenceAccuracy)
      if constexpr (!C::is_complex) return {"not_applicable", "complex right-half-plane log-Gamma API"};
    if (probe == ThetaJetIdentities || probe == ThetaJetAccuracy)
      if constexpr (!C::is_complex) return {"not_applicable", "complex rectangular theta jet API"};
    [[maybe_unused]] bool const provider =
        probe == ProviderGemmRetainsIncrement || probe == ProviderSolveResolvesSmallGap ||
        probe == ProviderSolvePreservesExtendedExponentRange || probe == ProviderSolveAccuracyImprovesWithPrecision ||
        probe == ProviderLuResolvesSmallGap || probe == ProviderLuAccuracyImprovesWithPrecision ||
        probe == ProviderLogDeterminantRetainsPrecision ||
        probe == ProviderLogDeterminantPreservesExtendedExponentRange;
#if !UNI20_BACKEND_BLAS
    if constexpr (!C::runtime && !C::binary80_provider)
      if (probe == ProviderGemmRetainsIncrement)
        return {"unavailable", "configure UNI20_BACKEND_BLAS for native provider GEMM"};
#endif
#if !UNI20_HAS_MPLAPACK_FLOAT80
    if constexpr (C::binary80_provider)
      if (provider) return {"unavailable", "enable float80 and UNI20_BACKEND_MPLAPACK"};
#endif
#if !UNI20_HAS_MPLAPACK_FLOAT128
    if constexpr (C::kind == PrecisionKind::float128)
      if (provider) return {"unavailable", "enable float128 and UNI20_BACKEND_MPLAPACK"};
#endif
#if UNI20_HAS_MPLAPACK_FLOAT80 && !UNI20_HAS_MPLAPACK_FLOAT80_COMPLEX
    if constexpr (C::binary80_provider && C::is_complex)
      if (provider && probe != ProviderGemmRetainsIncrement)
        return {"unsupported", "provider complex division is unsafe with distinct _Float64x"};
#endif
    if constexpr (C::is_complex)
      if (probe == ElementaryRetainsWorkingPrecision || probe == ElementarySmallArguments ||
          probe == ElementaryAccuracyImprovesWithPrecision || probe == UtilitiesRetainWorkingPrecision ||
          probe == FusedArithmeticRoundsOnce || probe == UtilitiesBoundarySemantics ||
          probe == UtilityAccuracyImprovesWithPrecision)
        return {"not_applicable", "elementary and utility expansion covers real scalars"};
    if (probe == ModifiedBesselIdentities || probe == ModifiedBesselAccuracy || probe == FiniteQuadratureIdentities || probe == FiniteQuadratureAccuracy ||
        probe == FiniteQuadratureSampleReuse || probe == AiryIdentities || probe == AiryAccuracy ||
        probe == UpperGammaIdentities || probe == UpperGammaAccuracy || probe == ZetaIdentities ||
        probe == ZetaAccuracy || probe == ExpintIdentities || probe == ExpintAccuracy || probe == DilogIdentities ||
        probe == DilogAccuracy || probe == BetaIdentities || probe == BetaAccuracy || probe == BetaPortableAccuracy ||
        probe == DigammaIdentities || probe == DigammaAccuracy || probe == FactorialIdentities ||
        probe == ThetaConstantIdentities || probe == ThetaConstantAccuracy || probe == FactorialAccuracy ||
        probe == AgmIdentities || probe == AgmAccuracy || probe == PiScaledIdentities || probe == PiScaledAccuracy ||
        probe == PiScaledPortableAccuracy || probe == ReciprocalFunctionIdentities ||
        probe == ReciprocalFunctionAccuracy || probe == CompoundIdentities || probe == CompoundAccuracy ||
        probe == CompoundPortableAccuracy || probe == ExponentialExtensionIdentities ||
        probe == ExponentialExtensionAccuracy || probe == ExponentialExtensionPortableAccuracy)
    {
      if constexpr (C::is_complex) return {"not_applicable", "elementary extensions cover real scalars"};
      if constexpr (C::runtime)
        if (probe == BetaPortableAccuracy || probe == PiScaledPortableAccuracy || probe == CompoundPortableAccuracy ||
            probe == ExponentialExtensionPortableAccuracy)
          return {"not_applicable", "portable path covers native scalars"};
    }
    if constexpr (!C::runtime && !C::is_complex)
      if (probe == BetaAccuracy)
      {
#if defined(__cpp_lib_math_special_functions) && __cpp_lib_math_special_functions >= 201603L
        using R = typename C::real_type;
        if constexpr (std::same_as<R, float> || std::same_as<R, double> || std::same_as<R, long double>)
          return {"not_applicable", "retained Beta provider has separate StandardProviderAccuracy coverage"};
#endif
      }
    if (probe == StandardProviderIdentities || probe == StandardProviderAccuracy || probe == MathConstantsAccuracy)
    {
      if constexpr (C::is_complex) return {"not_applicable", "real special functions and constants"};
      if constexpr (!C::runtime)
      {
        if (probe != MathConstantsAccuracy)
        {
          using R = typename C::real_type;
          if constexpr (!std::same_as<R, float> && !std::same_as<R, double> && !std::same_as<R, long double>)
            return {"unsupported", "no standard Beta provider for this extension type"};
#if !defined(__cpp_lib_math_special_functions) || __cpp_lib_math_special_functions < 201603L
          return {"unavailable", "standard library does not advertise mathematical special functions"};
#endif
        }
      }
    }
    if (probe == LogGammaAccuracy || probe == BesselAccuracy)
    {
      if constexpr (C::is_complex) return {"not_applicable", "native special functions cover real scalars"};
      if constexpr (!C::runtime)
      {
        using R = typename C::real_type;
        bool gamma = false, bessel = false;
        if constexpr (std::same_as<R, float>)
        {
          gamma = UNI20_HAS_LGAMMA_R_FLOAT;
          bessel = UNI20_HAS_BESSEL_FLOAT;
        }
        else if constexpr (std::same_as<R, double>)
        {
          gamma = UNI20_HAS_LGAMMA_R_DOUBLE;
          bessel = UNI20_HAS_BESSEL_DOUBLE;
        }
        else if constexpr (std::same_as<R, long double>)
        {
          gamma = UNI20_HAS_LGAMMA_R_LONG_DOUBLE;
          bessel = UNI20_HAS_BESSEL_LONG_DOUBLE;
        }
#if UNI20_HAS_FLOAT128
        else if constexpr (std::same_as<R, float128>)
        {
          gamma = UNI20_HAS_LGAMMA_R_FLOAT128;
          bessel = UNI20_HAS_BESSEL_FLOAT128;
        }
#endif
        if (!(probe == LogGammaAccuracy ? gamma : bessel))
          return {"unavailable", "native special-function provider not detected for this scalar"};
      }
    }
    if (probe == StandardSpecialAccuracy || probe == MpfrSpecialIdentities || probe == MpfrSpecialAccuracy ||
        probe == MpfrExtensionsStableArithmetic)
    {
      if constexpr (C::is_complex) return {"not_applicable", "special-function expansion covers real scalars"};
      if constexpr (!C::runtime)
        if (probe != StandardSpecialAccuracy)
          return {"not_applicable", "MPFR-specific aggregate probe; native families have separate probes"};
    }
    switch (probe)
    {
      case LogBarnesGReferenceAccuracy:
      case ComplexLogGammaReferenceAccuracy:
      case DecompositionAccuracyImprovesWithPrecision:
      case StandardSpecialAccuracy:
      case StandardProviderAccuracy:
      case MathConstantsAccuracy:
      case PiScaledAccuracy:
      case PiScaledPortableAccuracy:
      case BetaAccuracy:
      case BetaPortableAccuracy:
      case AiryAccuracy:
      case UpperGammaAccuracy:
      case ZetaAccuracy:
      case ExpintAccuracy:
      case DilogAccuracy:
      case DigammaAccuracy:
      case FactorialAccuracy:
      case FiniteQuadratureAccuracy:
      case ThetaConstantAccuracy:
      case ThetaJetAccuracy:
      case AgmAccuracy:
      case ReciprocalFunctionAccuracy:
      case CompoundAccuracy:
      case CompoundPortableAccuracy:
      case ExponentialExtensionAccuracy:
      case ExponentialExtensionPortableAccuracy:
      case LogGammaAccuracy:
      case ModifiedBesselAccuracy:
      case BesselAccuracy:
      case UtilityAccuracyImprovesWithPrecision:
      case ElementaryAccuracyImprovesWithPrecision:
      case ReciprocalAccuracyImprovesWithPrecision:
      case GmresAccuracyImprovesWithPrecision:
      case CpuSolveAccuracyImprovesWithPrecision:
      case ProviderSolveAccuracyImprovesWithPrecision:
      case CpuLuAccuracyImprovesWithPrecision:
      case ProviderLuAccuracyImprovesWithPrecision:
#if !UNI20_HAS_MPREAL
        return {"unavailable", "MPFR required for independent 512-bit error measurement"};
#endif
        break;
      case CpuSolvePreservesExtendedExponentRange:
      case ProviderSolvePreservesExtendedExponentRange:
      case CpuLogDeterminantPreservesExtendedExponentRange:
      case ProviderLogDeterminantPreservesExtendedExponentRange:
        if constexpr (!C::runtime)
          if constexpr (numeric_limits<typename C::real_type>::max_exponent <= 1024)
            return {"not_applicable", "this probe requires a wider exponent range than double"};
        break;
      case ProjectedTridiagonalResolvesGap:
        if constexpr (C::is_complex) return {"not_applicable", "Hermitian tridiagonal projection is real"};
        [[fallthrough]];
      case LanczosResolvesGapAndResidual:
        if constexpr (!C::tridiagonal_eigen) return {"unavailable", "enable the real MPLAPACK eigensolver"};
        break;
      case ScaledEigenpairs:
      case ProjectedScaleAtBreakdown:
      case ArnoldiResolvesGap:
      case ExponentialActionRetainsIncrement:
        if constexpr (!C::projected_lapack)
          return {"unsupported",
                  "projected LAPACK wrappers and dependent Krylov solvers are not wired for this scalar"};
        break;
      default:
        break;
    }
#if !UNI20_HAS_MPLAPACK_MPREAL
    if constexpr (C::runtime)
      if (provider) return {"unavailable", "enable mpreal and UNI20_BACKEND_MPLAPACK"};
#endif
    return {};
  }
}

template <class... Cases, class Action> void for_each_precision_case(testing::Types<Cases...>, Action action)
{
  (action.template operator()<Cases>(), ...);
}

template <auto Probe, template <class> class Test>
bool register_precision_probe(char const* group, char const* name, char const* file, int line, char const* domain)
{
  // The central probes have an independent inventory in precision_probes.
  // Algorithm suites declare their inventory at each test definition.
  if constexpr (!std::same_as<decltype(Probe), PrecisionProbe>) declare_precision_probe(Probe, group, name, domain);

  for_each_precision_case(PrecisionCases{}, [&]<class C>() {
    if constexpr (probe_coverage<C>(Probe).state == "ready")
    {
      auto suite = std::string(group) + "/" + C::name();
      // All probes in a scalar's suite share this fixture type. Google Test
      // owns the returned instance, just as it does for TEST/TYPED_TEST.
      testing::RegisterTest(suite.c_str(), name, nullptr, nullptr, file, line,
                            []() -> PrecisionTest<C>* { return new Test<C>; });
    }
  });
  return true;
}

// TYPED_TEST applies one type list to every operation in a suite. RegisterTest
// lets us retain the suite names while selecting applicable cases per operation.
#define UNI20_PRECISION_TEST(SUITE, NAME)                                                                              \
  static_assert(std::string_view(precision_probes[static_cast<std::size_t>(PrecisionProbe::NAME)].suite) == #SUITE &&  \
                std::string_view(precision_probes[static_cast<std::size_t>(PrecisionProbe::NAME)].name) == #NAME);     \
  UNI20_PRECISION_TEST_FOR(SUITE, NAME, ::uni20::test::PrecisionProbe::NAME)

// Algorithm suites can share one declared domain across many regression
// tests while using the same contexts and registration as individual probes.
#define UNI20_PRECISION_TEST_FOR(SUITE, NAME, DOMAIN)                                                                  \
  template <class TypeParam> class SUITE##_##NAME : public ::uni20::test::PrecisionTest<TypeParam> {                   \
      void TestBody() override;                                                                                        \
  };                                                                                                                   \
  [[maybe_unused]] static bool const SUITE##_##NAME##_registered =                                                     \
      ::uni20::test::register_precision_probe<DOMAIN, SUITE##_##NAME>(#SUITE, #NAME, __FILE__, __LINE__, #DOMAIN);     \
  template <class TypeParam> void SUITE##_##NAME<TypeParam>::TestBody()
} // namespace uni20::test
