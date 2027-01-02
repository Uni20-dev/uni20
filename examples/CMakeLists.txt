add_compile_options(${UNI20_PRIVATE_UNDEF_OPTIONS})

function(uni20_add_example target source)
  add_executable(${target} ${source})
  target_link_libraries(${target} PRIVATE ${ARGN})
endfunction()

uni20_add_example(task_accounting_example async/task_accounting_example.cpp uni20_async uni20_tbb)
add_test(NAME TaskAccountingExample COMMAND task_accounting_example)

uni20_add_example(gmres_transfer_example krylov/gmres_transfer_example.cpp uni20_krylov)
uni20_add_example(gmres_refinement_example krylov/gmres_refinement_example.cpp uni20_krylov)
add_test(NAME GmresTransferExample COMMAND gmres_transfer_example)
add_test(NAME GmresRefinementExample COMMAND gmres_refinement_example)

uni20_add_example(dense_decomposition_precision_example linalg/dense_decomposition_precision_example.cpp uni20_linalg)
add_test(NAME DenseDecompositionPrecisionExample COMMAND dense_decomposition_precision_example)
uni20_add_example(rank_aware_numerics_example linalg/rank_aware_numerics_example.cpp uni20_linalg)
uni20_add_example(lu_refinement_example linalg/lu_refinement_example.cpp uni20_linalg)
add_test(NAME LuRefinementExample COMMAND lu_refinement_example)
add_test(NAME RankAwareNumericsExample COMMAND rank_aware_numerics_example)
uni20_add_example(least_squares_precision_example linalg/least_squares_precision_example.cpp uni20_linalg)
add_test(NAME LeastSquaresPrecisionExample COMMAND least_squares_precision_example)

uni20_add_example(generic_precision_example linalg/generic_precision_example.cpp uni20_linalg)
add_test(NAME GenericPrecisionExample COMMAND generic_precision_example)

if(UNI20_HAS_MPREAL)
  uni20_add_example(mpreal_data_table_example presentation/mpreal_data_table_example.cpp uni20_common)
  add_test(NAME MpRealDataTableExample COMMAND mpreal_data_table_example)
  uni20_add_example(mpreal_example common/mpreal_example.cpp uni20_core)
  add_test(NAME MpRealExample COMMAND mpreal_example)
  uni20_add_example(mpreal_exact_example common/mpreal_exact_example.cpp uni20_core)
  add_test(NAME MpRealExactExample COMMAND mpreal_exact_example)
  uni20_add_example(mpreal_elementary_example common/mpreal_elementary_example.cpp uni20_core)
  add_test(NAME MpRealElementaryExample COMMAND mpreal_elementary_example)
  uni20_add_example(mpreal_utilities_example common/mpreal_utilities_example.cpp uni20_core)
  add_test(NAME MpRealUtilitiesExample COMMAND mpreal_utilities_example)
  uni20_add_example(mpreal_special_example common/mpreal_special_example.cpp uni20_core)
  add_test(NAME MpRealSpecialExample COMMAND mpreal_special_example)
  uni20_add_example(tensor_precision_example common/tensor_precision_example.cpp uni20_core uni20_linalg)
  add_test(NAME TensorPrecisionExample COMMAND tensor_precision_example)
  uni20_add_example(precision_policy_example common/precision_policy_example.cpp uni20_core uni20_linalg)
  add_test(NAME PrecisionPolicyExample COMMAND precision_policy_example)
endif()
if(UNI20_HAS_MPREAL)
  uni20_add_example(mpcomplex_example common/mpcomplex_example.cpp uni20_core)
  add_test(NAME MpComplexExample COMMAND mpcomplex_example)
endif()
if(UNI20_HAS_MPLAPACK_MPREAL)
  uni20_add_example(mplapack_mpfr_example common/mplapack_mpfr_example.cpp uni20_linalg)
  add_test(NAME MplapackMpfrExample COMMAND mplapack_mpfr_example)
  uni20_add_example(mplapack_precision_example async/mplapack_precision_example.cpp uni20_linalg uni20_async uni20_tbb)
  add_test(NAME MplapackPrecisionExample COMMAND mplapack_precision_example)
endif()

uni20_add_example(digamma_example common/digamma_example.cpp uni20_core)
add_test(NAME DigammaExample COMMAND digamma_example)
uni20_add_example(beta_example common/beta_example.cpp uni20_core)
add_test(NAME BetaExample COMMAND beta_example)
uni20_add_example(dilog_example common/dilog_example.cpp uni20_core)
add_test(NAME DilogExample COMMAND dilog_example)
uni20_add_example(expint_example common/expint_example.cpp uni20_core)
add_test(NAME ExpintExample COMMAND expint_example)
uni20_add_example(zeta_example common/zeta_example.cpp uni20_core)
add_test(NAME ZetaExample COMMAND zeta_example)
uni20_add_example(upper_gamma_example common/upper_gamma_example.cpp uni20_core)
add_test(NAME UpperGammaExample COMMAND upper_gamma_example)
uni20_add_example(airy_example common/airy_example.cpp uni20_core)
add_test(NAME AiryExample COMMAND airy_example)
uni20_add_example(factorial_example common/factorial_example.cpp uni20_core)
add_test(NAME FactorialExample COMMAND factorial_example)
uni20_add_example(native_agm_example common/native_agm_example.cpp uni20_core)
add_test(NAME NativeAgmExample COMMAND native_agm_example)
uni20_add_example(native_reciprocal_math_example common/native_reciprocal_math_example.cpp uni20_core)
add_test(NAME NativeReciprocalMathExample COMMAND native_reciprocal_math_example)
uni20_add_example(native_compound_example common/native_compound_example.cpp uni20_core)
add_test(NAME NativeCompoundExample COMMAND native_compound_example)
uni20_add_example(native_exponential_math_example common/native_exponential_math_example.cpp uni20_core)
add_test(NAME NativeExponentialMathExample COMMAND native_exponential_math_example)

uni20_add_example(buildinfo_example common/buildinfo_example.cpp fmt::fmt uni20_core uni20_common)
if(TARGET GTest::gtest)
  uni20_add_example(gtest_floating_eq_example common/gtest_floating_eq_example.cpp fmt::fmt uni20_common GTest::gtest)
endif()
uni20_add_example(trace_example common/trace_example.cpp fmt::fmt uni20_common)
uni20_add_example(stacktrace_frame_probe common/stacktrace_frame_probe.cpp uni20_common uni20_tbb)
target_compile_definitions(stacktrace_frame_probe PRIVATE UNI20_FRAME_PROBE_WITH_TBB=1)
add_test(NAME StacktraceFrameProbe COMMAND stacktrace_frame_probe)
if(NOT UNI20_ENABLE_STACKTRACE)
  set_target_properties(stacktrace_frame_probe PROPERTIES ENABLE_EXPORTS ON)
  target_link_libraries(stacktrace_frame_probe PRIVATE ${CMAKE_DL_LIBS})
endif()

uni20_add_example(mdspan_example mdspan/mdspan_example.cpp fmt::fmt uni20_common)

uni20_add_example(block_tensor_example symmetry/block_tensor_example.cpp uni20_symmetry)
add_test(NAME BlockTensorExample COMMAND block_tensor_example)
uni20_add_example(block_tensor_product_state_example symmetry/block_tensor_product_state_example.cpp uni20_symmetry)
add_test(NAME BlockTensorProductStateExample COMMAND block_tensor_product_state_example)
uni20_add_example(block_tensor_aklt_example symmetry/block_tensor_aklt_example.cpp uni20_symmetry)
add_test(NAME BlockTensorAkltExample COMMAND block_tensor_aklt_example)
uni20_add_example(block_tensor_svd_truncation_example symmetry/block_tensor_svd_truncation_example.cpp
                  uni20_symmetry)
add_test(NAME BlockTensorSvdTruncationExample COMMAND block_tensor_svd_truncation_example)
uni20_add_example(block_tensor_svd_nullspace_example symmetry/block_tensor_svd_nullspace_example.cpp
                  uni20_symmetry)
add_test(NAME BlockTensorSvdNullspaceExample COMMAND block_tensor_svd_nullspace_example)

uni20_add_example(ising_hotrg_example models/ising_hotrg_example.cpp uni20_linalg uni20_async uni20_tbb)
add_test(NAME IsingHotrgExample COMMAND ising_hotrg_example --check)
add_test(NAME IsingHotrgFlowExample COMMAND ising_hotrg_example --bond=8 --rounds=6)
add_test(NAME IsingHotrgLowTemperature
         COMMAND ising_hotrg_example --temperature=0.004 --bond=1 --rounds=1 --onsager-points=16)
add_test(NAME IsingHotrgVeryLowTemperature
         COMMAND ising_hotrg_example --temperature=0.0001 --bond=4 --rounds=2 --onsager-points=16)
add_test(NAME IsingHotrgLongFlow
         COMMAND ising_hotrg_example --bond=1 --rounds=1100 --onsager-points=16)
add_test(NAME IsingHotrgFloat32
         COMMAND ising_hotrg_example --precision=fp32 --bond=4 --rounds=1 --onsager-points=16)
if(UNI20_HAS_MPLAPACK_FLOAT80)
  add_test(NAME IsingHotrgFloat80
           COMMAND ising_hotrg_example --precision=fp80 --bond=4 --rounds=1 --onsager-points=16)
endif()
if(UNI20_HAS_MPLAPACK_FLOAT128)
  add_test(NAME IsingHotrgFloat128
           COMMAND ising_hotrg_example --precision=fp128 --bond=4 --rounds=1 --onsager-points=16)
endif()
if(UNI20_HAS_MPLAPACK_MPREAL)
  foreach(bits IN ITEMS 128 256)
    add_test(NAME IsingHotrgMpreal${bits}
             COMMAND ising_hotrg_example --precision=mpreal --bits=${bits} --bond=4 --rounds=1 --onsager-points=16)
  endforeach()
endif()
add_test(NAME IsingHotrgRejectFixedBits COMMAND ising_hotrg_example --precision=fp64 --bits=128)
set_tests_properties(IsingHotrgRejectFixedBits PROPERTIES WILL_FAIL TRUE)
add_test(NAME IsingHotrgEighFlow COMMAND ising_hotrg_example --gram-cut=eigh --bond=8 --rounds=6)
add_test(NAME IsingHotrgSelectedEighFlow COMMAND ising_hotrg_example --gram-cut=selected-eigh --bond=8 --rounds=6)
foreach(method IN ITEMS rsvd nystrom)
  add_test(NAME IsingHotrgFlow_${method} COMMAND ising_hotrg_example --gram-cut=${method} --bond=8 --rounds=3
           --seed=71 --oversampling=5 --power-iterations=2 --onsager-points=16)
  foreach(precision IN ITEMS fp80 fp128 mpreal)
    if((precision STREQUAL fp80 AND UNI20_HAS_MPLAPACK_FLOAT80) OR
       (precision STREQUAL fp128 AND UNI20_HAS_MPLAPACK_FLOAT128) OR
       (precision STREQUAL mpreal AND UNI20_HAS_MPLAPACK_MPREAL))
      add_test(NAME IsingHotrgFlow_${method}_${precision}
               COMMAND ising_hotrg_example --gram-cut=${method} --precision=${precision}
                       --bond=4 --rounds=2 --onsager-points=16)
    endif()
  endforeach()
endforeach()
# The Jacobi cuts have only CUDA implementations.
add_test(NAME IsingHotrgRejectHostJacobi COMMAND ising_hotrg_example --gram-cut=jacobi-eigh --bond=4 --rounds=1)
set_tests_properties(IsingHotrgRejectHostJacobi PROPERTIES WILL_FAIL TRUE)
# The explicit divide-and-conquer cuts have only host implementations.
add_test(NAME IsingHotrgDcEighFlow COMMAND ising_hotrg_example --gram-cut=dc-eigh --bond=8 --rounds=6)
add_test(NAME IsingHotrgDcSvdFlow COMMAND ising_hotrg_example --gram-cut=dc-svd --bond=8 --rounds=6)
add_test(NAME IsingHotrgCutBenchmark COMMAND ising_hotrg_example --benchmark-gram-cut --bonds=4,8 --rounds=2
                                             --repeat=1)
if(UNI20_BACKEND_CUDA AND UNI20_BACKEND_CUBLAS AND UNI20_BACKEND_CUSOLVER)
  add_test(NAME IsingHotrgCudaCheck COMMAND ising_hotrg_example --execution=cuda --check)
  add_test(NAME IsingHotrgCudaFlow COMMAND ising_hotrg_example --execution=cuda --bond=8 --rounds=6)
  add_test(NAME IsingHotrgCudaFloat32 COMMAND ising_hotrg_example --execution=cuda --precision=fp32 --bond=4 --rounds=2
                                              --onsager-points=16)
  # A step on a tensor held by a second device; skipped on a host with one usable device.
  add_test(NAME IsingHotrgCudaSecondDevice COMMAND ising_hotrg_example --execution=cuda --second-cuda-device=1 --check)
  add_test(NAME IsingHotrgCudaCutBenchmark COMMAND ising_hotrg_example --execution=cuda --benchmark-gram-cut
                                                   --bonds=4,8 --rounds=2 --repeat=1)
  add_test(NAME IsingHotrgCudaJacobiEighFlow COMMAND ising_hotrg_example --execution=cuda --gram-cut=jacobi-eigh
                                                     --bond=8 --rounds=6)
  add_test(NAME IsingHotrgCudaJacobiSvdFlow COMMAND ising_hotrg_example --execution=cuda --gram-cut=jacobi-svd
                                                    --bond=8 --rounds=6)
  foreach(method IN ITEMS rsvd nystrom)
    add_test(NAME IsingHotrgCudaFlow_${method} COMMAND ising_hotrg_example --execution=cuda --gram-cut=${method}
             --precision=fp32 --bond=8 --rounds=3 --seed=71 --oversampling=5 --power-iterations=2 --onsager-points=16)
    set_tests_properties(IsingHotrgCudaFlow_${method} PROPERTIES LABELS gpu SKIP_RETURN_CODE 77)
  endforeach()
  # The example exits with 77 when a CUDA device is not available, which CTest reports as skipped.
  set_tests_properties(IsingHotrgCudaCheck IsingHotrgCudaFlow IsingHotrgCudaFloat32 IsingHotrgCudaSecondDevice
                       IsingHotrgCudaCutBenchmark IsingHotrgCudaJacobiEighFlow IsingHotrgCudaJacobiSvdFlow
                       PROPERTIES LABELS gpu SKIP_RETURN_CODE 77)
  add_test(NAME IsingHotrgRejectCudaDc COMMAND ising_hotrg_example --execution=cuda --gram-cut=dc-eigh --bond=4
                                               --rounds=1)
  set_tests_properties(IsingHotrgRejectCudaDc PROPERTIES WILL_FAIL TRUE)
else()
  add_test(NAME IsingHotrgRejectCuda COMMAND ising_hotrg_example --execution=cuda --bond=4 --rounds=1)
  set_tests_properties(IsingHotrgRejectCuda PROPERTIES WILL_FAIL TRUE)
endif()

if(UNI20_BUILD_CLI)
  uni20_add_example(xy_hotrg_example models/xy_hotrg_example.cpp uni20_symmetry uni20_linalg uni20_krylov
                    uni20_cli uni20_async uni20_tbb uni20_loaded_libraries)
  target_sources(xy_hotrg_example PRIVATE models/xy_hotrg_cli.cpp models/xy_hotrg_checks.cpp models/xy_hotrg_wide.cpp)
  uni20_target_provenance(xy_hotrg_example HEADER xy_hotrg_revision.hpp NAMESPACE xy_hotrg_build SOURCE_DIR "${PROJECT_SOURCE_DIR}")
  add_test(NAME XyHotrgExample COMMAND xy_hotrg_example --check)
  add_test(NAME XyHotrgRejectCpuDevice COMMAND xy_hotrg_example --cuda-device=0 --rounds=0)
  set_tests_properties(XyHotrgRejectCpuDevice PROPERTIES WILL_FAIL TRUE)
  if(TARGET uni20_backend_cutensor AND TARGET uni20_backend_cublas AND TARGET uni20_backend_cusolver)
    add_test(NAME XyHotrgCudaScan COMMAND xy_hotrg_example --execution=cuda --locate --precision=fp32
             --window=1 --bond=4 --rounds=1 --rings=1 --t-min=0.89 --t-max=0.91 --t-step=0.01)
    set_tests_properties(XyHotrgCudaScan PROPERTIES LABELS gpu SKIP_RETURN_CODE 77)
  else()
    add_test(NAME XyHotrgRejectCuda COMMAND xy_hotrg_example --execution=cuda --rounds=0)
    set_tests_properties(XyHotrgRejectCuda PROPERTIES WILL_FAIL TRUE)
  endif()
  find_program(UNI20_TEST_PYTHON NAMES python3)
  if(UNI20_TEST_PYTHON)
    if(TARGET uni20_backend_cutensor AND TARGET uni20_backend_cublas AND TARGET uni20_backend_cusolver)
      add_test(NAME XyHotrgCudaFlow COMMAND "${UNI20_TEST_PYTHON}"
        "${PROJECT_SOURCE_DIR}/tests/models/check_hotrg_cuda.py" "$<TARGET_FILE:xy_hotrg_example>" xy)
      set_tests_properties(XyHotrgCudaFlow PROPERTIES LABELS gpu SKIP_RETURN_CODE 77)
    endif()
    add_test(NAME XyHotrgOutput COMMAND "${UNI20_TEST_PYTHON}"
      "${PROJECT_SOURCE_DIR}/tests/models/check_xy_hotrg_output.py" "$<TARGET_FILE:xy_hotrg_example>"
      $<$<BOOL:${UNI20_BACKEND_BLAS}>:--blas>
      $<$<BOOL:${UNI20_HAS_MPLAPACK_FLOAT128}>:--fp128>
      $<$<BOOL:${UNI20_HAS_MPLAPACK_FLOAT80}>:--fp80>
      $<$<BOOL:${UNI20_HAS_MPLAPACK_MPREAL}>:--mpreal>)
  endif()
  add_test(NAME XyHotrgFlowExample COMMAND xy_hotrg_example --window=2 --bond=9 --rounds=3)
  add_test(NAME XyHotrgGlobalRule COMMAND xy_hotrg_example --window=2 --bond=9 --rounds=2 --rule=global --max-charge=2)
  add_test(NAME XyHotrgLocate
           COMMAND xy_hotrg_example --locate --window=2 --bond=9 --rounds=3 --t-min=0.890 --t-max=0.898 --t-step=0.004)
  add_test(NAME XyHotrgLocateFloat32
           COMMAND xy_hotrg_example --locate --precision=fp32 --window=2 --bond=9 --rounds=2 --rings=1,2
                   --t-min=0.890 --t-max=0.898 --t-step=0.004)
  # The bond holds the whole window. Some Gram weights are zero and can come back with either sign.
  add_test(NAME XyHotrgLocateZeroWeights
           COMMAND xy_hotrg_example --locate --precision=fp32 --window=4 --bond=81 --rounds=1 --rings=1
                   --t-min=0.88 --t-max=0.91 --t-step=0.01)
  if(UNI20_HAS_MPLAPACK_FLOAT128)
    add_test(NAME XyHotrgLocateFloat128
             COMMAND xy_hotrg_example --locate --precision=fp128 --window=2 --bond=9 --rounds=2 --rings=1,2
                     --t-min=0.890 --t-max=0.898 --t-step=0.004)
  endif()
  add_test(NAME XyHotrgRejectPrecision COMMAND xy_hotrg_example --locate --precision=fp80)
  set_tests_properties(XyHotrgRejectPrecision PROPERTIES WILL_FAIL TRUE)
  if(UNI20_HAS_MPLAPACK_FLOAT80)
    add_test(NAME XyHotrgFloat80 COMMAND xy_hotrg_example --precision=fp80 --window=1 --bond=5 --rounds=2)
    add_test(NAME XyHotrgDenseFloat80
             COMMAND xy_hotrg_example --dense --precision=fp80 --window=1 --bond=5 --rounds=1)
  endif()
  if(UNI20_HAS_MPLAPACK_MPREAL)
    foreach(bits IN ITEMS 128 256)
      add_test(NAME XyHotrgMpreal${bits}
               COMMAND xy_hotrg_example --precision=mpreal --bits=${bits} --window=1 --bond=5 --rounds=2)
    endforeach()
  else()
    add_test(NAME XyHotrgRejectMpreal COMMAND xy_hotrg_example --precision=mpreal --rounds=0)
    set_tests_properties(XyHotrgRejectMpreal PROPERTIES PASS_REGULAR_EXPRESSION "--precision: mpreal not in")
  endif()
  add_test(NAME XyHotrgRejectFixedBits COMMAND xy_hotrg_example --precision=fp64 --bits=128)
  set_tests_properties(XyHotrgRejectFixedBits PROPERTIES PASS_REGULAR_EXPRESSION "--bits requires --precision=mpreal")
  # The unscaled vertex would overflow at this temperature.
  add_test(NAME XyHotrgLowTemperature COMMAND xy_hotrg_example --temperature=0.0001 --window=0 --bond=1 --rounds=2)
  # The width is reported logarithmically.
  add_test(NAME XyHotrgLongFlow COMMAND xy_hotrg_example --window=0 --bond=1 --rounds=80)
  add_test(NAME XyHotrgRejectRounds COMMAND xy_hotrg_example --window=0 --bond=1 --rounds=-1)
  add_test(NAME XyHotrgRejectRings COMMAND xy_hotrg_example --locate --rings=1,1)
  set_tests_properties(XyHotrgRejectRounds XyHotrgRejectRings PROPERTIES WILL_FAIL TRUE)

  uni20_add_example(clock_potts_hotrg_example models/clock_potts_hotrg_example.cpp uni20_symmetry uni20_linalg uni20_krylov
                    uni20_cli uni20_async uni20_tbb uni20_loaded_libraries)
  target_sources(clock_potts_hotrg_example PRIVATE models/clock_potts_hotrg_cli.cpp models/clock_potts_hotrg_checks.cpp)
  uni20_target_provenance(clock_potts_hotrg_example HEADER clock_potts_hotrg_revision.hpp NAMESPACE clock_potts_hotrg_build
                          SOURCE_DIR "${PROJECT_SOURCE_DIR}")
  add_test(NAME ClockPottsHotrgExample COMMAND clock_potts_hotrg_example --check)
  add_test(NAME ClockPottsHotrgRejectCpuDevice COMMAND clock_potts_hotrg_example --cuda-device=0 --rounds=0)
  set_tests_properties(ClockPottsHotrgRejectCpuDevice PROPERTIES
    PASS_REGULAR_EXPRESSION "--cuda-device requires --execution=cuda")
  if(TARGET uni20_backend_cutensor AND TARGET uni20_backend_cublas AND TARGET uni20_backend_cusolver)
    add_test(NAME ClockPottsHotrgCudaRings COMMAND clock_potts_hotrg_example --execution=cuda --precision=fp32
             --bond=6 --rounds=1 --levels=1 --rings=1,2)
    set_tests_properties(ClockPottsHotrgCudaRings PROPERTIES LABELS gpu SKIP_RETURN_CODE 77)
    if(UNI20_TEST_PYTHON)
      add_test(NAME ClockPottsHotrgCudaFlow COMMAND "${UNI20_TEST_PYTHON}"
        "${PROJECT_SOURCE_DIR}/tests/models/check_hotrg_cuda.py" "$<TARGET_FILE:clock_potts_hotrg_example>" clock-potts)
      set_tests_properties(ClockPottsHotrgCudaFlow PROPERTIES LABELS gpu SKIP_RETURN_CODE 77 TIMEOUT 600)
    endif()
  else()
    add_test(NAME ClockPottsHotrgRejectCuda COMMAND clock_potts_hotrg_example --execution=cuda --rounds=0)
    set_tests_properties(ClockPottsHotrgRejectCuda PROPERTIES PASS_REGULAR_EXPRESSION "CUDA execution requires CUDA")
  endif()
  if(UNI20_TEST_PYTHON)
    add_test(NAME ClockPottsHotrgOutput COMMAND "${UNI20_TEST_PYTHON}"
      "${PROJECT_SOURCE_DIR}/tests/models/check_clock_potts_hotrg_output.py" "$<TARGET_FILE:clock_potts_hotrg_example>"
      $<$<BOOL:${UNI20_HAS_MPLAPACK_FLOAT128}>:--fp128>
      $<$<BOOL:${UNI20_HAS_MPLAPACK_FLOAT80}>:--fp80>
      $<$<BOOL:${UNI20_HAS_MPLAPACK_MPREAL}>:--mpreal>)
  endif()
  add_test(NAME ClockPottsHotrgFlow COMMAND clock_potts_hotrg_example --model=potts --q=3 --bond=16 --rounds=3)
  add_test(NAME ClockPottsHotrgClockFive
           COMMAND clock_potts_hotrg_example --model=clock --q=5 --temperature=1.0 --bond=10 --rounds=2)
  add_test(NAME ClockPottsHotrgFloat32 COMMAND clock_potts_hotrg_example --precision=fp32 --bond=8 --rounds=2)
  # The unscaled vertex would overflow at this temperature. The three charges are degenerate there, so a
  # bond of 1 needs the global rule: the pair rule cannot keep a cluster of three.
  add_test(NAME ClockPottsHotrgLowTemperature
           COMMAND clock_potts_hotrg_example --temperature=0.0001 --rule=global --bond=1 --rounds=2)
  add_test(NAME ClockPottsHotrgGlobalRule
           COMMAND clock_potts_hotrg_example --model=clock --q=5 --rule=global --max-distance=1 --bond=9
                   --rounds=2)
  add_test(NAME ClockPottsHotrgGlobalSplit
           COMMAND clock_potts_hotrg_example --rule=global --clusters=split --bond=9 --rounds=2)
  add_test(NAME ClockPottsHotrgNoSymmetryField
           COMMAND clock_potts_hotrg_example --symmetry=none --model=clock --q=3 --temperature=1.25 --field=0.2
                   --bond=4 --rounds=3)
  add_test(NAME ClockPottsHotrgNoSymmetryFloat32
           COMMAND clock_potts_hotrg_example --symmetry=none --precision=fp32 --field=0.1 --bond=4 --rounds=2)
  if(UNI20_HAS_MPLAPACK_FLOAT80)
    add_test(NAME ClockPottsHotrgFloat80
             COMMAND clock_potts_hotrg_example --precision=fp80 --bond=4 --rounds=2)
  endif()
  if(UNI20_HAS_MPLAPACK_MPREAL)
    foreach(bits IN ITEMS 128 256)
      add_test(NAME ClockPottsHotrgMpreal${bits}
               COMMAND clock_potts_hotrg_example --precision=mpreal --bits=${bits} --bond=4 --rounds=2)
    endforeach()
    add_test(NAME ClockPottsHotrgNoSymmetryMpreal
             COMMAND clock_potts_hotrg_example --symmetry=none --precision=mpreal --field=0.1 --bond=4 --rounds=2)
  else()
    add_test(NAME ClockPottsHotrgRejectMpreal COMMAND clock_potts_hotrg_example --precision=mpreal --rounds=0)
    set_tests_properties(ClockPottsHotrgRejectMpreal PROPERTIES PASS_REGULAR_EXPRESSION "--precision: mpreal not in")
  endif()
  add_test(NAME ClockPottsHotrgRejectFixedBits COMMAND clock_potts_hotrg_example --precision=fp64 --bits=128)
  set_tests_properties(ClockPottsHotrgRejectFixedBits PROPERTIES
    PASS_REGULAR_EXPRESSION "--bits requires --precision=mpreal")
  add_test(NAME ClockPottsHotrgRejectTemperature COMMAND clock_potts_hotrg_example --temperature=0)
  add_test(NAME ClockPottsHotrgRejectRounds COMMAND clock_potts_hotrg_example --rounds=-1)
  add_test(NAME ClockPottsHotrgRejectClusters COMMAND clock_potts_hotrg_example --clusters=split)
  add_test(NAME ClockPottsHotrgRejectField COMMAND clock_potts_hotrg_example --field=0.1)
  set_tests_properties(ClockPottsHotrgRejectTemperature ClockPottsHotrgRejectRounds ClockPottsHotrgRejectClusters
                       ClockPottsHotrgRejectField PROPERTIES WILL_FAIL TRUE)

  uni20_add_example(ising_trg_example models/ising_trg_example.cpp uni20_linalg uni20_cli uni20_async uni20_tbb
                    uni20_loaded_libraries)
  target_sources(ising_trg_example PRIVATE models/ising_trg_cli.cpp models/ising_trg_checks.cpp)
  uni20_target_provenance(ising_trg_example HEADER ising_trg_revision.hpp NAMESPACE ising_trg_build SOURCE_DIR "${PROJECT_SOURCE_DIR}")
  add_test(NAME IsingTrgExample COMMAND ising_trg_example --check)
  if(UNI20_TEST_PYTHON)
    add_test(NAME IsingTrgOutput COMMAND "${UNI20_TEST_PYTHON}"
      "${PROJECT_SOURCE_DIR}/tests/models/check_ising_trg_output.py" "$<TARGET_FILE:ising_trg_example>")
  endif()
  add_test(NAME IsingTrgFlowExample COMMAND ising_trg_example --bond=8 --steps=12)
  add_test(NAME IsingTrgDcSvdFlow COMMAND ising_trg_example --svd=dc-svd --bond=8 --steps=12)
  add_test(NAME IsingTrgSvdFlow COMMAND ising_trg_example --svd=svd --bond=8 --steps=12)
  add_test(NAME IsingTrgRandomizedFlow COMMAND ising_trg_example --svd=rsvd --bond=8 --steps=12)
  add_test(NAME IsingTrgLowTemperature
           COMMAND ising_trg_example --temperature=0.004 --bond=1 --steps=2 --onsager-points=16)
  add_test(NAME IsingTrgVeryLowTemperature
           COMMAND ising_trg_example --temperature=0.0001 --bond=4 --steps=4 --onsager-points=16)
  add_test(NAME IsingTrgLongFlow COMMAND ising_trg_example --bond=1 --steps=1100 --onsager-points=16)
  add_test(NAME IsingTrgFloat32 COMMAND ising_trg_example --precision=fp32 --bond=4 --steps=2 --onsager-points=16)
  if(UNI20_HAS_MPLAPACK_FLOAT80)
    add_test(NAME IsingTrgFloat80
             COMMAND ising_trg_example --precision=fp80 --bond=4 --steps=2 --onsager-points=16)
    # binary80 has only the default SVD driver.
    add_test(NAME IsingTrgRejectDcFloat80
             COMMAND ising_trg_example --precision=fp80 --svd=dc-svd --bond=4 --steps=1)
    set_tests_properties(IsingTrgRejectDcFloat80 PROPERTIES WILL_FAIL TRUE)
  endif()
  if(UNI20_HAS_MPLAPACK_FLOAT128)
    add_test(NAME IsingTrgFloat128
             COMMAND ising_trg_example --precision=fp128 --bond=4 --steps=2 --onsager-points=16)
  endif()
  if(UNI20_HAS_MPLAPACK_MPREAL)
    foreach(bits IN ITEMS 128 256)
      add_test(NAME IsingTrgMpreal${bits}
               COMMAND ising_trg_example --precision=mpreal --bits=${bits} --bond=4 --steps=2 --onsager-points=16)
    endforeach()
  endif()
  add_test(NAME IsingTrgRejectFixedBits COMMAND ising_trg_example --precision=fp64 --bits=128)
  add_test(NAME IsingTrgRejectSteps COMMAND ising_trg_example --bond=4 --steps=-1)
  add_test(NAME IsingTrgRejectTemperature COMMAND ising_trg_example --bond=4 --steps=1 --temperature=0)
  set_tests_properties(IsingTrgRejectFixedBits IsingTrgRejectSteps IsingTrgRejectTemperature PROPERTIES WILL_FAIL TRUE)
  if(UNI20_BACKEND_CUDA AND UNI20_BACKEND_CUBLAS AND UNI20_BACKEND_CUSOLVER)
    add_test(NAME IsingTrgCudaCheck COMMAND ising_trg_example --execution=cuda --check)
    add_test(NAME IsingTrgCudaFlow COMMAND ising_trg_example --execution=cuda --bond=8 --steps=12)
    add_test(NAME IsingTrgCudaRandomizedFlow COMMAND ising_trg_example --execution=cuda --svd=rsvd --bond=8 --steps=12)
    add_test(NAME IsingTrgCudaFloat32
             COMMAND ising_trg_example --execution=cuda --precision=fp32 --bond=4 --steps=4 --onsager-points=16)
    # The example exits with 77 when a CUDA device is not available, which CTest reports as skipped.
    set_tests_properties(IsingTrgCudaCheck IsingTrgCudaFlow IsingTrgCudaRandomizedFlow IsingTrgCudaFloat32
                         PROPERTIES LABELS gpu SKIP_RETURN_CODE 77)
    # The divide-and-conquer driver has only a host implementation.
    add_test(NAME IsingTrgRejectCudaDc COMMAND ising_trg_example --execution=cuda --svd=dc-svd --bond=4 --steps=1)
    set_tests_properties(IsingTrgRejectCudaDc PROPERTIES WILL_FAIL TRUE)
  else()
    add_test(NAME IsingTrgRejectCuda COMMAND ising_trg_example --execution=cuda --bond=4 --steps=1)
    set_tests_properties(IsingTrgRejectCuda PROPERTIES WILL_FAIL TRUE)
  endif()
endif()

uni20_add_example(spin_half_heisenberg_dmrg_example models/spin_half_heisenberg_dmrg_example.cpp uni20_models
                  uni20_tbb)
add_test(NAME SpinHalfHeisenbergDmrgExample COMMAND spin_half_heisenberg_dmrg_example --check)
add_test(NAME SpinHalfHeisenbergDmrgSvd COMMAND spin_half_heisenberg_dmrg_example --svd=svd --check)
add_test(NAME SpinHalfHeisenbergDmrgDcSvd COMMAND spin_half_heisenberg_dmrg_example --svd=dc-svd --scalar=complex --check)
add_test(NAME SpinHalfHeisenbergDmrgEigensolver
         COMMAND spin_half_heisenberg_dmrg_example --truncation=eigensolver --scalar=complex --max-discarded-weight=1e-12 --check)
add_test(NAME SpinHalfHeisenbergDmrgRejectConflictingDriver
         COMMAND spin_half_heisenberg_dmrg_example --truncation=eigensolver --svd=svd)
set_tests_properties(SpinHalfHeisenbergDmrgRejectConflictingDriver PROPERTIES WILL_FAIL TRUE)
add_test(NAME SpinHalfHeisenbergDmrgComplexExample
         COMMAND spin_half_heisenberg_dmrg_example --scalar=complex --check)
add_test(NAME SpinHalfHeisenbergDmrgSteadySweepExample
         COMMAND spin_half_heisenberg_dmrg_example --sites=4 --max-states=4 --steady-sweeps=2)
add_test(NAME SpinHalfHeisenbergDmrgFloat32Example
         COMMAND spin_half_heisenberg_dmrg_example --precision=fp32 --check)
add_test(NAME SpinHalfHeisenbergDmrgComplexFloat32Example
         COMMAND spin_half_heisenberg_dmrg_example --precision=fp32 --scalar=complex --check)
if(UNI20_HAS_MPLAPACK_FLOAT128)
  add_test(NAME SpinHalfHeisenbergDmrgFloat128Example
           COMMAND spin_half_heisenberg_dmrg_example --precision=fp128 --check)
  add_test(NAME SpinHalfHeisenbergDmrgComplexFloat128Example
           COMMAND spin_half_heisenberg_dmrg_example --precision=fp128 --scalar=complex --check)
endif()

if(TARGET uni20_backend_cuda)
  uni20_add_example(cuda_hello_world_example cuda/cuda_hello_world_example.cpp fmt::fmt uni20_core uni20_common
                    uni20_backend_cuda)
else()
  uni20_add_example(cuda_hello_world_example cuda/cuda_hello_world_example.cpp fmt::fmt uni20_core uni20_common)
endif()

if(TARGET uni20_backend_blas)
  uni20_add_example(blas_example linalg/blas_example.cpp fmt::fmt uni20_backend_blas)
endif()

uni20_add_example(lu_log_determinant_example linalg/lu_log_determinant_example.cpp uni20_linalg)
add_test(NAME LuLogDeterminantExample COMMAND lu_log_determinant_example)

uni20_add_example(kernel_dispatch_example linalg/kernel_dispatch_example.cpp fmt::fmt uni20_linalg)
uni20_add_example(kernel_dispatch_error_example linalg/kernel_dispatch_error_example.cpp fmt::fmt uni20_linalg)
if(TARGET uni20_backend_blas)
  uni20_add_example(gemm_dispatch_example linalg/gemm_dispatch_example.cpp fmt::fmt uni20_linalg
                    uni20_backend_blas)
else()
  uni20_add_example(gemm_dispatch_example linalg/gemm_dispatch_example.cpp fmt::fmt uni20_linalg)
endif()
add_test(NAME KernelDispatchExample.OrderedFallback COMMAND kernel_dispatch_example)
add_test(NAME KernelDispatchExample.ErrorReporting COMMAND kernel_dispatch_error_example)
add_test(NAME KernelDispatchExample.TensorGemmFp32
    COMMAND gemm_dispatch_example --precision=fp32)
add_test(NAME KernelDispatchExample.TensorGemmFp64
    COMMAND gemm_dispatch_example --precision=fp64)
if(UNI20_HAS_FLOAT80)
  add_test(NAME KernelDispatchExample.TensorGemmFp80
      COMMAND gemm_dispatch_example --precision=fp80)
endif()
if(UNI20_HAS_MPLAPACK_FLOAT128)
  add_test(NAME KernelDispatchExample.TensorGemmFp128
      COMMAND gemm_dispatch_example --precision=fp128)
endif()

uni20_add_example(krylov_matrix_market_example krylov/krylov_matrix_market_example.cpp fmt::fmt uni20_common
                  uni20_krylov)
target_compile_definitions(krylov_matrix_market_example
    PRIVATE
        UNI20_KRYLOV_EXAMPLE_MATRIX_MARKET_DIR="${PROJECT_SOURCE_DIR}/tests/krylov/matrix_market"
)
add_test(NAME KrylovMatrixMarketExample.Float
    COMMAND krylov_matrix_market_example
        "${PROJECT_SOURCE_DIR}/tests/krylov/matrix_market/path_laplacian_30.mtx"
        --precision=float --which=LA --nev=2 --ncv=8 --tol=1e-5 --max-iters=100 --diagnostics=none)
add_test(NAME KrylovMatrixMarketExample.Double
    COMMAND krylov_matrix_market_example
        "${PROJECT_SOURCE_DIR}/tests/krylov/matrix_market/path_laplacian_30.mtx"
        --precision=double --which=LA --nev=2 --ncv=8 --tol=1e-10 --max-iters=100 --diagnostics=none)
add_test(NAME KrylovMatrixMarketExample.ShiftInvertDouble
    COMMAND krylov_matrix_market_example
        "${PROJECT_SOURCE_DIR}/tests/krylov/matrix_market/path_laplacian_30.mtx"
        --precision=double --mode=shift-invert --which=LM --nev=2 --ncv=8 --tol=1e-10 --max-iters=100
        --diagnostics=summary)
if(UNI20_HAS_MPLAPACK_FLOAT128)
  add_test(NAME KrylovMatrixMarketExample.Float128
      COMMAND krylov_matrix_market_example
          "${PROJECT_SOURCE_DIR}/tests/krylov/matrix_market/path_laplacian_30.mtx"
          --precision=float128 --which=LA --nev=2 --ncv=8 --tol=1e-20 --max-iters=100 --diagnostics=none)
endif()

uni20_add_example(krylov_nonsymmetric_matrix_market_example krylov/krylov_nonsymmetric_matrix_market_example.cpp
                  fmt::fmt uni20_common uni20_krylov)
target_compile_definitions(krylov_nonsymmetric_matrix_market_example
    PRIVATE
        UNI20_KRYLOV_EXAMPLE_MATRIX_MARKET_DIR="${PROJECT_SOURCE_DIR}/tests/krylov/matrix_market"
)
add_test(NAME KrylovNonsymmetricMatrixMarketExample.Lop163
    COMMAND krylov_nonsymmetric_matrix_market_example
        "${PROJECT_SOURCE_DIR}/tests/krylov/matrix_market/nep/stoch/lop163.mtx"
        --which=LM --nev=3 --nkeep=6 --ncv=24 --tol=1e-10 --diagnostics=summary --eigenvectors=false)
if(UNI20_HAS_MPLAPACK_FLOAT128)
  add_test(NAME KrylovNonsymmetricMatrixMarketExample.Lop163Float128
      COMMAND krylov_nonsymmetric_matrix_market_example
          "${PROJECT_SOURCE_DIR}/tests/krylov/matrix_market/nep/stoch/lop163.mtx"
          --precision=float128 --which=LM --nev=3 --nkeep=6 --ncv=24 --tol=1e-20
          --max-iters=500 --diagnostics=summary --eigenvectors=false)
endif()

uni20_add_example(krylov_exponential_probe_example krylov/krylov_exponential_probe_example.cpp fmt::fmt uni20_common
                  uni20_krylov)
add_test(NAME KrylovExponentialProbeExample.Float
    COMMAND krylov_exponential_probe_example --precision=float --tol=1e-4 --check)
add_test(NAME KrylovExponentialProbeExample.Double
    COMMAND krylov_exponential_probe_example --precision=double --tol=1e-8 --check)

uni20_add_example(krylov_exponential_orthogonality_example krylov/krylov_exponential_orthogonality_example.cpp
                  fmt::fmt uni20_common uni20_krylov)
add_test(NAME KrylovExponentialOrthogonalityExample.Float
    COMMAND krylov_exponential_orthogonality_example --precision=float --tol=1e-8 --check)

uni20_add_example(krylov_exponential_matrix_market_probe_example
                  krylov/krylov_exponential_matrix_market_probe_example.cpp fmt::fmt uni20_common uni20_krylov)
target_compile_definitions(krylov_exponential_matrix_market_probe_example
    PRIVATE
        UNI20_KRYLOV_EXAMPLE_MATRIX_MARKET_DIR="${PROJECT_SOURCE_DIR}/tests/krylov/matrix_market"
)
add_test(NAME KrylovExponentialMatrixMarketProbeExample.TdvpDouble
    COMMAND krylov_exponential_matrix_market_probe_example --check)
add_test(NAME KrylovExponentialMatrixMarketProbeExample.TdvpFloat
    COMMAND krylov_exponential_matrix_market_probe_example
        --precision=float --tol=1e-8 --time-imag=-0.01968473663975394 --max-dim=32 --check)
if(UNI20_HAS_MPLAPACK_FLOAT128)
  add_test(NAME KrylovExponentialMatrixMarketProbeExample.TdvpFloat128
      COMMAND krylov_exponential_matrix_market_probe_example
          --precision=float128 --tol=1e-20 --time-imag=-0.01968473663975394 --max-dim=32)
endif()

uni20_add_example(presentation_example presentation/table_layout_example.cpp fmt::fmt uni20_common)
if(UNI20_BUILD_CLI)
  uni20_add_example(presentation_cli_example presentation/cli_example.cpp uni20_cli)
  add_test(NAME CliExample.Help COMMAND presentation_cli_example --help --precision=unavailable)
  add_test(NAME CliExample.Tsv COMMAND presentation_cli_example --U=4 --spin=-3/2 --format=tsv)
  add_test(NAME CliExample.LongDouble COMMAND presentation_cli_example
    --U=4.000000000000000001 --precision=long-double --format=json)
  if(UNI20_HAS_FLOAT128)
    add_test(NAME CliExample.Float128 COMMAND presentation_cli_example
      --U=4.000000000000000000000000000001 --precision=fp128 --format=json)
  endif()
endif()
uni20_add_example(presentation_table_layout_example presentation/table_layout_example.cpp fmt::fmt uni20_common)
uni20_add_example(presentation_glyph_policy_example presentation/glyph_policy_example.cpp fmt::fmt uni20_common)
uni20_add_example(presentation_text_art_example presentation/text_art_example.cpp fmt::fmt uni20_common)
uni20_add_example(presentation_diagnostic_region_example presentation/diagnostic_region_example.cpp fmt::fmt uni20_common)
uni20_add_example(presentation_mdspan_example presentation/mdspan_example.cpp fmt::fmt uni20_common)
uni20_add_example(display_example presentation/display_example.cpp fmt::fmt uni20_common)
uni20_add_example(presentation_data_table_example presentation/data_table_example.cpp fmt::fmt uni20_common)

foreach(example IN ITEMS run_metadata configuration_sources output_live output_named_tables output_replay
                         output_no_retention output_failure)
  uni20_add_example(${example}_example presentation/${example}_example.cpp uni20_common)
  if(NOT example STREQUAL "output_live")
    add_test(NAME RunContextExample.${example} COMMAND ${example}_example)
  endif()
endforeach()
if(UNI20_BUILD_CLI)
  uni20_add_example(run_cli_example presentation/run_cli_example.cpp uni20_cli)
  uni20_target_provenance(run_cli_example HEADER run_cli_revision.hpp NAMESPACE run_cli_build
    SOURCE_DIR "${PROJECT_SOURCE_DIR}")
  add_test(NAME RunContextExample.CliHelp COMMAND run_cli_example --help --config=/nonexistent/run.toml)
  add_test(NAME RunContextExample.CliLongDouble COMMAND run_cli_example --U=4.000000000000000001 --format=named-json)
  find_program(UNI20_TEST_PYTHON NAMES python3)
  if(UNI20_TEST_PYTHON)
    add_test(NAME RunContextExample.ExportContracts COMMAND "${UNI20_TEST_PYTHON}"
      "${PROJECT_SOURCE_DIR}/tests/cli/check_run_examples.py" "$<TARGET_FILE_DIR:run_cli_example>")
    add_test(NAME RunContextExample.SourceProvenance COMMAND "${UNI20_TEST_PYTHON}"
      "${PROJECT_SOURCE_DIR}/tests/common/check_source_provenance.py" "${CMAKE_COMMAND}"
      "${PROJECT_SOURCE_DIR}/cmake/WriteSourceProvenance.cmake")
  endif()
  if(UNI20_HAS_FLOAT128)
    add_test(NAME RunContextExample.CliFloat128 COMMAND run_cli_example
      --U=4.000000000000000000000000000001 --precision=fp128 --format=named-json)
  endif()
endif()

uni20_add_example(async_example async/async_example.cpp fmt::fmt uni20_common uni20_async)
uni20_add_example(async_example2 async/async_example2.cpp fmt::fmt uni20_common uni20_async)
uni20_add_example(async_ops_example async/async_ops_example.cpp fmt::fmt uni20_common uni20_async)
uni20_add_example(async_buffer_semantics_example async/async_buffer_semantics_example.cpp fmt::fmt uni20_common uni20_async)
uni20_add_example(async_buffer_await_paths_example async/async_buffer_await_paths_example.cpp fmt::fmt uni20_common
                  uni20_async)
add_test(NAME AsyncBufferAwaitPathsExample COMMAND async_buffer_await_paths_example)
uni20_add_example(async_kernel_shapes_example async/async_kernel_shapes_example.cpp fmt::fmt uni20_common uni20_async)
uni20_add_example(async_tensor_matrix_product_example async/async_tensor_matrix_product_example.cpp fmt::fmt
                  uni20_linalg uni20_async)
add_test(NAME AsyncTensorMatrixProductExample COMMAND async_tensor_matrix_product_example)
uni20_add_example(async_tbb_matrix_product_batch_example async/async_tbb_matrix_product_batch_example.cpp fmt::fmt
                  uni20_linalg uni20_async uni20_tbb)
add_test(NAME AsyncTbbMatrixProductBatchExample
    COMMAND async_tbb_matrix_product_batch_example
        --size=16 --products=6 --threads=3 --backend=cpu --precision=fp64)
if(UNI20_HAS_FLOAT80)
  add_test(NAME AsyncTbbMatrixProductBatchExample.Float80
      COMMAND async_tbb_matrix_product_batch_example
          --size=12 --products=4 --threads=3 --backend=auto --precision=fp80)
endif()
if(UNI20_HAS_FLOAT128)
  add_test(NAME AsyncTbbMatrixProductBatchExample.Float128
      COMMAND async_tbb_matrix_product_batch_example
          --size=12 --products=4 --threads=3 --backend=auto --precision=fp128)
endif()
uni20_add_example(async_tbb_reduction_example async/async_tbb_reduction_example.cpp fmt::fmt uni20_common uni20_async
                  uni20_tbb)
uni20_add_example(async_ad_stress_example async/async_ad_stress_example.cpp fmt::fmt uni20_common uni20_async uni20_tbb)
add_test(NAME AsyncAdStressExample.Smoke
    COMMAND async_ad_stress_example
        --threads=2 --iterations=1 --depth=3 --dead-branches=4 --failing-branches=1 --seed=1234)
uni20_add_example(async_fib_example async/async_fib_example.cpp fmt::fmt uni20_common uni20_async uni20_tbb)
uni20_add_example(async_dag_debug_example async/async_dag_debug_example.cpp fmt::fmt uni20_common uni20_async)
uni20_add_example(async_dag_gallery_example async/async_dag_gallery_example.cpp fmt::fmt uni20_common uni20_async)
uni20_add_example(async_dag_deadlock_tbb_example async/async_dag_deadlock_tbb_example.cpp fmt::fmt uni20_common
                  uni20_async uni20_tbb)
uni20_add_example(async_diagnostics_guide_example async/async_diagnostics_guide_example.cpp fmt::fmt uni20_common
                  uni20_async)
uni20_add_example(async_coroutine_failure_example async/async_coroutine_failure_example.cpp fmt::fmt uni20_common
                  uni20_async)
add_test(NAME AsyncCoroutineFailureExample COMMAND async_coroutine_failure_example --no-dot)
uni20_add_example(future_example async/future_example.cpp fmt::fmt uni20_common uni20_async)

uni20_add_example(ad_example ad/ad_example.cpp fmt::fmt uni20_common uni20_async)
uni20_add_example(gradient_solver ad/gradient_solver.cpp fmt::fmt uni20_common uni20_async)

enable_testing()
include(GoogleTest)
