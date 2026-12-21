# Configure real parent projects, then compile and run their consumers. These
# tests exercise CMake usage requirements outside Uni20's directory scope.
include(subproject_args.cmake)

add_test(NAME CMakeSubproject.scalar_configuration
  COMMAND "${CMAKE_COMMAND}" "-DUNI20_SOURCE_DIR=${PROJECT_SOURCE_DIR}"
    "-Dtest_binary_dir=${CMAKE_CURRENT_BINARY_DIR}/scalar_configuration"
    "-Dcompiler=${CMAKE_CXX_COMPILER}" "-Dnative_float80=${UNI20_NATIVE_FLOAT80}"
    "-Dhas_mpreal=${UNI20_HAS_MPREAL}"
    "-Dhas_float128=${UNI20_HAS_FLOAT128}" "-Dmplapack_source=${UNI20_MPLAPACK_SOURCE}"
    "-Dmplapack_dir=${mplapack_DIR}"
    "-Dgmp_include=${UNI20_GMP_INCLUDE_DIR}" "-Dgmp_library=${UNI20_GMP_LIBRARY}"
    "-Dmpfr_include=${UNI20_MPFR_INCLUDE_DIR}" "-Dmpfr_library=${UNI20_MPFR_LIBRARY}"
    "-Dmpc_include=${UNI20_MPC_INCLUDE_DIR}" "-Dmpc_library=${UNI20_MPC_LIBRARY}"
    -P "${CMAKE_CURRENT_SOURCE_DIR}/check_scalars.cmake")
# Several cases configure with the scalar libraries, which takes minutes on a loaded host.
set_tests_properties(CMakeSubproject.scalar_configuration PROPERTIES LABELS cmake TIMEOUT 300)

if(UNI20_HAS_MPREAL)
  add_test(NAME CMakeSubproject.mpfr_dependencies
    COMMAND "${CMAKE_COMMAND}" "-DUNI20_SOURCE_DIR=${PROJECT_SOURCE_DIR}"
      "-Dtest_binary_dir=${CMAKE_CURRENT_BINARY_DIR}/mpfr_dependencies"
      "-Dgmp_include=${UNI20_GMP_INCLUDE_DIR}" "-Dgmp_library=${UNI20_GMP_LIBRARY}"
      "-Dmpfr_include=${UNI20_MPFR_INCLUDE_DIR}"
      "-Dcompiler=${CMAKE_CXX_COMPILER}" -P "${CMAKE_CURRENT_SOURCE_DIR}/check_mpfr.cmake")
  set_tests_properties(CMakeSubproject.mpfr_dependencies PROPERTIES LABELS cmake TIMEOUT 60)
endif()

if(UNI20_BUILD_CLI)
  # Exercise the public target from an embedding application and verify that
  # opting out leaves both the numerical targets and common documents CLI-free.
  get_target_property(UNI20_TEST_CLI_INCLUDE_DIRS CLI11::CLI11 INTERFACE_INCLUDE_DIRECTORIES)
  file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/cli_include_dirs.cmake"
    "set(CLI_INCLUDE_DIRS [==[${UNI20_TEST_CLI_INCLUDE_DIRS}]==])\n")
  configure_file(run_cli.cmake.in run_cli.cmake @ONLY)
  foreach(cli_case IN ITEMS disabled parent reconfigure)
    add_test(NAME CMakeSubproject.cli_${cli_case}
      COMMAND "${CMAKE_COMMAND}" "-Dcli_case=${cli_case}" "-Dconfig=$<CONFIG>"
        -P "${CMAKE_CURRENT_BINARY_DIR}/run_cli.cmake")
    set_tests_properties(CMakeSubproject.cli_${cli_case} PROPERTIES LABELS "cmake;cmake-host" TIMEOUT 180)
  endforeach()
endif()

configure_file(run_initialization.cmake.in run_initialization.cmake @ONLY)
set(_uni20_initialization_cases debug debugopt release on off)
if(CMAKE_GENERATOR MATCHES "^Ninja")
  list(APPEND _uni20_initialization_cases multiconfig)
endif()
foreach(case IN LISTS _uni20_initialization_cases)
  add_test(NAME CMakeSubproject.initialization_${case}
    COMMAND "${CMAKE_COMMAND}" "-Dcase=${case}"
      -P "${CMAKE_CURRENT_BINARY_DIR}/run_initialization.cmake")
  set_tests_properties(CMakeSubproject.initialization_${case} PROPERTIES LABELS cmake TIMEOUT 60)
endforeach()

add_test(NAME CMakeSubproject.dependency_arguments
  COMMAND "${CMAKE_COMMAND}" "-DUNI20_SOURCE_DIR=${PROJECT_SOURCE_DIR}"
    "-Dtest_binary_dir=${CMAKE_CURRENT_BINARY_DIR}/dependency_arguments"
    -P "${CMAKE_CURRENT_SOURCE_DIR}/check_dependency_arguments.cmake")
set_tests_properties(CMakeSubproject.dependency_arguments PROPERTIES LABELS cmake TIMEOUT 60)

add_test(NAME CMakeSubproject.existing_target_versions
  COMMAND "${CMAKE_COMMAND}" "-DUNI20_SOURCE_DIR=${PROJECT_SOURCE_DIR}"
    "-Dtest_binary_dir=${CMAKE_CURRENT_BINARY_DIR}/existing_target_versions"
    -P "${CMAKE_CURRENT_SOURCE_DIR}/check_existing_targets.cmake")
set_tests_properties(CMakeSubproject.existing_target_versions PROPERTIES LABELS cmake TIMEOUT 120)

add_test(NAME CMakeSubproject.tbb_source_subdir
  COMMAND "${CMAKE_COMMAND}" "-DUNI20_SOURCE_DIR=${PROJECT_SOURCE_DIR}"
    "-Dtest_binary_dir=${CMAKE_CURRENT_BINARY_DIR}/tbb_source_subdir"
    "-Dgenerator=${CMAKE_GENERATOR}" "-Dcompiler=${CMAKE_CXX_COMPILER}"
    -P "${CMAKE_CURRENT_SOURCE_DIR}/check_tbb_runtime_install.cmake")
set_tests_properties(CMakeSubproject.tbb_source_subdir PROPERTIES LABELS cmake TIMEOUT 60)

set(tbb_cases find_package_args find_package_always sanitizer_output)
if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_CXX_COMPILER_ID MATCHES "^(GNU|Clang)$")
  list(APPEND tbb_cases lsan_output)
endif()
foreach(case IN LISTS tbb_cases)
  add_test(NAME CMakeSubproject.tbb_${case}
    COMMAND "${CMAKE_COMMAND}" --fresh -G "${CMAKE_GENERATOR}"
      -S "${CMAKE_CURRENT_SOURCE_DIR}/tbb_fetchcontent"
      -B "${CMAKE_CURRENT_BINARY_DIR}/tbb_${case}"
      "-DUNI20_SOURCE_DIR=${PROJECT_SOURCE_DIR}" "-Dcase=${case}"
      "-DCMAKE_CXX_COMPILER=${CMAKE_CXX_COMPILER}")
  set_tests_properties(CMakeSubproject.tbb_${case} PROPERTIES LABELS cmake TIMEOUT 60)
endforeach()

if(CMAKE_GENERATOR MATCHES "Ninja|Makefiles")
  add_test(NAME CMakeSubproject.tbb_sanitizers
    COMMAND "${CMAKE_COMMAND}" "-DUNI20_SOURCE_DIR=${PROJECT_SOURCE_DIR}"
      "-Dtest_binary_dir=${CMAKE_CURRENT_BINARY_DIR}/tbb_sanitizers"
      "-Dgenerator=${CMAKE_GENERATOR}" "-Dcompiler=${CMAKE_CXX_COMPILER}"
      -P "${CMAKE_CURRENT_SOURCE_DIR}/check_tbb_sanitizers.cmake")
  set_tests_properties(CMakeSubproject.tbb_sanitizers PROPERTIES LABELS cmake TIMEOUT 60)
endif()

# Do not compile the entire MPLAPACK provider three more times in nested builds.
# Main-suite tests cover the fetched provider; an installed package also gives
# these downstream consumers inexpensive binary128 compile/link/run coverage.
if(UNI20_HAS_FLOAT128 AND UNI20_MPLAPACK_SOURCE STREQUAL "system")
  string(APPEND UNI20_SUBPROJECT_TEST_ARGS "  -DUNI20_ENABLE_FLOAT128=ON\n")
else()
  string(APPEND UNI20_SUBPROJECT_TEST_ARGS "  -DUNI20_ENABLE_FLOAT128=OFF\n")
endif()
if(NOT UNI20_MPLAPACK_SOURCE STREQUAL "system")
  string(APPEND UNI20_SUBPROJECT_TEST_ARGS "  -DUNI20_BACKEND_MPLAPACK=OFF\n")
endif()

configure_file(run_subproject.cmake.in run_subproject.cmake @ONLY)
configure_file(run_dependency_build.cmake.in run_dependency_build.cmake @ONLY)
configure_file(run_ipo.cmake.in run_ipo.cmake @ONLY)
foreach(ipo_case IN ITEMS enabled disabled debug inherited unsupported)
  add_test(NAME CMakeSubproject.ipo_${ipo_case}
    COMMAND "${CMAKE_COMMAND}" "-Dipo_case=${ipo_case}"
      -P "${CMAKE_CURRENT_BINARY_DIR}/run_ipo.cmake")
  set_tests_properties(CMakeSubproject.ipo_${ipo_case} PROPERTIES LABELS cmake TIMEOUT 120)
endforeach()
foreach(external_tests IN ITEMS OFF ON)
  add_test(NAME CMakeSubproject.dependency_build_${external_tests}
    COMMAND "${CMAKE_COMMAND}" "-Dexternal_tests=${external_tests}" "-Dconfig=$<CONFIG>"
      -P "${CMAKE_CURRENT_BINARY_DIR}/run_dependency_build.cmake")
  set_tests_properties(CMakeSubproject.dependency_build_${external_tests}
    PROPERTIES LABELS cmake TIMEOUT 120)
endforeach()
foreach(fixture IN ITEMS blas_vendor package_hints)
  add_test(NAME CMakeSubproject.${fixture}
    COMMAND "${CMAKE_COMMAND}" --fresh
      -S "${CMAKE_CURRENT_SOURCE_DIR}/${fixture}"
      -B "${CMAKE_CURRENT_BINARY_DIR}/${fixture}"
      "-DUNI20_SOURCE_DIR=${PROJECT_SOURCE_DIR}")
endforeach()
if(POLICY CMP0200)
  foreach(policy IN ITEMS OLD NEW)
    add_test(NAME CMakeSubproject.blas_vendor_policy_${policy}
      COMMAND "${CMAKE_COMMAND}" --fresh
        -S "${CMAKE_CURRENT_SOURCE_DIR}/blas_vendor"
        -B "${CMAKE_CURRENT_BINARY_DIR}/blas_vendor_policy_${policy}"
        "-DUNI20_SOURCE_DIR=${PROJECT_SOURCE_DIR}" "-Dvendor_policy=${policy}")
  endforeach()
endif()
set(blas_fixture_args "-DUNI20_SOURCE_DIR=${PROJECT_SOURCE_DIR}"
  "-Dtest_binary_dir=${CMAKE_CURRENT_BINARY_DIR}/blas_extensions")
set(blas_single_generator "${CMAKE_GENERATOR}")
set(blas_single_program "${CMAKE_MAKE_PROGRAM}")
if(CMAKE_GENERATOR MATCHES "^Ninja")
  set(blas_single_generator Ninja)
  set(blas_fixture_ninja "${CMAKE_MAKE_PROGRAM}")
else()
  find_program(blas_fixture_ninja NAMES ninja ninja-build PATHS ENV PATH NO_DEFAULT_PATH NO_CACHE)
  get_property(multi_config GLOBAL PROPERTY GENERATOR_IS_MULTI_CONFIG)
  if(multi_config)
    # Xcode has no single-config variant. Use the platform's Makefiles generator.
    set(blas_single_generator "Unix Makefiles")
    set(blas_single_program "")
  endif()
endif()
set(blas_fixture_script "${CMAKE_CURRENT_SOURCE_DIR}/check_blas_extensions.cmake")
add_test(NAME CMakeSubproject.blas_extensions
  COMMAND "${CMAKE_COMMAND}" ${blas_fixture_args}
    "-Dgenerator=${blas_single_generator}" "-Dmake_program=${blas_single_program}" -P "${blas_fixture_script}")
set_tests_properties(CMakeSubproject.blas_extensions PROPERTIES LABELS "cmake;cmake-host")
foreach(case IN ITEMS multi_plain multi_config_auto multi_config_on)
  set(test_name "CMakeSubproject.blas_extensions_${case}")
  if(blas_fixture_ninja)
    add_test(NAME ${test_name} COMMAND "${CMAKE_COMMAND}" ${blas_fixture_args} "-Dfixture_case=${case}"
      "-Dgenerator=Ninja Multi-Config" "-Dmake_program=${blas_fixture_ninja}" -P "${blas_fixture_script}")
  else()
    add_test(NAME ${test_name} COMMAND sh -c "echo 'Requires Ninja Multi-Config'; exit 77")
    set_tests_properties(${test_name} PROPERTIES SKIP_RETURN_CODE 77)
  endif()
endforeach()
add_test(NAME CMakeSubproject.blas_abi_contract
  COMMAND "${CMAKE_COMMAND}" "-DUNI20_SOURCE_DIR=${PROJECT_SOURCE_DIR}"
    "-Dtest_binary_dir=${CMAKE_CURRENT_BINARY_DIR}/blas_abi_contract"
    -P "${CMAKE_CURRENT_SOURCE_DIR}/check_blas_abi.cmake")
foreach(abi_case IN ITEMS matching conflicting imported imported_no_blas)
  add_test(NAME CMakeSubproject.parent_blas_${abi_case}
    COMMAND "${CMAKE_COMMAND}" -Dmode=subdirectory "-Dabi_case=${abi_case}"
      "-Dconfig=$<CONFIG>" -P "${CMAKE_CURRENT_BINARY_DIR}/run_subproject.cmake")
  set_tests_properties(CMakeSubproject.parent_blas_${abi_case} PROPERTIES LABELS cmake TIMEOUT 300)
endforeach()
set_property(TEST CMakeSubproject.parent_blas_matching CMakeSubproject.parent_blas_imported
  CMakeSubproject.parent_blas_imported_no_blas APPEND PROPERTY LABELS cmake-host)
add_test(NAME CMakeSubproject.dependency_ownership
  COMMAND "${CMAKE_COMMAND}" --fresh
    -S "${CMAKE_CURRENT_SOURCE_DIR}/dependency_ownership"
    -B "${CMAKE_CURRENT_BINARY_DIR}/dependency_ownership"
    "-DUNI20_SOURCE_DIR=${PROJECT_SOURCE_DIR}")
if(UNI20_BACKEND_CUDA)
  add_test(NAME CMakeSubproject.cuda_usage_requirements
    COMMAND "${CMAKE_COMMAND}" -Dmode=subdirectory -Dcuda_usage=ON
      "-Dconfig=$<CONFIG>" -P "${CMAKE_CURRENT_BINARY_DIR}/run_subproject.cmake")
  set_tests_properties(CMakeSubproject.cuda_usage_requirements PROPERTIES LABELS cmake TIMEOUT 300)
endif()
foreach(mode IN ITEMS subdirectory fetchcontent)
  add_test(NAME CMakeSubproject.${mode}
    COMMAND "${CMAKE_COMMAND}" "-Dmode=${mode}" "-Dconfig=$<CONFIG>"
      -P "${CMAKE_CURRENT_BINARY_DIR}/run_subproject.cmake")
  set_tests_properties(CMakeSubproject.${mode} PROPERTIES LABELS "cmake;cmake-host" TIMEOUT 300)
endforeach()
find_program(_uni20_test_make NAMES gmake make NO_CACHE)
if(_uni20_test_make)
  add_test(NAME CMakeSubproject.dispatch_diagnostics_off_make
    COMMAND "${CMAKE_COMMAND}" -Dmode=subdirectory "-Ddispatch_test_make=${_uni20_test_make}"
      "-Dconfig=$<CONFIG>" -P "${CMAKE_CURRENT_BINARY_DIR}/run_subproject.cmake")
  set_tests_properties(CMakeSubproject.dispatch_diagnostics_off_make PROPERTIES LABELS "cmake;cmake-host" TIMEOUT 300)
endif()
if(CMAKE_GENERATOR MATCHES "^Ninja")
  add_test(NAME CMakeSubproject.ipo_multiconfig
    COMMAND "${CMAKE_COMMAND}" -Dipo_case=enabled "-Dgenerator=Ninja Multi-Config"
      -P "${CMAKE_CURRENT_BINARY_DIR}/run_ipo.cmake")
  set_tests_properties(CMakeSubproject.ipo_multiconfig PROPERTIES LABELS cmake TIMEOUT 120)
  add_test(NAME CMakeSubproject.blas_vendor_multiconfig
    COMMAND "${CMAKE_COMMAND}" --fresh -G "Ninja Multi-Config"
      -S "${CMAKE_CURRENT_SOURCE_DIR}/blas_vendor/multiconfig"
      -B "${CMAKE_CURRENT_BINARY_DIR}/blas_vendor_multiconfig"
      "-DCMAKE_MAKE_PROGRAM=${CMAKE_MAKE_PROGRAM}"
      "-DUNI20_SOURCE_DIR=${PROJECT_SOURCE_DIR}")
  add_test(NAME CMakeSubproject.multiconfig
    COMMAND "${CMAKE_COMMAND}" -Dmode=subdirectory "-Dgenerator=Ninja Multi-Config"
      -Dconfig=RelWithDebInfo -P "${CMAKE_CURRENT_BINARY_DIR}/run_subproject.cmake")
  set_tests_properties(CMakeSubproject.multiconfig PROPERTIES LABELS "cmake;cmake-host" TIMEOUT 300)
endif()

find_package(Python3 QUIET COMPONENTS Interpreter)
if(UNIX AND Python3_Interpreter_FOUND)
  add_test(NAME CudaHeaders.AuditInputs
    COMMAND Python3::Interpreter -B "${CMAKE_CURRENT_SOURCE_DIR}/test_check_cuda_headers.py")
  set_tests_properties(CudaHeaders.AuditInputs PROPERTIES LABELS cmake)
  add_test(NAME CMakeSubproject.developer_targets
    COMMAND "${CMAKE_COMMAND}" -Dmode=subdirectory -Ddeveloper_targets=ON
      "-Dconfig=$<CONFIG>" -P "${CMAKE_CURRENT_BINARY_DIR}/run_subproject.cmake")
  set_tests_properties(CMakeSubproject.developer_targets PROPERTIES LABELS "cmake;cmake-host" TIMEOUT 300)
endif()
if(UNI20_BUILD_PYTHON)
  add_test(NAME CMakeSubproject.python
    COMMAND "${CMAKE_COMMAND}" -Dmode=subdirectory -Dpython_tests=ON
      "-Dconfig=$<CONFIG>" -P "${CMAKE_CURRENT_BINARY_DIR}/run_subproject.cmake")
  set_tests_properties(CMakeSubproject.python PROPERTIES LABELS cmake TIMEOUT 600)
endif()
