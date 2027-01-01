cmake_minimum_required(VERSION 3.28)
project(uni20 VERSION 0.1.0 LANGUAGES CXX)

# Uni20 uses headers, not C++ named modules. Keep this directory-local so an
# embedding project can independently enable scanning for its own targets.
set(CMAKE_CXX_SCAN_FOR_MODULES OFF)

if(NOT DEFINED CMAKE_CXX_STANDARD OR CMAKE_CXX_STANDARD LESS 23)
  set(CMAKE_CXX_STANDARD 23)
endif()
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND CMAKE_CXX_COMPILER_VERSION VERSION_LESS 13)
  message(FATAL_ERROR "Uni20 requires GCC 13 or newer for its C++23 implementation.")
elseif(CMAKE_CXX_COMPILER_ID STREQUAL "Clang" AND CMAKE_CXX_COMPILER_VERSION VERSION_LESS 19)
  message(FATAL_ERROR "Uni20 requires Clang 19 or newer, including complete C++20 alias-template CTAD support.")
endif()

# Build-type support
# For single-config generators (Makefile, Ninja), default to Release if none given.
if(PROJECT_IS_TOP_LEVEL AND NOT CMAKE_CONFIGURATION_TYPES AND NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE "Release"
      CACHE STRING
      "Choose the type of build (Debug, DebugOpt, Release, RelWithDebInfo, MinSizeRel)"
      FORCE)
endif()

# Define valid configs for multi-config generators (VS, Xcode).
if(PROJECT_IS_TOP_LEVEL)
  # A subproject must leave the parent's configurations and compiler flags alone.
  set(CMAKE_CONFIGURATION_TYPES
      Debug
      DebugOpt
      Release
      RelWithDebInfo
      MinSizeRel
      CACHE STRING "Configs" FORCE)

  # Tweak per-config flags for standalone development.
  set(CMAKE_CXX_FLAGS_DEBUG          "-O0 -g")
  set(CMAKE_CXX_FLAGS_DEBUGOPT       "-O2 -g")
  set(CMAKE_CXX_FLAGS_RELEASE        "-DNDEBUG -O2")
  set(CMAKE_CXX_FLAGS_RELWITHDEBINFO "-DNDEBUG -O2 -g")
  set(CMAKE_CXX_FLAGS_MINSIZEREL     "-DNDEBUG -Os")
endif()

# Include extra CMake modules.
list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")
include(DetectStacktrace)
include(Uni20TestHelpers)
include(Uni20Dependencies)
#include(cmake/DetectBlasIntSize.cmake)

# Configure where FetchContent stores third-party build trees.
# Default to a build-local directory to avoid cross-build cache contamination
# (for example Debug and Release builds sharing the same third-party build tree).
set(UNI20_FETCHCONTENT_BASE_DIR ""
    CACHE PATH
    "Override FetchContent base directory for build/stamp directories. Empty uses <binary_dir>/.cmake/third_party")
set(UNI20_FETCHCONTENT_SOURCE ${PROJECT_IS_TOP_LEVEL}
    CACHE BOOL
    "Store FetchContent source trees in a shared source cache directory. OFF keeps sources under FETCHCONTENT_BASE_DIR")
set(UNI20_FETCHCONTENT_SOURCE_BASE_DIR ""
    CACHE PATH
    "When UNI20_FETCHCONTENT_SOURCE=ON, override shared FetchContent source directory. Empty uses <source_dir>/.cmake/third_party")
if(NOT UNI20_FETCHCONTENT_BASE_DIR)
  set(UNI20_FETCHCONTENT_BASE_DIR "${PROJECT_BINARY_DIR}/.cmake/third_party")
endif()

if(UNI20_FETCHCONTENT_SOURCE)
  if(NOT UNI20_FETCHCONTENT_SOURCE_BASE_DIR)
    set(UNI20_FETCHCONTENT_SOURCE_BASE_DIR "${PROJECT_SOURCE_DIR}/.cmake/third_party")
  endif()
else()
  set(UNI20_FETCHCONTENT_SOURCE_BASE_DIR "${UNI20_FETCHCONTENT_BASE_DIR}")
endif()

set(UNI20_FETCHCONTENT_BASE_DIR "${UNI20_FETCHCONTENT_BASE_DIR}"
    CACHE PATH
    "Resolved FetchContent base directory for build/stamp directories"
    FORCE)
set(UNI20_FETCHCONTENT_SOURCE "${UNI20_FETCHCONTENT_SOURCE}"
    CACHE BOOL
    "Store FetchContent source trees in a shared source cache directory. OFF keeps sources under UNI20_FETCHCONTENT_BASE_DIR"
    FORCE)
set(UNI20_FETCHCONTENT_SOURCE_BASE_DIR "${UNI20_FETCHCONTENT_SOURCE_BASE_DIR}"
    CACHE PATH
    "Resolved FetchContent source directory. With UNI20_FETCHCONTENT_SOURCE=OFF this matches UNI20_FETCHCONTENT_BASE_DIR"
    FORCE)

set(FETCHCONTENT_BASE_DIR "${UNI20_FETCHCONTENT_BASE_DIR}")

# Build Options (including testing/benchmarking)
if(CMAKE_BUILD_TYPE STREQUAL "Debug")
  set(_uni20_debug_default ON)
else()
  set(_uni20_debug_default OFF)
endif()

uni20_dependency_option(UNI20_USE_SYSTEM_TBB "oneTBB library" AUTO)
uni20_dependency_option(UNI20_USE_SYSTEM_FMT "fmt library" AUTO)
uni20_dependency_option(UNI20_USE_SYSTEM_BENCHMARK "Google Benchmark library" AUTO)
uni20_dependency_option(UNI20_USE_SYSTEM_GTEST "Google Test library" AUTO)
uni20_dependency_option(UNI20_USE_SYSTEM_NANOBIND "nanobind library" AUTO)
option(UNI20_BUILD_EXTERNAL_TESTS "Build tests for external dependencies" OFF)
option(UNI20_ILP64                "Enable ILP64 integer type for BLAS (64-bit integers)" OFF)
option(UNI20_BUILD_PYTHON         "Build the Python bindings" ${PROJECT_IS_TOP_LEVEL})
option(UNI20_BUILD_EXAMPLES       "Build the example programs" ${PROJECT_IS_TOP_LEVEL})
option(UNI20_BUILD_CLI            "Build CLI11 application helpers and presentation adapters" OFF)
# These entries describe this configure's resolution, not package lookup hints.
# Rebuild them when CLI11 is enabled; leave them absent when it is disabled.
foreach(_uni20_cli_cache_var IN ITEMS
    UNI20_CLI11_DIR
    UNI20_CLI11_SOURCE
    UNI20_CLI11_TARGET
    UNI20_CLI11_VERSION
    UNI20_DETECTED_CLI11)
  unset(${_uni20_cli_cache_var} CACHE)
endforeach()
option(UNI20_BUILD_DOCS           "Add the Doxygen documentation target" ${PROJECT_IS_TOP_LEVEL})
option(UNI20_BUILD_FORMAT_TARGET  "Add the clang-format target" ${PROJECT_IS_TOP_LEVEL})
option(UNI20_ENABLE_CUDA          "Enable CUDA backend support" OFF)
option(UNI20_ENABLE_MPI           "Enable MPI support" OFF)
include(Uni20Scalars)
option(UNI20_BUILD_TESTS          "Build unit tests" ${PROJECT_IS_TOP_LEVEL})
option(UNI20_BUILD_COMBINED_TESTS "Build combined test executable (in addition to per-module tests)" ${PROJECT_IS_TOP_LEVEL})
option(UNI20_BUILD_BENCH          "Build benchmarks" ${PROJECT_IS_TOP_LEVEL})
option(UNI20_ENABLE_WARNINGS      "Enable compiler warnings" ON)
# IPO is not a transitive usage requirement. Embedded builds leave the parent
# responsible for enabling it on both the libraries and their final link targets.
option(UNI20_ENABLE_LTO           "Automatically enable LTO/IPO for optimized Uni20 builds" ${PROJECT_IS_TOP_LEVEL})
option(UNI20_BUILD_ASM            "Build stand-alone assembly dumps for snippets in asm/" ${PROJECT_IS_TOP_LEVEL})
option(UNI20_ENABLE_DISPATCH_DIAGNOSTICS "Compile runtime kernel-dispatch observation and profiling" ON)
option(UNI20_DEBUG_DAG            "Enable DAG debug info (for Async buffer tracking and visualization)" ${_uni20_debug_default})
uni20_detect_stacktrace()
option(UNI20_ENABLE_STACKTRACE    "Enable C++23 <stacktrace> support when available" ${UNI20_STACKTRACE_AVAILABLE})
if(UNI20_ENABLE_STACKTRACE AND NOT UNI20_STACKTRACE_AVAILABLE)
  message(FATAL_ERROR
    "UNI20_ENABLE_STACKTRACE=ON, but the active compiler and C++ standard library cannot compile and link "
    "std::stacktrace. Configure with -DUNI20_ENABLE_STACKTRACE=OFF for degraded diagnostics or use a "
    "toolchain with stacktrace support.")
endif()
include(Uni20Sanitizers)
include(Uni20Initialization)
option(UNI20_EXTERNAL_NO_WERROR   "Disable -Werror for external libraries" ON)
option(UNI20_EXTERNAL_NO_WARN     "Disable all warnings for external libraries" OFF)
option(UNI20_ENABLE_COVERAGE      "Enable code coverage instrumentation" OFF)
option(UNI20_DEBUG_ASYNC_TASKS    "Enable AsyncTask debug instrumentation" ${_uni20_debug_default})
option(UNI20_DOCS_WEB             "Enable web-oriented Doxygen configuration for deployment" OFF)
set(UNI20_FALLBACK_TERMINAL_WIDTH 132 CACHE STRING
    "Width used for a terminal that does not report its size when COLUMNS is unset")
if(NOT UNI20_FALLBACK_TERMINAL_WIDTH MATCHES "^[1-9][0-9]*$")
  message(FATAL_ERROR "UNI20_FALLBACK_TERMINAL_WIDTH must be a positive integer")
endif()

if(UNI20_DEBUG_DAG AND NOT UNI20_DEBUG_ASYNC_TASKS)
  set(UNI20_DEBUG_ASYNC_TASKS ON CACHE BOOL "Enable AsyncTask debug instrumentation" FORCE)
endif()

if(UNI20_DOCS_WEB)
  message(STATUS "UNI20_DOCS_WEB=ON: configuring docs-only mode")
  set(UNI20_BUILD_DOCS ON CACHE BOOL "Add the Doxygen documentation target" FORCE)
  set(UNI20_BUILD_TESTS OFF CACHE BOOL "Build unit tests" FORCE)
  set(UNI20_BUILD_COMBINED_TESTS OFF CACHE BOOL "Build combined test executable (in addition to per-module tests)" FORCE)
  set(UNI20_BUILD_EXAMPLES OFF CACHE BOOL "Build the example programs" FORCE)
  set(UNI20_BUILD_BENCH OFF CACHE BOOL "Build benchmarks" FORCE)
  set(UNI20_BUILD_PYTHON OFF CACHE BOOL "Build the Python bindings" FORCE)
  set(UNI20_BUILD_ASM OFF CACHE BOOL "Build stand-alone assembly dumps for snippets in asm/" FORCE)
  set(UNI20_ENABLE_CUDA OFF CACHE BOOL "Enable CUDA backend support" FORCE)
  set(UNI20_BACKEND_MPLAPACK OFF CACHE BOOL "Enable MPLAPACK kernels for configured scalar families" FORCE)
endif()

if(UNI20_BUILD_FORMAT_TARGET)
  include(ClangFormat)
endif()

# The nanobind extension links Uni20's static libraries into a shared module.
# Initialize every subsequently-created target with position-independent code so
# any project component can be exposed through Python without target-by-target
# linkage fixes.
if(UNI20_BUILD_PYTHON)
  set(CMAKE_POSITION_INDEPENDENT_CODE ON)
endif()

if(UNI20_ENABLE_COVERAGE)
  message(STATUS "Enabling coverage instrumentation")

  if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    add_compile_options(-fprofile-instr-generate -fcoverage-mapping)
    add_link_options(-fprofile-instr-generate -fcoverage-mapping)
  elseif(CMAKE_CXX_COMPILER_ID MATCHES "GNU")
    add_compile_options(--coverage -O0 -g)
    add_link_options(--coverage)
    set(_uni20_coverage_target uni20_coverage)
    if(PROJECT_IS_TOP_LEVEL)
      set(_uni20_coverage_target coverage)
    endif()
    add_custom_target(${_uni20_coverage_target}
      COMMAND ${CMAKE_COMMAND} -E env
              GCOVR_SRCDIR=${PROJECT_SOURCE_DIR}
              GCOVR_BUILDDIR=${PROJECT_BINARY_DIR}
              gcovr
                --root ${PROJECT_SOURCE_DIR}
                --object-directory ${PROJECT_BINARY_DIR}
                --exclude '.*third_party.*'
                --exclude '.*tests/.*'
                --exclude '.*examples/.*'
                --exclude '.*benchmarks/.*'
                --gcov-ignore-parse-errors=negative_hits.warn_once_per_file
                --html --html-details -o coverage.html
      WORKING_DIRECTORY ${PROJECT_BINARY_DIR}
      COMMENT "Generating coverage report"
    )
  else()
    message(WARNING "Coverage not supported for this compiler")
  endif()
endif()

if(NOT DEFINED UNI20_ASYNC_DEBUG)
    if(CMAKE_BUILD_TYPE STREQUAL "Debug")
        set(UNI20_ASYNC_DEBUG ON CACHE BOOL "Enable Async debug counters and tracing" FORCE)
    else()
        set(UNI20_ASYNC_DEBUG OFF CACHE BOOL "Enable Async debug counters and tracing" FORCE)
    endif()
endif()

if(NOT UNI20_BUILD_EXTERNAL_TESTS)
  # Directory-scoped settings must not overwrite a consuming project's cache.
  foreach(_uni20_dependency_option IN ITEMS FMT_TEST BENCHMARK_ENABLE_TESTING
      TBB_TEST TBB_BUILD_TESTS BUILD_GMOCK BUILD_GTEST INSTALL_GTEST)
    if(NOT DEFINED ${_uni20_dependency_option})
      set(${_uni20_dependency_option} OFF)
    endif()
  endforeach()
endif()

if(UNI20_ENABLE_WARNINGS)
  # -Wtype-limits is off: GCC reports `axis < rank` as always false when a generic
  # lambda inside a template loops to a rank that is zero, so rank-generic code
  # would otherwise need rank-zero guards that change nothing.
  set(UNI20_WARN_FLAGS "-Wall;-Wextra;-Wattributes;-pedantic;-pedantic-errors;-fstrict-aliasing;-Wstrict-aliasing;-Wno-unused-parameter;-Wno-array-bounds;-Wno-type-limits")

  set(UNI20_WARN_FLAGS_INTERNAL "${UNI20_WARN_FLAGS};-Werror")
  # Apply these only where Uni20 creates its own targets. Dependencies may
  # intentionally test undefined macros when compiling their own sources.
  set(UNI20_PRIVATE_UNDEF_OPTIONS
    $<$<COMPILE_LANG_AND_ID:CXX,GNU,Clang,AppleClang>:-Wundef>
    $<$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>:-Xcompiler=-Wundef>
    $<$<COMPILE_LANG_AND_ID:CUDA,Clang>:-Wundef>)

  # Clang's narrower warning keeps the unsigned-compared-with-zero check that
  # -Wno-type-limits gives up, without GCC's rank-zero false positive. It applies
  # to C++ sources only: nvcc's host compiler may be GCC, which rejects it.
  set(UNI20_CXX_ONLY_WARN_FLAGS "")
  if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    set(UNI20_CXX_ONLY_WARN_FLAGS "-Wtautological-unsigned-zero-compare")
  endif()

  if(UNI20_EXTERNAL_NO_WARN)
    set(UNI20_WARN_FLAGS_EXTERNAL "")
  else()
    set(UNI20_WARN_FLAGS_EXTERNAL "${UNI20_WARN_FLAGS}")
  endif()
else()
  set(UNI20_WARN_FLAGS_INTERNAL "")
  set(UNI20_PRIVATE_UNDEF_OPTIONS "")
  set(UNI20_WARN_FLAGS_EXTERNAL "")
  set(UNI20_CXX_ONLY_WARN_FLAGS "")
endif()

function(relax_warnings target)
  if(NOT TARGET ${target})
    return() # target not created yet
  endif()

  # If this is an ALIAS target, resolve to the real one
  get_target_property(alias ${target} ALIASED_TARGET)
  if(alias)
    set(real_target ${alias})
  else()
    set(real_target ${target})
  endif()

  get_target_property(_target_type ${real_target} TYPE)
  get_target_property(_target_imported ${real_target} IMPORTED)

  set(_external_warning_flags)
  if(NOT _target_imported AND NOT _target_type STREQUAL "INTERFACE_LIBRARY")
    if(UNI20_EXTERNAL_NO_WARN)
      if(MSVC)
        list(APPEND _external_warning_flags /w)
      elseif(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang|AppleClang")
        list(APPEND _external_warning_flags -w)
      endif()
    elseif(UNI20_WARN_FLAGS_EXTERNAL)
      list(APPEND _external_warning_flags ${UNI20_WARN_FLAGS_EXTERNAL})
    endif()

    if(UNI20_EXTERNAL_NO_WERROR)
      if(MSVC)
        list(APPEND _external_warning_flags /WX-)
      elseif(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang|AppleClang")
        list(APPEND _external_warning_flags -Wno-error)
      endif()
    endif()

    if(_external_warning_flags)
      message(STATUS "Relaxing warnings for external target: ${real_target}")
      target_compile_options(${real_target} PRIVATE ${_external_warning_flags})
    endif()
  endif()

  # Let CMake interpret the original include paths and generator expressions.
  set_property(TARGET ${real_target} PROPERTY SYSTEM TRUE)
endfunction()

foreach(_uni20_warning_flag IN LISTS UNI20_WARN_FLAGS_INTERNAL)
  add_compile_options($<$<COMPILE_LANGUAGE:CXX>:${_uni20_warning_flag}>)
  if(NOT _uni20_warning_flag MATCHES "^-pedantic")
    add_compile_options(
      $<$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>:-Xcompiler=${_uni20_warning_flag}>
      $<$<COMPILE_LANG_AND_ID:CUDA,Clang>:${_uni20_warning_flag}>)
  endif()
endforeach()
foreach(_uni20_warning_flag IN LISTS UNI20_CXX_ONLY_WARN_FLAGS)
  add_compile_options($<$<COMPILE_LANGUAGE:CXX>:${_uni20_warning_flag}>)
endforeach()

if(UNI20_SANITIZE)
  message(STATUS "Enabling sanitizers: ${UNI20_SANITIZE}")
  foreach(san IN LISTS UNI20_SANITIZE_LIST)
    if(san STREQUAL "memory" AND NOT CMAKE_CXX_COMPILER_ID MATCHES "Clang")
      message(FATAL_ERROR "UNI20_SANITIZE=memory requires Clang MemorySanitizer; GCC builds can use Valgrind Memcheck.")
    endif()
    list(APPEND SAN_FLAGS "-fsanitize=${san}")
  endforeach()

  list(APPEND SAN_FLAGS -fno-omit-frame-pointer -g)

  add_compile_options(${SAN_FLAGS})
  add_link_options(${SAN_FLAGS})
endif()

# Sub-modules, for detailed tracing/logging
set(SUBMODULES BLAS LAPACK CUBLAS CUSOLVER ASYNC TESTMODULE)

# Create an option for each module.
foreach(module IN LISTS SUBMODULES)
  # Convert the module name to upper case.
  string(TOUPPER "${module}" MODULE_UPPER)

   # Set the default value based on the module name.
   # the TEST module is for debugging the TRACE_MODULE macro, and defaults to ON
  if(module STREQUAL "TESTMODULE")
    set(default_value ON)
  else()
    set(default_value OFF)
  endif()

  # This creates options like UNI20_ENABLE_TRACE_BLAS2, UNI20_ENABLE_TRACE_BLAS3, etc.
  option(UNI20_ENABLE_TRACE_${MODULE_UPPER} "Enable tracing for ${module}" ${default_value})
endforeach()

set(UNI20_BACKEND_CUDA_DEFAULT OFF)
if(NOT UNI20_DOCS_WEB AND UNI20_ENABLE_CUDA)
  message(STATUS "CUDA support enabled. Looking for a CUDA compiler...")
  enable_language(CUDA)
  # Execution descriptors retain one C++ type identity across host and CUDA
  # translation units.  nvcc needs relaxed constexpr calls for value-semantic
  # libstdc++ components such as std::array and std::tuple.
  add_compile_options($<$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>:--expt-relaxed-constexpr>)
  set(UNI20_BACKEND_CUDA_DEFAULT ON)
endif()

include(Uni20Extents)
uni20_select_extents()

# Backends
option(UNI20_BACKEND_BLAS     "Enable the BLAS backend" ON)
option(UNI20_BACKEND_CUDA     "Enable the CUDA backend" ${UNI20_BACKEND_CUDA_DEFAULT})
option(UNI20_BACKEND_CUBLAS   "Enable the cuBLAS backend" ${UNI20_BACKEND_CUDA_DEFAULT})
option(UNI20_BACKEND_CUSOLVER "Enable the cuSOLVER backend" OFF)
option(UNI20_BACKEND_CUTENSOR "Enable cuTENSOR dense contraction, reduction and arithmetic permutations" OFF)
option(UNI20_BACKEND_CUTENSORNET "Enable the cuTensorNet decomposition backend" OFF)
foreach(_vendor IN ITEMS MKL OPENBLAS BLIS)
  uni20_auto_option(UNI20_BACKEND_${_vendor} AUTO "${_vendor} extensions of the selected BLAS library")
endforeach()
set(UNI20_BLAS_VENDOR "All" CACHE STRING "BLAS vendor hint passed to FindBLAS as BLA_VENDOR (for example: All, OpenBLAS, Generic, Intel10_64lp_seq, Intel10_64_dyn)")

if(UNI20_DOCS_WEB)
  set(UNI20_BACKEND_BLAS OFF CACHE BOOL "Enable the BLAS backend" FORCE)
  set(UNI20_BACKEND_CUDA OFF CACHE BOOL "Enable the CUDA backend" FORCE)
  set(UNI20_BACKEND_CUBLAS OFF CACHE BOOL "Enable the cuBLAS backend" FORCE)
  set(UNI20_BACKEND_CUTENSOR OFF CACHE BOOL "Enable cuTENSOR dense contraction, reduction and arithmetic permutations" FORCE)
  set(UNI20_BACKEND_CUTENSORNET OFF CACHE BOOL "Enable the cuTensorNet decomposition backend" FORCE)
  set(UNI20_BACKEND_CUSOLVER OFF CACHE BOOL "Enable the cuSOLVER backend" FORCE)
endif()

# Dependency: cuBLAS requires CUDA
if(UNI20_BACKEND_CUBLAS)
  if(DEFINED UNI20_BACKEND_CUDA AND NOT UNI20_BACKEND_CUDA)
    message(FATAL_ERROR "UNI20_BACKEND_CUBLAS requires UNI20_BACKEND_CUDA to be enabled.")
  endif()
  set(UNI20_BACKEND_CUDA ON CACHE BOOL "Enable the CUDA backend (required by cuBLAS)" FORCE)
endif()

if(UNI20_BACKEND_CUTENSOR AND NOT UNI20_BACKEND_CUDA)
  message(FATAL_ERROR "UNI20_BACKEND_CUTENSOR requires UNI20_BACKEND_CUDA")
endif()

if(UNI20_BACKEND_CUTENSORNET AND NOT UNI20_BACKEND_CUDA)
  message(FATAL_ERROR "UNI20_BACKEND_CUTENSORNET requires UNI20_BACKEND_CUDA")
endif()

# Dependency: cuSOLVER requires CUDA
if(UNI20_BACKEND_CUSOLVER)
  if(DEFINED UNI20_BACKEND_CUDA AND NOT UNI20_BACKEND_CUDA)
    message(FATAL_ERROR "UNI20_BACKEND_CUSOLVER requires UNI20_BACKEND_CUDA to be enabled.")
  endif()
  set(UNI20_BACKEND_CUDA ON CACHE BOOL "Enable the CUDA backend (required by cuSOLVER)" FORCE)
endif()

if(NOT UNI20_DOCS_WEB)
  include(FetchContent)

  uni20_configure_scalar_providers()

  uni20_add_dependency(
    NAME fmt
    VERSION 11.1.0
    TARGET fmt::fmt
    REPO https://github.com/fmtlib/fmt.git
    TAG 11.1.4
  )

  if(UNI20_BUILD_CLI)
    include(Uni20CLI)
  endif()

  include(Uni20TbbRuntime)
  uni20_fetched_tbb_settings(_uni20_tbb_settings)
  uni20_add_dependency(
    NAME TBB
    VERSION 2022.3
    TARGET TBB::tbb
    REPO https://github.com/uxlfoundation/oneTBB
    TAG v2022.3.0
    COMPONENTS tbb
    DEFAULTS
      "TBB_TEST=OFF"
      "TBB_BUILD_TESTS=OFF"
    SETTINGS ${_uni20_tbb_settings}
  )

  uni20_configure_fetched_tbb_runtime(_uni20_tbb_bindings)
  include(Uni20TbbSanitizers)
  uni20_configure_tbb_sanitizers(${_uni20_tbb_bindings})

  # Optionally fetch GoogleTest for unit testing
  if(UNI20_BUILD_TESTS)
    set(_gtest_settings)
    if(MSVC)
      # GoogleTest defaults to the static MSVC runtime (/MT); opt into the shared
      # CRT so that gtest links cleanly with uni20's /MD configuration.
      set(_gtest_settings SETTINGS "gtest_force_shared_crt:BOOL=ON")
    endif()

    uni20_add_dependency(
      NAME GTest
      VERSION 1.12.0
      TARGET GTest::gtest
      REPO https://github.com/google/googletest.git
      TAG v1.17.0
      ${_gtest_settings}
    )
  endif()

  # Optionally fetch Google Benchmark for performance testing
  if(UNI20_BUILD_BENCH)
    uni20_add_dependency(
      NAME benchmark
      VERSION 1.6.1
      TARGET benchmark::benchmark
      REPO https://github.com/google/benchmark.git
      TAG v1.9.0
      DEFAULTS
        "BENCHMARK_ENABLE_TESTING=OFF"
        "BENCHMARK_ENABLE_GTEST_TESTS=OFF"
        "BENCHMARK_ENABLE_INSTALL=OFF"
      SETTINGS
        "BENCHMARK_ENABLE_EXCEPTIONS=ON"
    )
  endif()

  # Set IPO defaults after fetched dependencies, before Uni20's own targets.
  include(Uni20IPO)
  # Work around a compiler defect, also only for Uni20's own targets.
  include(Uni20GccCollector)

  # Create an interface library for common dependencies
  add_library(uni20_deps INTERFACE)
  uni20_apply_initialization_configuration(uni20_deps)
  target_compile_features(uni20_deps INTERFACE cxx_std_23)
  target_link_libraries(uni20_deps INTERFACE fmt::fmt)
  # config.hpp selects one backend set throughout the build, including C++ consumers.
  if(UNI20_ENABLE_CUDA)
    find_package(CUDAToolkit REQUIRED)
    target_link_libraries(uni20_deps INTERFACE CUDA::cudart)
    if(UNI20_BACKEND_CUBLAS)
      target_link_libraries(uni20_deps INTERFACE CUDA::cublas)
      include(CheckCXXSymbolExists)
      include(CMakePushCheckState)
      cmake_push_check_state(RESET)
      set(CMAKE_REQUIRED_LIBRARIES CUDA::cublas)
      check_cxx_symbol_exists(cublasSgemmGroupedBatched "cublas_v2.h" UNI20_CUBLAS_HAS_SGEMM_GROUPED_BATCHED)
      check_cxx_symbol_exists(cublasDgemmGroupedBatched "cublas_v2.h" UNI20_CUBLAS_HAS_DGEMM_GROUPED_BATCHED)
      cmake_pop_check_state()
    endif()
    if(UNI20_BACKEND_CUSOLVER)
      target_link_libraries(uni20_deps INTERFACE CUDA::cusolver)
      include(CheckCXXSymbolExists)
      include(CMakePushCheckState)
      cmake_push_check_state(RESET)
      set(CMAKE_REQUIRED_LIBRARIES CUDA::cusolver)
      check_cxx_symbol_exists(cusolverDnXgeev "cusolverDn.h" UNI20_CUSOLVER_HAS_XGEEV)
      check_cxx_symbol_exists(cusolverDnXstedc "cusolverDn.h" UNI20_CUSOLVER_HAS_XSTEDC)
      cmake_pop_check_state()
    endif()
  endif()
  if(UNI20_HAS_MPREAL)
    target_link_libraries(uni20_deps INTERFACE uni20_mpc)
  endif()
  # Binary128's scalar math currently comes from MPLAPACK even without kernels.
  if(UNI20_HAS_FLOAT128)
    target_link_libraries(uni20_deps INTERFACE mplapack::mplapack_binary128)
  endif()
  if(UNI20_HAS_MPLAPACK_MPREAL)
    target_link_libraries(uni20_deps INTERFACE mplapack::mplapack_mpfr)
  endif()

  # Add subdirectories
  add_subdirectory(src)

  if(UNI20_BUILD_PYTHON)
    add_subdirectory(bindings/python)
  endif()

  if(UNI20_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
  endif()

  if(UNI20_BUILD_BENCH)
    add_subdirectory(benchmarks)
  endif()

  if(UNI20_BUILD_EXAMPLES)
    add_subdirectory(examples)
  endif()

  # Optional limit for CI hosts with little memory. It needs the targets above.
  include(Uni20ModelCompilePool)

  if(UNI20_BUILD_TESTS AND UNI20_ENABLE_CUDA AND CMAKE_GENERATOR MATCHES "^(Ninja|Unix Makefiles)")
    include(tests/cmake/cuda_header_audit.cmake)
  endif()

  if(UNI20_BUILD_ASM)
    add_subdirectory(asm)
  endif()
endif()

# Doxygen documentation target. Embedded builds opt in explicitly.
if(UNI20_BUILD_DOCS)
  find_package(Doxygen QUIET)

  if(DOXYGEN_FOUND)
    # Where to look for our sources and markdown files
    set(DOXYGEN_INPUT
        "${PROJECT_SOURCE_DIR}/README.md"
        "${PROJECT_SOURCE_DIR}/AGENTS.md"
        "${PROJECT_SOURCE_DIR}/src"
        "${PROJECT_SOURCE_DIR}/examples"
        "${PROJECT_SOURCE_DIR}/docs"
    )
    list(JOIN DOXYGEN_INPUT " " DOXYGEN_INPUT)

    # FILE_PATTERNS already excludes LaTeX sources and rendered PDFs. Keep the
    # Markdown index under docs/latex in the generated documentation.
    set(DOXYGEN_EXCLUDE "")

    set(DOXYGEN_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}/docs")
    if(UNI20_DOCS_WEB)
      set(DOXYGEN_HTML_EXTRA_STYLESHEET "${PROJECT_SOURCE_DIR}/docs/doxygen-custom.css")
    else()
      set(DOXYGEN_HTML_EXTRA_STYLESHEET "")
    endif()

    # Configure the Doxyfile from a template
    set(DOXYFILE_IN   "${PROJECT_SOURCE_DIR}/docs/Doxyfile.in")
    set(DOXYFILE_OUT  "${PROJECT_BINARY_DIR}/docs/Doxyfile")

    configure_file(${DOXYFILE_IN} ${DOXYFILE_OUT} @ONLY)

    set(_uni20_doc_target uni20_doc)
    if(PROJECT_IS_TOP_LEVEL)
      set(_uni20_doc_target doc)
    endif()
    add_custom_target(${_uni20_doc_target}
      COMMAND ${DOXYGEN_EXECUTABLE} ${DOXYFILE_OUT}
      WORKING_DIRECTORY ${PROJECT_BINARY_DIR}
      COMMENT "Generating API and Markdown documentation with Doxygen"
      VERBATIM
    )
  else()
    message(WARNING "Doxygen not found; Uni20 documentation target will be unavailable.")
  endif()
endif()

# ------------------------------
# Uni20 option summary
# ------------------------------

# Helper to print all UNI20_* options (excluding advanced unless user asked)
# options starting UNI20_DETECTED_ are part of the environment, not variables
# that we expect users will override.
message(STATUS "")
message(STATUS "===== Uni20 Build Options =====")
get_cmake_property(_vars CACHE_VARIABLES)
foreach(v ${_vars})
  if(v MATCHES "^UNI20_" AND NOT v MATCHES "^UNI20_DETECTED_")
    get_property(_help CACHE ${v} PROPERTY HELPSTRING)
    get_property(_adv  CACHE ${v} PROPERTY ADVANCED)
    if(NOT _adv OR UNI20_SHOW_ADVANCED)
      message(STATUS "${v} = ${${v}}   # ${_help}")
    endif()
  endif()
endforeach()

message(STATUS "")

# Determine current build type (for single-config generators)
if(NOT CMAKE_BUILD_TYPE AND CMAKE_CONFIGURATION_TYPES)
  set(_current_config "Release") # default assumption for multi-config
else()
  set(_current_config "${CMAKE_BUILD_TYPE}")
endif()
string(TOUPPER "${_current_config}" _config_uc)

set(_well_known
  CMAKE_SYSTEM_VERSION
  CMAKE_SYSTEM_PROCESSOR
  CMAKE_BUILD_TYPE
  CMAKE_INSTALL_PREFIX
  BUILD_SHARED_LIBS
  CMAKE_CXX_FLAGS
  CMAKE_CXX_FLAGS_${_config_uc}
)

message(STATUS "===== Common CMake Options =====")
foreach(v IN LISTS _well_known)
  if(DEFINED ${v})
    if(DEFINED CACHE{${v}})
      get_property(_help CACHE ${v} PROPERTY HELPSTRING)
      message(STATUS "${v} = ${${v}}   # ${_help}")
    else()
      message(STATUS "${v} = ${${v}}")
    endif()
  else()
    message(STATUS "${v} = # (not set)")
  endif()
endforeach()
message(STATUS "")

message(STATUS "===== Detected Environment =====")
foreach(v ${_vars})
  if(v MATCHES "^UNI20_DETECTED_")
    get_property(_help CACHE ${v} PROPERTY HELPSTRING)
    message(STATUS "${v} = ${${v}}   # ${_help}")
  endif()
endforeach()

message(STATUS "")
