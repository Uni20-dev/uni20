# Give every eligible header its own translation unit so earlier includes cannot
# supply a missing feature macro. The aggregate target provides consumer usage
# requirements, including system include directories for external dependencies.
set(probe_targets uni20_first_include_flags)
if(UNI20_ENABLE_CUDA)
  # CUDA-facing .hpp files also receive a device preprocessor check. Their host
  # C++23 declarations need not be accepted in the device compiler's C++20 mode.
  list(APPEND probe_targets uni20_device_preprocess_flags)
endif()
foreach(target IN LISTS probe_targets)
  add_library(${target} OBJECT EXCLUDE_FROM_ALL)
  # uni20/common/gtest.hpp needs GoogleTest, which may be a fetched copy.
  target_link_libraries(${target} PRIVATE uni20 uni20_tbb GTest::gtest)
  if(TARGET uni20_cli)
    target_link_libraries(${target} PRIVATE uni20_cli)
  endif()
  if(TARGET mplapack::mplapack_binary80 AND UNI20_HAS_MPLAPACK_FLOAT80)
    target_link_libraries(${target} PRIVATE mplapack::mplapack_binary80)
  endif()
  set_target_properties(${target} PROPERTIES EXPORT_COMPILE_COMMANDS ON
    UNITY_BUILD OFF DISABLE_PRECOMPILE_HEADERS ON
    CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED ON)
  target_compile_options(${target} PRIVATE
    "$<$<COMPILE_LANG_AND_ID:CXX,GNU,Clang,AppleClang>:-Werror=undef>"
    "$<$<COMPILE_LANG_AND_ID:CUDA,Clang>:-Werror=undef>"
    "$<$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>:-Xcompiler=-Werror=undef>")
endforeach()

function(uni20_header_skip_reason header output)
  set(reason "")
  if(NOT UNI20_ENABLE_CUDA AND header MATCHES "[.]cuh$")
    set(reason "CUDA compiler disabled")
  elseif(NOT TARGET uni20_cli AND header MATCHES "^uni20/cli/")
    set(reason "CLI11 support disabled")
  elseif(NOT TARGET uni20_backend_blis AND header STREQUAL "uni20/backend/blas/blis/copym_call.hpp")
    set(reason "BLIS backend unavailable")
  elseif(NOT TARGET uni20_backend_mkl AND header MATCHES "^uni20/backend/blas/mkl/")
    set(reason "MKL backend unavailable")
  elseif(NOT TARGET uni20_backend_openblas AND header MATCHES "^uni20/backend/blas/openblas/")
    set(reason "OpenBLAS backend unavailable")
  elseif(header STREQUAL "uni20/linalg/backends/blas/omatcopy_call.hpp"
      AND NOT (TARGET uni20_backend_openblas OR TARGET uni20_backend_mkl))
    set(reason "omatcopy requires an OpenBLAS or MKL provider header")
  elseif(NOT TARGET uni20_backend_blas
      AND header MATCHES "/(backend/blas/backend_blas|linalg/blas/(blas|gemm|gemv)|linalg/backends/blas/gemv)[.]hpp$")
    set(reason "BLAS backend disabled")
  elseif(NOT UNI20_HAS_FLOAT80 AND header MATCHES "/(binary80|binary80_common|lu_binary80|linear_solve_binary80)[.]hpp$")
    set(reason "native float80 scalar support disabled")
  elseif(NOT UNI20_HAS_MPREAL AND
      (header MATCHES "/(mpreal[^/]*|mpcomplex|mpfr|mpfr_common|mpfr_scratch|linear_solve_mpfr|lu_mpfr)[.]hpp$"
       OR header MATCHES "^uni20/core/(exact_rational|detail/(exact_bernoulli|scaled_rational))[.]hpp$"))
    set(reason "GMP/MPFR/MPC scalar support disabled")
  elseif(NOT UNI20_HAS_MPLAPACK_FLOAT128 AND header MATCHES "/lapack/mplapack/(band|general|tridiagonal)[.]hpp$")
    set(reason "MPLAPACK binary128 kernels unavailable")
  elseif(NOT UNI20_HAS_MPLAPACK_MPREAL AND header MATCHES "/backend/mplapack/precision_scope[.]hpp$")
    set(reason "MPLAPACK MPFR headers unavailable")
  elseif(NOT (UNI20_HAS_MPLAPACK_FLOAT80 OR UNI20_HAS_MPLAPACK_MPREAL)
      AND (header MATCHES "/backend/mplapack/(decompositions|diagnostics)_impl[.]hpp$"
           OR header MATCHES "/backends/lapack/(decompositions_packed|packed_decomposition_capabilities)[.]hpp$"))
    set(reason "MPLAPACK binary80 and MPFR kernels unavailable")
  elseif(NOT UNI20_ENABLE_CUDA AND header MATCHES "/(cuda|cublas|cusolver|cutensor|cutensornet)/|/(debug_cuda_scheduler|tbb_cuda_scheduler|cuda_accessor|cuda_storage|cuda_access|cuda_output)[.]hpp$")
    if(NOT header MATCHES "/(resource_pool|device|owner_thread|elementwise_plan)[.]hpp$")
      set(reason "CUDA toolkit disabled")
    endif()
  elseif(NOT TARGET uni20_backend_cublas
      AND (header MATCHES "/cublas/" OR header STREQUAL "uni20/symmetry/cuda_block_contraction.hpp"))
    set(reason "cuBLAS backend disabled")
  elseif(NOT TARGET uni20_backend_cusolver AND header MATCHES "/cusolver/")
    set(reason "cuSOLVER backend disabled")
  elseif(NOT TARGET uni20_backend_cutensor AND header MATCHES "/cutensor/")
    set(reason "cuTENSOR backend disabled")
  elseif(NOT TARGET uni20_backend_cutensornet AND header MATCHES "/cutensornet/")
    set(reason "cuTensorNet backend disabled")
  endif()
  set(${output} "${reason}" PARENT_SCOPE)
endfunction()

file(GLOB_RECURSE headers CONFIGURE_DEPENDS RELATIVE "${PROJECT_SOURCE_DIR}/src"
  "${PROJECT_SOURCE_DIR}/src/*.hpp" "${PROJECT_SOURCE_DIR}/src/*.cuh")
set(manifest "")
foreach(header IN LISTS headers)
  uni20_header_skip_reason("${header}" skip)
  if(skip)
    string(APPEND manifest "skip ${header} -- ${skip}\n")
    continue()
  endif()
  if(header MATCHES "[.]cuh$")
    set(languages cu)
  else()
    set(languages cpp)
    if(UNI20_ENABLE_CUDA AND header MATCHES "cuda|cublas|cusolver|cutensor")
      list(APPEND languages cu)
    endif()
  endif()
  foreach(ext IN LISTS languages)
    set(unit "${CMAKE_CURRENT_BINARY_DIR}/first/$<CONFIG>/${header}.${ext}")
    set(preamble "")
    if(header STREQUAL "uni20/backend/blas/reference/detail/blasproto.hpp")
      # The same complex-double instantiation used by reference_blas.hpp.
      set(preamble "#define BLASCHAR z\n#define BLASTYPE complex128\n#define BLASREALTYPE float64\n#define BLASCOMPLEX 1\n")
    endif()
    file(GENERATE OUTPUT "${unit}" CONTENT "${preamble}#include <${header}>\n")
    if(ext STREQUAL "cu" AND header MATCHES "[.]hpp$")
      target_sources(uni20_device_preprocess_flags PRIVATE "${unit}")
    else()
      target_sources(uni20_first_include_flags PRIVATE "${unit}")
    endif()
    string(APPEND manifest "${ext} ${header}\n")
  endforeach()
endforeach()
# These consumer headers become available through the normal target dependencies.
# Keep them out of the preprocessor check, which can run immediately after configure.
foreach(header IN ITEMS uni20/config.hpp uni20/buildinfo.hpp uni20/source_revision.hpp)
  set(unit "${CMAKE_CURRENT_BINARY_DIR}/generated/$<CONFIG>/${header}.cpp")
  file(GENERATE OUTPUT "${unit}" CONTENT "#include <${header}>\n")
  target_sources(uni20_first_include_flags PRIVATE "${unit}")
endforeach()
set(manifest_file "${CMAKE_CURRENT_BINARY_DIR}/headers-$<CONFIG>.txt")
file(GENERATE OUTPUT "${manifest_file}" CONTENT "${manifest}")

find_package(Python3 REQUIRED COMPONENTS Interpreter)
set(check Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/check_first_includes.py"
  --build "${CMAKE_BINARY_DIR}" --probes "${CMAKE_CURRENT_BINARY_DIR}/first/$<CONFIG>"
  --manifest "${manifest_file}")
# Build the same probes as ordinary translation units only when explicitly requested.
add_custom_target(uni20_compile_first_includes
  COMMAND ${CMAKE_COMMAND} -E cat "${manifest_file}"
  DEPENDS uni20_first_include_flags VERBATIM)
add_custom_target(uni20_check_first_includes COMMAND ${check} VERBATIM)
if(TARGET uni20_device_preprocess_flags)
  # The CUDA C++20 pass over host C++23 headers uses the preprocessor.
  add_dependencies(uni20_compile_first_includes uni20_check_first_includes)
endif()
add_test(NAME Headers.FirstInclude COMMAND ${check})
set_tests_properties(Headers.FirstInclude PROPERTIES LABELS headers TIMEOUT 1800)
