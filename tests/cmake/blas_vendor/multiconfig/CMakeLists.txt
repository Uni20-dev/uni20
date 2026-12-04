cmake_minimum_required(VERSION 3.28)
project(blas_vendor_multiconfig LANGUAGES NONE)
set(CMAKE_CONFIGURATION_TYPES "Debug;Release" CACHE STRING "Configurations under test" FORCE)
add_library(BLAS::BLAS INTERFACE IMPORTED)
add_library(provider UNKNOWN IMPORTED)
target_link_libraries(BLAS::BLAS INTERFACE provider)
set_target_properties(provider PROPERTIES IMPORTED_CONFIGURATIONS "DEBUG;RELEASE"
  IMPORTED_LOCATION_DEBUG "${CMAKE_CURRENT_BINARY_DIR}/libopenblas-debug.so"
  IMPORTED_LOCATION_RELEASE "${CMAKE_CURRENT_BINARY_DIR}/libopenblas.so")
include("${UNI20_SOURCE_DIR}/cmake/DetectBlasVendor.cmake")
detect_blas_vendor()
if(NOT UNI20_DETECTED_BLAS_VENDOR STREQUAL "OpenBLAS")
  message(FATAL_ERROR "Same provider in both configurations must identify OpenBLAS")
endif()
set_property(TARGET provider PROPERTY IMPORTED_LOCATION_RELEASE
  "${CMAKE_CURRENT_BINARY_DIR}/libmkl_rt.so")
detect_blas_vendor()
if(NOT UNI20_DETECTED_BLAS_VENDOR STREQUAL "Generic")
  message(FATAL_ERROR "Different configured providers cannot enable one shared vendor extension")
endif()

# A parent can choose a list of link items per configuration. Only the
# unconditional neighbors should contribute to configure-time detection.
# MKL::core follows the inner expression but still belongs to the Debug list.
add_library(MKL::core UNKNOWN IMPORTED)
set_target_properties(MKL::core PROPERTIES IMPORTED_LOCATION "${CMAKE_CURRENT_BINARY_DIR}/libmkl_core.a")
set_property(TARGET BLAS::BLAS PROPERTY INTERFACE_LINK_LIBRARIES
  -lm
  "$<$<CONFIG:Debug>:$<1:-lmkl_intel_lp64;-lmkl_sequential>;MKL::core;-pthread>"
  "$<$<CONFIG:Release>:-pthread;${CMAKE_CURRENT_BINARY_DIR}/libopenblas.a>"
  -ldl)
detect_blas_vendor()
if(NOT UNI20_DETECTED_BLAS_VENDOR STREQUAL "Generic" OR
    NOT UNI20_DETECTED_BLAS_LIBRARIES STREQUAL "-lm;-ldl")
  message(FATAL_ERROR "Detected ${UNI20_DETECTED_BLAS_VENDOR} from ${UNI20_DETECTED_BLAS_LIBRARIES}")
endif()
