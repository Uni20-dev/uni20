find_package(CUDAToolkit REQUIRED)
find_path(CUTENSOR_INCLUDE_DIR cutensor.h
  HINTS "${CUTENSOR_ROOT}" ENV CUTENSOR_ROOT
  PATH_SUFFIXES "libcutensor/${CUDAToolkit_VERSION_MAJOR}" include REQUIRED)
find_library(CUTENSOR_LIBRARY cutensor
  HINTS "${CUTENSOR_ROOT}" ENV CUTENSOR_ROOT
  PATH_SUFFIXES "lib/${CUDAToolkit_VERSION_MAJOR}" "libcutensor/${CUDAToolkit_VERSION_MAJOR}" lib lib64 REQUIRED)

foreach(component MAJOR MINOR PATCH)
  file(STRINGS "${CUTENSOR_INCLUDE_DIR}/cutensor.h" version_line
    REGEX "^#define CUTENSOR_${component} +[0-9]+")
  string(REGEX MATCH "[0-9]+" CUTENSOR_${component} "${version_line}")
endforeach()
if(NOT CUTENSOR_MAJOR STREQUAL "2")
  message(FATAL_ERROR "UNI20_BACKEND_CUTENSOR requires the cuTENSOR 2.x API (${CUTENSOR_INCLUDE_DIR})")
endif()
include(CheckCXXSourceCompiles)
include(CMakePushCheckState)
cmake_push_check_state(RESET)
set(CMAKE_REQUIRED_INCLUDES "${CUTENSOR_INCLUDE_DIR}")
set(CMAKE_REQUIRED_LIBRARIES "${CUTENSOR_LIBRARY}" CUDA::cudart)
# Check the selected library as well as the header (cross-compilation needs no GPU).
unset(UNI20_CUTENSOR_DENSE_OPERATIONS CACHE)
check_cxx_source_compiles([=[
  #include <cutensor.h>
  int main() {
    auto volatile create_plan = &cutensorCreatePlan;
    auto volatile create_op = &cutensorCreateContraction;
    auto volatile contract = &cutensorContract;
    auto volatile create_reduction = &cutensorCreateReduction;
    auto volatile reduce = &cutensorReduce;
    auto volatile create_permutation = &cutensorCreatePermutation;
    auto volatile permute = &cutensorPermute;
    auto volatile create_binary = &cutensorCreateElementwiseBinary;
    auto volatile binary = &cutensorElementwiseBinaryExecute;
    return !create_plan || !create_op || !contract || !create_reduction || !reduce ||
           !create_permutation || !permute || !create_binary || !binary;
  }
]=] UNI20_CUTENSOR_DENSE_OPERATIONS)
cmake_pop_check_state()
if(NOT UNI20_CUTENSOR_DENSE_OPERATIONS)
  message(FATAL_ERROR "The selected cuTENSOR library lacks the required 2.x dense operations API: ${CUTENSOR_LIBRARY}")
endif()
message(STATUS "cuTENSOR ${CUTENSOR_MAJOR}.${CUTENSOR_MINOR}.${CUTENSOR_PATCH}: ${CUTENSOR_LIBRARY}")

add_library(uni20_backend_cutensor STATIC operations.cpp)
target_link_libraries(uni20_backend_cutensor PUBLIC uni20_backend_cuda "${CUTENSOR_LIBRARY}")
target_include_directories(uni20_backend_cutensor SYSTEM PUBLIC "${CUTENSOR_INCLUDE_DIR}")
