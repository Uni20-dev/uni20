# The HOTRG examples and the model tests take far more compiler memory than the
# rest of Uni20. With GCC's collector off (see Uni20GccCollector.cmake),
# xy_hotrg_example.cpp needs about 12 GiB in a Debug build with binary128
# kernels. Two such compiles do not fit together on a GitHub runner with 16 GB.
#
# UNI20_HOTRG_COMPILE_JOBS limits how many of them Ninja compiles at the same
# time. The rest of the build keeps its parallelism. Other generators ignore
# it.
set(UNI20_HOTRG_COMPILE_JOBS 0 CACHE STRING "Number of HOTRG sources that Ninja compiles at once (0: no limit)")
if(UNI20_HOTRG_COMPILE_JOBS GREATER 0)
  set_property(GLOBAL APPEND PROPERTY JOB_POOLS uni20_hotrg_compile=${UNI20_HOTRG_COMPILE_JOBS})
  set(_uni20_hotrg_targets "")
  if(UNI20_BUILD_EXAMPLES)
    get_property(_uni20_hotrg_targets DIRECTORY "${PROJECT_SOURCE_DIR}/examples" PROPERTY BUILDSYSTEM_TARGETS)
    list(FILTER _uni20_hotrg_targets INCLUDE REGEX "_hotrg_example$")
  endif()
  if(TARGET uni20_models_tests)
    list(APPEND _uni20_hotrg_targets uni20_models_tests)
  endif()
  foreach(_uni20_hotrg_target IN LISTS _uni20_hotrg_targets)
    set_property(TARGET ${_uni20_hotrg_target} PROPERTY JOB_POOL_COMPILE uni20_hotrg_compile)
  endforeach()
  list(JOIN _uni20_hotrg_targets ", " _uni20_hotrg_targets)
  message(STATUS "At most ${UNI20_HOTRG_COMPILE_JOBS} HOTRG source(s) compile at once: ${_uni20_hotrg_targets}")
endif()
