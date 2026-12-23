# The model programs (examples/models and tests/models) take far more compiler
# memory than the rest of Uni20. With GCC's collector off (see
# Uni20GccCollector.cmake), xy_hotrg_example.cpp needs about 12 GiB in a Debug
# build with binary128 kernels, and others need 6 to 9 GiB. Two of them do not
# fit together on a GitHub runner with 16 GB.
#
# UNI20_MODEL_COMPILE_JOBS limits how many of these sources Ninja compiles at
# once. The rest of the build keeps its parallelism. Other generators ignore it.
set(UNI20_MODEL_COMPILE_JOBS 0 CACHE STRING "Number of model sources that Ninja compiles at once (0: no limit)")
if(UNI20_MODEL_COMPILE_JOBS GREATER 0)
  # CMake reads CMAKE_JOB_POOLS only while the property is unset. Keep its pools.
  get_property(_uni20_job_pools_set GLOBAL PROPERTY JOB_POOLS SET)
  if(NOT _uni20_job_pools_set)
    set_property(GLOBAL PROPERTY JOB_POOLS ${CMAKE_JOB_POOLS})
  endif()
  set_property(GLOBAL APPEND PROPERTY JOB_POOLS uni20_model_compile=${UNI20_MODEL_COMPILE_JOBS})
  set(_uni20_model_targets "")
  if(UNI20_BUILD_EXAMPLES)
    get_property(_uni20_examples DIRECTORY "${PROJECT_SOURCE_DIR}/examples" PROPERTY BUILDSYSTEM_TARGETS)
    foreach(_uni20_example IN LISTS _uni20_examples)
      get_property(_uni20_sources TARGET ${_uni20_example} PROPERTY SOURCES)
      if(_uni20_sources MATCHES "(^|;)models/")
        list(APPEND _uni20_model_targets ${_uni20_example})
      endif()
    endforeach()
  endif()
  if(TARGET uni20_models_tests)
    list(APPEND _uni20_model_targets uni20_models_tests)
  endif()
  foreach(_uni20_model_target IN LISTS _uni20_model_targets)
    set_property(TARGET ${_uni20_model_target} PROPERTY JOB_POOL_COMPILE uni20_model_compile)
  endforeach()
  list(JOIN _uni20_model_targets ", " _uni20_model_targets)
  message(STATUS "At most ${UNI20_MODEL_COMPILE_JOBS} model source(s) compile at once: ${_uni20_model_targets}")
endif()
