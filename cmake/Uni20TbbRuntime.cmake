function(uni20_fetched_tbb_settings out)
  set(_settings TBBMALLOC_BUILD=ON)
  if(UNI20_SANITIZE_LIST)
    # oneTBB searches beside the scheduler. Isolate it from optional libraries
    # left by earlier builds in the same tree.
    string(JOIN "_" _output_base ${TBB_OUTPUT_DIR_BASE} uni20_sanitized)
    set(_settings TBBMALLOC_BUILD=OFF)
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_CXX_COMPILER_ID STREQUAL "GNU"
       AND "leak" IN_LIST UNI20_SANITIZE_LIST AND NOT "address" IN_LIST UNI20_SANITIZE_LIST)
      # GCC's standalone LSan can hang during hwloc plugin initialization.
      # Use oneTBB's fallback topology when hwloc would be autodetected.
      list(APPEND _settings TBB_DISABLE_HWLOC_AUTOMATIC_SEARCH=ON)
      string(APPEND _output_base "_lsan")
    endif()
    list(APPEND _settings "TBB_OUTPUT_DIR_BASE=${_output_base}")
  endif()
  set(${out} "${_settings}" PARENT_SCOPE)
endfunction()

# Keep the fetched scheduler and its runtime libraries together.
function(uni20_configure_fetched_tbb_runtime binding_targets_out)
  if(NOT UNI20_TBB_SOURCE STREQUAL "fetched")
    set(${binding_targets_out} "" PARENT_SCOPE)
    return()
  endif()
  # oneTBB loads these siblings on demand. Its hwloc detection determines
  # which variants exist, and a scheduler-only consumer also needs them built.
  set(_binding_libraries)
  foreach(_binding IN ITEMS tbbbind tbbbind_2_0 tbbbind_2_5)
    if(TARGET ${_binding} AND TARGET TBB::${_binding})
      add_dependencies(tbb ${_binding})
      list(APPEND _binding_libraries ${_binding})
    endif()
  endforeach()
  set(${binding_targets_out} "${_binding_libraries}" PARENT_SCOPE)
  if(_binding_libraries AND ("address" IN_LIST UNI20_SANITIZE_LIST OR "thread" IN_LIST UNI20_SANITIZE_LIST
                             OR "memory" IN_LIST UNI20_SANITIZE_LIST OR "leak" IN_LIST UNI20_SANITIZE_LIST))
    # oneTBB's glibc loader uses RTLD_DEEPBIND unless it detects a sanitizer.
    # Deep binding can bypass the sanitizer's allocator inside the binding library.
    target_compile_definitions(tbb PRIVATE __TBB_USE_SANITIZERS=1)
  endif()
  get_property(_multi_config GLOBAL PROPERTY GENERATOR_IS_MULTI_CONFIG)
  if(UNI20_SANITIZE_LIST AND CMAKE_BUILD_TYPE AND NOT _multi_config)
    # Single-config oneTBB puts its isolated path in LIBRARY_OUTPUT_DIRECTORY.
    # An inherited per-config property otherwise overrides that path.
    string(TOUPPER "${CMAKE_BUILD_TYPE}" _config)
    set_property(TARGET tbb ${_binding_libraries} PROPERTY "LIBRARY_OUTPUT_DIRECTORY_${_config}")
  endif()
  if(APPLE)
    set(_uni20_tbb_origin "@loader_path")
  else()
    set(_uni20_tbb_origin "$ORIGIN")
  endif()
  set(_runtime_libraries tbb)
  if(TARGET tbbmalloc)
    list(APPEND _runtime_libraries tbbmalloc)
    # oneTBB compiles tbbmalloc as C++ and links it with the C driver. Mixed
    # toolchains cannot consume one another's LTO objects.
    get_target_property(_malloc_source tbbmalloc SOURCE_DIR)
    get_directory_property(_c_id DIRECTORY "${_malloc_source}" DEFINITION CMAKE_C_COMPILER_ID)
    get_directory_property(_c_version DIRECTORY "${_malloc_source}" DEFINITION CMAKE_C_COMPILER_VERSION)
    if(NOT _c_id STREQUAL CMAKE_CXX_COMPILER_ID OR NOT _c_version VERSION_EQUAL CMAKE_CXX_COMPILER_VERSION)
      set_property(TARGET tbbmalloc PROPERTY INTERPROCEDURAL_OPTIMIZATION OFF)
      foreach(_config IN LISTS CMAKE_CONFIGURATION_TYPES CMAKE_BUILD_TYPE)
        string(TOUPPER "${_config}" _config)
        set_property(TARGET tbbmalloc PROPERTY INTERPROCEDURAL_OPTIMIZATION_${_config} OFF)
      endforeach()
    endif()
  endif()

  # Using the install path in both trees avoids CMake's build-time padding and
  # excludes inherited MKL directories from the loader search inside oneTBB.
  set_target_properties(${_runtime_libraries} PROPERTIES
    BUILD_WITH_INSTALL_RPATH ON
    INSTALL_RPATH "${_uni20_tbb_origin}"
    INSTALL_RPATH_USE_LINK_PATH OFF)

  # FetchContent normally excludes upstream install rules from the parent.
  FetchContent_GetProperties(TBB BINARY_DIR _uni20_tbb_binary)
  get_directory_property(_uni20_tbb_excluded DIRECTORY "${_uni20_tbb_binary}" EXCLUDE_FROM_ALL)
  if(_uni20_tbb_excluded)
    add_custom_target(uni20_tbb_runtime_libraries ALL DEPENDS ${_runtime_libraries})
    include(GNUInstallDirs)
    install(TARGETS ${_runtime_libraries} ${_binding_libraries}
      LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}" COMPONENT runtime NAMELINK_COMPONENT devel
      ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}" COMPONENT devel)
  endif()
endfunction()
