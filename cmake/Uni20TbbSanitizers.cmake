# Keep the historical oneTBB instrumentation boundary local to its compiled
# implementation. Public headers instantiated by consumers remain instrumented.
function(uni20_configure_tbb_sanitizers)
  if(NOT UNI20_SANITIZE_LIST)
    return()
  endif()

  get_target_property(_tbb_target TBB::tbb ALIASED_TARGET)
  if(NOT _tbb_target)
    set(_tbb_target TBB::tbb)
  endif()
  get_target_property(_tbb_imported "${_tbb_target}" IMPORTED)
  if(_tbb_imported)
    message(STATUS "oneTBB is prebuilt; its sanitizer instrumentation is unchanged")
    if("address" IN_LIST UNI20_SANITIZE_LIST OR "thread" IN_LIST UNI20_SANITIZE_LIST
       OR "memory" IN_LIST UNI20_SANITIZE_LIST OR "leak" IN_LIST UNI20_SANITIZE_LIST)
      # A prebuilt scheduler loads its NUMA binding library with RTLD_DEEPBIND
      # unless TBB_ENABLE_SANITIZERS is set. ASan, TSan and MSan end the process
      # on that flag, and deep binding bypasses a sanitizer's allocator. The
      # fetched scheduler omits the flag at compile time.
      message(STATUS "CTest sets TBB_ENABLE_SANITIZERS=1 so that oneTBB loads its NUMA binding without RTLD_DEEPBIND")
      set_property(DIRECTORY "${PROJECT_SOURCE_DIR}" APPEND PROPERTY TEST_INCLUDE_FILES
        "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/Uni20TbbSanitizerTestEnvironment.cmake")
    endif()
    return()
  endif()

  if(NOT "address" IN_LIST UNI20_SANITIZE_LIST
     AND NOT "undefined" IN_LIST UNI20_SANITIZE_LIST
     AND NOT "thread" IN_LIST UNI20_SANITIZE_LIST)
    return()
  endif()

  message(STATUS "Disabling sanitizer instrumentation for the oneTBB implementation (${UNI20_SANITIZE})")
  # Source properties set here would not reach oneTBB's directory. PRIVATE
  # target options apply there without disabling checks in linked consumers.
  # Scheduler-to-binding handoffs cross this same implementation boundary.
  foreach(_target IN ITEMS "${_tbb_target}" ${ARGN})
    target_compile_options("${_target}" PRIVATE -fno-sanitize=all)
  endforeach()
  if("address" IN_LIST UNI20_SANITIZE_LIST OR "thread" IN_LIST UNI20_SANITIZE_LIST)
    # Disabling instrumentation also disables the compiler's sanitizer macros.
    # Preserve oneTBB's sanitizer-selected coroutine implementation: switching
    # an instrumented caller through makecontext/swapcontext is unsupported.
    target_compile_definitions("${_tbb_target}" PRIVATE __TBB_RESUMABLE_TASKS_USE_THREADS=1)
  endif()
endfunction()
