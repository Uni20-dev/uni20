# tests/async/CMakeLists.txt

add_test_module(async
  SOURCES test_async_basic.cpp test_async_awaiters.cpp test_async_concepts.cpp
          test_debug_scheduler.cpp
          test_async_task_await.cpp test_async_write_to.cpp test_async_ops.cpp
          test_async_destroy.cpp test_async_task_lifetime.cpp test_future_value.cpp test_reverse_value.cpp test_var.cpp
          test_async_deferred.cpp test_async_emplace.cpp test_async_default_init_threads.cpp
          test_async_move.cpp test_async_alias.cpp test_async_toys.cpp test_shared_storage.cpp
          test_task_registry.cpp test_task_registry_lifetime.cpp test_task_stacktrace.cpp
          test_async_unwinding.cpp test_async_caught_failure.cpp
  LIBS uni20_common uni20_async
)

# Put tests that use TBB into a separate module, since thread creation and death tests do not work well together
# https://github.com/google/googletest/blob/main/docs/advanced.md#death-tests-and-threads
add_test_module(async_tbb
  SOURCES test_tbb_numa_scheduler.cpp test_scheduler_stress.cpp test_tbb_scheduler.cpp
          test_tbb_single_concurrency.cpp test_tbb_wait.cpp test_async_unwinding_threads.cpp
          test_async_write_proxy_threads.cpp
  LIBS uni20_common uni20_async uni20_tbb
)

# The fetched provider uses thread-backed suspension under these sanitizers.
if("address" IN_LIST UNI20_SANITIZE_LIST OR "thread" IN_LIST UNI20_SANITIZE_LIST)
  # Both the module and the optional combined test executable compile this source.
  set_property(SOURCE test_tbb_numa_scheduler.cpp
    DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}" "${PROJECT_SOURCE_DIR}/tests"
    APPEND PROPERTY COMPILE_DEFINITIONS UNI20_TEST_TBB_THREAD_BACKED_WAITS=1)
endif()

# Set the deadline after GoogleTest has discovered the nested batch tests.
set_property(DIRECTORY APPEND PROPERTY TEST_INCLUDE_FILES "${CMAKE_CURRENT_SOURCE_DIR}/numa_batch_timeout.cmake")

if(UNI20_DEBUG_ASYNC_TASKS AND CMAKE_SYSTEM_NAME STREQUAL "Linux")
  add_executable(uni20_task_registry_signal_startup_test test_task_registry_signal_startup.cpp)
  target_link_libraries(uni20_task_registry_signal_startup_test PRIVATE uni20_async)
  add_test(
    NAME TaskRegistryDebugTest.SignalEnvironmentStartsDiagnosticsServiceAtStartup
    COMMAND
      ${CMAKE_COMMAND} -E env
      --unset=UNI20_DEBUG_DAG_REQUEST_FILE
      UNI20_DEBUG_DAG_SIGNAL=SIGUSR1
      UNI20_DEBUG_DAG_POLL_MS=10
      UNI20_DEBUG_DAG_OUTPUT_DIR=${CMAKE_CURRENT_BINARY_DIR}/task_registry_signal_startup
      UNI20_DEBUG_DAG_FILE_PREFIX=startup
      $<TARGET_FILE:uni20_task_registry_signal_startup_test>
  )
endif()

# Accounting uses real TBB workers; keep it separate from ordinary death tests.
add_test_module(task_accounting
  SOURCES test_task_accounting.cpp
  LIBS uni20_async uni20_tbb
)

if(UNI20_TBB_SOURCE STREQUAL "fetched" AND UNI20_SANITIZE_LIST)
  add_executable(uni20_tbb_sanitizer_allocator_test test_tbb_sanitizer_allocator.cpp)
  target_link_libraries(uni20_tbb_sanitizer_allocator_test PRIVATE uni20_tbb)
  add_test(NAME TbbRuntime.SanitizerUsesStandardAllocator COMMAND uni20_tbb_sanitizer_allocator_test)
elseif(UNI20_TBB_SOURCE STREQUAL "fetched" AND CMAKE_SYSTEM_NAME STREQUAL "Linux")
  get_target_property(_tbb_type tbb TYPE)
  if(_tbb_type STREQUAL "SHARED_LIBRARY")
    add_executable(uni20_tbb_runtime_paths_test test_tbb_runtime_paths.cpp)
    target_link_libraries(uni20_tbb_runtime_paths_test PRIVATE uni20_tbb)
    add_test(NAME TbbRuntime.FetchedLibrariesShareDirectory
      COMMAND uni20_tbb_runtime_paths_test $<TARGET_FILE:tbb> $<TARGET_FILE:tbbmalloc>)
  endif()
endif()
