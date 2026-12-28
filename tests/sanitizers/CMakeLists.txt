# Keep diagnostic allocation filtering separate from real owning-value leaks.
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  find_package(Python3 COMPONENTS Interpreter QUIET)
  if(Python3_Interpreter_FOUND)
    add_test(NAME Sanitizers.PrepareSymbols
      COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/test_prepare_symbols.py")
    set_tests_properties(Sanitizers.PrepareSymbols PROPERTIES LABELS sanitizers TIMEOUT 300)
  endif()
endif()

if(CMAKE_SYSTEM_NAME STREQUAL "Linux"
   AND ("address" IN_LIST UNI20_SANITIZE_LIST OR "leak" IN_LIST UNI20_SANITIZE_LIST))
  add_executable(uni20_dag_metadata_probe dag_metadata_probe.cpp)
  target_link_libraries(uni20_dag_metadata_probe PRIVATE uni20_common)
  target_compile_options(uni20_dag_metadata_probe PRIVATE -O1 -g1)
  add_test(NAME Sanitizers.DagMetadataPolicy
    COMMAND "${CMAKE_COMMAND}"
      "-Dprobe=$<TARGET_FILE:uni20_dag_metadata_probe>"
      "-Dsuppressions=${CMAKE_CURRENT_SOURCE_DIR}/lsan.supp"
      "-Dtest_binary_dir=${CMAKE_CURRENT_BINARY_DIR}"
      -P "${CMAKE_CURRENT_SOURCE_DIR}/check_dag_metadata.cmake")
  set_tests_properties(Sanitizers.DagMetadataPolicy PROPERTIES
    LABELS sanitizers TIMEOUT 600)

  # Exercise the qualified-symbol rule independently of source-line lookup.
  add_executable(uni20_dag_metadata_symbol_probe dag_metadata_probe.cpp)
  target_link_libraries(uni20_dag_metadata_symbol_probe PRIVATE uni20_common)
  target_compile_options(uni20_dag_metadata_symbol_probe PRIVATE -O1 -g0)
  add_test(NAME Sanitizers.DagMetadataSymbolPolicy
    COMMAND "${CMAKE_COMMAND}"
      "-Dprobe=$<TARGET_FILE:uni20_dag_metadata_symbol_probe>"
      "-Dsuppressions=${CMAKE_CURRENT_SOURCE_DIR}/lsan.supp"
      "-Dtest_binary_dir=${CMAKE_CURRENT_BINARY_DIR}/symbol-policy"
      -P "${CMAKE_CURRENT_SOURCE_DIR}/check_dag_metadata.cmake")
  set_tests_properties(Sanitizers.DagMetadataSymbolPolicy PROPERTIES
    LABELS sanitizers TIMEOUT 600)
endif()

# LSan subprocess controls intentionally fail on real leaks. Other builds do
# not register these checks; Linux is the validated LSan runtime here.
if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND UNI20_HAS_MPREAL
   AND ("address" IN_LIST UNI20_SANITIZE_LIST OR "leak" IN_LIST UNI20_SANITIZE_LIST))
  add_executable(uni20_mpfr_cache_probe mpfr_cache_probe.cpp)
  target_link_libraries(uni20_mpfr_cache_probe PRIVATE uni20_core)
  # Keep the owning-result allocation stack visible, including the templated
  # apply<&mpfr_atan> frame that an unanchored suppression would also match.
  target_compile_options(uni20_mpfr_cache_probe PRIVATE -O1 -g1)
  add_test(NAME Sanitizers.MpfrCachePolicy
    COMMAND "${CMAKE_COMMAND}"
      "-Dprobe=$<TARGET_FILE:uni20_mpfr_cache_probe>"
      "-Dsuppressions=${CMAKE_CURRENT_SOURCE_DIR}/lsan.supp"
      "-Dtest_binary_dir=${CMAKE_CURRENT_BINARY_DIR}"
      -P "${CMAKE_CURRENT_SOURCE_DIR}/check_mpfr_cache.cmake")
  set_tests_properties(Sanitizers.MpfrCachePolicy PROPERTIES
    LABELS sanitizers TIMEOUT 600)
endif()
